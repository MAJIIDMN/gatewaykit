"""Replay a labelled traffic file through a gateway config, offline, on a simulated clock.

Each traffic line's `t` drives the clock that rate limits and circuit breakers read, so a replay of
minutes of traffic takes well under a second and gives the same numbers every run.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gatewaykit.config import GatewayConfig
from gatewaykit.core.registry import StageSpec
from gatewaykit.core.schemas import ChatCompletionRequest, GatewayError
from gatewaykit.gateway import Gateway

LIMIT_STATUSES = {402, 429}


def load_traffic(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


@dataclass
class Row:
    id: str
    status: int
    difficulty: str
    model: str | None = None
    provider: str | None = None
    cache: str = "miss"
    correct: bool = False
    false_hit: bool = False
    fallback: bool = False
    attempts: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class _SimClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def _no_sleep(_: float) -> None:
    return None


def prepare(config: GatewayConfig, down: list[str] | None = None) -> GatewayConfig:
    """Copy of `config` that keeps usage in memory and forces the `down` providers to fail."""
    cfg = config.model_copy(deep=True)
    cfg.usage = StageSpec(impl="memory")
    for name in down or []:
        if name not in cfg.providers:
            raise ValueError(f"unknown provider {name!r}; configured: {', '.join(cfg.providers)}")
        spec = cfg.providers[name]
        if spec.impl != "fake":
            raise ValueError(f"chaos needs fake providers; {name!r} is {spec.impl!r}")
        spec.__pydantic_extra__["always_fail"] = True
    return cfg


async def _replay(
    config: GatewayConfig, traffic: list[dict[str, Any]]
) -> tuple[list[Row], Gateway]:
    clock = _SimClock()
    gateway = Gateway(config, clock=clock, sleep=_no_sleep, rng=random.Random(0))
    rows = []
    for line in traffic:
        clock.now = float(line.get("t", clock.now))
        meta = {"expected": line["expected"], "difficulty": line["difficulty"]}
        if "group" in line:
            meta["group"] = line["group"]
        request = ChatCompletionRequest(
            model=line.get("model", config.router_alias),
            messages=line["messages"],
            metadata=meta,
        )
        row = Row(id=line["id"], status=200, difficulty=line["difficulty"])
        try:
            result = await gateway.handle(request, line.get("api_key"))
        except GatewayError as e:
            row.status = e.status
        else:
            rec = result.record
            row.model, row.provider, row.cache = rec.model, rec.provider, rec.cache
            row.correct = result.response.text == line["expected"]
            row.false_hit = _false_hit(result.cache_hit, line)
            row.fallback, row.attempts = rec.fallback_used, rec.attempts
            row.cost_usd, row.latency_ms = rec.cost_usd, rec.latency_ms
        rows.append(row)
    return rows, gateway


def _false_hit(hit: Any, line: dict[str, Any]) -> bool:
    """A hit served from another question is false even when the answers happen to match.

    Lines without `group` fall back to comparing the labelled answers.
    """
    if not hit:
        return False
    stored = hit.answer.meta
    if "group" in line and "group" in stored:
        return stored["group"] != line["group"]
    return stored.get("expected") != line["expected"]


def replay(
    config: GatewayConfig, traffic: list[dict[str, Any]], down: list[str] | None = None
) -> tuple[list[Row], Gateway]:
    return asyncio.run(_replay(prepare(config, down), traffic))


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(rows: list[Row], strong_models: set[str] | None = None) -> dict[str, Any]:
    total = len(rows)
    ok = [r for r in rows if r.status == 200]
    limited = sum(r.status in LIMIT_STATUSES for r in rows)
    failed = total - len(ok) - limited
    hits = [r for r in ok if r.cache in ("exact", "semantic")]
    upstream = [r for r in ok if r.cache not in ("exact", "semantic")]
    return {
        "requests": total,
        "answered": len(ok),
        "rejected_by_limits": limited,
        "failed": failed,
        "availability": len(ok) / (total - limited) if total - limited else 0.0,
        "cost_usd": sum(r.cost_usd for r in ok),
        "quality": sum(r.correct for r in ok) / len(ok) if ok else 0.0,
        "cache_hits": len(hits),
        "cache_hit_rate": len(hits) / len(ok) if ok else 0.0,
        "exact_hits": sum(r.cache == "exact" for r in hits),
        "semantic_hits": sum(r.cache == "semantic" for r in hits),
        "false_hits": sum(r.false_hit for r in hits),
        "false_hit_rate": sum(r.false_hit for r in hits) / len(hits) if hits else 0.0,
        "semantic_false_hit_rate": (
            sum(r.false_hit for r in hits if r.cache == "semantic") / len(semantic)
            if (semantic := [r for r in hits if r.cache == "semantic"])
            else 0.0
        ),
        "strong_share": (
            sum(r.model in strong_models for r in upstream) / len(upstream)
            if upstream and strong_models
            else None
        ),
        "fallbacks": sum(r.fallback for r in ok),
        "attempts_per_upstream_call": (
            sum(r.attempts for r in upstream) / len(upstream) if upstream else 0.0
        ),
        "latency_p50_ms": _percentile([r.latency_ms for r in ok], 0.50),
        "latency_p95_ms": _percentile([r.latency_ms for r in ok], 0.95),
    }


def write_rows(rows: list[Row], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows))
