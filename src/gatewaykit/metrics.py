"""Prometheus text exposition (format 0.0.4) of the gateway's usage records and breaker states."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

from gatewaykit.core.schemas import UsageRecord

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
LATENCY_BUCKETS_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
BREAKER_STATES = ("closed", "half_open", "open")

Labels = tuple[tuple[str, str], ...]


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt(labels: Labels) -> str:
    return "{" + ",".join(f'{k}="{_escape(v)}"' for k, v in labels) + "}"


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


class Metrics:
    def __init__(self) -> None:
        self._counters: dict[str, dict[Labels, float]] = defaultdict(lambda: defaultdict(float))
        self._buckets: dict[Labels, list[int]] = {}
        self._sums: dict[Labels, float] = defaultdict(float)

    def observe(self, r: UsageRecord) -> None:
        model = r.model or "(none)"
        c = self._counters
        c["requests_total"][
            (("tenant", r.tenant), ("model", model), ("status", str(r.status)), ("cache", r.cache))
        ] += 1
        c["cost_usd_total"][(("tenant", r.tenant), ("model", model))] += r.cost_usd
        c["tokens_total"][(("tenant", r.tenant), ("kind", "prompt"))] += r.prompt_tokens
        c["tokens_total"][(("tenant", r.tenant), ("kind", "completion"))] += r.completion_tokens
        if r.fallback_used:
            c["fallbacks_total"][(("model", model),)] += 1
        key = (("model", model),)
        seconds = r.latency_ms / 1000
        counts = self._buckets.setdefault(key, [0] * (len(LATENCY_BUCKETS_S) + 1))
        for i, bound in enumerate((*LATENCY_BUCKETS_S, float("inf"))):
            counts[i] += seconds <= bound
        self._sums[key] += seconds

    def render(self, breakers: Mapping[str, str]) -> str:
        """`breakers` maps provider name -> breaker state value."""
        out: list[str] = []
        helps = {
            "requests_total": "Requests by tenant, model, HTTP status and cache outcome.",
            "cost_usd_total": "Upstream cost in USD from the pricing table.",
            "tokens_total": "Prompt and completion tokens.",
            "fallbacks_total": "Requests answered by a fallback target.",
        }
        for name, help_text in helps.items():
            out += [f"# HELP gatewaykit_{name} {help_text}", f"# TYPE gatewaykit_{name} counter"]
            for labels, value in self._counters[name].items():
                out.append(f"gatewaykit_{name}{_fmt(labels)} {_num(value)}")

        name = "gatewaykit_request_duration_seconds"
        out += [f"# HELP {name} Time spent in the gateway per request.", f"# TYPE {name} histogram"]
        for key, counts in self._buckets.items():
            for bound, count in zip((*LATENCY_BUCKETS_S, "+Inf"), counts, strict=True):
                le = bound if isinstance(bound, str) else _num(bound)
                out.append(f"{name}_bucket{_fmt((*key, ('le', le)))} {count}")
            out.append(f"{name}_sum{_fmt(key)} {_num(self._sums[key])}")
            out.append(f"{name}_count{_fmt(key)} {counts[-1]}")

        name = "gatewaykit_breaker_state"
        out += [
            f"# HELP {name} Circuit breaker state per provider (1 = current).",
            f"# TYPE {name} gauge",
        ]
        for provider, current in breakers.items():
            for state in BREAKER_STATES:
                labels = (("provider", provider), ("state", state))
                out.append(f"{name}{_fmt(labels)} {int(state == current)}")
        return "\n".join(out) + "\n"
