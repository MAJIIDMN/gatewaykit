"""Cost per request from a dated pricing table, and usage sinks for the per-request log."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from gatewaykit.config import PricingConfig
from gatewaykit.core.registry import USAGE_SINKS, NoParams
from gatewaykit.core.schemas import UsageRecord


def request_cost(
    pricing: PricingConfig | None, upstream_model: str, prompt_tokens: int, completion_tokens: int
) -> float | None:
    """USD for one call, or None when the model has no price (logged, never guessed)."""
    price = pricing.models.get(upstream_model) if pricing else None
    if price is None:
        return None
    return (prompt_tokens * price.input_per_mtok + completion_tokens * price.output_per_mtok) / 1e6


class NullSink:
    def write(self, record: UsageRecord) -> None:
        pass


class MemorySink:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def write(self, record: UsageRecord) -> None:
        self.records.append(record)


class JsonlParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "runs/usage.jsonl"


class JsonlSink:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: UsageRecord) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(record), sort_keys=True) + "\n")


@USAGE_SINKS.register("none", NoParams)
def none(params: NoParams, **_) -> NullSink:
    """Drop usage records."""
    return NullSink()


@USAGE_SINKS.register("memory", NoParams)
def memory(params: NoParams, **_) -> MemorySink:
    """Keep usage records in a list (tests, replay)."""
    return MemorySink()


@USAGE_SINKS.register("jsonl", JsonlParams)
def jsonl(params: JsonlParams, **_) -> JsonlSink:
    """Append one JSON line per request to `path`."""
    return JsonlSink(params.path)
