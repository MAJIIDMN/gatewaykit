import json

import pytest

from gatewaykit.accounting import request_cost
from gatewaykit.config import PricingConfig
from gatewaykit.core.registry import USAGE_SINKS
from gatewaykit.core.schemas import UsageRecord

PRICING = PricingConfig(
    as_of="2026-12-21",
    models={"m": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}},
)


def record(**kw) -> UsageRecord:
    base = dict(
        request_id="r1", ts=0.0, tenant="t", requested_model="auto", model="small",
        provider="a", upstream_model="m", prompt_tokens=10, completion_tokens=5,
        cost_usd=0.0, latency_ms=1.0, cache="miss", fallback_used=False, attempts=1, status=200,
    )  # fmt: skip
    return UsageRecord(**{**base, **kw})


def test_request_cost_uses_per_million_prices():
    assert request_cost(PRICING, "m", 1_000_000, 100_000) == pytest.approx(3.0)
    assert request_cost(PRICING, "unknown", 10, 10) is None
    assert request_cost(None, "m", 10, 10) is None


def test_jsonl_sink_appends_lines(tmp_path):
    path = tmp_path / "sub" / "usage.jsonl"
    sink = USAGE_SINKS.create({"impl": "jsonl", "path": str(path)})
    sink.write(record())
    sink.write(record(request_id="r2", cache="exact"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["request_id"] for r in rows] == ["r1", "r2"]
    assert rows[1]["cache"] == "exact" and rows[0]["upstream_model"] == "m"


def test_memory_and_none_sinks():
    mem = USAGE_SINKS.create({"impl": "memory"})
    mem.write(record())
    assert len(mem.records) == 1
    USAGE_SINKS.create({"impl": "none"}).write(record())
