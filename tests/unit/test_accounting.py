import importlib.util
import json
import os
import sys
import uuid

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


def sink_spec(impl, tmp_path):
    paths = {"jsonl": tmp_path / "u.jsonl", "sqlite": tmp_path / "u.sqlite"}
    return {"impl": impl, "path": str(paths[impl])} if impl in paths else {"impl": impl}


@pytest.mark.parametrize("impl", ["memory", "jsonl", "sqlite"])
def test_sinks_total_usage_per_tenant(impl, tmp_path):
    sink = USAGE_SINKS.create(sink_spec(impl, tmp_path))
    sink.write(record(tenant="a", cost_usd=0.5, model="small"))
    sink.write(record(request_id="r2", tenant="a", cost_usd=0.0, cache="exact", model="small"))
    sink.write(record(request_id="r3", tenant="a", cost_usd=0.25, model="large", status=503))
    sink.write(record(request_id="r4", tenant="b", cost_usd=9.0))
    totals = sink.totals("a")
    assert (totals.requests, totals.errors, totals.cache_hits) == (3, 1, 1)
    assert totals.cost_usd == pytest.approx(0.75)
    assert (totals.prompt_tokens, totals.completion_tokens) == (30, 15)
    assert totals.by_model["small"] == {"requests": 2, "cost_usd": pytest.approx(0.5)}
    assert sink.totals("nobody").requests == 0


def test_sqlite_sink_keeps_records_across_restarts(tmp_path):
    spec = sink_spec("sqlite", tmp_path)
    first = USAGE_SINKS.create(spec)
    first.write(record(tenant="a", cost_usd=0.5, extra={"cache_score": 0.93}))
    first.close()
    again = USAGE_SINKS.create(spec)
    assert again.totals("a").cost_usd == pytest.approx(0.5)
    again.write(record(request_id="r2", tenant="a", cost_usd=0.5))
    assert again.totals("a").requests == 2


def test_sqlite_sink_uses_wal_and_the_configured_sync_mode(tmp_path):
    sink = USAGE_SINKS.create({"impl": "sqlite", "path": str(tmp_path / "u.sqlite")})
    assert sink._execute("PRAGMA journal_mode") == [("wal",)]
    assert sink._execute("PRAGMA synchronous") == [(1,)]  # NORMAL
    full = USAGE_SINKS.create(
        {"impl": "sqlite", "path": str(tmp_path / "f.sqlite"), "synchronous": "FULL"}
    )
    assert full._execute("PRAGMA synchronous") == [(2,)]


def test_postgres_sink_explains_the_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.setenv("GK_TEST_DSN", "postgresql://localhost/none")
    with pytest.raises(ValueError, match=r"gatewaykit\[postgres\]"):
        USAGE_SINKS.create({"impl": "postgres", "dsn_env": "GK_TEST_DSN"})


@pytest.mark.skipif(
    importlib.util.find_spec("psycopg") is None
    or not os.environ.get("GATEWAYKIT_TEST_POSTGRES_DSN"),
    reason="needs the postgres extra and GATEWAYKIT_TEST_POSTGRES_DSN pointing at a scratch database",
)
def test_postgres_sink_totals():
    sink = USAGE_SINKS.create({"impl": "postgres", "dsn_env": "GATEWAYKIT_TEST_POSTGRES_DSN"})
    tenant = f"t-{uuid.uuid4().hex[:8]}"
    sink.write(record(tenant=tenant, cost_usd=0.5))
    sink.write(record(request_id="r2", tenant=tenant, cache="exact"))
    totals = sink.totals(tenant)
    assert (totals.requests, totals.cache_hits, totals.prompt_tokens) == (2, 1, 20)
    assert totals.cost_usd == pytest.approx(0.5)
