import asyncio
from pathlib import Path

import httpx
import pytest

from gatewaykit import loadtest
from gatewaykit.api import create_app
from gatewaykit.config import load_config
from gatewaykit.gateway import Gateway

ROOT = Path(__file__).resolve().parents[2]


def test_load_run_counts_requests_and_reports_latency():
    app = create_app(Gateway(load_config(ROOT / "configs" / "loadtest.yaml")))

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            return await loadtest.run(client, requests=40, concurrency=4, stream=False)

    result = asyncio.run(go())
    assert result["requests"] == 40 and result["errors"] == 0
    assert 0 < result["p50_ms"] <= result["p95_ms"] <= result["max_ms"]
    assert result["rps"] > 0


def test_measure_needs_exactly_one_target():
    with pytest.raises(ValueError, match="exactly one"):
        loadtest.measure()
    with pytest.raises(ValueError, match="exactly one"):
        loadtest.measure(config="configs/loadtest.yaml", url="http://127.0.0.1:1")


def test_measure_starts_and_stops_a_gateway_from_a_config(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = loadtest.measure(config="configs/loadtest.yaml", port=18437, n=20, concurrency=2)
    assert result["requests"] == 20 and result["errors"] == 0
    with pytest.raises(httpx.HTTPError):
        httpx.get("http://127.0.0.1:18437/healthz", timeout=1)
