import asyncio
import importlib.util
from pathlib import Path

import httpx

from gatewaykit.api import create_app
from gatewaykit.config import load_config
from gatewaykit.gateway import Gateway

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("loadtest", ROOT / "scripts" / "loadtest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_run_counts_requests_and_reports_latency():
    loadtest = load_script()
    app = create_app(Gateway(load_config(ROOT / "configs" / "loadtest.yaml")))

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            return await loadtest.run(client, requests=40, concurrency=4, stream=False)

    result = asyncio.run(go())
    assert result["requests"] == 40 and result["errors"] == 0
    assert 0 < result["p50_ms"] <= result["p95_ms"] <= result["max_ms"]
    assert result["rps"] > 0
