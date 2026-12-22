"""Measure gateway latency over HTTP with concurrent requests (httpx, no load-test framework).

`measure(config=...)` starts `gatewaykit serve` on 127.0.0.1:PORT, waits for /healthz, runs the load
and stops the server; `measure(url=...)` targets a gateway that is already running. Every prompt is
unique, so each request takes the full path (cache miss, routing, upstream call, accounting).
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import httpx


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


async def run(
    client: httpx.AsyncClient,
    requests: int,
    concurrency: int,
    stream: bool,
    model: str = "auto",
    api_key: str | None = None,
) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    latencies: list[float] = []
    errors = 0
    queue = iter(range(requests))

    async def worker() -> None:
        nonlocal errors
        for i in queue:
            body = {
                "model": model,
                "stream": stream,
                "messages": [{"role": "user", "content": f"Load test question number {i}?"}],
            }
            started = time.perf_counter()
            response = await client.post("/v1/chat/completions", json=body, headers=headers)
            await response.aread()
            latencies.append((time.perf_counter() - started) * 1000)
            errors += response.status_code != 200

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - started
    return {
        "requests": requests,
        "concurrency": concurrency,
        "stream": stream,
        "errors": errors,
        "rps": requests / elapsed,
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "max_ms": max(latencies),
    }


def _wait_healthy(url: str, server: subprocess.Popen, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"gatewaykit serve exited with code {server.returncode}")
        try:
            if httpx.get(f"{url}/healthz", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"gateway at {url} did not become healthy in {timeout_s:.0f}s")


async def _load(url: str, n: int, concurrency: int, stream: bool, model: str, api_key) -> dict:
    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        await run(client, min(20, n), 1, stream, model, api_key)  # warm-up
        return await run(client, n, concurrency, stream, model, api_key)


def measure(
    *,
    config: str | Path | None = None,
    url: str | None = None,
    port: int = 18433,
    n: int = 500,
    concurrency: int = 10,
    stream: bool = False,
    model: str = "auto",
    api_key: str | None = None,
) -> dict:
    """Load-test a running gateway (`url`) or one started from `config` on 127.0.0.1:`port`."""
    if (config is None) == (url is None):
        raise ValueError("pass exactly one of config, url")
    server = None
    if config is not None:
        url = f"http://127.0.0.1:{port}"
        serve = "from gatewaykit.cli import app; app()"
        cmd = [sys.executable, "-c", serve, "serve", "-c", str(config), "--port", str(port)]
        server = subprocess.Popen([*cmd, "--log-level", "warning"])
    try:
        if server is not None:
            _wait_healthy(url, server)
        return asyncio.run(_load(url.rstrip("/"), n, concurrency, stream, model, api_key))
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)
