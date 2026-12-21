"""Measure gateway latency over HTTP with concurrent requests (httpx, no load-test framework).

With `--config` it starts `gatewaykit serve` on 127.0.0.1:PORT, waits for /healthz, runs the load
and stops the server. With `--url` it targets a gateway that is already running. Every prompt is
unique, so each request takes the full path (cache miss, routing, upstream call, accounting).

    uv run --no-sync python scripts/loadtest.py -c configs/loadtest.yaml --port 18433 -n 500
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time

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
            sys.exit(f"gatewaykit serve exited with code {server.returncode}")
        try:
            if httpx.get(f"{url}/healthz", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    sys.exit(f"gateway at {url} did not become healthy in {timeout_s:.0f}s")


async def _main(args: argparse.Namespace, url: str) -> dict:
    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        await run(client, min(20, args.n), 1, args.stream, args.model, args.api_key)  # warm-up
        return await run(client, args.n, args.concurrency, args.stream, args.model, args.api_key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("-c", "--config", help="Start `gatewaykit serve` with this config.")
    target.add_argument("--url", help="Base URL of a running gateway.")
    parser.add_argument("--port", type=int, default=18433)
    parser.add_argument("-n", type=int, default=500, help="Requests to send.")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--stream", action="store_true", help="Send stream=true requests.")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--api-key")
    args = parser.parse_args()

    server = None
    url = args.url
    if args.config:
        url = f"http://127.0.0.1:{args.port}"
        cmd = ["gatewaykit", "serve", "-c", args.config, "--port", str(args.port)]
        server = subprocess.Popen([*cmd, "--log-level", "warning"])
        _wait_healthy(url, server)
    try:
        result = asyncio.run(_main(args, url.rstrip("/")))
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
