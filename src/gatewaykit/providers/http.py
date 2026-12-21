"""Shared pieces of the HTTP providers: key lookup, error mapping and SSE reading."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gatewaykit.core.schemas import ProviderError


def env_key(name: str) -> str:
    key = os.environ.get(name)
    if not key:
        raise ValueError(f"env var {name} is not set")
    return key


def transport_error(e: httpx.HTTPError, model: str) -> ProviderError:
    if isinstance(e, httpx.TimeoutException):
        return ProviderError(f"{model}: upstream timeout", status=504)
    return ProviderError(f"{model}: {type(e).__name__}: {e}", status=502)


def status_error(status: int, body: str, model: str) -> ProviderError:
    """429 and 5xx are worth a retry or a fallback; other 4xx are the request's fault."""
    retryable = status == 429 or status >= 500
    return ProviderError(
        f"{model}: upstream returned {status}: {body[:200]}",
        status=status if not retryable else 502,
        retryable=retryable,
    )


async def post_json(
    client: httpx.AsyncClient, path: str, payload: dict[str, Any], model: str
) -> dict[str, Any]:
    try:
        response = await client.post(path, json=payload)
    except httpx.HTTPError as e:
        raise transport_error(e, model) from e
    if response.status_code >= 400:
        raise status_error(response.status_code, response.text, model)
    return response.json()


async def stream_json(
    client: httpx.AsyncClient, path: str, payload: dict[str, Any], model: str
) -> AsyncIterator[dict[str, Any]]:
    """POST and yield the JSON of each SSE `data:` line until `[DONE]` or the end of the body."""
    try:
        async with client.stream("POST", path, json=payload) as response:
            if response.status_code >= 400:
                body = (await response.aread()).decode(errors="replace")
                raise status_error(response.status_code, body, model)
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    return
                yield json.loads(data)
    except httpx.HTTPError as e:
        raise transport_error(e, model) from e
