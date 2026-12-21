"""Any OpenAI-compatible `/chat/completions` upstream: OpenAI, vLLM, Ollama, LiteLLM, ..."""

from __future__ import annotations

import os
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ProviderError,
    ProviderResult,
    estimate_tokens,
)

# Gateway-only request fields that upstreams may reject.
_DROP = {"stream", "metadata"}


class OpenAICompatParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = Field(description="e.g. https://api.openai.com/v1 or http://localhost:11434/v1")
    api_key_env: str | None = Field(None, description="Env var holding the upstream key.")
    timeout_s: float = Field(60.0, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class OpenAICompatProvider:
    def __init__(
        self, params: OpenAICompatParams, transport: httpx.AsyncBaseTransport | None = None
    ):
        headers = dict(params.headers)
        if params.api_key_env:
            key = os.environ.get(params.api_key_env)
            if not key:
                raise ValueError(f"env var {params.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self._client = httpx.AsyncClient(
            base_url=params.base_url.rstrip("/"),
            headers=headers,
            timeout=params.timeout_s,
            transport=transport,
        )

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        payload = request.model_dump(exclude_none=True, exclude=_DROP)
        payload["model"] = model
        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as e:
            raise ProviderError(f"{model}: upstream timeout", status=504) from e
        except httpx.HTTPError as e:
            raise ProviderError(f"{model}: {type(e).__name__}: {e}", status=502) from e
        if response.status_code >= 400:
            status = response.status_code
            retryable = status == 429 or status >= 500
            raise ProviderError(
                f"{model}: upstream returned {status}: {response.text[:200]}",
                status=status if not retryable else 502,
                retryable=retryable,
            )
        return _parse(response.json(), request)

    async def aclose(self) -> None:
        await self._client.aclose()


def _parse(body: dict[str, Any], request: ChatCompletionRequest) -> ProviderResult:
    try:
        choice = body["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"malformed upstream response: {e!r}", status=502) from e
    usage = body.get("usage") or {}
    return ProviderResult(
        text=text,
        prompt_tokens=usage.get("prompt_tokens") or estimate_tokens(request.prompt_text()),
        completion_tokens=usage.get("completion_tokens") or estimate_tokens(text),
        finish_reason=choice.get("finish_reason") or "stop",
    )


@PROVIDERS.register("openai_compat", OpenAICompatParams)
def openai_compat(params: OpenAICompatParams, transport=None, **_) -> OpenAICompatProvider:
    """OpenAI-compatible HTTP upstream over httpx (OpenAI, vLLM, Ollama, LiteLLM)."""
    return OpenAICompatProvider(params, transport=transport)
