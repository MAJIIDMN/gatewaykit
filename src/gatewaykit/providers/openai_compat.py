"""Any OpenAI-compatible `/chat/completions` upstream: OpenAI, vLLM, Ollama, LiteLLM, ..."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ProviderError,
    ProviderResult,
    StreamDelta,
    estimate_tokens,
)
from gatewaykit.providers.http import env_key, post_json, stream_json

# Gateway-only request fields that upstreams may reject.
_DROP = {"stream", "stream_options", "metadata"}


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
            headers["Authorization"] = f"Bearer {env_key(params.api_key_env)}"
        self._client = httpx.AsyncClient(
            base_url=params.base_url.rstrip("/"),
            headers=headers,
            timeout=params.timeout_s,
            transport=transport,
        )

    def _payload(self, request: ChatCompletionRequest, model: str) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True, exclude=_DROP)
        payload["model"] = model
        return payload

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        body = await post_json(
            self._client, "/chat/completions", self._payload(request, model), model
        )
        return _parse(body, request)

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        payload = self._payload(request, model)
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        async for delta in _deltas(stream_json(self._client, "/chat/completions", payload, model)):
            yield delta

    async def aclose(self) -> None:
        await self._client.aclose()


async def _deltas(chunks: AsyncIterator[dict[str, Any]]) -> AsyncIterator[StreamDelta]:
    """OpenAI stream chunks -> deltas. With `include_usage` the last chunk has usage and no choices."""
    pending: StreamDelta | None = None
    async for chunk in chunks:
        usage = chunk.get("usage")
        if usage and pending is not None:
            pending.prompt_tokens = usage.get("prompt_tokens")
            pending.completion_tokens = usage.get("completion_tokens")
        for choice in chunk.get("choices") or []:
            text = (choice.get("delta") or {}).get("content") or ""
            if not text and not choice.get("finish_reason"):
                continue  # the role-only opening chunk
            if pending is not None:
                yield pending
            pending = StreamDelta(text, choice.get("finish_reason"))
    if pending is not None:
        yield pending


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
