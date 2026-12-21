"""Anthropic Messages API upstream over httpx: OpenAI chat requests in, OpenAI-shaped results out."""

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

API_VERSION = "2023-06-01"
_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}
_PASSTHROUGH = ("temperature", "top_p", "stop_sequences")


class AnthropicParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.anthropic.com"
    api_key_env: str = Field("ANTHROPIC_API_KEY", description="Env var holding the API key.")
    max_tokens: int = Field(1024, ge=1, description="Used when the request sets no max_tokens.")
    timeout_s: float = Field(60.0, gt=0)


class AnthropicProvider:
    def __init__(self, params: AnthropicParams, transport: httpx.AsyncBaseTransport | None = None):
        self.params = params
        self._client = httpx.AsyncClient(
            base_url=params.base_url.rstrip("/"),
            headers={"x-api-key": env_key(params.api_key_env), "anthropic-version": API_VERSION},
            timeout=params.timeout_s,
            transport=transport,
        )

    def _payload(self, request: ChatCompletionRequest, model: str) -> dict[str, Any]:
        # The Messages API takes system text as a top-level field, not as a message.
        system = [m.text() for m in request.messages if m.role in ("system", "developer")]
        messages = [
            {"role": m.role, "content": m.text()}
            for m in request.messages
            if m.role in ("user", "assistant")
        ]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": request.max_tokens or self.params.max_tokens,
        }
        if system:
            payload["system"] = "\n\n".join(system)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        extra = request.model_extra or {}
        payload.update({k: extra[k] for k in _PASSTHROUGH if k in extra})
        return payload

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        body = await post_json(self._client, "/v1/messages", self._payload(request, model), model)
        try:
            text = "".join(b["text"] for b in body["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as e:
            raise ProviderError(f"malformed upstream response: {e!r}", status=502) from e
        usage = body.get("usage") or {}
        return ProviderResult(
            text=text,
            prompt_tokens=usage.get("input_tokens") or estimate_tokens(request.prompt_text()),
            completion_tokens=usage.get("output_tokens") or estimate_tokens(text),
            finish_reason=_FINISH.get(body.get("stop_reason"), "stop"),
        )

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        payload = {**self._payload(request, model), "stream": True}
        prompt_tokens = None
        async for event in stream_json(self._client, "/v1/messages", payload, model):
            kind = event.get("type")
            if kind == "message_start":
                prompt_tokens = (event["message"].get("usage") or {}).get("input_tokens")
            elif kind == "content_block_delta" and event["delta"].get("type") == "text_delta":
                yield StreamDelta(event["delta"]["text"])
            elif kind == "message_delta":
                yield StreamDelta(
                    "",
                    _FINISH.get(event["delta"].get("stop_reason"), "stop"),
                    prompt_tokens,
                    (event.get("usage") or {}).get("output_tokens"),
                )
            elif kind == "error":
                raise ProviderError(f"{model}: stream error: {event.get('error')}", status=502)

    async def aclose(self) -> None:
        await self._client.aclose()


@PROVIDERS.register("anthropic", AnthropicParams)
def anthropic(params: AnthropicParams, transport=None, **_) -> AnthropicProvider:
    """Anthropic Messages API over httpx (system prompt, usage and streaming mapped to OpenAI)."""
    return AnthropicProvider(params, transport=transport)
