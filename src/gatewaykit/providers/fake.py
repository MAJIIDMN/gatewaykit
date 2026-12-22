"""Offline provider for tests, demos and replays. No network, deterministic for a given seed."""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
from collections.abc import AsyncIterator
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import (
    CHARS_PER_TOKEN,
    ChatCompletionRequest,
    ProviderError,
    ProviderResult,
    StreamDelta,
    estimate_tokens,
)

_WORD_WITH_SPACE = re.compile(r"\S+\s*")


class FakeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["echo", "fixed", "oracle"] = "fixed"
    text: str = "ok"
    solve_rate: dict[str, float] = Field(
        default_factory=lambda: {"easy": 1.0, "hard": 1.0},
        description="oracle mode: chance of returning metadata.expected, per metadata.difficulty.",
    )
    failure_rate: float = Field(0.0, ge=0, le=1)
    always_fail: bool = False
    latency_ms: float = Field(0.0, ge=0)
    fail_after_chunks: int | None = Field(
        None, ge=0, description="Streaming only: raise after this many chunks were sent."
    )
    seed: int = 0


def _unit_hash(*parts: object) -> float:
    digest = hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class FakeProvider:
    def __init__(self, params: FakeParams):
        self.params = params
        self._rng = random.Random(params.seed)

    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        p = self.params
        if p.latency_ms:
            await asyncio.sleep(p.latency_ms / 1000)
        if p.always_fail or (p.failure_rate and self._rng.random() < p.failure_rate):
            raise ProviderError(f"fake provider for {model} is unavailable", status=503)
        prompt = request.prompt_text()
        text = self._answer(request, model, prompt)
        finish_reason = "stop"
        if request.max_tokens is not None and estimate_tokens(text) > request.max_tokens:
            text = text[: request.max_tokens * CHARS_PER_TOKEN]
            finish_reason = "length"
        return ProviderResult(text, estimate_tokens(prompt), estimate_tokens(text), finish_reason)

    async def stream(
        self, request: ChatCompletionRequest, model: str
    ) -> AsyncIterator[StreamDelta]:
        """The `complete` answer, one word per chunk."""
        result = await self.complete(request, model)
        words = _WORD_WITH_SPACE.findall(result.text) or [""]
        for i, word in enumerate(words):
            if self.params.fail_after_chunks is not None and i >= self.params.fail_after_chunks:
                raise ProviderError(f"fake provider for {model} dropped the stream", status=502)
            if i < len(words) - 1:
                yield StreamDelta(word)
            else:
                yield StreamDelta(
                    word, result.finish_reason, result.prompt_tokens, result.completion_tokens
                )

    def _answer(self, request: ChatCompletionRequest, model: str, prompt: str) -> str:
        p = self.params
        if p.mode == "echo":
            return request.last_user_text()
        if p.mode == "fixed":
            return p.text
        meta = request.metadata or {}
        rate = p.solve_rate.get(str(meta.get("difficulty", "easy")), 1.0)
        if "expected" in meta and _unit_hash(p.seed, prompt) < rate:
            return str(meta["expected"])
        return f"unsure ({model})"


@PROVIDERS.register("fake", FakeParams)
def fake(params: FakeParams, **_) -> FakeProvider:
    """Offline fake: echo, fixed or oracle answers; configurable latency and failures."""
    return FakeProvider(params)
