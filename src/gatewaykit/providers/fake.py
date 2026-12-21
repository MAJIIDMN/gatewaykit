"""Offline provider for tests, demos and replays. No network, deterministic for a given seed."""

from __future__ import annotations

import asyncio
import hashlib
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ProviderError,
    ProviderResult,
    estimate_tokens,
)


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
        return ProviderResult(text, estimate_tokens(prompt), estimate_tokens(text))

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
