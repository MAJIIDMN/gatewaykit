"""Stage protocols. A project swaps an implementation by registering it and naming it in YAML."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from gatewaykit.core.schemas import ChatCompletionRequest, ProviderResult, UsageRecord


@runtime_checkable
class Provider(Protocol):
    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        """Call the upstream `model`. Raise `ProviderError` on failure."""
        ...


@runtime_checkable
class Router(Protocol):
    def route(self, request: ChatCompletionRequest) -> str:
        """Return the name of a configured model for this request."""
        ...


@runtime_checkable
class Embedder(Protocol):
    def embed(self, text: str) -> list[float]:
        """Return an L2-normalized vector."""
        ...


@runtime_checkable
class VectorStore(Protocol):
    def search(self, namespace: str, vector: list[float]) -> tuple[float, Any] | None:
        """Best (cosine score, payload) inside `namespace` only, or None when empty."""
        ...

    def add(self, namespace: str, vector: list[float], payload: Any) -> None: ...


@runtime_checkable
class UsageSink(Protocol):
    def write(self, record: UsageRecord) -> None: ...
