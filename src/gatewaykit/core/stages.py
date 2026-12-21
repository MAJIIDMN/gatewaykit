"""Stage protocols. A project swaps an implementation by registering it and naming it in YAML."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from gatewaykit.core.schemas import ChatCompletionRequest, ProviderResult, StreamDelta, UsageRecord


@runtime_checkable
class Provider(Protocol):
    async def complete(self, request: ChatCompletionRequest, model: str) -> ProviderResult:
        """Call the upstream `model`. Raise `ProviderError` on failure."""
        ...


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    """Optional. Providers without `stream` are streamed as one chunk from `complete`."""

    def stream(self, request: ChatCompletionRequest, model: str) -> AsyncIterator[StreamDelta]:
        """Yield the answer in pieces. Raise `ProviderError` before the first one to allow fallback."""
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
    def search(self, namespace: str, vector: list[float]) -> tuple[float, dict] | None:
        """Best (cosine score, payload) inside `namespace` only, or None when empty."""
        ...

    def add(self, namespace: str, vector: list[float], payload: dict) -> None:
        """`payload` is JSON-serializable, so stores may keep it outside the process."""
        ...


@runtime_checkable
class UsageSink(Protocol):
    def write(self, record: UsageRecord) -> None: ...


@runtime_checkable
class UsageLedger(UsageSink, Protocol):
    """A sink that can read its records back: enables `GET /v1/usage` and budgets across restarts."""

    def totals(self, tenant: str) -> Any:
        """`UsageTotals` for one tenant."""
        ...


@runtime_checkable
class Redactor(Protocol):
    def redact(self, text: str) -> str:
        """Return `text` with personal data replaced by placeholders."""
        ...
