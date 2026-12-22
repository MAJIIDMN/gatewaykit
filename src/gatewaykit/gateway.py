"""The request pipeline: auth -> limits -> cache -> route -> resilient provider call -> accounting."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

from gatewaykit.accounting import request_cost
from gatewaykit.cache.response_cache import CachedAnswer, CacheHit, ResponseCache
from gatewaykit.config import GatewayConfig, Target
from gatewaykit.core.registry import PROVIDERS, REDACTORS, ROUTERS, USAGE_SINKS
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    GatewayError,
    ProviderResult,
    StreamDelta,
    Usage,
    UsageRecord,
    estimate_tokens,
)
from gatewaykit.core.stages import UsageLedger
from gatewaykit.limits import Limiter, Tenant
from gatewaykit.metrics import Metrics
from gatewaykit.resilience import AllTargetsFailed, ResilientCaller, StreamOutcome

T = TypeVar("T")

access_log = logging.getLogger("gatewaykit.access")
_LOGGED = (
    "ts", "request_id", "tenant", "requested_model", "model", "provider", "status", "error",
    "cache", "fallback_used", "attempts", "prompt_tokens", "completion_tokens", "cost_usd",
    "latency_ms",
)  # fmt: skip


def _headers(record: UsageRecord) -> dict[str, str]:
    return {
        "x-gatewaykit-model": record.model or "",
        "x-gatewaykit-provider": record.provider or "",
        "x-gatewaykit-cache": record.cache,
        "x-gatewaykit-fallback": str(record.fallback_used).lower(),
    }


@dataclass
class GatewayResult:
    response: ChatCompletionResponse
    record: UsageRecord
    cache_hit: CacheHit | None = None

    def headers(self) -> dict[str, str]:
        return {**_headers(self.record), "x-gatewaykit-cost-usd": f"{self.record.cost_usd:.8f}"}


@dataclass
class GatewayStream:
    """Server-sent events for one streamed answer. Cost is only known once the stream ends."""

    record: UsageRecord
    events: AsyncIterator[str]

    def headers(self) -> dict[str, str]:
        return _headers(self.record)


def _sse(payload: dict[str, Any] | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        provider_deps: dict[str, dict[str, Any]] | None = None,
    ):
        self.config = config
        self._clock = clock
        deps = provider_deps or {}
        self.providers = {
            name: PROVIDERS.create(spec, **deps.get(name, {}))
            for name, spec in config.providers.items()
        }
        self.router = ROUTERS.create(config.router) if config.router else None
        if self.router is not None:
            unknown = set(getattr(self.router, "models", ())) - set(config.models)
            if unknown:
                raise ValueError(f"router points at unknown models: {sorted(unknown)}")
        self.caller = ResilientCaller(self.providers, config.resilience, clock, sleep, rng)
        self.redactor = REDACTORS.create(config.redactor) if config.redactor else None
        self.usage_sink = USAGE_SINKS.create(config.usage)
        ledger = self.usage_sink if isinstance(self.usage_sink, UsageLedger) else None
        self.limiter = Limiter(config.limits, clock, ledger)
        self.cache = ResponseCache(config.cache)
        self.metrics = Metrics()

    async def aclose(self) -> None:
        """Close providers that hold connections (the HTTP ones)."""
        for provider in self.providers.values():
            if hasattr(provider, "aclose"):
                await provider.aclose()

    def breaker_states(self) -> dict[str, str]:
        return {name: b.state.value for name, b in self.caller.breakers.items()}

    def model_names(self) -> list[str]:
        names = list(self.config.models)
        return [self.config.router_alias, *names] if self.router else names

    def _resolve_model(self, request: ChatCompletionRequest) -> str:
        if request.model in self.config.models:
            return request.model
        if self.router is not None and request.model == self.config.router_alias:
            return self.router.route(request)
        raise GatewayError(
            404,
            f"The model {request.model!r} does not exist. Available: {', '.join(self.model_names())}.",
            type="invalid_request_error",
            code="model_not_found",
        )

    def usage(self, api_key: str | None) -> dict[str, Any]:
        """The caller's own totals from the usage log, plus its budget."""
        tenant = self.limiter.authenticate(api_key)
        if not isinstance(self.usage_sink, UsageLedger):
            raise GatewayError(
                501,
                f"The usage sink {self.config.usage.impl!r} keeps no readable records; "
                "use memory, jsonl or sqlite.",
                type="invalid_request_error",
                code="usage_unavailable",
            )
        budget = tenant.config.budget_usd if tenant.config else None
        return {
            "object": "usage",
            **asdict(self.usage_sink.totals(tenant.name)),
            "budget_usd": budget,
            "spent_usd": tenant.spent_usd,
        }

    def _redact(self, request: ChatCompletionRequest) -> ChatCompletionRequest:
        if self.redactor is None:
            return request
        messages = []
        for m in request.messages:
            if isinstance(m.content, str):
                content = self.redactor.redact(m.content)
            elif isinstance(m.content, list):
                content = [
                    {**part, "text": self.redactor.redact(part["text"])} if "text" in part else part
                    for part in m.content
                ]
            else:
                content = m.content
            messages.append(m.model_copy(update={"content": content}))
        return request.model_copy(update={"messages": messages})

    def _begin(
        self, request: ChatCompletionRequest, api_key: str | None
    ) -> tuple[ChatCompletionRequest, Tenant, UsageRecord]:
        tenant = self.limiter.authenticate(api_key)
        redacted = self._redact(request)
        record = self._new_record(redacted, tenant)
        if redacted.messages != request.messages:
            record.extra["redacted"] = True
        return redacted, tenant, record

    def _new_record(self, request: ChatCompletionRequest, tenant: Tenant) -> UsageRecord:
        return UsageRecord(
            request_id=f"req-{uuid.uuid4().hex[:16]}",
            ts=time.time(),
            tenant=tenant.name,
            requested_model=request.model,
            model=None,
            provider=None,
            upstream_model=None,
            prompt_tokens=estimate_tokens(request.prompt_text()),
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
            cache="miss" if self.cache.enabled else "off",
            fallback_used=False,
            attempts=0,
            status=200,
        )

    def _finish(self, record: UsageRecord, started: float, error: Exception | None = None) -> None:
        if isinstance(error, GatewayError):
            record.status, record.error = error.status, error.code or error.type
        elif error is not None:
            record.status, record.error = 500, "internal_error"
        record.latency_ms = (time.perf_counter() - started) * 1000
        self.usage_sink.write(record)
        self.metrics.observe(record)
        if access_log.isEnabledFor(logging.INFO):
            access_log.info(json.dumps({k: getattr(record, k) for k in _LOGGED}))

    def _admit(
        self, request: ChatCompletionRequest, tenant: Tenant, record: UsageRecord
    ) -> tuple[str, CacheHit | None]:
        """Resolve the model, apply limits and look up the cache; nothing upstream yet."""
        model = self._resolve_model(request)
        record.model = model
        self.limiter.admit(tenant, record.prompt_tokens)
        hit = self.cache.lookup(tenant.name, request) if self.cache.enabled else None
        if hit is not None:
            record.cache = hit.kind
            record.model = hit.answer.model
            record.completion_tokens = hit.answer.completion_tokens
            record.extra["cache_score"] = round(hit.score, 4)
        return model, hit

    async def handle(self, request: ChatCompletionRequest, api_key: str | None) -> GatewayResult:
        started = time.perf_counter()
        request, tenant, record = self._begin(request, api_key)
        try:
            result = await self._handle(request, tenant, record)
        except Exception as e:
            self._finish(record, started, e)
            raise
        self._finish(record, started)
        return result

    async def _handle(
        self, request: ChatCompletionRequest, tenant: Tenant, record: UsageRecord
    ) -> GatewayResult:
        model, hit = self._admit(request, tenant, record)
        if hit is not None:
            return GatewayResult(
                self._response(hit.answer.model, hit.answer.text, record), record, hit
            )
        targets = self.config.models[model].targets
        outcome = await self._upstream(self.caller.call(request, targets), record)
        result = outcome.result
        record.fallback_used = outcome.fallback_used
        record.attempts = len(outcome.attempts)
        self._settle(request, tenant, record, model, outcome.target, result)
        return GatewayResult(
            self._response(model, result.text, record, result.finish_reason), record
        )

    async def stream(self, request: ChatCompletionRequest, api_key: str | None) -> GatewayStream:
        """Open the stream: errors up to the first upstream delta raise, so the API answers JSON."""
        started = time.perf_counter()
        request, tenant, record = self._begin(request, api_key)
        try:
            model, hit = self._admit(request, tenant, record)
            if hit is None:
                targets = self.config.models[model].targets
                outcome = await self._upstream(self.caller.open_stream(request, targets), record)
                record.provider = outcome.target.provider
                record.fallback_used = outcome.fallback_used
                record.attempts = len(outcome.attempts)
        except Exception as e:
            self._finish(record, started, e)
            raise
        if hit is not None:
            events = self._cached_events(request, record, hit, started)
        else:
            events = self._upstream_events(request, tenant, record, model, outcome, started)
        return GatewayStream(record, events)

    async def _upstream(self, call: Awaitable[T], record: UsageRecord) -> T:
        try:
            return await call
        except AllTargetsFailed as e:
            record.attempts = len(e.attempts)
            raise GatewayError(
                e.status,
                str(e),
                type="upstream_error" if e.status < 500 else "service_unavailable",
                code="upstream_failed",
            ) from e

    def _settle(
        self,
        request: ChatCompletionRequest,
        tenant: Tenant,
        record: UsageRecord,
        model: str,
        target: Target,
        result: ProviderResult,
    ) -> None:
        """Book cost and tokens of a finished upstream answer, then cache it."""
        prompt_tokens, completion_tokens = result.prompt_tokens, result.completion_tokens
        cost = request_cost(self.config.pricing, target.model, prompt_tokens, completion_tokens)
        record.provider = target.provider
        record.upstream_model = target.model
        record.prompt_tokens = prompt_tokens
        record.completion_tokens = completion_tokens
        record.cost_usd = cost or 0.0
        if cost is None:
            record.extra["unpriced"] = True
        self.limiter.charge(tenant, completion_tokens, record.cost_usd)
        if self.cache.enabled:
            self.cache.store(
                tenant.name,
                request,
                CachedAnswer(
                    text=result.text,
                    model=model,
                    prompt=request.prompt_text(),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    meta=dict(request.metadata or {}),
                ),
            )

    def _chunk(self, record: UsageRecord, model: str, **fields: Any) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{record.request_id[4:]}",
            "object": "chat.completion.chunk",
            "created": int(record.ts),
            "model": model,
            **fields,
        }

    def _delta(
        self, record: UsageRecord, model: str, delta: dict[str, Any], finish: str | None = None
    ) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        return _sse(self._chunk(record, model, choices=[choice]))

    def _closing(self, request: ChatCompletionRequest, record: UsageRecord, model: str):
        options = (request.model_extra or {}).get("stream_options") or {}
        if options.get("include_usage"):
            usage = Usage(
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                total_tokens=record.prompt_tokens + record.completion_tokens,
            )
            yield _sse(self._chunk(record, model, choices=[], usage=usage.model_dump()))
        yield _sse("[DONE]")

    async def _cached_events(
        self, request: ChatCompletionRequest, record: UsageRecord, hit: CacheHit, started: float
    ) -> AsyncIterator[str]:
        model = hit.answer.model
        try:
            yield self._delta(record, model, {"role": "assistant", "content": hit.answer.text})
            yield self._delta(record, model, {}, "stop")
            for event in self._closing(request, record, model):
                yield event
        finally:
            self._finish(record, started)

    async def _upstream_events(
        self,
        request: ChatCompletionRequest,
        tenant: Tenant,
        record: UsageRecord,
        model: str,
        outcome: StreamOutcome,
        started: float,
    ) -> AsyncIterator[str]:
        parts: list[str] = []
        last = StreamDelta("")
        done = False
        try:
            yield self._delta(record, model, {"role": "assistant", "content": ""})
            async for delta in outcome.deltas:
                parts.append(delta.text)
                last = delta
                if delta.text:
                    yield self._delta(record, model, {"content": delta.text})
            text = "".join(parts)
            result = ProviderResult(
                text,
                last.prompt_tokens or record.prompt_tokens,
                last.completion_tokens or estimate_tokens(text),
            )
            self._settle(request, tenant, record, model, outcome.target, result)
            yield self._delta(record, model, {}, last.finish_reason or "stop")
            for event in self._closing(request, record, model):
                yield event
            done = True
        except Exception as e:
            # Headers are sent, so a mid-stream failure can only end the stream with an error event.
            record.status, record.error = 502, "stream_interrupted"
            error = GatewayError(502, str(e), type="upstream_error", code="stream_interrupted")
            yield _sse(error.body())
            done = True
        finally:
            if not done:
                record.status, record.error = 499, "client_disconnected"
            await outcome.deltas.aclose()
            self._finish(record, started)

    @staticmethod
    def _response(
        model: str, text: str, record: UsageRecord, finish_reason: str = "stop"
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            id=f"chatcmpl-{record.request_id[4:]}",
            model=model,
            choices=[
                Choice(
                    message=ChatMessage(role="assistant", content=text), finish_reason=finish_reason
                )
            ],
            usage=Usage(
                prompt_tokens=record.prompt_tokens,
                completion_tokens=record.completion_tokens,
                total_tokens=record.prompt_tokens + record.completion_tokens,
            ),
        )
