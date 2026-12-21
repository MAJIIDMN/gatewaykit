"""The request pipeline: auth -> limits -> cache -> route -> resilient provider call -> accounting."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from gatewaykit.accounting import request_cost
from gatewaykit.cache.response_cache import CachedAnswer, CacheHit, ResponseCache
from gatewaykit.config import GatewayConfig
from gatewaykit.core.registry import PROVIDERS, ROUTERS, USAGE_SINKS
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    GatewayError,
    Usage,
    UsageRecord,
    estimate_tokens,
)
from gatewaykit.limits import Limiter, Tenant
from gatewaykit.resilience import AllTargetsFailed, ResilientCaller


@dataclass
class GatewayResult:
    response: ChatCompletionResponse
    record: UsageRecord
    cache_hit: CacheHit | None = None

    def headers(self) -> dict[str, str]:
        r = self.record
        return {
            "x-gatewaykit-model": r.model or "",
            "x-gatewaykit-provider": r.provider or "",
            "x-gatewaykit-cache": r.cache,
            "x-gatewaykit-fallback": str(r.fallback_used).lower(),
            "x-gatewaykit-cost-usd": f"{r.cost_usd:.8f}",
        }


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
        self.limiter = Limiter(config.limits, clock)
        self.cache = ResponseCache(config.cache)
        self.usage = USAGE_SINKS.create(config.usage)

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

    async def handle(self, request: ChatCompletionRequest, api_key: str | None) -> GatewayResult:
        started = time.perf_counter()
        tenant = self.limiter.authenticate(api_key)
        record = UsageRecord(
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
        try:
            result = await self._handle(request, tenant, record)
        except GatewayError as e:
            record.status, record.error = e.status, e.code or e.type
            raise
        except Exception:
            record.status, record.error = 500, "internal_error"
            raise
        finally:
            record.latency_ms = (time.perf_counter() - started) * 1000
            self.usage.write(record)
        return result

    async def _handle(
        self, request: ChatCompletionRequest, tenant: Tenant, record: UsageRecord
    ) -> GatewayResult:
        if request.stream:
            raise GatewayError(
                400,
                "stream=true is not supported yet.",
                type="invalid_request_error",
                code="unsupported",
            )
        model = self._resolve_model(request)
        record.model = model
        self.limiter.admit(tenant, record.prompt_tokens)

        hit = self.cache.lookup(tenant.name, request) if self.cache.enabled else None
        if hit is not None:
            record.cache = hit.kind
            record.model = hit.answer.model
            record.completion_tokens = hit.answer.completion_tokens
            record.extra["cache_score"] = round(hit.score, 4)
            return GatewayResult(
                self._response(hit.answer.model, hit.answer.text, record), record, hit
            )

        try:
            outcome = await self.caller.call(request, self.config.models[model].targets)
        except AllTargetsFailed as e:
            record.attempts = len(e.attempts)
            raise GatewayError(
                e.status,
                str(e),
                type="upstream_error" if e.status < 500 else "service_unavailable",
                code="upstream_failed",
            ) from e

        result = outcome.result
        cost = request_cost(
            self.config.pricing,
            outcome.target.model,
            result.prompt_tokens,
            result.completion_tokens,
        )
        record.provider = outcome.target.provider
        record.upstream_model = outcome.target.model
        record.prompt_tokens = result.prompt_tokens
        record.completion_tokens = result.completion_tokens
        record.cost_usd = cost or 0.0
        record.fallback_used = outcome.fallback_used
        record.attempts = len(outcome.attempts)
        if cost is None:
            record.extra["unpriced"] = True
        self.limiter.charge(tenant, result.completion_tokens, record.cost_usd)
        if self.cache.enabled:
            self.cache.store(
                tenant.name,
                request,
                CachedAnswer(
                    text=result.text,
                    model=model,
                    prompt=request.prompt_text(),
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    meta=dict(request.metadata or {}),
                ),
            )
        return GatewayResult(
            self._response(model, result.text, record, result.finish_reason), record
        )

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
