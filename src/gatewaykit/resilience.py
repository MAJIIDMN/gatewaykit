"""Retries with full-jitter backoff, a circuit breaker per provider, and an ordered fallback chain."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeVar

from gatewaykit.config import ResilienceConfig, Target
from gatewaykit.core.schemas import (
    ChatCompletionRequest,
    ProviderError,
    ProviderResult,
    StreamDelta,
)
from gatewaykit.core.stages import Provider, StreamingProvider

Clock = Callable[[], float]
Sleep = Callable[[float], Awaitable[None]]


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures; after `recovery_s` lets one probe through."""

    def __init__(self, failure_threshold: int, recovery_s: float, clock: Clock):
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self.transitions: list[tuple[BreakerState, BreakerState]] = []

    @property
    def state(self) -> BreakerState:
        if self._state is BreakerState.OPEN and self._clock() - self._opened_at >= self.recovery_s:
            self._move(BreakerState.HALF_OPEN)
        return self._state

    def allow(self) -> bool:
        state = self.state
        if state is BreakerState.CLOSED:
            return True
        if state is BreakerState.HALF_OPEN and not self._probe_in_flight:
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._probe_in_flight = False
        if self._state is not BreakerState.CLOSED:
            self._move(BreakerState.CLOSED)

    def record_failure(self) -> None:
        self._probe_in_flight = False
        self._failures += 1
        if self._state is BreakerState.HALF_OPEN or (
            self._state is BreakerState.CLOSED and self._failures >= self.failure_threshold
        ):
            self._opened_at = self._clock()
            self._move(BreakerState.OPEN)

    def _move(self, new: BreakerState) -> None:
        self.transitions.append((self._state, new))
        self._state = new


def backoff_delay(retry: int, base_s: float, cap_s: float, rng: random.Random) -> float:
    """Full jitter: uniform in [0, min(cap, base * 2**retry)]."""
    return rng.uniform(0, min(cap_s, base_s * 2**retry))


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    error: str | None = None
    skipped: bool = False


def _fell_back(target: Target, attempts: list[Attempt]) -> bool:
    return any(a.provider != target.provider or a.model != target.model for a in attempts)


@dataclass
class CallOutcome:
    result: ProviderResult
    target: Target
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fallback_used(self) -> bool:
        return _fell_back(self.target, self.attempts)


def _as_provider_error(exc: Exception, model: str) -> ProviderError:
    """Timeouts and unexpected exceptions (a buggy plugin, a parse error) count as retryable upstream failures."""
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, TimeoutError):
        return ProviderError(f"{model}: timeout", status=504)
    return ProviderError(f"{model}: {type(exc).__name__}: {exc}", status=502)


class AllTargetsFailed(ProviderError):
    def __init__(self, message: str, attempts: list[Attempt], status: int):
        super().__init__(message, status=status, retryable=False)
        self.attempts = attempts


@dataclass
class StreamOutcome:
    """An upstream stream that already produced its first delta; later failures cannot fall back."""

    target: Target
    deltas: AsyncIterator[StreamDelta]
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def fallback_used(self) -> bool:
        return _fell_back(self.target, self.attempts)


async def _as_stream(
    provider: Provider, request: ChatCompletionRequest, model: str
) -> AsyncIterator[StreamDelta]:
    if isinstance(provider, StreamingProvider):
        async with aclosing(provider.stream(request, model)) as deltas:
            async for delta in deltas:
                yield delta
        return
    result = await provider.complete(request, model)
    yield StreamDelta(
        result.text, result.finish_reason, result.prompt_tokens, result.completion_tokens
    )


T = TypeVar("T")


class ResilientCaller:
    def __init__(
        self,
        providers: Mapping[str, Provider],
        config: ResilienceConfig,
        clock: Clock,
        sleep: Sleep = asyncio.sleep,
        rng: random.Random | None = None,
    ):
        self.providers = providers
        self.config = config
        self._sleep = sleep
        self._rng = rng or random.Random()
        self.breakers = {
            name: CircuitBreaker(config.breaker.failure_threshold, config.breaker.recovery_s, clock)
            for name in providers
        }

    async def call(self, request: ChatCompletionRequest, targets: list[Target]) -> CallOutcome:
        async def complete(provider: Provider, target: Target) -> ProviderResult:
            return await provider.complete(request, target.model)

        result, target, attempts = await self._run(targets, complete)
        return CallOutcome(result, target, attempts)

    async def open_stream(
        self, request: ChatCompletionRequest, targets: list[Target]
    ) -> StreamOutcome:
        """Retry and fall back until one target sends its first delta, then commit to it."""

        async def first_delta(
            provider: Provider, target: Target
        ) -> tuple[StreamDelta, AsyncIterator[StreamDelta]]:
            deltas = _as_stream(provider, request, target.model)
            try:
                head = await anext(deltas, StreamDelta("", finish_reason="stop"))
            except BaseException:
                await deltas.aclose()
                raise
            return head, deltas

        (head, rest), target, attempts = await self._run(targets, first_delta)
        return StreamOutcome(target, self._continue(target, head, rest), attempts)

    async def _continue(
        self, target: Target, head: StreamDelta, rest: AsyncIterator[StreamDelta]
    ) -> AsyncIterator[StreamDelta]:
        try:
            yield head
            while True:
                try:
                    delta = await asyncio.wait_for(anext(rest), self.config.timeout_s)
                except StopAsyncIteration:
                    return
                yield delta
        except Exception as e:
            self.breakers[target.provider].record_failure()
            raise _as_provider_error(e, target.model) from e
        finally:
            await rest.aclose()

    async def _run(
        self, targets: list[Target], op: Callable[[Provider, Target], Awaitable[T]]
    ) -> tuple[T, Target, list[Attempt]]:
        attempts: list[Attempt] = []
        last_status = 503
        for target in targets:
            breaker = self.breakers[target.provider]
            provider = self.providers[target.provider]
            for retry in range(self.config.max_retries + 1):
                if not breaker.allow():
                    attempts.append(
                        Attempt(target.provider, target.model, False, "circuit open", True)
                    )
                    break
                try:
                    result = await asyncio.wait_for(op(provider, target), self.config.timeout_s)
                except Exception as e:
                    error = _as_provider_error(e, target.model)
                    attempts.append(Attempt(target.provider, target.model, False, str(error)))
                    last_status = error.status
                    if not error.retryable:
                        # A client-side error from this upstream: retrying will not help, the next target might.
                        breaker.record_success()
                        break
                    breaker.record_failure()
                    if retry < self.config.max_retries:
                        await self._sleep(
                            backoff_delay(
                                retry,
                                self.config.backoff_base_s,
                                self.config.backoff_max_s,
                                self._rng,
                            )
                        )
                    continue
                breaker.record_success()
                attempts.append(Attempt(target.provider, target.model, True))
                return result, target, attempts
        tried = ", ".join(f"{a.provider}/{a.model}: {a.error}" for a in attempts if not a.ok)
        status = last_status if 400 <= last_status < 500 and last_status not in (408, 429) else 503
        raise AllTargetsFailed(f"all upstream targets failed ({tried})", attempts, status)
