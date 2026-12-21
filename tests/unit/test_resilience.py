import asyncio
import random

import pytest

from gatewaykit.config import ResilienceConfig, Target
from gatewaykit.core.schemas import ProviderError, ProviderResult, StreamDelta
from gatewaykit.resilience import (
    AllTargetsFailed,
    BreakerState,
    CircuitBreaker,
    ResilientCaller,
    backoff_delay,
)
from tests.conftest import chat


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class Scripted:
    """Fails with the queued errors, then answers."""

    def __init__(self, *errors, answer="ok", hang=False):
        self.errors = list(errors)
        self.answer = answer
        self.hang = hang
        self.calls = 0

    async def complete(self, request, model):
        self.calls += 1
        if self.hang:
            await asyncio.sleep(10)
        if self.errors:
            raise self.errors.pop(0)
        return ProviderResult(self.answer, 1, 1)


def boom(status=503, retryable=True):
    return ProviderError("boom", status=status, retryable=retryable)


async def no_sleep(_):
    return None


def caller(providers, clock=None, **cfg):
    config = ResilienceConfig(
        **{"max_retries": 2, "breaker": {"failure_threshold": 3, "recovery_s": 10}, **cfg}
    )
    return ResilientCaller(
        providers, config, clock or Clock(), sleep=no_sleep, rng=random.Random(0)
    )


A = Target(provider="a", model="a-1")
B = Target(provider="b", model="b-1")


def test_breaker_closed_open_half_open_closed():
    clock = Clock()
    br = CircuitBreaker(failure_threshold=2, recovery_s=5, clock=clock)
    br.record_failure()
    assert br.state is BreakerState.CLOSED and br.allow()
    br.record_failure()
    assert br.state is BreakerState.OPEN and not br.allow()
    clock.now = 5
    assert br.state is BreakerState.HALF_OPEN
    assert br.allow() and not br.allow(), "only one probe in half-open"
    br.record_success()
    assert br.state is BreakerState.CLOSED
    assert [(a.value, b.value) for a, b in br.transitions] == [
        ("closed", "open"),
        ("open", "half_open"),
        ("half_open", "closed"),
    ]


def test_failed_probe_reopens():
    clock = Clock()
    br = CircuitBreaker(1, 5, clock)
    br.record_failure()
    clock.now = 6
    assert br.allow()
    br.record_failure()
    assert br.state is BreakerState.OPEN
    clock.now = 10
    assert br.state is BreakerState.OPEN, "recovery restarts from the failed probe"


def test_backoff_is_bounded_full_jitter():
    rng = random.Random(1)
    delays = [backoff_delay(r, 0.1, 1.0, rng) for r in range(10) for _ in range(20)]
    assert all(0 <= d <= 1.0 for d in delays)
    assert max(backoff_delay(0, 0.1, 1.0, rng) for _ in range(50)) <= 0.1


def test_retry_then_success_on_same_target():
    a = Scripted(boom(), boom())
    out = asyncio.run(caller({"a": a, "b": Scripted()}).call(chat("x"), [A, B]))
    assert (a.calls, out.target, out.fallback_used) == (3, A, False)


def test_fallback_after_retries_exhausted():
    a, b = Scripted(boom(), boom(), boom()), Scripted(answer="from b")
    out = asyncio.run(caller({"a": a, "b": b}, max_retries=1).call(chat("x"), [A, B]))
    assert out.result.text == "from b" and out.fallback_used and a.calls == 2


def test_non_retryable_error_skips_retries_and_falls_back():
    a, b = Scripted(boom(400, False)), Scripted()
    out = asyncio.run(caller({"a": a, "b": b}).call(chat("x"), [A, B]))
    assert a.calls == 1 and out.target == B


def test_open_breaker_skips_primary_without_calling_it():
    clock = Clock()
    a = Scripted(*[boom() for _ in range(10)])
    b = Scripted()
    rc = caller({"a": a, "b": b}, clock=clock, max_retries=0)
    for _ in range(3):
        asyncio.run(rc.call(chat("x"), [A, B]))
    assert rc.breakers["a"].state is BreakerState.OPEN
    calls_before = a.calls
    out = asyncio.run(rc.call(chat("x"), [A, B]))
    assert a.calls == calls_before and out.attempts[0].skipped
    clock.now = 10
    a.errors.clear()
    out = asyncio.run(rc.call(chat("x"), [A, B]))
    assert out.target == A and rc.breakers["a"].state is BreakerState.CLOSED


def test_timeout_counts_as_retryable_failure():
    out = asyncio.run(
        caller({"a": Scripted(hang=True), "b": Scripted()}, timeout_s=0.01, max_retries=0).call(
            chat("x"), [A, B]
        )
    )
    assert out.target == B and "timeout" in out.attempts[0].error


def test_all_targets_failed_reports_attempts():
    rc = caller({"a": Scripted(*[boom()] * 5), "b": Scripted(*[boom()] * 5)}, max_retries=0)
    with pytest.raises(AllTargetsFailed) as e:
        asyncio.run(rc.call(chat("x"), [A, B]))
    assert e.value.status == 503 and len(e.value.attempts) == 2


def test_client_error_everywhere_keeps_its_status():
    rc = caller({"a": Scripted(boom(400, False)), "b": Scripted(boom(400, False))})
    with pytest.raises(AllTargetsFailed) as e:
        asyncio.run(rc.call(chat("x"), [A, B]))
    assert e.value.status == 400


def test_unexpected_exception_is_a_retryable_failure_with_fallback():
    a = Scripted(KeyError("choices"), KeyError("choices"), KeyError("choices"))
    out = asyncio.run(caller({"a": a, "b": Scripted()}).call(chat("x"), [A, B]))
    assert out.target == B and "KeyError" in out.attempts[0].error and a.calls == 3


class Streaming(Scripted):
    """Like Scripted, but streams the answer as two chunks."""

    async def stream(self, request, model):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        yield StreamDelta(self.answer[:1])
        yield StreamDelta(self.answer[1:], finish_reason="stop")


def open_and_drain(c, targets):
    async def go():
        outcome = await c.open_stream(chat("x"), targets)
        return outcome, "".join([d.text async for d in outcome.deltas])

    return asyncio.run(go())


def test_open_stream_retries_and_falls_back_before_the_first_chunk():
    primary, backup = Streaming(boom(), boom(), boom()), Streaming(answer="backup")
    c = caller({"a": primary, "b": backup})
    targets = [Target(provider="a", model="m"), Target(provider="b", model="m")]
    outcome, text = open_and_drain(c, targets)
    assert outcome.target.provider == "b" and outcome.fallback_used and text == "backup"


def test_open_stream_wraps_providers_without_stream_support():
    c = caller({"a": Scripted(answer="whole")})
    assert open_and_drain(c, [Target(provider="a", model="m")])[1] == "whole"
