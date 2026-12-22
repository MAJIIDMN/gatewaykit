import pytest

from gatewaykit.config import LimitsConfig
from gatewaykit.core.schemas import GatewayError
from gatewaykit.limits import Limiter, TokenBucket


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def limiter(clock=None, require_key=True, **key):
    cfg = LimitsConfig(require_key=require_key, keys=[{"tenant": "team-a", "key": "demo-a", **key}])
    return Limiter(cfg, clock or Clock())


def expect(status, fn, *args):
    with pytest.raises(GatewayError) as e:
        fn(*args)
    assert e.value.status == status
    return e.value


def test_token_bucket_refills_over_time():
    clock = Clock()
    bucket = TokenBucket(60, clock)
    bucket.take(60)
    assert not bucket.can_take(1) and bucket.seconds_until(1) == pytest.approx(1.0)
    clock.now = 30
    assert bucket.level() == pytest.approx(30)
    clock.now = 1000
    assert bucket.level() == 60, "capped at capacity"


def test_token_bucket_resumes_from_stored_state():
    clock = Clock()
    bucket = TokenBucket(60, clock)
    bucket.take(50)
    level, at = bucket.state()
    clock.now = 20
    restored = TokenBucket(60, clock, level=level, at=at)
    assert restored.level() == pytest.approx(30), "10 left plus 20 s of refill"
    assert TokenBucket(5, clock, level=level, at=at).level() == 5, "a lower limit caps it"


def test_token_bucket_ignores_a_clock_that_steps_back():
    clock = Clock()
    clock.now = 100
    bucket = TokenBucket(60, clock, level=10, at=130)
    assert bucket.level() == 10


def test_auth_rejects_missing_and_unknown_keys():
    lim = limiter()
    assert lim.authenticate("demo-a").name == "team-a"
    err = expect(401, lim.authenticate, None)
    assert err.body()["error"]["code"] == "invalid_api_key"
    expect(401, lim.authenticate, "nope")


def test_anonymous_allowed_when_key_not_required():
    assert limiter(require_key=False).authenticate(None).name == "anonymous"


def test_key_from_unset_env_cannot_log_in(monkeypatch):
    monkeypatch.delenv("GK_UNSET", raising=False)
    lim = Limiter(LimitsConfig(keys=[{"tenant": "x", "key_env": "GK_UNSET"}]), Clock())
    expect(401, lim.authenticate, "")


def test_request_rate_limit_with_retry_after():
    clock = Clock()
    lim = limiter(clock, requests_per_min=2)
    tenant = lim.authenticate("demo-a")
    lim.admit(tenant, 1)
    lim.admit(tenant, 1)
    err = expect(429, lim.admit, tenant, 1)
    assert err.headers["Retry-After"] == "30" and err.type == "rate_limit_exceeded"
    clock.now = 30
    lim.admit(tenant, 1)


def test_token_rate_limit_counts_completion_tokens():
    lim = limiter(tokens_per_min=100)
    tenant = lim.authenticate("demo-a")
    lim.admit(tenant, 40)
    lim.charge(tenant, 50, 0.0)
    err = expect(429, lim.admit, tenant, 20)
    assert "Token rate limit" in err.message


def test_budget_exhaustion_returns_402():
    lim = limiter(budget_usd=0.01)
    tenant = lim.authenticate("demo-a")
    lim.admit(tenant, 1)
    lim.charge(tenant, 1, 0.006)
    lim.admit(tenant, 1)
    lim.charge(tenant, 1, 0.006)
    err = expect(402, lim.admit, tenant, 1)
    assert err.type == "insufficient_quota" and "team-a" in err.message
