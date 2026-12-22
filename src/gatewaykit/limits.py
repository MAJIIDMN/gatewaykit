"""API-key auth, token-bucket rate limits (requests/min, tokens/min) and USD budgets, in memory."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from gatewaykit.config import KeyConfig, LimitsConfig
from gatewaykit.core.schemas import GatewayError
from gatewaykit.core.stages import UsageLedger

Clock = Callable[[], float]


class TokenBucket:
    """`per_min` capacity, refilled continuously. Charges after the fact may push it below zero.

    `level` and `at` resume a bucket saved with `state()`; use a clock that means the same thing in
    every process that shares it, such as `time.time`.
    """

    def __init__(
        self, per_min: float, clock: Clock, *, level: float | None = None, at: float | None = None
    ):
        self.capacity = per_min
        self.rate = per_min / 60.0
        self._clock = clock
        self._level = per_min if level is None else level
        self._at = clock() if at is None else at

    def state(self) -> tuple[float, float]:
        """(level, clock time of that level), for storing the bucket outside this process."""
        return self._level, self._at

    def level(self) -> float:
        now = self._clock()
        # max(): a wall clock can step back, which must not drain the bucket.
        self._level = min(self.capacity, self._level + max(0.0, now - self._at) * self.rate)
        self._at = now
        return self._level

    def can_take(self, amount: float) -> bool:
        return self.level() >= amount

    def take(self, amount: float) -> None:
        self._level = self.level() - amount

    def seconds_until(self, amount: float) -> float:
        return max(0.0, (amount - self.level()) / self.rate)


@dataclass
class Tenant:
    name: str
    config: KeyConfig | None
    requests: TokenBucket | None = None
    tokens: TokenBucket | None = None
    spent_usd: float = 0.0


def _rate_limited(message: str, wait_s: float) -> GatewayError:
    retry_after = max(1, math.ceil(wait_s))
    return GatewayError(
        429,
        f"{message}; retry after {retry_after}s",
        type="rate_limit_exceeded",
        code="rate_limit_exceeded",
        headers={"Retry-After": str(retry_after)},
    )


class Limiter:
    """`ledger`, when given, restores each tenant's spend so budgets hold across restarts.

    Rate-limit buckets start full after a restart; they cover a minute, so persisting them buys little.
    """

    def __init__(self, config: LimitsConfig, clock: Clock, ledger: UsageLedger | None = None):
        self.config = config
        self._by_key: dict[str, Tenant] = {}
        for key_cfg in config.keys:
            key = key_cfg.resolve()
            if not key:
                continue  # key_env unset: that tenant simply cannot log in
            self._by_key[key] = Tenant(
                name=key_cfg.tenant,
                config=key_cfg,
                requests=TokenBucket(key_cfg.requests_per_min, clock)
                if key_cfg.requests_per_min
                else None,
                tokens=TokenBucket(key_cfg.tokens_per_min, clock)
                if key_cfg.tokens_per_min
                else None,
                spent_usd=ledger.totals(key_cfg.tenant).cost_usd if ledger else 0.0,
            )
        self._anonymous = Tenant("anonymous", None)

    def authenticate(self, api_key: str | None) -> Tenant:
        if api_key and api_key in self._by_key:
            return self._by_key[api_key]
        if not api_key and not self.config.require_key:
            return self._anonymous
        message = "Missing API key." if not api_key else "Invalid API key."
        raise GatewayError(401, message, type="invalid_request_error", code="invalid_api_key")

    def admit(self, tenant: Tenant, prompt_tokens: int) -> None:
        """Raise 402/429 before any upstream call; on success reserve one request and the prompt tokens."""
        cfg = tenant.config
        if cfg and cfg.budget_usd is not None and tenant.spent_usd >= cfg.budget_usd:
            raise GatewayError(
                402,
                f"Budget exhausted for tenant {tenant.name!r}: spent ${tenant.spent_usd:.6f} "
                f"of ${cfg.budget_usd:.6f}.",
                type="insufficient_quota",
                code="budget_exceeded",
            )
        if tenant.requests and not tenant.requests.can_take(1):
            raise _rate_limited(
                f"Request rate limit for tenant {tenant.name!r} ({cfg.requests_per_min:g}/min) reached",
                tenant.requests.seconds_until(1),
            )
        if tenant.tokens and not tenant.tokens.can_take(prompt_tokens):
            raise _rate_limited(
                f"Token rate limit for tenant {tenant.name!r} ({cfg.tokens_per_min:g}/min) reached",
                tenant.tokens.seconds_until(prompt_tokens),
            )
        if tenant.requests:
            tenant.requests.take(1)
        if tenant.tokens:
            tenant.tokens.take(prompt_tokens)

    def charge(self, tenant: Tenant, completion_tokens: int, cost_usd: float) -> None:
        """Book what the call actually used. One request may overshoot the budget by its own cost."""
        if tenant.tokens:
            tenant.tokens.take(completion_tokens)
        tenant.spent_usd += cost_usd
