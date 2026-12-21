"""Redactors mask personal data in prompts before the cache, the logs and any upstream see them."""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import REDACTORS


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


# label -> (pattern, extra check on the match). Order matters: cards and IPs before phones.
BUILTINS: dict[str, tuple[str, Callable[[str], bool] | None]] = {
    "email": (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", None),
    "card": (r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", lambda m: _luhn(_digits(m))),
    "ip": (r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)", None),
    "phone": (r"(?<![\w+])\+?\(?\d[\d ().-]{7,}\d(?!\w)", lambda m: 9 <= len(_digits(m)) <= 15),
}


class RegexParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    builtins: list[str] = Field(
        default_factory=lambda: list(BUILTINS), description=f"Any of {list(BUILTINS)}."
    )
    patterns: dict[str, str] = Field(
        default_factory=dict, description="Extra LABEL -> regex; matches become [LABEL]."
    )


class RegexRedactor:
    def __init__(self, params: RegexParams):
        unknown = set(params.builtins) - set(BUILTINS)
        if unknown:
            raise ValueError(f"unknown builtin patterns {sorted(unknown)}; use {list(BUILTINS)}")
        self._rules = [
            (re.compile(pattern), f"[{label.upper()}]", check)
            for label, (pattern, check) in BUILTINS.items()
            if label in params.builtins
        ]
        self._rules += [(re.compile(p), f"[{label}]", None) for label, p in params.patterns.items()]

    def redact(self, text: str) -> str:
        for pattern, label, check in self._rules:
            text = pattern.sub(
                lambda m, label=label, check=check: (
                    label if check is None or check(m.group()) else m.group()
                ),
                text,
            )
        return text


@REDACTORS.register("regex", RegexParams)
def regex(params: RegexParams, **_) -> RegexRedactor:
    """Masks emails, card numbers (Luhn-checked), IPv4 addresses, phone numbers, plus your regexes."""
    return RegexRedactor(params)
