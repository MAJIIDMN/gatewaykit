"""Exact + semantic response cache. Namespaces are (tenant, requested model), so answers never cross tenants."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from gatewaykit.config import CacheConfig
from gatewaykit.core.registry import EMBEDDERS, STORES
from gatewaykit.core.schemas import ChatCompletionRequest


@dataclass
class CachedAnswer:
    text: str
    model: str
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheHit:
    kind: Literal["exact", "semantic"]
    answer: CachedAnswer
    score: float = 1.0


def _namespace(tenant: str, request: ChatCompletionRequest) -> str:
    return f"{tenant}\x1f{request.model}"


def _exact_key(namespace: str, request: ChatCompletionRequest) -> str:
    messages = [(m.role, m.text()) for m in request.messages]
    raw = json.dumps([namespace, messages, request.temperature, request.max_tokens])
    return hashlib.sha256(raw.encode()).hexdigest()


class ResponseCache:
    def __init__(self, config: CacheConfig):
        self.config = config
        self._exact: OrderedDict[str, CachedAnswer] = OrderedDict()
        semantic = config.semantic
        self.threshold = semantic.threshold if semantic else None
        self._embedder = EMBEDDERS.create(semantic.embedder) if semantic else None
        self._store = STORES.create(semantic.store) if semantic else None

    @property
    def enabled(self) -> bool:
        return self.config.exact or self._store is not None

    def lookup(self, tenant: str, request: ChatCompletionRequest) -> CacheHit | None:
        ns = _namespace(tenant, request)
        key = _exact_key(ns, request)
        if self.config.exact and (hit := self._exact.get(key)):
            self._exact.move_to_end(key)
            return CacheHit("exact", hit)
        if self._store is not None:
            found = self._store.search(ns, self._embedder.embed(request.prompt_text()))
            if found and found[0] >= self.threshold:
                return CacheHit("semantic", CachedAnswer(**found[1]), found[0])
        return None

    def store(self, tenant: str, request: ChatCompletionRequest, answer: CachedAnswer) -> None:
        ns = _namespace(tenant, request)
        if self.config.exact:
            key = _exact_key(ns, request)
            self._exact[key] = answer
            self._exact.move_to_end(key)
            if len(self._exact) > self.config.exact_max_entries:
                self._exact.popitem(last=False)
        if self._store is not None:
            self._store.add(ns, self._embedder.embed(request.prompt_text()), asdict(answer))
