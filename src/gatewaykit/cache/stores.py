"""Vector stores for the semantic cache. Every lookup is confined to one namespace."""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import STORES


class MemoryParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_entries: int = Field(10_000, ge=1, description="Per namespace; oldest entries drop first.")


class MemoryStore:
    """Brute-force cosine over a numpy matrix per namespace."""

    def __init__(self, params: MemoryParams):
        self.max_entries = params.max_entries
        self._vectors: dict[str, np.ndarray] = {}
        self._payloads: dict[str, list[Any]] = {}

    def search(self, namespace: str, vector: list[float]) -> tuple[float, Any] | None:
        matrix = self._vectors.get(namespace)
        if matrix is None or not len(matrix):
            return None
        scores = matrix @ np.asarray(vector)
        best = int(np.argmax(scores))
        return float(scores[best]), self._payloads[namespace][best]

    def add(self, namespace: str, vector: list[float], payload: Any) -> None:
        row = np.asarray(vector)[None, :]
        matrix = self._vectors.get(namespace)
        payloads = self._payloads.setdefault(namespace, [])
        matrix = row if matrix is None else np.vstack([matrix, row])
        payloads.append(payload)
        if len(payloads) > self.max_entries:
            matrix = matrix[1:]
            payloads.pop(0)
        self._vectors[namespace] = matrix

    def __len__(self) -> int:
        return sum(len(p) for p in self._payloads.values())


@STORES.register("memory", MemoryParams)
def memory(params: MemoryParams, **_) -> MemoryStore:
    """In-process cosine search, one namespace per tenant."""
    return MemoryStore(params)


class RedisParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = "redis://localhost:6379/0"
    prefix: str = "gatewaykit:cache:"
    max_entries: int = Field(10_000, ge=1, description="Per namespace; oldest entries drop first.")
    ttl_s: int | None = Field(
        None, ge=1, description="Expire a namespace this long after its last write."
    )


class RedisStore:
    """One Redis list per namespace, shared by every gateway replica; cosine is computed locally."""

    def __init__(self, params: RedisParams, client: Any):
        self.params = params
        self._redis = client

    def _key(self, namespace: str) -> str:
        return self.params.prefix + namespace

    def search(self, namespace: str, vector: list[float]) -> tuple[float, Any] | None:
        entries = [json.loads(raw) for raw in self._redis.lrange(self._key(namespace), 0, -1)]
        if not entries:
            return None
        matrix = np.stack(
            [np.frombuffer(base64.b64decode(e["v"]), dtype=np.float32) for e in entries]
        )
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        best = int(np.argmax(scores))
        return float(scores[best]), entries[best]["p"]

    def add(self, namespace: str, vector: list[float], payload: Any) -> None:
        packed = base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode()
        key = self._key(namespace)
        self._redis.rpush(key, json.dumps({"v": packed, "p": payload}))
        self._redis.ltrim(key, -self.params.max_entries, -1)
        if self.params.ttl_s:
            self._redis.expire(key, self.params.ttl_s)


@STORES.register("redis", RedisParams)
def redis(params: RedisParams, **_) -> RedisStore:
    """Shared Redis lists, one per namespace (extra: gatewaykit[redis])."""
    try:
        import redis as redis_lib
    except ImportError as e:
        raise ValueError("the redis store needs: pip install 'gatewaykit[redis]'") from e
    return RedisStore(params, redis_lib.Redis.from_url(params.url))
