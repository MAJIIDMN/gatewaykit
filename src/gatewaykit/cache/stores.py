"""Vector stores for the semantic cache. Every lookup is confined to one namespace."""

from __future__ import annotations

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
