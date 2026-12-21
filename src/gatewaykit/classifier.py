"""Logistic regression over hashed text features: the model behind the `classifier` router.

Trained offline from labelled JSONL (`gatewaykit router train`). The split puts whole paraphrase
groups on one side, so the test score is not inflated by near-copies of training prompts.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gatewaykit.cache.embedders import HashingEmbedder, HashingParams
from gatewaykit.core.schemas import ChatMessage


def line_text(line: dict[str, Any]) -> str:
    return "\n".join(ChatMessage.model_validate(m).text() for m in line["messages"])


class LogisticModel:
    def __init__(self, weights: np.ndarray, bias: float, features: HashingParams, meta: dict):
        self.weights = weights
        self.bias = bias
        self.meta = meta
        self._embedder = HashingEmbedder(features)

    def features(self, text: str) -> np.ndarray:
        # Hashed words and n-grams carry no length signal after normalization, so add it back.
        return np.append(self._embedder.embed(text), math.log1p(len(text)) / 8)

    def probability(self, text: str) -> float:
        z = float(self.features(text) @ self.weights + self.bias)
        return 1 / (1 + math.exp(-z))

    def label(self, line: dict[str, Any]) -> bool:
        return str(line[self.meta["label_field"]]) == self.meta["positive"]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {
            "features": self._embedder.params.model_dump(),
            "bias": self.bias,
            "weights": [round(float(w), 6) for w in self.weights],
            "meta": self.meta,
        }
        path.write_text(json.dumps(body) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> LogisticModel:
        body = json.loads(Path(path).read_text())
        return cls(
            np.asarray(body["weights"]),
            body["bias"],
            HashingParams.model_validate(body["features"]),
            body["meta"],
        )


def train(
    lines: list[dict[str, Any]],
    *,
    label_field: str = "difficulty",
    positive: str = "hard",
    dim: int = 1024,
    epochs: int = 300,
    learning_rate: float = 0.5,
    l2: float = 1e-3,
    meta: dict[str, Any] | None = None,
) -> LogisticModel:
    """Full-batch gradient descent from zero weights, so the same data gives the same model."""
    if not lines:
        raise ValueError("no training lines")
    params = HashingParams(dim=dim)
    info = {"label_field": label_field, "positive": positive, "trained_on": len(lines)}
    model = LogisticModel(np.zeros(dim + 1), 0.0, params, {**info, **(meta or {})})
    x = np.stack([model.features(line_text(line)) for line in lines])
    y = np.asarray([model.label(line) for line in lines], dtype=float)
    if y.min() == y.max():
        raise ValueError(f"training lines need both classes of {label_field!r}")
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(x @ model.weights + model.bias)))
        error = p - y
        model.weights -= learning_rate * (x.T @ error / len(y) + l2 * model.weights)
        model.bias -= learning_rate * float(error.mean())
    return model


def split_by_group(
    lines: list[dict[str, Any]], test_share: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hash each line's `group` (or `id`) into train or test; stable across runs and machines."""
    train_part, test_part = [], []
    for line in lines:
        key = f"{seed}\x1f{line.get('group', line.get('id'))}"
        u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
        (test_part if u < test_share else train_part).append(line)
    return train_part, test_part


def evaluate(
    model: LogisticModel, lines: list[dict[str, Any]], threshold: float = 0.5
) -> dict[str, Any]:
    predicted = [model.probability(line_text(line)) >= threshold for line in lines]
    actual = [model.label(line) for line in lines]
    tp = sum(p and a for p, a in zip(predicted, actual, strict=True))
    n = len(lines)
    return {
        "n": n,
        "accuracy": sum(p == a for p, a in zip(predicted, actual, strict=True)) / n if n else 0.0,
        "precision": tp / sum(predicted) if any(predicted) else None,
        "recall": tp / sum(actual) if any(actual) else None,
        "strong_share": sum(predicted) / n if n else 0.0,
    }
