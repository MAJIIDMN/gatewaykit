"""Offline embedders for the semantic cache."""

from __future__ import annotations

import hashlib
import re

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import EMBEDDERS

_WORD = re.compile(r"[a-z0-9]+")


class HashingParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dim: int = Field(1024, ge=16)
    char_ngram: int = Field(3, ge=0, description="0 disables character n-grams.")


class HashingEmbedder:
    """Feature hashing of words and character n-grams. Lexical similarity, not meaning."""

    def __init__(self, params: HashingParams):
        self.params = params

    def _features(self, text: str) -> list[str]:
        words = _WORD.findall(text.lower())
        feats = [f"w:{w}" for w in words]
        n = self.params.char_ngram
        if n:
            joined = f" {' '.join(words)} "
            feats += [f"c:{joined[i : i + n]}" for i in range(len(joined) - n + 1)]
        return feats

    def embed(self, text: str) -> list[float]:
        vec = np.zeros(self.params.dim)
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            vec[h % self.params.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()


@EMBEDDERS.register("hashing", HashingParams)
def hashing(params: HashingParams, **_) -> HashingEmbedder:
    """Signed feature hashing of words + char n-grams (stdlib + numpy, no model download)."""
    return HashingEmbedder(params)


class SentenceTransformersParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", description="Hugging Face model id."
    )
    device: str | None = Field(None, description="e.g. cpu or cuda; None lets the library pick.")


class SentenceTransformersEmbedder:
    """Dense sentence embeddings: paraphrases match by meaning, not shared words."""

    def __init__(self, params: SentenceTransformersParams, model: object):
        self.params = params
        self._model = model

    def embed(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()


@EMBEDDERS.register("sentence_transformers", SentenceTransformersParams)
def sentence_transformers(params: SentenceTransformersParams, **_) -> SentenceTransformersEmbedder:
    """sentence-transformers model, downloaded on first use (extra: gatewaykit[embeddings])."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ValueError(
            "the sentence_transformers embedder needs: pip install 'gatewaykit[embeddings]'"
        ) from e
    return SentenceTransformersEmbedder(
        params, SentenceTransformer(params.model, device=params.device)
    )
