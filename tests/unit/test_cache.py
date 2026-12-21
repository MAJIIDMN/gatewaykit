import numpy as np
import pytest

from gatewaykit.cache.response_cache import CachedAnswer, ResponseCache
from gatewaykit.config import CacheConfig
from gatewaykit.core.registry import EMBEDDERS, STORES
from tests.conftest import chat


def answer(text, prompt="q"):
    return CachedAnswer(
        text=text, model="small", prompt=prompt, prompt_tokens=1, completion_tokens=1
    )


def semantic_cache(threshold=0.8, exact=True):
    return ResponseCache(CacheConfig(exact=exact, semantic={"threshold": threshold}))


def test_hashing_embedder_is_normalized_and_lexical():
    emb = EMBEDDERS.create({"impl": "hashing", "dim": 512})
    a, b, c = (
        np.array(emb.embed(t))
        for t in (
            "What is the capital of France?",
            "what is the capital of france",
            "Explain TCP congestion control",
        )
    )
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert a @ b == pytest.approx(1.0), "case and punctuation are ignored"
    assert a @ c < 0.3


def test_memory_store_searches_one_namespace_and_caps_size():
    store = STORES.create({"impl": "memory", "max_entries": 2})
    store.add("t1", [1.0, 0.0], "x")
    assert store.search("t2", [1.0, 0.0]) is None
    store.add("t1", [0.0, 1.0], "y")
    store.add("t1", [0.6, 0.8], "z")
    assert len(store) == 2
    assert store.search("t1", [1.0, 0.0])[1] == "z", "oldest entry 'x' was dropped"


def test_exact_hit_requires_identical_messages():
    cache = ResponseCache(CacheConfig(exact=True))
    cache.store("team-a", chat("hello"), answer("hi"))
    assert cache.lookup("team-a", chat("hello")).kind == "exact"
    assert cache.lookup("team-a", chat("hello!")) is None


def test_semantic_hit_above_threshold_only():
    cache = semantic_cache(threshold=0.8, exact=False)
    cache.store("team-a", chat("What is the capital of France?"), answer("Paris"))
    hit = cache.lookup("team-a", chat("what's the capital of France"))
    assert hit and hit.kind == "semantic" and hit.answer.text == "Paris" and 0.8 <= hit.score < 1
    assert cache.lookup("team-a", chat("How do I reverse a linked list in C?")) is None


def test_tenant_isolation_exact_and_semantic():
    cache = semantic_cache(threshold=0.5)
    cache.store("team-a", chat("Our Q3 revenue figure?"), answer("secret-a"))
    assert cache.lookup("team-a", chat("Our Q3 revenue figure?")).answer.text == "secret-a"
    assert cache.lookup("team-b", chat("Our Q3 revenue figure?")) is None
    assert cache.lookup("team-b", chat("our q3 revenue figure")) is None


def test_requested_model_is_part_of_the_namespace():
    cache = semantic_cache()
    cache.store("team-a", chat("hello", model="small"), answer("hi"))
    assert cache.lookup("team-a", chat("hello", model="large")) is None
