import importlib.util
import sys
from types import SimpleNamespace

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


class FakeRedis:
    """The four list commands the redis store uses, on a dict."""

    def __init__(self):
        self.lists, self.ttl = {}, {}

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)

    def ltrim(self, key, start, end):
        items = self.lists.get(key, [])
        self.lists[key] = items[start:] if end == -1 else items[start : end + 1]

    def lrange(self, key, start, end):
        return list(self.lists.get(key, []))

    def expire(self, key, seconds):
        self.ttl[key] = seconds


@pytest.fixture
def fake_redis(monkeypatch):
    client = FakeRedis()
    urls = []

    def from_url(url):
        urls.append(url)
        return client

    monkeypatch.setitem(
        sys.modules, "redis", SimpleNamespace(Redis=SimpleNamespace(from_url=from_url))
    )
    client.urls = urls
    return client


def test_redis_store_searches_one_namespace_caps_size_and_sets_ttl(fake_redis):
    client = fake_redis
    store = STORES.create({"impl": "redis", "max_entries": 2, "ttl_s": 60})
    assert client.urls == ["redis://localhost:6379/0"]
    store.add("t1", [1.0, 0.0], {"text": "x"})
    assert store.search("t2", [1.0, 0.0]) is None
    store.add("t1", [0.0, 1.0], {"text": "y"})
    store.add("t1", [0.6, 0.8], {"text": "z"})
    score, payload = store.search("t1", [1.0, 0.0])
    assert payload == {"text": "z"} and score == pytest.approx(0.6), "oldest entry x was dropped"
    assert list(client.ttl.values()) == [60]


def test_redis_store_needs_the_extra_without_a_client(monkeypatch):
    monkeypatch.setitem(sys.modules, "redis", None)
    with pytest.raises(ValueError, match=r"gatewaykit\[redis\]"):
        STORES.create({"impl": "redis"})


def test_semantic_cache_works_over_the_redis_store(fake_redis):
    store = {"impl": "redis"}
    cache = ResponseCache(CacheConfig(exact=False, semantic={"threshold": 0.8, "store": store}))
    cache.store("team-a", chat("What is the capital of France?"), answer("Paris"))
    hit = cache.lookup("team-a", chat("what is the capital of france"))
    assert hit.kind == "semantic" and hit.answer == answer("Paris")
    assert cache.lookup("team-b", chat("what is the capital of france")) is None


def test_sentence_transformers_embedder_needs_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ValueError, match=r"gatewaykit\[embeddings\]"):
        EMBEDDERS.create({"impl": "sentence_transformers"})


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="needs the embeddings extra (sentence-transformers and torch)",
)
def test_sentence_transformers_embedder_scores_paraphrases_higher():
    emb = EMBEDDERS.create({"impl": "sentence_transformers"})
    a, b, c = (
        np.array(emb.embed(t))
        for t in ("How do I reset my password?", "I forgot my login password", "Capital of Peru?")
    )
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-4)
    assert a @ b > a @ c


def test_exact_cache_drops_the_least_recently_used_entry():
    cache = ResponseCache(CacheConfig(exact=True, exact_max_entries=2))
    for q in ("q1", "q2"):
        cache.store("t", chat(q), answer(q))
    assert cache.lookup("t", chat("q1")) is not None, "touch q1 so q2 is the oldest"
    cache.store("t", chat("q3"), answer("q3"))
    assert cache.lookup("t", chat("q2")) is None
    assert cache.lookup("t", chat("q1")).answer.text == "q1"
