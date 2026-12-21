import asyncio
import json

import httpx
import pytest

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import ProviderError
from tests.conftest import chat


def run(coro):
    return asyncio.run(coro)


def test_fake_modes():
    echo = PROVIDERS.create({"impl": "fake", "mode": "echo"})
    assert run(echo.complete(chat("hello there"), "m")).text == "hello there"
    fixed = PROVIDERS.create({"impl": "fake", "text": "yes"})
    result = run(fixed.complete(chat("abcdefgh"), "m"))
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("yes", 2, 1)


def test_fake_oracle_follows_solve_rate():
    strong = PROVIDERS.create({"impl": "fake", "mode": "oracle", "solve_rate": {"hard": 1.0}})
    weak = PROVIDERS.create({"impl": "fake", "mode": "oracle", "solve_rate": {"hard": 0.0}})
    req = chat("prove it", expected="42", difficulty="hard")
    assert run(strong.complete(req, "s")).text == "42"
    assert run(weak.complete(req, "w")).text == "unsure (w)"


def test_fake_failures():
    down = PROVIDERS.create({"impl": "fake", "always_fail": True})
    with pytest.raises(ProviderError) as e:
        run(down.complete(chat("x"), "m"))
    assert e.value.retryable and e.value.status == 503
    flaky = PROVIDERS.create({"impl": "fake", "failure_rate": 0.5, "seed": 3})
    outcomes = []
    for _ in range(40):
        try:
            run(flaky.complete(chat("x"), "m"))
            outcomes.append(True)
        except ProviderError:
            outcomes.append(False)
    assert 5 < sum(outcomes) < 35


def upstream(handler):
    return PROVIDERS.create(
        {"impl": "openai_compat", "base_url": "http://upstream/v1"},
        transport=httpx.MockTransport(handler),
    )


def test_openai_compat_sends_upstream_model_and_parses_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 1},
            },
        )

    result = run(upstream(handler).complete(chat("hello", tag="x"), "gpt-test"))
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("hi", 7, 1)
    assert seen["url"] == "http://upstream/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-test"
    assert "metadata" not in seen["body"] and "stream" not in seen["body"]


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (503, True), (400, False), (401, False)]
)
def test_openai_compat_error_classes(status, retryable):
    provider = upstream(lambda r: httpx.Response(status, json={"error": {"message": "no"}}))
    with pytest.raises(ProviderError) as e:
        run(provider.complete(chat("x"), "m"))
    assert e.value.retryable is retryable


def test_openai_compat_timeout_is_retryable():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ProviderError) as e:
        run(upstream(handler).complete(chat("x"), "m"))
    assert e.value.retryable and e.value.status == 504


def test_openai_compat_requires_key_env_when_named(monkeypatch):
    monkeypatch.delenv("GK_MISSING", raising=False)
    with pytest.raises(ValueError, match="GK_MISSING"):
        PROVIDERS.create(
            {"impl": "openai_compat", "base_url": "http://x", "api_key_env": "GK_MISSING"}
        )
