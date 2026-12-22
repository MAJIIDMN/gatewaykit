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


def test_fake_cuts_the_answer_at_max_tokens():
    echo = PROVIDERS.create({"impl": "fake", "mode": "echo"})
    request = chat("abcdefghij").model_copy(update={"max_tokens": 2})
    result = run(echo.complete(request, "m"))
    assert (result.text, result.completion_tokens) == ("abcdefgh", 2)
    assert result.finish_reason == "length"
    assert run(echo.complete(chat("abcdefghij"), "m")).finish_reason == "stop"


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


async def collect(stream):
    return [delta async for delta in stream]


def test_fake_streams_words_and_can_fail_mid_stream():
    fixed = PROVIDERS.create({"impl": "fake", "text": "one two three"})
    deltas = run(collect(fixed.stream(chat("abcdefgh"), "m")))
    assert "".join(d.text for d in deltas) == "one two three" and len(deltas) == 3
    assert (deltas[-1].finish_reason, deltas[-1].completion_tokens) == ("stop", 4)
    broken = PROVIDERS.create({"impl": "fake", "text": "one two three", "fail_after_chunks": 2})
    seen = []

    async def consume():
        async for d in broken.stream(chat("x"), "m"):
            seen.append(d.text)

    with pytest.raises(ProviderError):
        run(consume())
    assert seen == ["one ", "two "]


def sse(*events) -> bytes:
    return "".join(
        f"data: {e if isinstance(e, str) else json.dumps(e)}\n\n" for e in events
    ).encode()


def test_openai_compat_streams_sse_and_reads_final_usage():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        body = sse(
            {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}},
            "[DONE]",
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    deltas = run(collect(upstream(handler).stream(chat("hello"), "gpt-test")))
    assert "".join(d.text for d in deltas) == "Hello"
    assert seen["body"]["stream"] is True and seen["body"]["model"] == "gpt-test"
    assert seen["body"]["stream_options"] == {"include_usage": True}
    last = deltas[-1]
    assert (last.finish_reason, last.prompt_tokens, last.completion_tokens) == ("stop", 9, 2)


def test_openai_compat_stream_errors_before_first_chunk():
    provider = upstream(lambda r: httpx.Response(503, json={"error": {"message": "busy"}}))
    with pytest.raises(ProviderError) as e:
        run(collect(provider.stream(chat("x"), "m")))
    assert e.value.retryable
