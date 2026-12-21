import asyncio
import json

import httpx
import pytest

from gatewaykit.core.registry import PROVIDERS
from gatewaykit.core.schemas import ChatCompletionRequest, ProviderError


def provider(handler, monkeypatch, **params):
    monkeypatch.setenv("GK_TEST_ANTHROPIC", "sk-test")
    return PROVIDERS.create(
        {"impl": "anthropic", "api_key_env": "GK_TEST_ANTHROPIC", **params},
        transport=httpx.MockTransport(handler),
    )


def request(**extra) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto",
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Capital of Peru?"},
        ],
        metadata={"difficulty": "easy"},
        **extra,
    )


def test_translates_openai_messages_to_the_messages_api(monkeypatch):
    seen = {}

    def handler(r: httpx.Request) -> httpx.Response:
        seen["url"], seen["headers"], seen["body"] = str(r.url), r.headers, json.loads(r.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "Lima"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 21, "output_tokens": 2},
            },
        )

    result = asyncio.run(
        provider(handler, monkeypatch).complete(request(temperature=0.2), "claude-x")
    )
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("Lima", 21, 2)
    assert result.finish_reason == "length"
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == "sk-test" and seen["headers"]["anthropic-version"]
    body = seen["body"]
    assert body["system"] == "Be brief." and body["model"] == "claude-x"
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert body["max_tokens"] == 1024 and body["temperature"] == 0.2
    assert "metadata" not in body


def test_streams_text_deltas_with_usage(monkeypatch):
    events = [
        ("message_start", {"message": {"usage": {"input_tokens": 12, "output_tokens": 1}}}),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "Li"}}),
        ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "ma"}}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}),
        ("message_stop", {}),
    ]
    body = "".join(f"event: {e}\ndata: {json.dumps({'type': e, **d})}\n\n" for e, d in events)

    def handler(r):
        assert json.loads(r.content)["stream"] is True
        return httpx.Response(
            200, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    async def collect():
        return [d async for d in provider(handler, monkeypatch).stream(request(), "claude-x")]

    deltas = asyncio.run(collect())
    assert "".join(d.text for d in deltas) == "Lima"
    last = deltas[-1]
    assert (last.finish_reason, last.prompt_tokens, last.completion_tokens) == ("stop", 12, 3)


@pytest.mark.parametrize(("status", "retryable"), [(529, True), (429, True), (400, False)])
def test_error_classes(monkeypatch, status, retryable):
    p = provider(lambda r: httpx.Response(status, json={"type": "error"}), monkeypatch)
    with pytest.raises(ProviderError) as e:
        asyncio.run(p.complete(request(), "claude-x"))
    assert e.value.retryable is retryable
