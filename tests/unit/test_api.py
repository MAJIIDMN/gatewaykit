import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from gatewaykit.api import create_app
from gatewaykit.config import GatewayConfig, load_config
from gatewaykit.core.registry import StageSpec
from gatewaykit.core.schemas import ChatCompletionRequest, StreamDelta
from gatewaykit.gateway import Gateway

A = {"Authorization": "Bearer demo-a"}
B = {"Authorization": "Bearer demo-b"}


def config(**changes) -> GatewayConfig:
    base = {
        "name": "test",
        "providers": {
            "cheap": {"impl": "fake", "text": "cheap answer"},
            "strong": {"impl": "fake", "text": "strong answer"},
            "backup": {"impl": "fake", "text": "backup answer"},
        },
        "models": {
            "small": {
                "targets": [
                    {"provider": "cheap", "model": "c-1"},
                    {"provider": "backup", "model": "b-1"},
                ]
            },
            "large": {
                "targets": [
                    {"provider": "strong", "model": "s-1"},
                    {"provider": "backup", "model": "b-1"},
                ]
            },
        },
        "router": {"impl": "rules", "cheap": "small", "strong": "large", "max_cheap_chars": 40},
        "resilience": {"max_retries": 1, "backoff_base_s": 0},
        "cache": {"exact": True, "semantic": {"threshold": 0.9}},
        "limits": {
            "keys": [
                {"tenant": "team-a", "key": "demo-a"},
                {"tenant": "team-b", "key": "demo-b", "requests_per_min": 1},
                {"tenant": "team-c", "key": "demo-c", "budget_usd": 0.00002},
            ]
        },
        "pricing": {
            "as_of": "2026-12-21",
            "models": {
                "c-1": {"input_per_mtok": 1, "output_per_mtok": 1},
                "s-1": {"input_per_mtok": 10, "output_per_mtok": 10},
                "b-1": {"input_per_mtok": 2, "output_per_mtok": 2},
            },
        },
        "usage": {"impl": "memory"},
    }
    base.update(changes)
    return GatewayConfig.model_validate(base)


def client(cfg=None) -> TestClient:
    return TestClient(create_app(Gateway(cfg or config())))


def chat_body(text, model="auto", **extra):
    return {"model": model, "messages": [{"role": "user", "content": text}], **extra}


def post(c, text, headers=A, model="auto", **extra):
    return c.post(
        "/v1/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": text}], **extra},
        headers=headers,
    )


def records(c):
    return c.app.state.gateway.usage_sink.records


def test_chat_completion_openai_shape_and_headers():
    c = client()
    r = post(c, "hi")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "small"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "cheap answer"}
    assert (
        body["usage"]["total_tokens"]
        == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    assert (
        r.headers["x-gatewaykit-provider"] == "cheap" and r.headers["x-gatewaykit-cache"] == "miss"
    )
    rec = records(c)[0]
    assert (rec.tenant, rec.upstream_model, rec.status) == (
        "team-a",
        "c-1",
        200,
    ) and rec.cost_usd > 0


def test_router_sends_long_prompts_to_strong_and_explicit_model_bypasses_router():
    c = client()
    assert post(c, "x" * 60).json()["model"] == "large"
    assert (
        post(c, "short", model="large").json()["choices"][0]["message"]["content"]
        == "strong answer"
    )


def test_models_and_healthz():
    c = client()
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["auto", "small", "large"]
    health = c.get("/healthz").json()
    assert health["status"] == "ok" and health["breakers"]["cheap"] == "closed"


@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [({}, 401, "invalid_api_key"), ({"Authorization": "Bearer wrong"}, 401, "invalid_api_key")],
)
def test_auth_errors(headers, status, code):
    r = post(client(), "hi", headers=headers)
    assert r.status_code == status and r.json()["error"]["code"] == code


def test_unknown_model_and_bad_body():
    c = client()
    r = post(c, "hi", model="gpt-9")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = c.post("/v1/chat/completions", json={"model": "auto"}, headers=A)
    assert r.status_code == 400 and "messages" in r.json()["error"]["message"]


def test_rate_limit_returns_429_with_retry_after():
    c = client()
    assert post(c, "one", headers=B).status_code == 200
    r = post(c, "two", headers=B)
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert r.json()["error"]["type"] == "rate_limit_exceeded"


def test_budget_exhaustion_returns_402():
    c = client()
    headers = {"Authorization": "Bearer demo-c"}
    statuses = [post(c, f"question number {i}", headers=headers).status_code for i in range(20)]
    assert 200 in statuses and statuses[-1] == 402
    assert statuses.index(402) == len(statuses) - statuses[::-1].count(402), (
        "402 sticks once reached"
    )
    assert records(c)[-1].error == "budget_exceeded"


def test_fallback_when_primary_is_down():
    cfg = config()
    cfg.providers["cheap"].__pydantic_extra__["always_fail"] = True
    c = client(cfg)
    r = post(c, "hi")
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "backup answer"
    assert r.headers["x-gatewaykit-fallback"] == "true"
    assert records(c)[0].attempts == 3, "two tries on cheap, one on backup"


def test_all_providers_down_returns_503():
    cfg = config()
    for name in ("cheap", "backup"):
        cfg.providers[name].__pydantic_extra__["always_fail"] = True
    r = post(client(cfg), "hi")
    assert r.status_code == 503 and r.json()["error"]["type"] == "service_unavailable"


def test_cache_hits_are_free_and_tenant_isolated():
    c = client()
    post(c, "What is the capital of France?")
    r = post(c, "What is the capital of France?")
    assert (
        r.headers["x-gatewaykit-cache"] == "exact"
        and float(r.headers["x-gatewaykit-cost-usd"]) == 0
    )
    r = post(c, "what is the capital of france")
    assert r.headers["x-gatewaykit-cache"] == "semantic"
    r = post(c, "What is the capital of France?", headers=B)
    assert r.headers["x-gatewaykit-cache"] == "miss", "team-b must not see team-a's answer"


def test_toy_config_serves_offline():
    cfg = load_config("configs/toy.yaml")
    cfg.usage = StageSpec(impl="memory")
    c = TestClient(create_app(Gateway(cfg)))
    r = post(
        c, "Why is the sky blue? Explain.", headers={"Authorization": "Bearer demo-key-team-a"}
    )
    assert r.status_code == 200 and r.json()["model"] == "large"


def test_unexpected_error_is_logged_as_500():
    gateway = Gateway(config())

    async def broken(request, targets):
        raise RuntimeError("bug")

    gateway.caller.call = broken
    c = TestClient(create_app(gateway), raise_server_exceptions=False)
    assert post(c, "hi").status_code == 500
    assert (records(c)[0].status, records(c)[0].error) == (500, "internal_error")


def test_non_bearer_authorization_is_rejected():
    r = post(client(), "hi", headers={"Authorization": "Basic demo-a"})
    assert r.status_code == 401


def stream_events(r) -> list:
    events = []
    for line in r.text.splitlines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def streamed_text(events) -> str:
    return "".join(
        e["choices"][0]["delta"].get("content") or ""
        for e in events
        if isinstance(e, dict) and e.get("choices")
    )


def test_stream_sends_openai_chunks_and_logs_usage():
    c = client()
    r = post(c, "hi", stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = stream_events(r)
    assert events[-1] == "[DONE]"
    assert all(e["object"] == "chat.completion.chunk" for e in events[:-1])
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert streamed_text(events) == "cheap answer"
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    rec = records(c)[0]
    assert (rec.status, rec.provider, rec.completion_tokens) == (200, "cheap", 3)
    assert rec.cost_usd > 0


def test_stream_include_usage_adds_a_usage_chunk():
    events = stream_events(
        post(client(), "hi", stream=True, stream_options={"include_usage": True})
    )
    usage_chunk = events[-2]
    assert usage_chunk["choices"] == [] and usage_chunk["usage"]["completion_tokens"] == 3


def test_stream_falls_back_before_the_first_chunk():
    cfg = config()
    cfg.providers["cheap"].__pydantic_extra__["always_fail"] = True
    c = client(cfg)
    r = post(c, "hi", stream=True)
    assert r.headers["x-gatewaykit-fallback"] == "true"
    assert streamed_text(stream_events(r)) == "backup answer"


def test_stream_failing_after_the_first_chunk_does_not_fall_back():
    cfg = config()
    cfg.providers["cheap"].__pydantic_extra__["fail_after_chunks"] = 1
    c = client(cfg)
    r = post(c, "hi", stream=True)
    events = stream_events(r)
    assert streamed_text(events) == "cheap ", "only the chunk sent before the failure"
    assert events[-1]["error"]["code"] == "stream_interrupted"
    assert "[DONE]" not in events
    rec = records(c)[0]
    assert (rec.status, rec.error, rec.fallback_used) == (502, "stream_interrupted", False)


def test_stream_answers_are_cached():
    c = client()
    first = streamed_text(stream_events(post(c, "What is the capital of France?", stream=True)))
    r = post(c, "What is the capital of France?", stream=True)
    assert r.headers["x-gatewaykit-cache"] == "exact"
    assert streamed_text(stream_events(r)) == first
    assert post(c, "What is the capital of France?").headers["x-gatewaykit-cache"] == "exact"


def test_stream_errors_before_the_first_byte_are_json():
    c = client()
    post(c, "one", headers=B)
    r = post(c, "two", headers=B, stream=True)
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit_exceeded"


def test_usage_endpoint_reports_only_the_callers_tenant():
    c = client()
    post(c, "hi")
    post(c, "hi")
    post(c, "other team", headers=B)
    r = c.get("/v1/usage", headers=A)
    assert r.status_code == 200
    body = r.json()
    assert (body["tenant"], body["requests"], body["cache_hits"]) == ("team-a", 2, 1)
    assert body["cost_usd"] > 0 and body["by_model"]["small"]["requests"] == 2
    assert body["budget_usd"] is None
    assert c.get("/v1/usage").status_code == 401


def test_usage_endpoint_shows_budget_and_needs_a_readable_sink():
    c = client()
    headers = {"Authorization": "Bearer demo-c"}
    post(c, "hi", headers=headers)
    body = c.get("/v1/usage", headers=headers).json()
    assert body["budget_usd"] == 0.00002 and body["spent_usd"] == body["cost_usd"] > 0
    r = client(config(usage={"impl": "none"})).get("/v1/usage", headers=A)
    assert r.status_code == 501 and r.json()["error"]["code"] == "usage_unavailable"


def test_budget_spend_survives_a_restart_with_a_persistent_sink(tmp_path):
    cfg = config(usage={"impl": "sqlite", "path": str(tmp_path / "usage.sqlite")})
    headers = {"Authorization": "Bearer demo-c"}
    first = client(cfg)
    statuses = [post(first, f"question number {i}", headers=headers).status_code for i in range(20)]
    assert statuses[-1] == 402
    restarted = client(cfg)
    assert post(restarted, "a brand new question", headers=headers).status_code == 402
    spent = restarted.get("/v1/usage", headers=headers).json()["spent_usd"]
    assert spent >= 0.00002


def test_each_request_is_logged_as_one_json_line(caplog):
    c = client()
    with caplog.at_level("INFO", logger="gatewaykit.access"):
        post(c, "hi")
        post(c, "hi", model="gpt-9")
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "gatewaykit.access"]
    assert [(x["status"], x["tenant"]) for x in lines] == [(200, "team-a"), (404, "team-a")]
    assert lines[0]["provider"] == "cheap" and lines[1]["error"] == "model_not_found"
    assert {"request_id", "latency_ms", "cost_usd", "cache", "fallback_used"} <= set(lines[0])


def test_a_client_disconnect_closes_the_upstream_stream():
    closed = []

    class Endless:
        async def complete(self, request, model):
            raise NotImplementedError

        async def stream(self, request, model):
            try:
                while True:
                    yield StreamDelta("tick ")
            finally:
                closed.append(model)

    gateway = Gateway(config())
    gateway.providers["cheap"] = gateway.caller.providers["cheap"] = Endless()

    async def go():
        stream = await gateway.stream(ChatCompletionRequest(**chat_body("hi")), "demo-a")
        await anext(stream.events)
        await anext(stream.events)
        await stream.events.aclose()
        return list(closed)

    assert asyncio.run(go()) == ["c-1"], "closed right away, not when the event loop shuts down"
    rec = gateway.usage_sink.records[0]
    assert (rec.status, rec.error) == (499, "client_disconnected")


def test_shutdown_closes_http_provider_clients():
    gateway = Gateway(config())
    closed = []

    async def aclose():
        closed.append(True)

    gateway.providers["cheap"].aclose = aclose
    with TestClient(create_app(gateway)):
        pass
    assert closed == [True]
