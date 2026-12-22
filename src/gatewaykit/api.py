"""FastAPI app exposing the gateway with the OpenAI wire format."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from gatewaykit import __version__
from gatewaykit.core.schemas import ChatCompletionRequest, GatewayError
from gatewaykit.gateway import Gateway
from gatewaykit.metrics import CONTENT_TYPE


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    return value.strip() or None


def create_app(gateway: Gateway) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await gateway.aclose()

    app = FastAPI(title="gatewaykit", version=__version__, lifespan=lifespan)
    app.state.gateway = gateway

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ())[1:])
        err = GatewayError(
            400,
            f"Invalid request: {where}: {first.get('msg', 'bad body')}",
            type="invalid_request_error",
        )
        return JSONResponse(err.body(), status_code=400)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> JSONResponse | StreamingResponse:
        if body.stream:
            stream = await gateway.stream(body, _bearer(request))
            return StreamingResponse(
                stream.events, media_type="text/event-stream", headers=stream.headers()
            )
        result = await gateway.handle(body, _bearer(request))
        return JSONResponse(result.response.model_dump(), headers=result.headers())

    @app.get("/v1/models")
    async def models() -> dict:
        data = [
            {"id": name, "object": "model", "created": 0, "owned_by": "gatewaykit"}
            for name in gateway.model_names()
        ]
        return {"object": "list", "data": data}

    @app.get("/v1/usage")
    async def usage(request: Request) -> dict:
        return gateway.usage(_bearer(request))

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        text = gateway.metrics.render(gateway.breaker_states())
        return PlainTextResponse(text, media_type=CONTENT_TYPE)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok", "config": gateway.config.name, "breakers": gateway.breaker_states()}

    return app
