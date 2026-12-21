"""Routers pick one configured model for a request sent to the router alias (default `auto`)."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.core.registry import ROUTERS
from gatewaykit.core.schemas import ChatCompletionRequest


class StaticParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str


class StaticRouter:
    def __init__(self, params: StaticParams):
        self.model = params.model
        self.models = {params.model}

    def route(self, request: ChatCompletionRequest) -> str:
        return self.model


class RulesParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cheap: str = Field(description="Model for requests no rule flags.")
    strong: str = Field(description="Model for long or flagged requests.")
    max_cheap_chars: int = Field(400, ge=1, description="Prompts longer than this go to `strong`.")
    strong_keywords: list[str] = Field(
        default_factory=list, description="Whole words (case-insensitive) that force `strong`."
    )


class RulesRouter:
    def __init__(self, params: RulesParams):
        self.params = params
        self.models = {params.cheap, params.strong}
        words = [re.escape(w.lower()) for w in params.strong_keywords]
        self._keywords = re.compile(rf"\b({'|'.join(words)})\b") if words else None

    def route(self, request: ChatCompletionRequest) -> str:
        text = request.prompt_text()
        if len(text) > self.params.max_cheap_chars:
            return self.params.strong
        if self._keywords and self._keywords.search(text.lower()):
            return self.params.strong
        return self.params.cheap


@ROUTERS.register("static", StaticParams)
def static(params: StaticParams, **_) -> StaticRouter:
    """Always the same model."""
    return StaticRouter(params)


@ROUTERS.register("rules", RulesParams)
def rules(params: RulesParams, **_) -> RulesRouter:
    """Prompt length and keyword heuristics: cheap model unless a rule says strong."""
    return RulesRouter(params)
