"""OpenAI chat-completions wire models plus the gateway's internal records."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        if isinstance(self.content, list):
            return " ".join(str(part.get("text", "")) for part in self.content)
        return ""


class ChatCompletionRequest(BaseModel):
    """Unknown OpenAI fields are kept and forwarded to OpenAI-compatible upstreams."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = Field(None, ge=1)
    stream: bool = False
    user: str | None = None
    metadata: dict[str, Any] | None = None

    def prompt_text(self) -> str:
        return "\n".join(m.text() for m in self.messages)

    def last_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.role == "user":
                return message.text()
        return self.messages[-1].text()


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage

    @property
    def text(self) -> str:
        return self.choices[0].message.text() if self.choices else ""


@dataclass
class ProviderResult:
    """What a provider returns for one upstream call."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


@dataclass
class StreamDelta:
    """One streamed piece of an answer. The last delta may carry the finish reason and usage."""

    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ProviderError(Exception):
    """Upstream failure. `retryable` decides whether resilience retries or falls back."""

    def __init__(self, message: str, *, status: int = 502, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class GatewayError(Exception):
    """Error returned to the client in the OpenAI error format."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        type: str,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.headers = headers or {}

    def body(self) -> dict[str, Any]:
        return {
            "error": {"message": self.message, "type": self.type, "param": None, "code": self.code}
        }


@dataclass
class UsageRecord:
    """One line of the usage log."""

    request_id: str
    ts: float
    tenant: str
    requested_model: str
    model: str | None
    provider: str | None
    upstream_model: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    cache: Literal["miss", "exact", "semantic", "off"]
    fallback_used: bool
    attempts: int
    status: int
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """About 4 characters per token, the usual rule of thumb for English with BPE tokenizers."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN)) if text else 0
