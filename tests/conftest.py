from gatewaykit.core.schemas import ChatCompletionRequest


def chat(text: str, model: str = "auto", **metadata) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[{"role": "user", "content": text}],
        metadata=metadata or None,
    )
