from gatewaykit.core.registry import ROUTERS
from tests.conftest import chat


def test_static_router():
    router = ROUTERS.create({"impl": "static", "model": "large"})
    assert router.route(chat("anything")) == "large" and router.models == {"large"}


def test_rules_router_length_and_keywords():
    router = ROUTERS.create(
        {
            "impl": "rules",
            "cheap": "small",
            "strong": "large",
            "max_cheap_chars": 50,
            "strong_keywords": ["prove", "step by step"],
        }
    )
    assert router.route(chat("What is 2+2?")) == "small"
    assert router.route(chat("x" * 51)) == "large"
    assert router.route(chat("Prove that sqrt(2) is irrational")) == "large"
    assert router.route(chat("Explain it STEP BY STEP")) == "large"
    assert router.route(chat("improve my essay")) == "small", "whole words only"
    assert router.models == {"small", "large"}
