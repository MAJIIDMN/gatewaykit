from gatewaykit.core.registry import REDACTORS
from tests.unit.test_api import client, config, post, records


def test_regex_redactor_masks_common_pii():
    r = REDACTORS.create({"impl": "regex"})
    text = (
        "Mail jane.doe+x@example.co.uk or call +1 (415) 555-0134, card 4111 1111 1111 1111, "
        "server 10.0.0.12. Order 12345 ships 2026-12-21."
    )
    assert r.redact(text) == (
        "Mail [EMAIL] or call [PHONE], card [CARD], server [IP]. Order 12345 ships 2026-12-21."
    )


def test_regex_redactor_takes_extra_patterns_and_can_drop_builtins():
    r = REDACTORS.create(
        {"impl": "regex", "builtins": ["email"], "patterns": {"EMPLOYEE": r"\bEMP-\d{4}\b"}}
    )
    assert r.redact("EMP-0042 at a@b.io, 10.0.0.1") == "[EMPLOYEE] at [EMAIL], 10.0.0.1"


def test_gateway_redacts_before_the_upstream_and_the_cache():
    cfg = config(redactor={"impl": "regex"})
    cfg.providers["cheap"].__pydantic_extra__["mode"] = "echo"
    c = client(cfg)
    r = post(c, "my mail is a@b.io")
    assert r.json()["choices"][0]["message"]["content"] == "my mail is [EMAIL]"
    assert records(c)[0].extra["redacted"] is True
    assert post(c, "my mail is c@d.io").headers["x-gatewaykit-cache"] == "exact"
