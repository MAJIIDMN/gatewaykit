import importlib.util
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gatewaykit.cli import app
from gatewaykit.config import load_config
from gatewaykit.replay import prepare, replay, summarize

ROOT = Path(__file__).resolve().parents[2]
TOY = ROOT / "configs" / "toy.yaml"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "make_traffic", ROOT / "scripts" / "make_traffic.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def line(i, text, expected, difficulty="easy", key="demo-key-team-a", t=None):
    return {
        "id": f"r{i}",
        "t": float(i) if t is None else t,
        "api_key": key,
        "expected": expected,
        "difficulty": difficulty,
        "messages": [{"role": "user", "content": text}],
    }


HARD = (
    "Explain step by step why B-trees suit disk-based databases, then compare them with LSM trees."
)


def test_generator_is_deterministic_and_consistent():
    gen = load_generator()
    a, b = gen.generate(120, seed=3), gen.generate(120, seed=3)
    assert a == b and a != gen.generate(120, seed=4)
    answers = {}
    for row in a:
        assert answers.setdefault(row["group"], row["expected"]) == row["expected"]
    assert {row["difficulty"] for row in a} == {"easy", "hard"}
    assert all(x["t"] < y["t"] for x, y in zip(a, a[1:], strict=False))


def test_committed_traffic_matches_the_generator():
    committed = (ROOT / "evals" / "traffic" / "toy.jsonl").read_text().splitlines()
    assert [json.loads(x) for x in committed] == load_generator().generate(400, seed=7)


def test_replay_routes_caches_and_labels():
    traffic = [
        line(0, "What is the capital of France?", "Paris"),
        line(1, HARD, "essay-1", "hard"),
        line(2, "What is the capital of France?", "Paris"),
        line(3, "What is the capital of France?", "Paris", key="demo-key-team-b"),
    ]
    rows, _ = replay(load_config(TOY), traffic)
    assert [r.model for r in rows] == ["small", "large", "small", "small"]
    assert [r.cache for r in rows] == ["miss", "miss", "exact", "miss"]
    assert rows[2].cost_usd == 0 and rows[0].cost_usd > 0
    summary = summarize(rows, {"large"})
    assert summary["answered"] == 4 and summary["cache_hits"] == 1
    assert summary["strong_share"] == pytest.approx(1 / 3)


def test_loose_threshold_produces_counted_false_hits():
    cfg = load_config(TOY)
    cfg.cache.semantic.threshold = 0.5
    traffic = [
        line(0, "What is the capital of France?", "Paris"),
        line(1, "What is the capital of Spain?", "Madrid"),
    ]
    rows, _ = replay(cfg, traffic)
    assert rows[1].cache == "semantic" and rows[1].false_hit and not rows[1].correct


def test_a_hit_from_another_group_is_false_even_with_the_same_answer():
    cfg = load_config(TOY)
    cfg.cache.semantic.threshold = 0.5
    first = {**line(0, "Which option is right? Pick A, B, C or D: lions", "B"), "group": "q1"}
    second = {**line(1, "Which option is right? Pick A, B, C or D: tigers", "B"), "group": "q2"}
    same = {**line(2, "Which option is right? Pick A, B, C or D: lions!", "B"), "group": "q1"}
    rows, _ = replay(cfg, [first, second, same])
    assert rows[1].cache == "semantic" and rows[1].false_hit
    assert rows[2].cache == "semantic" and not rows[2].false_hit
    summary = summarize(rows)
    assert summary["semantic_false_hit_rate"] == pytest.approx(0.5)


def test_budget_stops_a_tenant_during_replay():
    traffic = [
        line(i, f"{HARD} Variant {i}.", f"e{i}", "hard", key="demo-key-team-c") for i in range(30)
    ]
    cfg = load_config(TOY)
    cfg.cache.exact, cfg.cache.semantic = False, None
    rows, _ = replay(cfg, traffic)
    statuses = [r.status for r in rows]
    assert statuses[0] == 200 and statuses[-1] == 402


def test_prepare_validates_down_providers():
    cfg = load_config(TOY)
    with pytest.raises(ValueError, match="unknown provider"):
        prepare(cfg, ["nope"])
    assert prepare(cfg, ["cheap"]).providers["cheap"].params["always_fail"] is True
    assert "always_fail" not in cfg.providers["cheap"].params, "original config untouched"


def test_chaos_and_replay_cli(tmp_path):
    traffic = tmp_path / "t.jsonl"
    rows = [line(i, f"What is {i} + {i}?", str(2 * i)) for i in range(20)] + [
        line(20, HARD, "x", "hard")
    ]
    traffic.write_text("".join(json.dumps(r) + "\n" for r in rows))
    runner = CliRunner()
    out = tmp_path / "chaos"
    result = runner.invoke(
        app, ["chaos", str(traffic), "-c", str(TOY), "--down", "cheap", "--out-dir", str(out)]
    )
    assert result.exit_code == 0, result.output
    scenarios = json.loads((out / "summary.json").read_text())["scenarios"]
    down = scenarios["down: cheap"]
    assert down["availability"] == 1.0 and down["fallbacks"] > 0 and down["breaker_transitions"] > 0

    out = tmp_path / "replay"
    strong = ROOT / "configs" / "strong_only.yaml"
    result = runner.invoke(
        app,
        [
            "replay",
            str(traffic),
            "-c",
            str(strong),
            "-c",
            str(TOY),
            "--thresholds",
            "0.9",
            "--out-dir",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads((out / "summary.json").read_text())
    assert data["configs"]["toy"]["cost_usd"] < data["configs"]["strong_only"]["cost_usd"]
    assert "0.90" in data["threshold_sweep"] and (out / "report.md").exists()
