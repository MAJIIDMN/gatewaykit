import json

import pytest
from typer.testing import CliRunner

from gatewaykit.classifier import LogisticModel, evaluate, split_by_group, train
from gatewaykit.cli import app
from gatewaykit.core.registry import ROUTERS
from tests.conftest import chat

EASY = ["What is {} + 3?", "Capital of {}?", "Name the capital of {}.", "what is {} plus 4"]
HARD = [
    "Explain step by step why {} matters, then compare the trade-offs in production.",
    "Please analyze the failure modes of {} and recommend a design for a production service.",
]
WORDS = ["Peru", "Chile", "Ghana", "Oslo", "17", "250", "caching", "quorums", "indexes", "GC"]


def lines() -> list[dict]:
    out = []
    for i, word in enumerate(WORDS):
        for j, template in enumerate(EASY):
            out.append(item(f"e{i}", template.format(word), "easy", j))
        for j, template in enumerate(HARD):
            out.append(item(f"h{i}", template.format(word), "hard", j))
    return out


def item(group, text, difficulty, variant):
    return {
        "id": f"{group}-{variant}",
        "group": group,
        "difficulty": difficulty,
        "messages": [{"role": "user", "content": text}],
    }


def test_split_keeps_paraphrase_groups_on_one_side():
    data = lines()
    train_part, test_part = split_by_group(data, test_share=0.3, seed=0)
    assert len(train_part) + len(test_part) == len(data) and test_part
    assert not {x["group"] for x in train_part} & {x["group"] for x in test_part}
    assert split_by_group(data, 0.3, 0) == (train_part, test_part), "deterministic"


def test_trained_model_separates_hard_from_easy_prompts():
    model = train(lines(), label_field="difficulty", positive="hard")
    assert model.probability("Explain step by step why sharding matters in production.") > 0.5
    assert model.probability("Capital of Kenya?") < 0.5


def test_model_round_trips_through_json(tmp_path):
    model = train(lines(), label_field="difficulty", positive="hard")
    path = tmp_path / "m.json"
    model.save(path)
    loaded = LogisticModel.load(path)
    text = "Compare B-trees and LSM trees"
    assert loaded.probability(text) == pytest.approx(model.probability(text))


def test_evaluate_reports_accuracy_and_strong_share():
    model = train(lines(), label_field="difficulty", positive="hard")
    metrics = evaluate(model, lines())
    assert metrics["n"] == len(lines()) and metrics["accuracy"] == 1.0
    assert metrics["strong_share"] == pytest.approx(1 / 3)


def test_classifier_router_from_a_saved_model(tmp_path):
    path = tmp_path / "m.json"
    train(lines(), label_field="difficulty", positive="hard").save(path)
    router = ROUTERS.create(
        {"impl": "classifier", "path": str(path), "cheap": "small", "strong": "large"}
    )
    assert router.models == {"small", "large"}
    assert router.route(chat("Capital of Kenya?")) == "small"
    assert router.route(chat("Explain step by step why sharding matters, with trade-offs.")) == (
        "large"
    )


def test_classifier_router_missing_model_names_the_train_command(tmp_path):
    with pytest.raises(ValueError, match="gatewaykit router train"):
        ROUTERS.create(
            {"impl": "classifier", "path": str(tmp_path / "nope.json"), "cheap": "a", "strong": "b"}
        )


def test_router_train_and_eval_cli_report_the_held_out_split(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps(x) + "\n" for x in lines()))
    out = tmp_path / "router.json"
    runner = CliRunner()
    result = runner.invoke(app, ["router", "train", str(data), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists() and "test accuracy" in result.output
    result = runner.invoke(app, ["router", "eval", str(data), "--model", str(out)])
    assert result.exit_code == 0, result.output
    _, test_part = split_by_group(lines(), 0.3, 0)
    assert f"| test | {len(test_part)} |" in result.output
