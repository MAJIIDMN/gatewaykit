from typer.testing import CliRunner

from gatewaykit.cli import app

runner = CliRunner()


def test_stages_lists_every_stage_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ("provider:", "router:", "embedder:", "store:", "usage_sink:"):
        assert kind in result.output


def test_router_train_takes_training_options_and_records_them(tmp_path):
    import json

    out = tmp_path / "model.json"
    args = ["router", "train", "evals/traffic/toy.jsonl", "--out", str(out)]
    args += ["--epochs", "50", "--learning-rate", "1.0", "--l2", "0.01", "--dim", "256"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    body = json.loads(out.read_text())
    assert len(body["weights"]) == 257
    assert body["meta"]["epochs"] == 50
    assert body["meta"]["learning_rate"] == 1.0
    assert body["meta"]["l2"] == 0.01
