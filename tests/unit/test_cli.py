from typer.testing import CliRunner

from gatewaykit.cli import app

runner = CliRunner()


def test_stages_lists_every_stage_kind():
    result = runner.invoke(app, ["stages"])
    assert result.exit_code == 0, result.output
    for kind in ("provider:", "router:", "embedder:", "store:", "usage_sink:"):
        assert kind in result.output
