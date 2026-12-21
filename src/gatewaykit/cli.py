"""`gatewaykit` command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from gatewaykit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Gateway config YAML.")]
TrafficArg = Annotated[Path, typer.Argument(help="Labelled traffic JSONL.")]
OutDirOpt = Annotated[Path, typer.Option("--out-dir", help="Where report.md and JSON go.")]
OverrideOpt = Annotated[
    list[str] | None, typer.Option("--override", "-o", help="key.path=value, repeatable.")
]


@app.callback()
def main() -> None:
    """Serve, replay and chaos-test an LLM gateway."""


@app.command()
def stages() -> None:
    """List every registered implementation per stage."""
    for kind, registry in REGISTRIES.items():
        typer.echo(f"{kind}:")
        for name in registry.names():
            typer.echo(f"  {name:<16} {registry.describe(name)}")


@app.command()
def serve(
    config: ConfigOpt,
    override: OverrideOpt = None,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:
    """Serve CONFIG as an OpenAI-compatible API (POST /v1/chat/completions)."""
    import uvicorn

    from gatewaykit.api import create_app
    from gatewaykit.config import load_config, parse_overrides
    from gatewaykit.gateway import Gateway

    gateway = Gateway(load_config(config, parse_overrides(override)))
    uvicorn.run(create_app(gateway), host=host, port=port)


def _write_report(out_dir: Path, text: str, data: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(text)
    (out_dir / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    typer.echo(text, nl=False)
    typer.echo(f"wrote {out_dir / 'report.md'}")


@app.command()
def replay(
    traffic: TrafficArg,
    config: Annotated[
        list[Path], typer.Option("--config", "-c", help="Repeatable; the first is the baseline.")
    ],
    thresholds: Annotated[
        str, typer.Option(help="Semantic-cache thresholds to sweep on the last config; '' skips.")
    ] = "0.75,0.85,0.95",
    strong_model: Annotated[
        str, typer.Option(help="Model counted as 'strong' in the routing share.")
    ] = "large",
    out_dir: OutDirOpt = Path("runs/replay"),
) -> None:
    """Replay TRAFFIC through each config: cost, quality proxy, cache and fallback numbers."""
    from gatewaykit import report
    from gatewaykit.config import SemanticCacheConfig, load_config
    from gatewaykit.replay import load_traffic, summarize, write_rows
    from gatewaykit.replay import replay as run_replay

    lines = load_traffic(traffic)
    results, data = [], {"traffic": str(traffic), "requests": len(lines), "configs": {}}
    for path in config:
        cfg = load_config(path)
        rows, _ = run_replay(cfg, lines)
        summary = summarize(rows, {strong_model})
        results.append((cfg.name, summary))
        data["configs"][cfg.name] = summary
        write_rows(rows, out_dir / f"rows-{cfg.name}.jsonl")
    text = f"## Replay: {traffic} ({len(lines)} requests)\n\n" + report.replay_table(results)

    sweep = [float(t) for t in thresholds.split(",") if t.strip()]
    if sweep:
        last = load_config(config[-1])
        semantic = last.cache.semantic or SemanticCacheConfig()
        swept = []
        for t in sweep:
            cfg = last.model_copy(deep=True)
            cfg.cache.semantic = semantic.model_copy(update={"threshold": t})
            swept.append((t, summarize(run_replay(cfg, lines)[0], {strong_model})))
        data["threshold_sweep"] = {f"{t:.2f}": s for t, s in swept}
        text += f"\n## Semantic cache thresholds ({last.name})\n\n" + report.threshold_table(swept)
    _write_report(out_dir, text, data)


@app.command()
def chaos(
    traffic: TrafficArg,
    config: ConfigOpt,
    down: Annotated[list[str], typer.Option("--down", help="Provider forced to fail; repeatable.")],
    out_dir: OutDirOpt = Path("runs/chaos"),
) -> None:
    """Replay TRAFFIC normally and with the --down providers failing every call."""
    from gatewaykit import report
    from gatewaykit.config import load_config
    from gatewaykit.replay import load_traffic, summarize
    from gatewaykit.replay import replay as run_replay

    cfg = load_config(config)
    lines = load_traffic(traffic)
    results, data = [], {"traffic": str(traffic), "config": cfg.name, "scenarios": {}}
    for name, broken in (("normal", []), (f"down: {', '.join(down)}", down)):
        rows, gateway = run_replay(cfg, lines, down=broken)
        transitions = sum(len(b.transitions) for b in gateway.caller.breakers.values())
        summary = summarize(rows)
        results.append((name, summary, transitions))
        data["scenarios"][name] = {**summary, "breaker_transitions": transitions}
    text = f"## Chaos: {cfg.name} on {traffic}\n\n" + report.chaos_table(results)
    _write_report(out_dir, text, data)
