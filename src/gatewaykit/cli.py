"""`gatewaykit` command line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from gatewaykit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
router_app = typer.Typer(no_args_is_help=True, help="Train and evaluate the classifier router.")
app.add_typer(router_app, name="router")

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
    log_level: Annotated[str, typer.Option(help="Level of the JSON access log.")] = "info",
) -> None:
    """Serve CONFIG as an OpenAI-compatible API (POST /v1/chat/completions)."""
    import logging

    import uvicorn

    from gatewaykit.api import create_app
    from gatewaykit.config import load_config, parse_overrides
    from gatewaykit.gateway import Gateway

    access = logging.getLogger("gatewaykit.access")
    access.setLevel(log_level.upper())
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    access.addHandler(handler)
    gateway = Gateway(load_config(config, parse_overrides(override)))
    uvicorn.run(create_app(gateway), host=host, port=port, log_level=log_level)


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


@app.command()
def loadtest(
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Start `gatewaykit serve` with it.")
    ] = None,
    url: Annotated[str | None, typer.Option(help="Base URL of a running gateway.")] = None,
    port: Annotated[int, typer.Option(help="Port for the started gateway.")] = 18433,
    n: Annotated[int, typer.Option("-n", help="Requests to send.")] = 500,
    concurrency: Annotated[int, typer.Option(help="Requests in flight.")] = 10,
    stream: Annotated[bool, typer.Option(help="Send stream=true requests.")] = False,
    model: Annotated[str, typer.Option(help="Requested model.")] = "auto",
    api_key: Annotated[str | None, typer.Option(help="Bearer key for the requests.")] = None,
    out: Annotated[Path | None, typer.Option(help="Also write the result JSON here.")] = None,
) -> None:
    """HTTP latency of a gateway: unique prompts, so every request takes the full path."""
    from gatewaykit.loadtest import measure

    if (config is None) == (url is None):
        raise typer.BadParameter("pass exactly one of --config, --url")
    result = measure(
        config=config,
        url=url,
        port=port,
        n=n,
        concurrency=concurrency,
        stream=stream,
        model=model,
        api_key=api_key,
    )
    text = json.dumps(result, indent=2)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    typer.echo(text)


DataArg = Annotated[Path, typer.Argument(help="Labelled JSONL with `messages` and a label field.")]


@router_app.command("train")
def router_train(
    data: DataArg,
    out: Annotated[Path, typer.Option(help="Model file to write.")] = Path(
        "runs/router/classifier.json"
    ),
    label_field: Annotated[str, typer.Option(help="Field holding the label.")] = "difficulty",
    positive: Annotated[str, typer.Option(help="Label value that should go to `strong`.")] = "hard",
    test_share: Annotated[float, typer.Option(help="Share of groups held out for testing.")] = 0.3,
    seed: Annotated[int, typer.Option(help="Seed of the group split.")] = 0,
    epochs: Annotated[int, typer.Option(help="Full-batch gradient steps.")] = 300,
    learning_rate: Annotated[float, typer.Option(help="Gradient step size.")] = 0.5,
    l2: Annotated[float, typer.Option(help="L2 penalty on the weights.")] = 1e-3,
    dim: Annotated[int, typer.Option(help="Hashed feature dimensions.")] = 1024,
) -> None:
    """Train on the train split of DATA and report accuracy on the held-out groups."""
    from gatewaykit import report
    from gatewaykit.classifier import evaluate, split_by_group, train
    from gatewaykit.replay import load_traffic

    train_part, test_part = split_by_group(load_traffic(data), test_share, seed)
    if not test_part:
        raise typer.BadParameter("the split left no test lines; raise --test-share")
    meta = {"data": str(data), "test_share": test_share, "seed": seed}
    meta |= {"epochs": epochs, "learning_rate": learning_rate, "l2": l2}
    model = train(
        train_part,
        label_field=label_field,
        positive=positive,
        dim=dim,
        epochs=epochs,
        learning_rate=learning_rate,
        l2=l2,
        meta=meta,
    )
    model.save(out)
    metrics = evaluate(model, test_part)
    typer.echo(report.router_table([("test", metrics)]), nl=False)
    typer.echo(f"test accuracy {metrics['accuracy']:.3f} on {metrics['n']} held-out requests")
    typer.echo(f"wrote {out} (trained on {len(train_part)} requests)")


@router_app.command("eval")
def router_eval(
    data: DataArg,
    model: Annotated[Path, typer.Option(help="Model file from `router train`.")] = Path(
        "runs/router/classifier.json"
    ),
    threshold: Annotated[float, typer.Option(help="P(strong) at or above which -> strong.")] = 0.5,
) -> None:
    """Score MODEL on the held-out groups of DATA (the same split `router train` used)."""
    from gatewaykit import report
    from gatewaykit.classifier import LogisticModel, evaluate, split_by_group
    from gatewaykit.replay import load_traffic

    loaded = LogisticModel.load(model)
    meta = loaded.meta
    _, test_part = split_by_group(load_traffic(data), meta["test_share"], meta["seed"])
    typer.echo(report.router_table([("test", evaluate(loaded, test_part, threshold))]), nl=False)
