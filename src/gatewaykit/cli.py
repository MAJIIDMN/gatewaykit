"""`gatewaykit` command line."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from gatewaykit.core.registry import REGISTRIES

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Gateway config YAML.")]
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
