"""Gateway configuration, loaded from YAML.

Relative paths inside a config (pricing file, usage log) resolve against the working directory, so
`make` targets and the CLI behave the same from the repo root.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gatewaykit.core.registry import StageSpec


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Target(_Strict):
    provider: str
    model: str = Field(description="Model name sent upstream.")


class ModelRoute(_Strict):
    targets: list[Target] = Field(
        min_length=1, description="Tried in order: primary, then fallbacks."
    )


class BreakerConfig(_Strict):
    failure_threshold: int = Field(
        5, ge=1, description="Consecutive failures that open the circuit."
    )
    recovery_s: float = Field(30.0, gt=0, description="Open time before one half-open probe.")


class ResilienceConfig(_Strict):
    max_retries: int = Field(2, ge=0, description="Retries per target after the first attempt.")
    backoff_base_s: float = Field(0.1, ge=0)
    backoff_max_s: float = Field(2.0, ge=0)
    timeout_s: float = Field(30.0, gt=0)
    breaker: BreakerConfig = BreakerConfig()


class SemanticCacheConfig(_Strict):
    threshold: float = Field(0.9, gt=0, le=1, description="Minimum cosine similarity for a hit.")
    embedder: StageSpec = StageSpec(impl="hashing")
    store: StageSpec = StageSpec(impl="memory")


class CacheConfig(_Strict):
    exact: bool = True
    exact_max_entries: int = Field(
        10_000, ge=1, description="Across tenants; the least recently used entry drops first."
    )
    semantic: SemanticCacheConfig | None = None


class KeyConfig(_Strict):
    tenant: str
    key: str | None = Field(None, description="Literal key; fine for demos, use key_env otherwise.")
    key_env: str | None = Field(None, description="Environment variable holding the key.")
    requests_per_min: float | None = Field(None, gt=0)
    tokens_per_min: float | None = Field(None, gt=0)
    budget_usd: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _one_source(self) -> KeyConfig:
        if (self.key is None) == (self.key_env is None):
            raise ValueError(f"key for tenant {self.tenant!r}: set exactly one of key, key_env")
        return self

    def resolve(self) -> str | None:
        return self.key if self.key is not None else os.environ.get(self.key_env or "")


class LimitsConfig(_Strict):
    require_key: bool = True
    keys: list[KeyConfig] = Field(default_factory=list)


class Price(_Strict):
    input_per_mtok: float = Field(ge=0, description="USD per million prompt tokens.")
    output_per_mtok: float = Field(ge=0, description="USD per million completion tokens.")


class PricingConfig(_Strict):
    as_of: str = Field(description="Date the prices were copied; prices drift.")
    currency: str = "USD"
    models: dict[str, Price] = Field(default_factory=dict, description="Keyed by upstream model.")


class GatewayConfig(_Strict):
    name: str
    description: str = ""
    plugins: list[str] = Field(
        default_factory=list,
        description="Modules imported first, so project-specific stages can register themselves.",
    )
    providers: dict[str, StageSpec] = Field(min_length=1)
    models: dict[str, ModelRoute] = Field(min_length=1)
    router_alias: str = Field("auto", description="Requested model name that triggers the router.")
    router: StageSpec | None = None
    redactor: StageSpec | None = Field(
        None, description="Masks personal data in prompts before cache, logs and upstreams."
    )
    resilience: ResilienceConfig = ResilienceConfig()
    cache: CacheConfig = CacheConfig()
    limits: LimitsConfig = LimitsConfig()
    pricing: PricingConfig | str | None = None
    usage: StageSpec = StageSpec(impl="none")

    @field_validator("plugins")
    @classmethod
    def _import_plugins(cls, modules: list[str]) -> list[str]:
        for module in modules:
            try:
                importlib.import_module(module)
            except ImportError as e:
                raise ValueError(f"Cannot import plugin {module!r}: {e}") from e
        return modules

    @model_validator(mode="after")
    def _check_refs(self) -> GatewayConfig:
        for name, route in self.models.items():
            for target in route.targets:
                if target.provider not in self.providers:
                    raise ValueError(f"model {name!r} uses unknown provider {target.provider!r}")
        if self.router_alias in self.models:
            raise ValueError(f"router_alias {self.router_alias!r} clashes with a model name")
        if isinstance(self.pricing, str):
            self.pricing = load_pricing(self.pricing)
        return self


def load_pricing(path: str | Path) -> PricingConfig:
    return PricingConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """`a.b=1` -> {"a": {"b": 1}}. Values are parsed as YAML scalars."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key.path=value")
        dotted, raw = item.split("=", 1)
        node = out
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = yaml.safe_load(raw)
    return out


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        swaps_impl = (
            isinstance(value, dict)
            and isinstance(current, dict)
            and value.get("impl", current.get("impl")) != current.get("impl")
        )
        if isinstance(value, dict) and isinstance(current, dict) and not swaps_impl:
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> GatewayConfig:
    """Load YAML; `extends: other.yaml` (relative to this file) is deep-merged underneath.

    A mapping that names a different `impl` than its parent replaces it instead of merging, so the
    parent's params do not leak into another implementation.
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    parent = data.pop("extends", None)
    if parent:
        base = yaml.safe_load((path.parent / parent).read_text()) or {}
        base.pop("extends", None)
        data = _deep_merge(base, data)
    return GatewayConfig.model_validate(_deep_merge(data, overrides or {}))
