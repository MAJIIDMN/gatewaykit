"""Name -> factory registries. Configs pick implementations by name; the gateway never branches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict

T = TypeVar("T")


class StageSpec(BaseModel):
    """`{impl: <name>, ...params}` from YAML. Params are validated by the implementation."""

    model_config = ConfigDict(extra="allow")
    impl: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _load_builtins() -> None:
    # Deferred import: implementation modules import this module to register themselves.
    import gatewaykit.builtins  # noqa: F401


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, tuple[Callable[..., T], type[BaseModel]]] = {}

    def register(self, name: str, params: type[BaseModel] | None = None):
        if name in self._entries:
            raise ValueError(f"{self.kind} '{name}' is already registered")

        def deco(factory: Callable[..., T]) -> Callable[..., T]:
            self._entries[name] = (factory, params or NoParams)
            return factory

        return deco

    def names(self) -> list[str]:
        _load_builtins()
        return sorted(self._entries)

    def describe(self, name: str) -> str:
        """First docstring line of the implementation, for `gatewaykit stages`."""
        doc = (self._lookup(name)[0].__doc__ or "").strip()
        return doc.splitlines()[0] if doc else ""

    def create(self, spec: StageSpec | dict[str, Any], **deps: Any) -> T:
        spec = spec if isinstance(spec, StageSpec) else StageSpec.model_validate(spec)
        factory, params_model = self._lookup(spec.impl)
        fields = params_model.model_fields
        known = set(fields) | {f.alias for f in fields.values() if f.alias}
        unknown = set(spec.params) - known
        if unknown:
            raise ValueError(f"{self.kind} '{spec.impl}' got unknown params: {sorted(unknown)}")
        return factory(params_model.model_validate(spec.params), **deps)

    def _lookup(self, name: str) -> tuple[Callable[..., T], type[BaseModel]]:
        if name not in self._entries:
            _load_builtins()
        if name not in self._entries:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {', '.join(self.names())}")
        return self._entries[name]


PROVIDERS: Registry = Registry("provider")
ROUTERS: Registry = Registry("router")
EMBEDDERS: Registry = Registry("embedder")
STORES: Registry = Registry("store")
USAGE_SINKS: Registry = Registry("usage_sink")
REDACTORS: Registry = Registry("redactor")

REGISTRIES: dict[str, Registry] = {
    "provider": PROVIDERS,
    "router": ROUTERS,
    "embedder": EMBEDDERS,
    "store": STORES,
    "usage_sink": USAGE_SINKS,
    "redactor": REDACTORS,
}
