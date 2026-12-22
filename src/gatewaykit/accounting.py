"""Cost per request from a dated pricing table, and usage sinks for the per-request log."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from gatewaykit.config import PricingConfig
from gatewaykit.core.registry import USAGE_SINKS, NoParams
from gatewaykit.core.schemas import UsageRecord


def request_cost(
    pricing: PricingConfig | None, upstream_model: str, prompt_tokens: int, completion_tokens: int
) -> float | None:
    """USD for one call, or None when the model has no price (logged, never guessed)."""
    price = pricing.models.get(upstream_model) if pricing else None
    if price is None:
        return None
    return (prompt_tokens * price.input_per_mtok + completion_tokens * price.output_per_mtok) / 1e6


NO_MODEL = "(none)"


@dataclass
class UsageTotals:
    """Per-tenant sums over the usage log, served by `GET /v1/usage`."""

    tenant: str
    requests: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    cache_hits: int = 0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def of(cls, tenant: str, records: Iterable[UsageRecord]) -> UsageTotals:
        totals = cls(tenant)
        for r in records:
            if r.tenant != tenant:
                continue
            totals.requests += 1
            totals.errors += r.status != 200
            totals.prompt_tokens += r.prompt_tokens
            totals.completion_tokens += r.completion_tokens
            totals.cost_usd += r.cost_usd
            totals.cache_hits += r.cache in ("exact", "semantic")
            model = totals.by_model.setdefault(
                r.model or NO_MODEL, {"requests": 0, "cost_usd": 0.0}
            )
            model["requests"] += 1
            model["cost_usd"] += r.cost_usd
        return totals


class NullSink:
    def write(self, record: UsageRecord) -> None:
        pass


class MemorySink:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def write(self, record: UsageRecord) -> None:
        self.records.append(record)

    def totals(self, tenant: str) -> UsageTotals:
        return UsageTotals.of(tenant, self.records)


class JsonlParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "runs/usage.jsonl"


class JsonlSink:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: UsageRecord) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    def totals(self, tenant: str) -> UsageTotals:
        """Scans the whole file: fine for a demo log, use the sqlite sink for long-lived ones."""
        if not self.path.exists():
            return UsageTotals(tenant)
        with self.path.open() as f:
            records = (UsageRecord(**json.loads(line)) for line in f if line.strip())
            return UsageTotals.of(tenant, records)


_SQL_TYPES = {int: "BIGINT", float: "DOUBLE PRECISION", bool: "BOOLEAN"}
_COLUMNS = [f.name for f in fields(UsageRecord)]


def _sql_type(name: str) -> str:
    hint = UsageRecord.__annotations__[name]
    return next((sql for py, sql in _SQL_TYPES.items() if hint == py.__name__), "TEXT")


class SqlSink:
    """Usage records in one SQL table, over any DB-API connection (sqlite3, psycopg)."""

    TABLE = "gatewaykit_usage"

    def __init__(self, connection: Any, placeholder: str = "?"):
        self._db = connection
        self._ph = placeholder
        columns = ", ".join(f"{c} {_sql_type(c)}" for c in _COLUMNS)
        self._execute(f"CREATE TABLE IF NOT EXISTS {self.TABLE} ({columns})")
        self._execute(f"CREATE INDEX IF NOT EXISTS {self.TABLE}_tenant ON {self.TABLE} (tenant)")
        self._db.commit()

    def _execute(self, sql: str, params: tuple = ()) -> list[tuple]:
        cursor = self._db.cursor()
        try:
            cursor.execute(sql, params)
            return cursor.fetchall() if cursor.description else []
        finally:
            cursor.close()

    def write(self, record: UsageRecord) -> None:
        row = asdict(record)
        row["extra"] = json.dumps(row["extra"], sort_keys=True)
        marks = ", ".join([self._ph] * len(_COLUMNS))
        self._execute(
            f"INSERT INTO {self.TABLE} ({', '.join(_COLUMNS)}) VALUES ({marks})",
            tuple(row[c] for c in _COLUMNS),
        )
        self._db.commit()

    def totals(self, tenant: str) -> UsageTotals:
        ph = self._ph
        [(requests, errors, prompt, completion, cost, hits)] = self._execute(
            "SELECT COUNT(*), SUM(CASE WHEN status <> 200 THEN 1 ELSE 0 END), "
            "SUM(prompt_tokens), SUM(completion_tokens), SUM(cost_usd), "
            "SUM(CASE WHEN cache IN ('exact', 'semantic') THEN 1 ELSE 0 END) "
            f"FROM {self.TABLE} WHERE tenant = {ph}",
            (tenant,),
        )
        by_model = self._execute(
            f"SELECT COALESCE(model, {ph}), COUNT(*), SUM(cost_usd) FROM {self.TABLE} "
            f"WHERE tenant = {ph} GROUP BY 1",
            (NO_MODEL, tenant),
        )
        # int()/float(): Postgres returns SUM over integers as Decimal.
        return UsageTotals(
            tenant,
            int(requests),
            int(errors or 0),
            int(prompt or 0),
            int(completion or 0),
            float(cost or 0.0),
            int(hits or 0),
            {m: {"requests": int(n), "cost_usd": float(c or 0.0)} for m, n, c in by_model},
        )

    def close(self) -> None:
        self._db.close()


class PostgresParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dsn_env: str = Field("GATEWAYKIT_POSTGRES_DSN", description="Env var holding the DSN.")


class SqliteParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "runs/usage.sqlite"
    synchronous: Literal["FULL", "NORMAL", "OFF"] = Field(
        "NORMAL",
        description="SQLite synchronous mode, with a WAL journal. NORMAL skips the fsync on each "
        "commit; a power cut can lose the last records but not corrupt the file. FULL syncs every row.",
    )


@USAGE_SINKS.register("none", NoParams)
def none(params: NoParams, **_) -> NullSink:
    """Drop usage records."""
    return NullSink()


@USAGE_SINKS.register("memory", NoParams)
def memory(params: NoParams, **_) -> MemorySink:
    """Keep usage records in a list (tests, replay)."""
    return MemorySink()


@USAGE_SINKS.register("jsonl", JsonlParams)
def jsonl(params: JsonlParams, **_) -> JsonlSink:
    """Append one JSON line per request to `path`."""
    return JsonlSink(params.path)


@USAGE_SINKS.register("sqlite", SqliteParams)
def sqlite(params: SqliteParams, **_) -> SqlSink:
    """One row per request in a SQLite file; survives restarts and answers per-tenant totals."""
    Path(params.path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(params.path, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute(f"PRAGMA synchronous={params.synchronous}")
    return SqlSink(connection)


@USAGE_SINKS.register("postgres", PostgresParams)
def postgres(params: PostgresParams, **_) -> SqlSink:
    """Same table as sqlite in a Postgres database (extra: gatewaykit[postgres])."""
    try:
        import psycopg
    except ImportError as e:
        raise ValueError("the postgres sink needs: pip install 'gatewaykit[postgres]'") from e
    dsn = os.environ.get(params.dsn_env)
    if not dsn:
        raise ValueError(f"env var {params.dsn_env} is not set")
    return SqlSink(psycopg.connect(dsn), placeholder="%s")
