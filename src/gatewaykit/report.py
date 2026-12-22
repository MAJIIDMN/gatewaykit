"""Markdown tables for replay, cache-threshold sweep, chaos and router results."""

from __future__ import annotations

from typing import Any


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def replay_table(results: list[tuple[str, dict[str, Any]]]) -> str:
    base_cost = results[0][1]["cost_usd"] if results else 0.0
    rows = []
    for name, s in results:
        vs = f"{100 * (s['cost_usd'] / base_cost - 1):+.1f}%" if base_cost else "n/a"
        rows.append(
            [
                name,
                f"{s['answered']}/{s['requests']}",
                str(s["rejected_by_limits"]),
                f"${s['cost_usd']:.6f}",
                vs,
                _pct(s["quality"]),
                f"{s['cache_hits']} ({s['false_hits']} false)",
                _pct(s["strong_share"]),
                f"{s['latency_p95_ms']:.2f}",
            ]
        )
    header = [
        "config", "answered", "limited (402/429)", "cost", "cost vs first",
        "quality proxy", "cache hits", "sent to strong", "overhead p95 ms",
    ]  # fmt: skip
    return _table(header, rows)


def threshold_table(results: list[tuple[float, dict[str, Any]]]) -> str:
    rows = [
        [
            f"{t:.2f}",
            _pct(s["cache_hit_rate"]),
            str(s["exact_hits"]),
            str(s["semantic_hits"]),
            str(s["false_hits"]),
            _pct(s["false_hit_rate"]),
            _pct(s.get("semantic_false_hit_rate")),
            _pct(s["quality"]),
        ]
        for t, s in results
    ]
    header = [
        "threshold",
        "hit rate",
        "exact",
        "semantic",
        "false hits",
        "false-hit rate",
        "of semantic hits",
        "quality proxy",
    ]
    return _table(header, rows)


def chaos_table(results: list[tuple[str, dict[str, Any], int]]) -> str:
    rows = [
        [
            name,
            _pct(s["availability"]),
            f"{s['answered']}/{s['requests']}",
            str(s["failed"]),
            str(s["fallbacks"]),
            f"{s['attempts_per_upstream_call']:.2f}",
            str(transitions),
            _pct(s["quality"]),
            f"${s['cost_usd']:.6f}",
        ]
        for name, s, transitions in results
    ]
    header = [
        "scenario", "availability", "answered", "failed", "fallbacks",
        "attempts per call", "breaker transitions", "quality proxy", "cost",
    ]  # fmt: skip
    return _table(header, rows)


def router_table(results: list[tuple[str, dict[str, Any]]]) -> str:
    rows = [
        [
            name,
            str(m["n"]),
            _pct(m["accuracy"]),
            _pct(m["precision"]),
            _pct(m["recall"]),
            _pct(m["strong_share"]),
        ]
        for name, m in results
    ]
    header = [
        "split",
        "requests",
        "accuracy",
        "strong precision",
        "strong recall",
        "sent to strong",
    ]
    return _table(header, rows)
