"""Core frozen dataclasses shared by every module (stdlib only)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VER = 1

LATENCY_EDGES_MS = (50, 250, 1000, 5000, 30000)

TAXONOMY = (
    "wrong_tool",
    "bad_args",
    "extra_calls",
    "missed_calls",
    "missed_error_path",
    "budget_overrun",
    "order_change",
)


def bucket_latency(ms: float) -> int:
    """Map a latency to the upper edge of its bucket so traces stay comparable."""
    for edge in LATENCY_EDGES_MS:
        if ms <= edge:
            return edge
    return 60000


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict = field(default_factory=dict)
    status: str = "ok"  # "ok" | "error"
    error_type: str | None = None
    tokens: int = 0
    latency_ms: int = 0
    group: int = 0  # steps sharing a group were issued in one parallel batch

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "args": dict(self.args),
            "status": self.status,
            "error_type": self.error_type,
            "tokens": self.tokens,
            "latency_ms": self.latency_ms,
            "group": self.group,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Step:
        return cls(
            tool=str(d["tool"]),
            args=dict(d.get("args") or {}),
            status=str(d.get("status", "ok")),
            error_type=d.get("error_type"),
            tokens=int(d.get("tokens", 0)),
            latency_ms=int(d.get("latency_ms", 0)),
            group=int(d.get("group", 0)),
        )


@dataclass(frozen=True)
class NormTrace:
    steps: tuple = ()
    status: str = "ok"  # run status: ok | budget_exceeded | model_error
    final: str = ""
    total_tokens: int = 0

    @property
    def tools(self) -> list:
        return [s.tool for s in self.steps]

    def to_dict(self) -> dict:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "status": self.status,
            "final": self.final,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, d: dict) -> NormTrace:
        return cls(
            steps=tuple(Step.from_dict(s) for s in d.get("steps", [])),
            status=str(d.get("status", "ok")),
            final=str(d.get("final", "")),
            total_tokens=int(d.get("total_tokens", 0)),
        )


@dataclass(frozen=True)
class Tolerance:
    required_tools: tuple = ()
    stable_orderings: tuple = ()  # ((a, b), ...): a must come before b
    volatile_fields: tuple = ()  # "tool.field" or "field"; ignored by the diff
    matchers: dict = field(default_factory=dict)  # "tool.field" | "field" -> matcher spec
    max_calls: int | None = None
    max_tokens: int | None = None
    latency_max_ms: int | None = None
    expected_error_path: tuple | None = None  # (error_type, recovery_tool)
    threshold: float = 0.0
    margin: float = 0.05
    floor_p95: float = 0.0
    floor_mean: float = 0.0
    floor_n: int = 0

    def to_dict(self) -> dict:
        return {
            "required_tools": list(self.required_tools),
            "stable_orderings": [list(p) for p in self.stable_orderings],
            "volatile_fields": list(self.volatile_fields),
            "matchers": dict(self.matchers),
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
            "latency_max_ms": self.latency_max_ms,
            "expected_error_path": (
                list(self.expected_error_path) if self.expected_error_path else None
            ),
            "threshold": self.threshold,
            "margin": self.margin,
            "floor_p95": self.floor_p95,
            "floor_mean": self.floor_mean,
            "floor_n": self.floor_n,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Tolerance:
        eep = d.get("expected_error_path")
        return cls(
            required_tools=tuple(d.get("required_tools", ())),
            stable_orderings=tuple(tuple(p) for p in d.get("stable_orderings", ())),
            volatile_fields=tuple(d.get("volatile_fields", ())),
            matchers=dict(d.get("matchers") or {}),
            max_calls=d.get("max_calls"),
            max_tokens=d.get("max_tokens"),
            latency_max_ms=d.get("latency_max_ms"),
            expected_error_path=tuple(eep) if eep else None,
            threshold=float(d.get("threshold", 0.0)),
            margin=float(d.get("margin", 0.05)),
            floor_p95=float(d.get("floor_p95", 0.0)),
            floor_mean=float(d.get("floor_mean", 0.0)),
            floor_n=int(d.get("floor_n", 0)),
        )


@dataclass(frozen=True)
class DiffResult:
    verdict: str  # "pass" | "fail" | "n/a"  (n/a is never a pass)
    drift: float = 0.0
    first_divergence: int | None = None
    taxonomy: tuple = ()
    violations: tuple = ()  # taxonomy labels caused by hard rules (not drift)
    columns: tuple = ()  # aligned columns: dicts with op, g, c, gi, ci, drift, mismatch
    threshold: float = 0.0
    floor_p95: float = 0.0
    text: str = ""

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"
