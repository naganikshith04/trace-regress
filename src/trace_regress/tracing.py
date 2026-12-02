"""Provider helpers, redaction and OTLP/JSON-lines import/export (no instrumentation package)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|secret|passw|authoriz|(^|_)token($|_)|credential)")
_WIN_PATH = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")
_POSIX_PATH = re.compile(r"(?<![\w.:/])/(?:[\w.\-]+/)*[\w.\-]+")

REDACTED = "<redacted>"
PATH_MASK = "<path>"


def make_provider():
    """A private TracerProvider with an in-memory exporter. Never touches the global provider."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def redact_text(text: str) -> str:
    text = _WIN_PATH.sub(PATH_MASK, text)
    return _POSIX_PATH.sub(PATH_MASK, text)


def redact(obj):
    """Mask secret-like keys and absolute paths, recursively."""
    if isinstance(obj, dict):
        return {
            k: (REDACTED if _SECRET_KEY.search(str(k)) else redact(v)) for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


@dataclass
class SpanRec:
    name: str
    start_ns: int
    end_ns: int
    attributes: dict = field(default_factory=dict)
    trace_id: str = ""
    span_id: str = ""
    parent_id: str = ""


def to_recs(spans) -> list:
    recs = []
    for s in spans:
        if isinstance(s, SpanRec):
            recs.append(s)
            continue
        ctx = s.get_span_context()
        parent = getattr(s, "parent", None)
        recs.append(
            SpanRec(
                name=s.name,
                start_ns=int(s.start_time or 0),
                end_ns=int(s.end_time or 0),
                attributes=dict(s.attributes or {}),
                trace_id=f"{ctx.trace_id:032x}",
                span_id=f"{ctx.span_id:016x}",
                parent_id=f"{parent.span_id:016x}" if parent else "",
            )
        )
    return recs


def _enc(value) -> dict:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _dec(d: dict):
    if "boolValue" in d:
        return bool(d["boolValue"])
    if "intValue" in d:
        return int(d["intValue"])
    if "doubleValue" in d:
        return float(d["doubleValue"])
    return str(d.get("stringValue", ""))


def spans_to_otlp_line(spans) -> str:
    """One trace as a single OTLP/JSON line."""
    out = []
    for r in to_recs(spans):
        out.append(
            {
                "traceId": r.trace_id,
                "spanId": r.span_id,
                "parentSpanId": r.parent_id,
                "name": r.name,
                "startTimeUnixNano": str(r.start_ns),
                "endTimeUnixNano": str(r.end_ns),
                "attributes": [{"key": k, "value": _enc(v)} for k, v in r.attributes.items()],
            }
        )
    doc = {
        "resourceSpans": [
            {"resource": {"attributes": []},
             "scopeSpans": [{"scope": {"name": "trace_regress"}, "spans": out}]}
        ]
    }
    return json.dumps(doc, sort_keys=True, separators=(",", ":"))


def otlp_line_to_recs(line: str) -> list:
    doc = json.loads(line)
    recs = []
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for sp in ss.get("spans", []):
                recs.append(
                    SpanRec(
                        name=sp["name"],
                        start_ns=int(sp.get("startTimeUnixNano", 0)),
                        end_ns=int(sp.get("endTimeUnixNano", 0)),
                        attributes={a["key"]: _dec(a["value"]) for a in sp.get("attributes", [])},
                        trace_id=sp.get("traceId", ""),
                        span_id=sp.get("spanId", ""),
                        parent_id=sp.get("parentSpanId", ""),
                    )
                )
    return recs


def write_jsonl(path, traces) -> None:
    """``traces`` is a list of span lists; one trace per line."""
    Path(path).write_text(
        "".join(spans_to_otlp_line(t) + "\n" for t in traces), encoding="utf-8"
    )


def read_jsonl(path) -> list:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [otlp_line_to_recs(ln) for ln in lines if ln.strip()]
