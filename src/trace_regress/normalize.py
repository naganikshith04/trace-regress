"""Turn raw spans into a NormTrace: ids, timestamps and durations are dropped."""

from __future__ import annotations

import json

from trace_regress import attrs as A
from trace_regress.schema import NormTrace, Step, bucket_latency
from trace_regress.tracing import to_recs


def _int(value, default=0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalize(spans) -> NormTrace:
    recs = to_recs(spans)
    root = next((r for r in recs if r.name == "agent.run"), None)
    tool_recs = [r for r in recs if r.name.startswith("execute_tool")]
    tool_recs.sort(key=lambda r: (r.start_ns, _int(r.attributes.get(A.SEQ))))
    steps = []
    for r in tool_recs:
        at = r.attributes
        name = str(at.get(A.TOOL_NAME) or r.name[len("execute_tool"):].strip())
        raw = at.get(A.TOOL_ARGS)
        try:
            args = json.loads(raw) if isinstance(raw, str) else {}
        except ValueError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        steps.append(
            Step(
                tool=name,
                args=args,
                status=str(at.get(A.STEP_STATUS, "ok")),
                error_type=at.get(A.ERROR_TYPE) or None,
                tokens=_int(at.get(A.STEP_TOKENS)),
                latency_ms=bucket_latency((r.end_ns - r.start_ns) / 1e6),
                group=_int(at.get(A.GROUP)),
            )
        )
    if root is not None:
        status = str(root.attributes.get(A.RUN_STATUS, "ok"))
        final = str(root.attributes.get(A.FINAL, ""))
        total = _int(root.attributes.get(A.TOTAL_TOKENS))
    else:
        status, final = "ok", ""
        total = sum(_int(r.attributes.get(A.CHAT_TOKENS)) for r in recs if r.name == "chat")
    return NormTrace(steps=tuple(steps), status=status, final=final, total_tokens=total)
