"""Golden-free invariants for small local models. Each check is pass, fail or n/a + a reason."""

from __future__ import annotations

from dataclasses import dataclass

from trace_regress.schema import NormTrace
from trace_regress.tools import validate_args


@dataclass(frozen=True)
class InvContext:
    tool_schemas: dict | None = None  # tool name -> JSON schema
    max_steps: int | None = None
    max_tokens: int | None = None
    retry_n: int = 3
    irrelevant: bool | None = None


@dataclass(frozen=True)
class InvResult:
    name: str
    status: str  # "pass" | "fail" | "n/a"
    reason: str


def _r(name: str, status: str, reason: str) -> InvResult:
    return InvResult(name, status, reason)


def valid_tool_name(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "valid_tool_name"
    if not t.steps:
        return _r(name, "n/a", "no tool calls")
    for i, s in enumerate(t.steps):
        unknown = s.error_type == "unknown_tool" or (
            ctx.tool_schemas is not None and s.tool not in ctx.tool_schemas)
        if unknown:
            return _r(name, "fail", f"unknown tool '{s.tool}' at step {i + 1}")
    return _r(name, "pass", f"all {len(t.steps)} tool names valid")


def args_match_schema(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "args_match_schema"
    if not t.steps:
        return _r(name, "n/a", "no tool calls")
    if ctx.tool_schemas is None:
        return _r(name, "n/a", "no tool schemas provided")
    for i, s in enumerate(t.steps):
        schema = ctx.tool_schemas.get(s.tool)
        if schema is None:
            continue
        if s.error_type == "bad_args":
            return _r(name, "fail", f"step {i + 1}: {s.tool}: reported bad_args")
        problem = validate_args(schema, s.args)
        if problem:
            return _r(name, "fail", f"step {i + 1}: {s.tool}: {problem}")
    return _r(name, "pass", f"all {len(t.steps)} calls match their schemas")


def no_retry_loop(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "no_retry_loop"
    n = ctx.retry_n
    if len(t.steps) < n:
        return _r(name, "n/a", f"fewer than {n} tool calls")
    run_start = 0
    for i in range(1, len(t.steps) + 1):
        same = (i < len(t.steps) and t.steps[i].tool == t.steps[run_start].tool
                and t.steps[i].args == t.steps[run_start].args)
        if same:
            continue
        length = i - run_start
        if length >= n:
            return _r(name, "fail", f"{t.steps[run_start].tool} called {length} times in a row "
                                    f"with identical args (steps {run_start + 1}-{i})")
        run_start = i
    return _r(name, "pass", f"no identical call repeated {n}+ times in a row")


def error_path_recovered(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "error_path_recovered"
    errors = [i for i, s in enumerate(t.steps) if s.status == "error"]
    if not errors:
        return _r(name, "n/a", "no tool errors")
    for i in errors:
        s = t.steps[i]
        if i + 1 >= len(t.steps):
            if t.status != "ok":
                return _r(name, "fail", f"error at step {i + 1} ({s.error_type}) was not "
                                        f"recovered: run ended with status {t.status}")
            continue
        nxt = t.steps[i + 1]
        if nxt.tool == s.tool and nxt.args == s.args:
            return _r(name, "fail", f"error at step {i + 1} ({s.error_type}) was retried "
                                    "with identical arguments")
    return _r(name, "pass", f"all {len(errors)} tool errors were recovered or ended cleanly")


def max_steps(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "max_steps"
    if ctx.max_steps is None:
        return _r(name, "n/a", "no max_steps configured")
    if len(t.steps) > ctx.max_steps:
        return _r(name, "fail", f"{len(t.steps)} tool calls exceed max_steps={ctx.max_steps}")
    return _r(name, "pass", f"{len(t.steps)} tool calls within max_steps={ctx.max_steps}")


def max_tokens(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "max_tokens"
    if ctx.max_tokens is None:
        return _r(name, "n/a", "no max_tokens configured")
    if t.total_tokens > ctx.max_tokens:
        return _r(name, "fail", f"{t.total_tokens} tokens exceed max_tokens={ctx.max_tokens}")
    return _r(name, "pass", f"{t.total_tokens} tokens within max_tokens={ctx.max_tokens}")


def no_tool_when_irrelevant(t: NormTrace, ctx: InvContext) -> InvResult:
    name = "no_tool_when_irrelevant"
    if not ctx.irrelevant:
        return _r(name, "n/a", "task is not marked irrelevant")
    if t.steps:
        return _r(name, "fail", f"{len(t.steps)} tool call(s) made on an irrelevant task")
    return _r(name, "pass", "no tool calls on an irrelevant task")


CHECKS = (valid_tool_name, args_match_schema, no_retry_loop, error_path_recovered,
          max_steps, max_tokens, no_tool_when_irrelevant)


def run_invariants(trace: NormTrace, ctx: InvContext | None = None) -> list:
    ctx = ctx or InvContext()
    return [check(trace, ctx) for check in CHECKS]


def aggregate(results) -> str:
    """fail if any fail; pass only if at least one pass and none fail; otherwise n/a."""
    statuses = [r.status for r in results]
    if "fail" in statuses:
        return "fail"
    if "pass" in statuses:
        return "pass"
    return "n/a"
