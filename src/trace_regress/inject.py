"""Regression and benign mutations applied to recorded (real or scripted) normalized traces."""

from __future__ import annotations

from dataclasses import dataclass, replace

from trace_regress.schema import NormTrace


@dataclass(frozen=True)
class Labelled:
    name: str
    kind: str  # "regression" | "benign"
    expected: tuple  # taxonomy labels a good detector should report (empty for benign)
    trace: NormTrace


def drop_tool(t: NormTrace, task=None):
    if not t.steps:
        return None
    return replace(t, steps=t.steps[:-1])


def swap_dependent(t: NormTrace, task=None):
    s = list(t.steps)
    for i in range(len(s) - 1):
        if s[i].group != s[i + 1].group and s[i].tool != s[i + 1].tool:
            a, b = s[i], s[i + 1]
            s[i] = replace(b, group=a.group)
            s[i + 1] = replace(a, group=b.group)
            return replace(t, steps=tuple(s))
    return None


def add_loop(t: NormTrace, task=None):
    if not t.steps:
        return None
    last = t.steps[-1]
    extras = tuple(replace(last, group=last.group + k + 1) for k in range(3))
    return replace(t, steps=t.steps + extras)


def force_error(t: NormTrace, task=None):
    if not t.steps:
        return None
    first = replace(t.steps[0], status="error", error_type="bad_args")
    return replace(t, steps=(first,) + t.steps[1:])


def budget_overrun(t: NormTrace, task=None):
    return replace(t, status="budget_exceeded", total_tokens=t.total_tokens * 10 + 1000)


def rename_tool(t: NormTrace, task=None):
    if not t.steps:
        return None
    first = replace(t.steps[0], tool=t.steps[0].tool + "_v2")
    return replace(t, steps=(first,) + t.steps[1:])


def reorder_parallel(t: NormTrace, task=None):
    by_group: dict = {}
    for i, s in enumerate(t.steps):
        by_group.setdefault(s.group, []).append(i)
    for idxs in by_group.values():
        if len(idxs) > 1:
            steps = list(t.steps)
            rev = [steps[i] for i in reversed(idxs)]
            if rev == [steps[i] for i in idxs]:
                continue
            for pos, i in enumerate(idxs):
                steps[i] = rev[pos]
            return replace(t, steps=tuple(steps))
    return None


def reword_free_text(t: NormTrace, task=None):
    if task is None or not task.free_text:
        return None
    tool, name = task.free_text
    changed = False
    steps = []
    for s in t.steps:
        if s.tool == tool and isinstance(s.args.get(name), str):
            steps.append(replace(s, args={**s.args, name: s.args[name] + " please"}))
            changed = True
        else:
            steps.append(s)
    return replace(t, steps=tuple(steps)) if changed else None


def change_volatile_id(t: NormTrace, task=None):
    if task is None or "ticket_create.reference" not in task.volatile_fields:
        return None
    changed = False
    steps = []
    for i, s in enumerate(t.steps):
        if s.tool == "ticket_create":
            steps.append(replace(s, args={**s.args, "reference": f"REF-{9000 + i}"}))
            changed = True
        else:
            steps.append(s)
    return replace(t, steps=tuple(steps)) if changed else None


MUTATIONS = (
    ("drop_tool", "regression", ("missed_calls",), drop_tool),
    ("swap_dependent", "regression", ("order_change",), swap_dependent),
    ("add_loop", "regression", ("extra_calls",), add_loop),
    ("force_error", "regression", ("bad_args",), force_error),
    ("budget_overrun", "regression", ("budget_overrun",), budget_overrun),
    ("rename_tool", "regression", ("wrong_tool",), rename_tool),
    ("reorder_parallel", "benign", (), reorder_parallel),
    ("reword_free_text", "benign", (), reword_free_text),
    ("change_volatile_id", "benign", (), change_volatile_id),
)


def inject_all(trace: NormTrace, task=None) -> list:
    """Every applicable mutation of ``trace`` with its label and expected taxonomy."""
    out = []
    for name, kind, expected, fn in MUTATIONS:
        mutated = fn(trace, task)
        if mutated is not None and mutated != trace:
            out.append(Labelled(name, kind, expected, mutated))
    return out
