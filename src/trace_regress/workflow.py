"""Shared record / approve / compare helpers used by the CLI, the pytest plugin and the eval."""

from __future__ import annotations

import os
from dataclasses import replace

from trace_regress.agent import DEFAULT_SYSTEM, TaskRun, run_task
from trace_regress.calibrate import calibrate, choose_golden
from trace_regress.diff import diff_traces
from trace_regress.invariants import InvContext
from trace_regress.schema import NormTrace, Tolerance, stable_hash
from trace_regress.store import Store
from trace_regress.tools import tool_schema_hash, tool_schemas

BASE_SEED = 7
MIN_RUNS = 5


def task_hashes(task) -> dict:
    return {"prompt_hash": stable_hash([DEFAULT_SYSTEM, task.prompt]),
            "tool_schema_hash": tool_schema_hash()}


def inv_context(task) -> InvContext:
    return InvContext(tool_schemas=tool_schemas(), max_steps=task.max_steps,
                      irrelevant=True if task.irrelevant else None)


def record_runs(task, client_factory, n: int, model: str, seed: int = BASE_SEED,
                temperature: float = 0.2) -> list:
    """Run ``task`` n times; client_factory(i) returns the ChatClient for run i."""
    out: list[TaskRun] = []
    for i in range(n):
        out.append(run_task(task, client_factory(i), model=model, seed=seed + i,
                            temperature=temperature))
    return out


def build_golden(task, traces, margin: float = 0.05):
    """Calibrate a tolerance from the traces and pick the medoid run as the golden."""
    tol = calibrate(traces, margin=margin, matchers=task.matchers,
                    volatile=task.volatile_fields, min_runs=MIN_RUNS)
    return traces[choose_golden(traces, tol)], tol


def approve_golden(store: Store, task, model: str, traces, *, task_id: str | None = None,
                   approved_by: str | None = None, replace_existing: bool = False,
                   margin: float = 0.05, model_digest: str = "") -> tuple:
    golden, tol = build_golden(task, traces, margin)
    hashes = task_hashes(task)
    store.save_golden(
        task_id or task.id, model, golden, tol, approve=True, replace=replace_existing,
        approved_by=approved_by or os.environ.get("TRACE_REGRESS_APPROVER", "local"),
        model_digest=model_digest, **hashes)
    return golden, tol


def cross_model_rows(store: Store, task_ids, model_a: str, model_b: str) -> list:
    """Diff model B's latest run of each task against model A's approved golden."""
    rows = []
    for tid in task_ids:
        golden = store.load_golden(tid, model_a)
        cand = store.latest_run(tid, model_b)
        if golden is None or cand is None:
            note = (f"no golden for {model_a}" if golden is None
                    else f"no recorded run for {model_b}")
            rows.append({"task": tid, "verdict": "n/a", "drift": None, "taxonomy": [],
                         "first_divergence": None, "floor_p95": None, "above_floor": None,
                         "ok_marked": False, "note": note})
            continue
        res = diff_traces(golden.trace, cand, golden.tolerance)
        rows.append({
            "task": tid, "verdict": res.verdict, "drift": res.drift,
            "taxonomy": list(res.taxonomy), "first_divergence": res.first_divergence,
            "floor_p95": golden.tolerance.floor_p95,
            "above_floor": res.drift > golden.tolerance.floor_p95 + 1e-9,
            "ok_marked": store.is_cross_model_ok(tid, model_a, model_b), "note": "",
            "result": res,
        })
    return rows


def with_threshold(tol: Tolerance, threshold: float) -> Tolerance:
    return replace(tol, threshold=threshold)


__all__ = ["BASE_SEED", "MIN_RUNS", "NormTrace", "approve_golden", "build_golden",
           "cross_model_rows", "inv_context", "record_runs", "task_hashes", "with_threshold"]
