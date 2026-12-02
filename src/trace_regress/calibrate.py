"""Per-task noise calibration: derive a Tolerance from N recorded runs of the same task."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import replace

from trace_regress.diff import canon_steps, diff_traces
from trace_regress.schema import NormTrace, Tolerance

_MISSING = "__missing__"


def percentile(values, q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _error_path(trace: NormTrace):
    for i, s in enumerate(trace.steps):
        if s.status == "error":
            nxt = next((x for x in trace.steps[i + 1:] if x.status == "ok"), None)
            return (s.error_type or "", nxt.tool) if nxt else None
    return None


def _first_positions(trace: NormTrace) -> dict:
    out: dict = {}
    for i, s in enumerate(trace.steps):
        out.setdefault(s.tool, (i, s.group))
    return out


def pairwise_drifts(runs, tol: Tolerance) -> list:
    return [diff_traces(runs[i], runs[j], tol).drift
            for i in range(len(runs)) for j in range(i + 1, len(runs))]


def calibrate(runs, *, margin: float = 0.05, budget_margin: float = 1.25, matchers=None,
              volatile=(), min_runs: int = 5, required_frac: float = 0.8,
              order_frac: float = 0.8) -> Tolerance:
    runs = list(runs)
    n = len(runs)
    if n < min_runs:
        raise ValueError(f"need at least {min_runs} runs to calibrate, got {n}")

    counts: Counter = Counter()
    for r in runs:
        counts.update({s.tool for s in r.steps})
    required = tuple(sorted(t for t, c in counts.items() if c >= required_frac * n - 1e-9))

    firsts = [_first_positions(r) for r in runs]
    orderings = []
    for a in required:
        for b in required:
            if a == b:
                continue
            ok = sum(1 for d in firsts
                     if a in d and b in d and d[a][1] != d[b][1] and d[a][0] < d[b][0])
            if ok >= order_frac * n - 1e-9:
                orderings.append((a, b))

    # volatile fields: same (tool, occurrence) takes different values across runs
    occ_runs = []
    for r in runs:
        seen: Counter = Counter()
        occ = {}
        for s in canon_steps(sorted(r.steps, key=lambda s: s.group)):
            occ[(s.tool, seen[s.tool])] = s.args
            seen[s.tool] += 1
        occ_runs.append(occ)
    fields_by_occ = defaultdict(set)
    for occ in occ_runs:
        for key, args in occ.items():
            fields_by_occ[key].update(args)
    found = set(volatile)
    for (tool, k), names in fields_by_occ.items():
        for name in names:
            values = {json.dumps(o.get((tool, k), {}).get(name, _MISSING), sort_keys=True)
                      for o in occ_runs}
            if len(values) > 1:
                found.add(f"{tool}.{name}")

    max_steps = max((len(r.steps) for r in runs), default=0)
    max_tok = max((r.total_tokens for r in runs), default=0)
    paths = Counter(p for p in (_error_path(r) for r in runs) if p)
    expected = None
    if paths:
        path, cnt = max(paths.items(), key=lambda kv: (kv[1], kv[0]))
        if cnt >= required_frac * n - 1e-9:
            expected = path

    base = Tolerance(
        required_tools=required, stable_orderings=tuple(orderings),
        volatile_fields=tuple(sorted(found)), matchers=dict(matchers or {}),
        max_calls=int(math.ceil(max_steps * budget_margin)),
        max_tokens=int(math.ceil(max_tok * budget_margin)) if max_tok > 0 else None,
        expected_error_path=expected, margin=margin,
    )
    drifts = pairwise_drifts(runs, base)
    p95 = percentile(drifts, 95)
    mean = sum(drifts) / len(drifts) if drifts else 0.0
    return replace(base, threshold=round(p95 + margin, 6), floor_p95=round(p95, 6),
                   floor_mean=round(mean, 6), floor_n=len(drifts))


def choose_golden(runs, tol: Tolerance) -> int:
    """Index of the medoid run (lowest total drift to the others); prefers successful runs."""
    runs = list(runs)
    pool = [i for i, r in enumerate(runs) if r.status == "ok"] or list(range(len(runs)))
    best, best_score = pool[0], None
    for i in pool:
        score = sum(diff_traces(runs[i], runs[j], tol).drift for j in range(len(runs)) if j != i)
        if best_score is None or score < best_score - 1e-12:
            best, best_score = i, score
    return best


def generic_tolerance(reference: NormTrace, task, margin: float,
                      budget_margin: float = 1.25) -> Tolerance:
    """Tolerance for a task that was NOT calibrated: derived from one reference run only."""
    tools = []
    for s in reference.steps:
        if s.tool not in tools:
            tools.append(s.tool)
    first = _first_positions(reference)
    orderings = tuple((a, b) for a in tools for b in tools
                      if a != b and first[a][1] != first[b][1] and first[a][0] < first[b][0])
    return Tolerance(
        required_tools=tuple(sorted(tools)), stable_orderings=orderings,
        volatile_fields=tuple(task.volatile_fields), matchers=dict(task.matchers),
        max_calls=int(math.ceil(len(reference.steps) * budget_margin)),
        max_tokens=(int(math.ceil(reference.total_tokens * budget_margin))
                    if reference.total_tokens > 0 else None),
        expected_error_path=_error_path(reference), threshold=margin, margin=margin,
    )
