"""Tolerant, pure-function trace diff: alignment, argument matchers, rules, drift taxonomy."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from trace_regress.schema import DiffResult, NormTrace, Step, Tolerance

MAX_PATTERN_LEN = 64
MAX_VALUE_LEN = 200
_ALLOWED = re.compile(r"^[\w\s\\.\[\]\^$|()?*+{},:\-]*$")
_NESTED_QUANT = re.compile(r"\((?:[^()]*[+*{][^()]*)\)[+*{]")
_ALT_QUANT = re.compile(r"\((?:[^()]*\|[^()]*)\)[+*{]")


class UnsafePattern(ValueError):
    """A regex matcher was rejected (too long, disallowed characters, or backtracking risk)."""


@lru_cache(maxsize=128)
def compile_safe(pattern: str):
    if not isinstance(pattern, str) or len(pattern) > MAX_PATTERN_LEN:
        raise UnsafePattern("pattern too long")
    if not _ALLOWED.match(pattern):
        raise UnsafePattern("pattern uses characters outside the allowlist")
    if _NESTED_QUANT.search(pattern) or _ALT_QUANT.search(pattern):
        raise UnsafePattern("pattern risks catastrophic backtracking")
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise UnsafePattern(f"invalid pattern: {exc}") from exc


def _norm_text(value) -> str:
    return " ".join(str(value).split()).casefold()


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def match_value(spec: dict, golden, cand) -> bool:
    kind = spec.get("type", "exact")
    if kind == "ignore":
        return True
    if kind == "exact":
        return golden == cand
    if kind == "nocase":
        return _norm_text(golden) == _norm_text(cand)
    if kind == "numeric":
        if not (_is_num(golden) and _is_num(cand)):
            return False
        allowed = max(float(spec.get("abs", 0.0)), float(spec.get("rel", 0.0)) * abs(golden))
        return abs(golden - cand) <= allowed + 1e-12
    if kind == "regex":
        text = str(cand)
        if len(text) > MAX_VALUE_LEN:
            return False
        try:
            return compile_safe(spec.get("pattern", "")).fullmatch(text) is not None
        except UnsafePattern:
            return False
    return False


def arg_mismatches(tool: str, g_args: dict, c_args: dict, tol: Tolerance) -> list:
    bad = []
    for key in sorted(set(g_args) | set(c_args)):
        if f"{tool}.{key}" in tol.volatile_fields or key in tol.volatile_fields:
            continue
        spec = tol.matchers.get(f"{tool}.{key}") or tol.matchers.get(key) or {"type": "exact"}
        if spec.get("type") == "ignore":
            continue
        if key not in g_args or key not in c_args:
            bad.append(key)
        elif not match_value(spec, g_args[key], c_args[key]):
            bad.append(key)
    return bad


def _step_mismatch(g: Step, c: Step, tol: Tolerance) -> list:
    bad = arg_mismatches(g.tool, g.args, c.args, tol)
    if g.status != c.status:
        bad.append("(status)")
    return bad


def align(a: list, b: list, match: float = 2, sub: float = -1, gap: float = -2) -> list:
    """Needleman-Wunsch. Returns (i, j) pairs; None marks a gap on that side."""
    n, m = len(a), len(b)
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i == n:
                S[i][j] = (m - j) * gap
            elif j == m:
                S[i][j] = (n - i) * gap
            else:
                s = match if a[i] == b[j] else sub
                S[i][j] = max(S[i + 1][j + 1] + s, S[i + 1][j] + gap, S[i][j + 1] + gap)
    pairs = []
    i = j = 0
    while i < n or j < m:
        if i < n and j < m:
            s = match if a[i] == b[j] else sub
            if S[i][j] == S[i + 1][j + 1] + s:
                pairs.append((i, j))
                i += 1
                j += 1
                continue
        if i < n and S[i][j] == S[i + 1][j] + gap:
            pairs.append((i, None))
            i += 1
            continue
        pairs.append((None, j))
        j += 1
    return pairs


def canon_steps(steps) -> list:
    """Steps in the same parallel group are an unordered set: sort them by tool name."""
    out = []
    run: list = []
    for s in steps:
        if run and run[-1].group != s.group:
            out.extend(sorted(run, key=lambda x: x.tool))
            run = []
        run.append(s)
    out.extend(sorted(run, key=lambda x: x.tool))
    return out


def _reassign(g: list, c: list, pairs: list, tol: Tolerance) -> list:
    """Inside a parallel batch of same-tool calls, pair each golden step with its best match."""
    out = list(pairs)
    k = 0
    while k < len(out):
        gi, ci = out[k]
        if gi is None or ci is None or g[gi].tool != c[ci].tool:
            k += 1
            continue
        e = k + 1
        while e < len(out):
            gj, cj = out[e]
            if (gj is None or cj is None or g[gj].tool != g[gi].tool or c[cj].tool != g[gi].tool
                    or g[gj].group != g[gi].group or c[cj].group != c[ci].group):
                break
            e += 1
        if e - k > 1:
            gs = [out[x][0] for x in range(k, e)]
            avail = [out[x][1] for x in range(k, e)]
            for pos, gidx in enumerate(gs):
                pick = next((x for x in avail if not _step_mismatch(g[gidx], c[x], tol)), avail[0])
                avail.remove(pick)
                out[k + pos] = (gidx, pick)
        k = e
    return out


def has_error_path(steps, error_type: str, recovery_tool: str) -> bool:
    for i, s in enumerate(steps):
        if s.status == "error" and s.error_type == error_type:
            if any(t.tool == recovery_tool and t.status == "ok" for t in steps[i + 1:]):
                return True
    return False


def _first_index(steps: list, tool: str):
    for i, s in enumerate(steps):
        if s.tool == tool:
            return i
    return None


def diff_traces(golden: NormTrace | None, cand: NormTrace | None, tol: Tolerance | None = None,
                *, match: float = 2, sub: float = -1, gap: float = -2,
                arg_weight: float = 0.5) -> DiffResult:
    tol = tol or Tolerance()
    if golden is None or cand is None:
        return DiffResult(verdict="n/a", threshold=tol.threshold, floor_p95=tol.floor_p95,
                          text="n/a: no golden or no candidate trace to compare.")
    g = canon_steps(golden.steps)
    c = canon_steps(cand.steps)
    pairs = _reassign(g, c, align([s.tool for s in g], [s.tool for s in c], match, sub, gap),
                      tol)
    gt, ct = [s.tool for s in g], [s.tool for s in c]
    reordered = sorted(gt) == sorted(ct) and gt != ct
    labels: set = set()
    violations: set = set()
    columns = []
    for gi, ci in pairs:
        if gi is not None and ci is not None:
            mism = _step_mismatch(g[gi], c[ci], tol) if g[gi].tool == c[ci].tool else []
            if g[gi].tool == c[ci].tool:
                op = "match"
                nkeys = max(1, len(set(g[gi].args) | set(c[ci].args)))
                drift = min(1.0, arg_weight * len(mism) / nkeys)
                for f in mism:
                    if f != "(status)":
                        labels.add("bad_args")
                if "(status)" in mism:
                    if c[ci].status == "error" and g[gi].status != "error":
                        labels.add("wrong_tool" if c[ci].error_type == "unknown_tool"
                                   else "bad_args")
                    else:
                        labels.add("missed_error_path")
            else:
                op, drift = "sub", 1.0
                if not reordered:
                    labels.add("wrong_tool")
        elif ci is None:
            op, drift, mism = "missing", 1.0, []
            labels.add("missed_calls")
        else:
            op, drift, mism = "extra", 1.0, []
            labels.add("extra_calls")
        columns.append({
            "op": op, "g": g[gi].tool if gi is not None else None,
            "c": c[ci].tool if ci is not None else None, "gi": gi, "ci": ci,
            "drift": round(drift, 6), "mismatch": mism,
        })
    if reordered:
        labels.add("order_change")
    for s in c:
        if s.error_type == "bad_args":
            labels.add("bad_args")
        if s.error_type == "unknown_tool":
            labels.add("wrong_tool")

    # hard rules
    for req in tol.required_tools:
        if req not in ct:
            labels.add("missed_calls")
            violations.add("missed_calls")
    for a, b in tol.stable_orderings:
        ia, ib = _first_index(c, a), _first_index(c, b)
        if ia is not None and ib is not None and ia > ib and c[ia].group != c[ib].group:
            labels.add("order_change")
            violations.add("order_change")
    if tol.expected_error_path and not has_error_path(cand.steps, *tol.expected_error_path):
        labels.add("missed_error_path")
        violations.add("missed_error_path")
    over = cand.status == "budget_exceeded"
    over = over or (tol.max_calls is not None and len(cand.steps) > tol.max_calls)
    over = over or (tol.max_tokens is not None and cand.total_tokens > tol.max_tokens)
    over = over or (tol.latency_max_ms is not None
                    and any(s.latency_ms > tol.latency_max_ms for s in cand.steps))
    if over:
        labels.add("budget_overrun")
        violations.add("budget_overrun")

    drift_total = sum(col["drift"] for col in columns) / len(columns) if columns else 0.0
    first = next((i for i, col in enumerate(columns)
                  if col["op"] != "match" or col["mismatch"]), None)
    verdict = "pass" if not violations and drift_total <= tol.threshold + 1e-9 else "fail"
    result = DiffResult(
        verdict=verdict, drift=round(drift_total, 6), first_divergence=first,
        taxonomy=tuple(sorted(labels)), violations=tuple(sorted(violations)),
        columns=tuple(columns), threshold=tol.threshold, floor_p95=tol.floor_p95,
    )
    return DiffResult(**{**result.__dict__, "text": render_text(result)})


def match_rate(result: DiffResult) -> float:
    cols = result.columns
    if not cols:
        return 1.0 if result.verdict != "n/a" else 0.0
    return sum(1 for c in cols if c["op"] == "match" and not c["mismatch"]) / len(cols)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def render_text(res: DiffResult) -> str:
    if res.verdict == "n/a":
        return "n/a: no golden or no candidate trace to compare."
    cols = res.columns
    if not cols:
        head = "No tool calls on either side."
    else:
        matched = sum(1 for c in cols if c["op"] == "match" and not c["mismatch"])
        head = f"Matched {matched}/{len(cols)}."
        gaps = [i for i, c in enumerate(cols) if c["op"] in ("missing", "extra")]
        subs = [i for i, c in enumerate(cols) if c["op"] == "sub"]
        args = [i for i, c in enumerate(cols) if c["op"] == "match" and c["mismatch"]]
        if gaps:
            head += f" {_plural(len(gaps), 'gap')} at step {gaps[0] + 1}."
        if subs:
            head += f" {_plural(len(subs), 'substitution')} at step {subs[0] + 1}."
        if args:
            head += f" {_plural(len(args), 'argument mismatch')} at step {args[0] + 1}."
    lines = [head, f"Verdict: {res.verdict}. Drift {res.drift:.2f} vs threshold "
                   f"{res.threshold:.2f} (noise floor p95 {res.floor_p95:.2f})."]
    if res.taxonomy:
        lines.append("Taxonomy: " + ", ".join(res.taxonomy))
    if res.violations:
        lines.append("Rule violations: " + ", ".join(res.violations))
    for i, col in enumerate(cols):
        if col["op"] == "match" and not col["mismatch"]:
            continue
        if col["op"] == "match":
            lines.append(f"  step {i + 1}: {col['g']} arguments differ: "
                         + ", ".join(col["mismatch"]))
        elif col["op"] == "sub":
            lines.append(f"  step {i + 1}: expected {col['g']}, got {col['c']}")
        elif col["op"] == "missing":
            lines.append(f"  step {i + 1}: missing {col['g']}")
        else:
            lines.append(f"  step {i + 1}: extra call {col['c']}")
    return "\n".join(lines)


def taxonomy_counts(results) -> dict:
    counts: Counter = Counter()
    for r in results:
        counts.update(r.taxonomy)
    return dict(sorted(counts.items()))
