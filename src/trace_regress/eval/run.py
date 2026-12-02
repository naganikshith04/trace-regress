"""Evaluation harness.

    python -m trace_regress.eval.run --models qwen3:8b llama3.1:8b --runs 5 --out eval/results

Phase 1: stub-state pass rate per model (Wilson 95% intervals).
Phase 2: calibrate + approve goldens from the TUNING tasks only; self-vs-self noise floor.
Phase 3: detector quality on injected regressions/benign mutations (strict, final-output-only,
         tolerant); margin tuned on tuning tasks, headline numbers on held-out tasks.
Phase 4: cross-model drift of model B against model A's goldens.
Every number comes from recorded runs; nothing is simulated. Nothing is written if Ollama
is unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from trace_regress.agent import OllamaChat, ollama_reachable, ollama_url
from trace_regress.calibrate import calibrate, choose_golden, generic_tolerance
from trace_regress.diff import diff_traces, taxonomy_counts
from trace_regress.inject import inject_all
from trace_regress.tasks import HELDOUT_IDS, TASKS, TASKS_BY_ID, TUNING_IDS, scripted_client
from trace_regress.workflow import BASE_SEED, record_runs

MARGIN_GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
DETECTORS = ("strict_exact", "final_output_only", "tolerant_diff")


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _interval(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "lo": round(lo, 4), "hi": round(hi, 4)}


class OllamaBackend:
    def available(self) -> bool:
        return ollama_reachable()

    def check_model(self, model: str):
        try:
            import ollama

            info = ollama.Client(host=ollama_url()).show(model)
        except Exception:
            return f"model '{model}' is not pulled. Run `ollama pull {model}`."
        caps = getattr(info, "capabilities", None)
        if caps is None and isinstance(info, dict):
            caps = info.get("capabilities")
        if caps is not None and "tools" not in list(caps):
            return f"model '{model}' does not report the 'tools' capability."
        return None

    def client_for(self, model: str, task, i: int):
        return OllamaChat()


class FakeBackend:
    """Offline backend: each model name maps to a scripted behaviour variant."""

    def __init__(self, models: dict):
        self.models = models

    def available(self) -> bool:
        return True

    def check_model(self, model: str):
        return None if model in self.models else f"model '{model}' is not available."

    def client_for(self, model: str, task, i: int):
        variant = self.models[model]
        try:
            return scripted_client(task, variant)
        except ValueError:
            return scripted_client(task, "good")


def confusion(items) -> dict:
    tp = sum(1 for reg, alert in items if reg and alert)
    fn = sum(1 for reg, alert in items if reg and not alert)
    fp = sum(1 for reg, alert in items if not reg and alert)
    tn = sum(1 for reg, alert in items if not reg and not alert)

    def ratio(a, b):
        return round(a / b, 4) if b else None

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": len(items),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "false_alarm_rate": ratio(fp, fp + tn)}


def _f1(c: dict) -> float:
    p, r = c["precision"] or 0.0, c["recall"] or 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def _cases(trace, task):
    """(is_regression, trace) pairs: the unmodified run is a negative; mutations are labelled."""
    out = [(False, trace)]
    out += [(m.kind == "regression", m.trace) for m in inject_all(trace, task)]
    return out


def _alerts(detector: str, golden, tol, cand) -> bool:
    if detector == "strict_exact":
        return [(s.tool, s.args, s.status) for s in golden.steps] != [
            (s.tool, s.args, s.status) for s in cand.steps]
    if detector == "final_output_only":
        norm = lambda t: " ".join(t.final.split()).casefold()  # noqa: E731
        return cand.status != "ok" or norm(golden) != norm(cand)
    return diff_traces(golden, cand, tol).verdict != "pass"


def run_eval(backend, models, runs: int = 5, seed: int = BASE_SEED, temperature: float = 0.7,
             tasks=TASKS) -> dict:
    recorded = {m: {} for m in models}
    for m in models:
        for task in tasks:
            recorded[m][task.id] = record_runs(
                task, lambda i, m=m, t=task: backend.client_for(m, t, i), runs, m, seed=seed,
                temperature=temperature)

    phase1 = {}
    for m in models:
        per = {t.id: _interval(sum(r.success for r in recorded[m][t.id]), runs) for t in tasks}
        phase1[m] = {"overall": _interval(sum(v["k"] for v in per.values()), runs * len(tasks)),
                     "per_task": per}

    tuning = [t for t in tasks if t.split == "tuning"]
    heldout = [t for t in tasks if t.split == "heldout"]
    calibrated, goldens = {}, {}
    phase2 = {}
    for m in models:
        floors = {}
        for t in tuning:
            traces = [r.trace for r in recorded[m][t.id]]
            tol = calibrate(traces, matchers=t.matchers, volatile=t.volatile_fields,
                            min_runs=min(5, runs))
            calibrated[(m, t.id)] = tol
            goldens[(m, t.id)] = traces[choose_golden(traces, tol)]
            floors[t.id] = {"p95": tol.floor_p95, "mean": tol.floor_mean, "pairs": tol.floor_n}
        phase2[m] = {"noise_floor": floors,
                     "mean_p95": round(sum(f["p95"] for f in floors.values()) / len(floors), 4)
                     if floors else None}

    phase3 = {}
    for m in models:
        def collect(margin: float, group, use_calibrated: bool):
            by_det = {d: [] for d in DETECTORS}
            for t in group:
                traces = [r.trace for r in recorded[m][t.id] if r.success]
                if use_calibrated:
                    golden, base = goldens[(m, t.id)], calibrated[(m, t.id)]
                    tol = replace(base, threshold=round(base.floor_p95 + margin, 6))
                    pool = traces
                else:
                    if len(traces) < 2:
                        continue
                    golden = traces[0]
                    tol = generic_tolerance(golden, t, margin)
                    pool = traces[1:]
                for tr in pool:
                    for is_reg, cand in _cases(tr, t):
                        for d in DETECTORS:
                            by_det[d].append((is_reg, _alerts(d, golden, tol, cand)))
            return {d: confusion(v) for d, v in by_det.items()}

        sweep = {mg: collect(mg, tuning, True) for mg in MARGIN_GRID}
        best = max(MARGIN_GRID, key=lambda mg: (_f1(sweep[mg]["tolerant_diff"]), -mg))
        phase3[m] = {"tuned_margin": best, "tuning": sweep[best],
                     "heldout": collect(best, heldout, False)}

    phase4 = None
    if len(models) >= 2:
        a, b = models[0], models[1]
        rows, all_results = [], []
        for t in tasks:
            if t.split == "tuning":
                tol = calibrated[(a, t.id)]
                golden = goldens[(a, t.id)]
            else:
                ref = [r.trace for r in recorded[a][t.id] if r.success]
                if not ref:
                    continue
                golden = ref[0]
                tol = generic_tolerance(golden, t, phase3[a]["tuned_margin"])
            results = [diff_traces(golden, r.trace, tol) for r in recorded[b][t.id]]
            all_results += results
            rows.append({
                "task": t.id, "split": t.split, "runs": len(results),
                "mean_drift": round(sum(r.drift for r in results) / len(results), 4),
                "floor_p95": tol.floor_p95,
                "above_floor": sum(1 for r in results if r.drift > tol.floor_p95 + 1e-9),
                "failed": sum(1 for r in results if r.verdict != "pass"),
                "taxonomy": taxonomy_counts(results),
            })
        phase4 = {"model_a": a, "model_b": b, "per_task": rows,
                  "taxonomy_counts": taxonomy_counts(all_results)}

    return {
        "schema": 1,
        "meta": {"models": list(models), "runs_per_task": runs, "base_seed": seed,
                 "temperature": temperature, "tasks": len(tasks),
                 "tuning_tasks": [t.id for t in tuning], "heldout_tasks": [t.id for t in heldout],
                 "calibrated_tasks": sorted({tid for (_, tid) in calibrated}),
                 "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "phase1_pass_rate": phase1, "phase2_noise_floor": phase2,
        "phase3_detectors": phase3, "phase4_cross_model": phase4,
    }


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def render_md(res: dict) -> str:
    meta = res["meta"]
    n = meta["runs_per_task"]
    lines = ["# trace-regress evaluation results", "",
             f"Models: {', '.join(meta['models'])}. {meta['tasks']} tasks, N={n} runs per task "
             f"per model, temperature {meta['temperature']}, base seed {meta['base_seed']}. "
             f"Generated {meta['generated_at']}.", "",
             "## Phase 1: stub-state pass rate (Wilson 95% interval)", "",
             "| model | passed | runs | rate | 95% CI |", "|---|---|---|---|---|"]
    for m, v in res["phase1_pass_rate"].items():
        o = v["overall"]
        lines.append(f"| {m} | {o['k']} | {o['n']} | {_fmt(o['k'] / o['n'])} | "
                     f"{_fmt(o['lo'])} to {_fmt(o['hi'])} |")
    lines += ["", "## Phase 2: self-vs-self noise floor (tuning tasks, p95 pairwise drift)", "",
              "| model | mean of per-task p95 | pairs per task |", "|---|---|---|"]
    for m, v in res["phase2_noise_floor"].items():
        pairs = next(iter(v["noise_floor"].values()), {}).get("pairs", 0)
        lines.append(f"| {m} | {_fmt(v['mean_p95'])} | {pairs} |")
    lines += ["", "## Phase 3: detector quality (held-out tasks; margin tuned on tuning tasks)", "",
              "| model | detector | TP | FP | TN | FN | precision | recall | false-alarm rate |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m, v in res["phase3_detectors"].items():
        for d, c in v["heldout"].items():
            lines.append(f"| {m} | {d} | {c['tp']} | {c['fp']} | {c['tn']} | {c['fn']} | "
                         f"{_fmt(c['precision'])} | {_fmt(c['recall'])} | "
                         f"{_fmt(c['false_alarm_rate'])} |")
        lines.append(f"| {m} | (tuned margin) | {v['tuned_margin']} | | | | | | |")
    p4 = res["phase4_cross_model"]
    if p4:
        lines += ["", f"## Phase 4: drift of {p4['model_b']} against {p4['model_a']}'s goldens", "",
                  "| task | split | runs | mean drift | floor p95 | above floor | failed |",
                  "|---|---|---|---|---|---|---|"]
        for r in p4["per_task"]:
            lines.append(f"| {r['task']} | {r['split']} | {r['runs']} | {_fmt(r['mean_drift'])} | "
                         f"{_fmt(r['floor_p95'])} | {r['above_floor']}/{r['runs']} | "
                         f"{r['failed']}/{r['runs']} |")
        lines += ["", "Taxonomy counts: " + (", ".join(
            f"{k}={v}" for k, v in p4["taxonomy_counts"].items()) or "none")]
    return "\n".join(lines) + "\n"


def write_results(res: dict, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    (out / "results.md").write_text(render_md(res), encoding="utf-8")


def main(argv=None, backend=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trace_regress.eval.run")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args(argv)
    if args.runs < 5:
        print("error: --runs must be at least 5 so calibration has enough runs.",
              file=sys.stderr)
        return 2
    backend = backend or OllamaBackend()
    if not backend.available():
        print(f"error: Ollama is not reachable at {ollama_url()}. Start it with `ollama serve` "
              "and pull the models. Nothing was written.", file=sys.stderr)
        return 3
    for m in args.models:
        problem = backend.check_model(m)
        if problem:
            print(f"error: {problem} Nothing was written.", file=sys.stderr)
            return 3
    res = run_eval(backend, args.models, args.runs, args.seed, args.temperature)
    write_results(res, args.out)
    print(f"wrote {Path(args.out) / 'results.json'} and results.md")
    return 0


__all__ = ["HELDOUT_IDS", "TASKS_BY_ID", "TUNING_IDS", "main", "run_eval", "wilson"]

if __name__ == "__main__":
    sys.exit(main())
