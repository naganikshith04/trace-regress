"""trace-regress command line: record, diff, approve, export, import, compare, report."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from trace_regress.agent import OllamaChat, ollama_reachable, ollama_url
from trace_regress.diff import diff_traces
from trace_regress.report import (
    ascii_strand,
    fake_groups,
    store_groups,
    write_report,
)
from trace_regress.store import GoldenExists, Store, new_run_id
from trace_regress.tasks import TASKS, TASKS_BY_ID, VARIANTS, scripted_client
from trace_regress.workflow import (
    MIN_RUNS,
    approve_golden,
    build_golden,
    cross_model_rows,
    record_runs,
    task_hashes,
)

EXIT_OK, EXIT_REGRESSION, EXIT_USAGE, EXIT_ENV = 0, 1, 2, 3


class CliError(Exception):
    def __init__(self, message: str, code: int = EXIT_USAGE):
        super().__init__(message)
        self.code = code


class Out:
    """Writes text; adds ANSI colour only for a tty with NO_COLOR unset."""

    def __init__(self, stream):
        self.stream = stream
        isatty = getattr(stream, "isatty", lambda: False)
        self.color = bool(isatty()) and not os.environ.get("NO_COLOR")

    def paint(self, text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.color else text

    def line(self, text: str = "") -> None:
        self.stream.write(text + "\n")

    def verdict(self, verdict: str) -> str:
        tag = {"pass": ("[PASS]", "32"), "fail": ("[FAIL]", "31"), "n/a": ("[N/A ]", "33")}
        label, code = tag.get(verdict, (f"[{verdict}]", "0"))
        return self.paint(label, code)

    def table(self, headers, rows) -> None:
        cells = [[str(c) for c in r] for r in rows]
        widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h)
                  for i, h in enumerate(headers)]
        self.line("  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip())
        for r in cells:
            self.line("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())


def _task(task_id: str):
    if task_id not in TASKS_BY_ID:
        raise CliError(f"Unknown task '{task_id}'. Known tasks: "
                       + ", ".join(t.id for t in TASKS))
    return TASKS_BY_ID[task_id]


def _db(args) -> Store:
    path = args.db or os.environ.get("TRACE_REGRESS_DB") or ".trace_regress/store.db"
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return Store(path)


def _factory(args, task):
    if getattr(args, "fake", False):
        return lambda i: scripted_client(task, args.fake_variant)
    if not ollama_reachable():
        raise CliError(f"Ollama is not reachable at {ollama_url()}. Start it with `ollama serve`, "
                       "set TRACE_REGRESS_OLLAMA_URL, or use --fake for the scripted client.",
                       EXIT_ENV)
    return lambda i: OllamaChat()


def cmd_record(args, out: Out, stdin) -> int:
    task = _task(args.task)
    if args.runs < 1:
        raise CliError("--runs must be at least 1")
    store = _db(args)
    run_id = new_run_id()
    runs = record_runs(task, _factory(args, task), args.runs, args.model, seed=args.seed,
                       temperature=args.temperature)
    rows = []
    for i, r in enumerate(runs):
        store.save_run(run_id, task.id, args.model, i, r.trace, r.result.status)
        rows.append([i, r.result.status, len(r.trace.steps), r.trace.total_tokens,
                     "yes" if r.success else "no"])
    out.table(["run", "status", "steps", "tokens", "success"], rows)
    out.line(f"recorded {len(runs)} run(s) for {task.id} / {args.model} as {run_id}")
    store.close()
    return EXIT_OK


def cmd_diff(args, out: Out, stdin) -> int:
    task = _task(args.task)
    store = _db(args)
    golden = store.load_golden(task.id, args.model)
    if golden is None:
        raise CliError(f"Golden missing for task {task.id}. Run `trace-regress approve --task "
                       f"{task.id} --model {args.model}` after recording runs.")
    cand = store.latest_run(task.id, args.model)
    if cand is None:
        raise CliError(f"No recorded run for {task.id} / {args.model}. Run `trace-regress record "
                       f"--task {task.id} --model {args.model}` first.")
    stale = store.stale_reasons(task.id, args.model, **task_hashes(task))
    if stale:
        out.line("warning: golden is stale (" + ", ".join(stale) + "); re-approve it.")
    res = diff_traces(golden.trace, cand, golden.tolerance)
    out.line(f"{out.verdict(res.verdict)} {task.id} / {args.model}")
    out.line(res.text)
    out.line()
    out.line(ascii_strand(res))
    store.close()
    return EXIT_OK if res.verdict == "pass" else EXIT_REGRESSION


def cmd_approve(args, out: Out, stdin) -> int:
    task = _task(args.task)
    store = _db(args)
    run_id = args.runs_from or store.latest_run_id(task.id, args.model)
    if not run_id:
        raise CliError(f"No recorded runs for {task.id} / {args.model}. "
                       "Run `trace-regress record` first.")
    traces = store.load_runs(run_id)
    if len(traces) < MIN_RUNS:
        raise CliError(f"Run set {run_id} has {len(traces)} run(s); calibration needs at least "
                       f"{MIN_RUNS}. Record more with --runs {MIN_RUNS}.")
    golden, tol = build_golden(task, traces)
    out.line(f"candidate golden for {task.id} / {args.model} from {run_id} ({len(traces)} runs)")
    out.line("steps: " + (" -> ".join(s.tool for s in golden.steps) or "(no tool calls)"))
    out.line(f"required tools: {', '.join(tol.required_tools) or '-'}")
    out.line(f"volatile fields: {', '.join(tol.volatile_fields) or '-'}")
    out.line(f"budgets: max_calls={tol.max_calls} max_tokens={tol.max_tokens}")
    out.line(f"noise floor p95={tol.floor_p95:.3f} over {tol.floor_n} pairs; "
             f"pass threshold={tol.threshold:.3f}")
    existing = store.load_golden(task.id, args.model)
    if existing:
        res = diff_traces(existing.trace, golden, existing.tolerance)
        out.line("diff against the current golden:")
        out.line(res.text)
        out.line(ascii_strand(res))
    if not args.yes:
        out.stream.write("Approve this golden? Type y to confirm: ")
        out.stream.flush()
        if stdin.readline().strip().lower() != "y":
            out.line("Not approved. Nothing was written.")
            return EXIT_REGRESSION
    approve_golden(store, task, args.model, traces, replace_existing=True)
    out.line(f"approved golden for {task.id} / {args.model}")
    store.close()
    return EXIT_OK


def cmd_export(args, out: Out, stdin) -> int:
    store = _db(args)
    text = store.export_goldens()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        out.line(f"wrote {args.out}")
    else:
        out.stream.write(text)
    store.close()
    return EXIT_OK


def cmd_import(args, out: Out, stdin) -> int:
    path = Path(args.file)
    if not path.exists():
        raise CliError(f"File not found: {path}")
    store = _db(args)
    try:
        n = store.import_goldens(path.read_text(encoding="utf-8"), replace=args.replace)
    except GoldenExists as exc:
        raise CliError(f"{exc}. Use --replace to overwrite.") from exc
    except (ValueError, KeyError) as exc:
        raise CliError(f"Not a valid golden export: {exc}") from exc
    out.line(f"imported {n} golden(s)")
    store.close()
    return EXIT_OK


def cmd_compare(args, out: Out, stdin) -> int:
    if len(args.models) != 2:
        raise CliError("--models takes exactly two model names: A (golden) and B (candidate)")
    a, b = args.models
    store = _db(args)
    ids = [args.task] if args.task else [t.id for t in TASKS]
    for tid in ids:
        _task(tid)
    rows = cross_model_rows(store, ids, a, b)
    if args.json:
        out.line(json.dumps([{k: v for k, v in r.items() if k != "result"} for r in rows],
                            indent=2, sort_keys=True))
    else:
        table = []
        for r in rows:
            table.append([r["task"], {"pass": "[PASS]", "fail": "[FAIL]"}.get(r["verdict"], "[N/A ]"),
                          "-" if r["drift"] is None else f"{r['drift']:.2f}",
                          "-" if r["floor_p95"] is None else f"{r['floor_p95']:.2f}",
                          {None: "-", True: "yes", False: "no"}[r["above_floor"]],
                          ",".join(r["taxonomy"]) or r["note"] or "-"])
        out.table(["task", "verdict", "drift", "floor_p95", "above_floor", "taxonomy"], table)
    if args.mark_ok:
        for r in rows:
            if r["verdict"] == "pass":
                store.mark_cross_model_ok(r["task"], a, b)
    store.close()
    return EXIT_OK if all(r["verdict"] == "pass" for r in rows) else EXIT_REGRESSION


def cmd_report(args, out: Out, stdin) -> int:
    if args.fake:
        groups = fake_groups()
        source = "scripted demo (--fake): runs from the scripted client, not a real model"
    else:
        if not args.models:
            raise CliError("Pass --models M [M ...] (the first model owns the goldens) or --fake.")
        store = _db(args)
        ids = [args.task] if args.task else [t.id for t in TASKS]
        groups = store_groups(store, ids, args.models)
        source = "recorded runs: " + ", ".join(args.models)
        store.close()
    path = write_report(args.out, groups, source)
    out.line(f"wrote {path} ({len(groups)} task(s))")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=None, help="SQLite store (default: $TRACE_REGRESS_DB)")
    default_model = os.environ.get("TRACE_REGRESS_MODEL", "qwen3:8b")
    p = argparse.ArgumentParser(
        prog="trace-regress",
        description="Catch regressions in a local LLM agent by diffing tool-call traces "
                    "against approved golden runs. Exit codes: 0 pass, 1 regression, "
                    "2 usage error, 3 environment error.")
    sub = p.add_subparsers(dest="cmd", metavar="{record,diff,approve,export,import,compare,report}")

    r = sub.add_parser("record", parents=[common], help="run the agent N times and save the runs")
    r.add_argument("--task", required=True)
    r.add_argument("--model", default=default_model)
    r.add_argument("--runs", type=int, default=5)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--temperature", type=float, default=0.2)
    r.add_argument("--fake", action="store_true", help="use the scripted client (no Ollama)")
    r.add_argument("--fake-variant", choices=VARIANTS, default="good")
    r.set_defaults(func=cmd_record)

    d = sub.add_parser("diff", parents=[common], help="compare the latest run to the golden")
    d.add_argument("--task", required=True)
    d.add_argument("--model", default=default_model)
    d.set_defaults(func=cmd_diff)

    a = sub.add_parser("approve", parents=[common], help="calibrate and approve a golden")
    a.add_argument("--task", required=True)
    a.add_argument("--model", default=default_model)
    a.add_argument("--runs-from", default=None, help="run set id (default: latest)")
    a.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a.set_defaults(func=cmd_approve)

    e = sub.add_parser("export", parents=[common], help="write goldens as sorted JSON")
    e.add_argument("--out", default=None)
    e.set_defaults(func=cmd_export)

    i = sub.add_parser("import", parents=[common], help="load goldens from a JSON export")
    i.add_argument("--file", required=True)
    i.add_argument("--replace", action="store_true")
    i.set_defaults(func=cmd_import)

    c = sub.add_parser("compare", parents=[common], help="drift of model B against A's goldens")
    c.add_argument("--models", nargs="+", required=True, metavar="MODEL")
    c.add_argument("--task", default=None)
    c.add_argument("--json", action="store_true")
    c.add_argument("--mark-ok", action="store_true", help="record passing tasks as cross-model ok")
    c.set_defaults(func=cmd_compare)

    rp = sub.add_parser("report", parents=[common], help="write the self-contained HTML report")
    rp.add_argument("--out", default="report.html")
    rp.add_argument("--models", nargs="+", default=None)
    rp.add_argument("--task", default=None)
    rp.add_argument("--fake", action="store_true", help="build from the scripted client")
    rp.set_defaults(func=cmd_report)
    return p


def main(argv=None, out=None, stdin=None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_USAGE
    stream = Out(out or sys.stdout)
    try:
        return args.func(args, stream, stdin or sys.stdin)
    except CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except GoldenExists as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def console_main() -> None:
    sys.exit(main())


if __name__ == "__main__":
    console_main()
