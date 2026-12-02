"""pytest plugin: ``trace_regress`` fixture, ``@pytest.mark.golden`` and the --tr-* options."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from trace_regress.agent import OllamaChat, run_task
from trace_regress.diff import diff_traces, match_rate
from trace_regress.invariants import aggregate, run_invariants
from trace_regress.report import ascii_strand
from trace_regress.store import Store
from trace_regress.workflow import (
    BASE_SEED,
    MIN_RUNS,
    approve_golden,
    inv_context,
    record_runs,
    task_hashes,
)


def _ci_active() -> bool:
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


def pytest_addoption(parser):
    group = parser.getgroup("trace-regress", "golden-trace regression testing")
    group.addoption("--tr-db", default=None,
                    help="SQLite store (default: <rootdir>/.trace_regress/store.db)")
    group.addoption("--tr-update-golden", action="store_true", default=False,
                    help="re-record and approve goldens (explicit; refused when CI is set)")
    group.addoption("--tr-force", action="store_true", default=False,
                    help="allow --tr-update-golden even when the CI environment variable is set")
    group.addoption("--tr-model", default=None,
                    help="model name that keys the goldens (default: $TRACE_REGRESS_MODEL)")
    group.addoption("--tr-golden-file", default=None,
                    help="golden export JSON imported into the store when a golden is missing")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "golden(task_id, runs=3, min_pass=2): diff agent runs against a golden trace")
    config.addinivalue_line(
        "markers", "live: needs a running local Ollama (skipped unless TRACE_REGRESS_LIVE=1)")
    if config.getoption("tr_update_golden") and _ci_active() and not config.getoption("tr_force"):
        raise pytest.UsageError(
            "Refusing --tr-update-golden: the CI environment variable is set. "
            "Pass --tr-force as well if you really mean to rewrite goldens.")


@pytest.fixture(scope="session")
def tr_store(request):
    cfg = request.config
    raw = cfg.getoption("tr_db") or os.environ.get("TRACE_REGRESS_DB")
    path = Path(raw) if raw else Path(cfg.rootpath) / ".trace_regress" / "store.db"
    if str(raw) != ":memory:":
        if not path.is_absolute():
            path = Path(cfg.rootpath) / path
        path.parent.mkdir(parents=True, exist_ok=True)
    store = Store(path if str(raw) != ":memory:" else ":memory:")
    gfile = cfg.getoption("tr_golden_file")
    if gfile:
        gpath = Path(gfile)
        if not gpath.is_absolute():
            gpath = Path(cfg.rootpath) / gpath
        if gpath.exists():
            store.import_goldens(gpath.read_text(encoding="utf-8"), skip_existing=True)
    yield store
    store.close()


class TraceRegress:
    def __init__(self, store, task_id, model, runs, min_pass, update):
        self.store, self.task_id, self.model = store, task_id, model
        self.runs, self.min_pass, self.update = runs, min_pass, update

    def check(self, task, client_factory=None, *, runs=None, min_pass=None,
              fallback_match_rate=None) -> None:
        runs = runs or self.runs
        min_pass = min_pass or self.min_pass
        factory = client_factory or (lambda i: OllamaChat())
        if self.update:
            traces = [r.trace for r in record_runs(task, factory, max(runs, MIN_RUNS), self.model)]
            approve_golden(self.store, task, self.model, traces, task_id=self.task_id,
                           approved_by="--tr-update-golden", replace_existing=True)
            return
        golden = self.store.load_golden(self.task_id, self.model)
        if golden is None:
            pytest.fail(f"Golden missing for task {self.task_id}. Run `trace-regress approve`.",
                        pytrace=False)
        stale = self.store.stale_reasons(self.task_id, self.model, **task_hashes(task))
        if stale:
            pytest.fail(f"Golden for task {self.task_id} is stale ({', '.join(stale)}). "
                        "Re-approve it with `trace-regress approve`.", pytrace=False)
        ctx = inv_context(task)
        passed, reports = 0, []
        for i in range(runs):
            tr = run_task(task, factory(i), model=self.model, seed=BASE_SEED + i)
            inv = run_invariants(tr.trace, ctx)
            inv_status = aggregate(inv)
            res = diff_traces(golden.trace, tr.trace, golden.tolerance)
            ok = inv_status != "fail" and res.verdict == "pass" and tr.success
            if (not ok and fallback_match_rate is not None and inv_status != "fail"
                    and match_rate(res) >= fallback_match_rate):
                ok = True
            if ok:
                passed += 1
                continue
            lines = [f"run {i + 1}/{runs}: FAIL"]
            if not tr.success:
                lines.append(f"  stub-state success check failed (run status {tr.result.status})")
            for r in inv:
                if r.status == "fail":
                    lines.append(f"  invariant {r.name}: {r.reason}")
            lines += ["  " + ln for ln in res.text.splitlines()]
            lines += ["  " + ln for ln in ascii_strand(res).splitlines()]
            lines.append(f"  drift {res.drift:.2f} vs noise floor p95 {res.floor_p95:.2f} "
                         f"(pass threshold {res.threshold:.2f}, {golden.tolerance.floor_n} "
                         "pairs measured when approved)")
            reports.append("\n".join(lines))
        if passed < min_pass:
            head = (f"{self.task_id}: {passed}/{runs} runs passed (min_pass={min_pass}) "
                    f"against the golden for model '{self.model}'.")
            pytest.fail(head + "\n" + "\n".join(reports), pytrace=False)


@pytest.fixture(name="trace_regress")
def trace_regress_fixture(request, tr_store):
    marker = request.node.get_closest_marker("golden")
    if marker is None or not marker.args:
        pytest.fail("mark the test with @pytest.mark.golden('task_id', runs=3, min_pass=2)",
                    pytrace=False)
    cfg = request.config
    model = cfg.getoption("tr_model") or os.environ.get("TRACE_REGRESS_MODEL", "qwen3:8b")
    return TraceRegress(tr_store, str(marker.args[0]), model,
                        int(marker.kwargs.get("runs", 3)), int(marker.kwargs.get("min_pass", 2)),
                        bool(cfg.getoption("tr_update_golden")))
