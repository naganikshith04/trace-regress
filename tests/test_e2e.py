"""T14: end-to-end offline flow plus the example project."""

import os
import subprocess
import sys
import time
from pathlib import Path

from trace_regress.diff import diff_traces
from trace_regress.invariants import aggregate, run_invariants
from trace_regress.store import Store
from trace_regress.tasks import TASKS_BY_ID, scripted_client
from trace_regress.workflow import (
    approve_golden,
    cross_model_rows,
    inv_context,
    record_runs,
)

ROOT = Path(__file__).parents[1]


def _record(store, task, model, variant, n):
    runs = record_runs(task, lambda i: scripted_client(task, variant), n, model)
    for i, r in enumerate(runs):
        store.save_run(f"{model}-{variant}", task.id, model, i, r.trace, r.result.status)
    return runs


def test_record_calibrate_approve_pass_then_regress_then_cross_model(tmp_path):
    store = Store(tmp_path / "e2e.db")
    task = TASKS_BY_ID["weather_two"]

    # 1. record, calibrate, approve
    runs = _record(store, task, "model-a", "good", 5)
    approve_golden(store, task, "model-a", [r.trace for r in runs], approved_by="e2e")
    golden = store.load_golden(task.id, "model-a")
    assert golden.tolerance.floor_n == 10 and golden.tolerance.required_tools == ("get_weather",)

    verdicts = []
    # 2. a healthy run passes (invariants first, then the golden diff)
    healthy = record_runs(task, lambda i: scripted_client(task), 1, "model-a")[0].trace
    assert aggregate(run_invariants(healthy, inv_context(task))) == "pass"
    verdicts.append(diff_traces(golden.trace, healthy, golden.tolerance))

    # 3. an injected regression fails with the right taxonomy and leaves the DB untouched
    before = store.export_goldens()
    broken = record_runs(task, lambda i: scripted_client(task, "skip_tools"), 1, "model-a")[0]
    verdicts.append(diff_traces(golden.trace, broken.trace, golden.tolerance))
    assert store.export_goldens() == before

    assert [v.verdict for v in verdicts] == ["pass", "fail"]
    assert "missed_calls" in verdicts[1].taxonomy

    # 4. swap in scripted "model B": cross-model drift above the noise floor
    _record(store, task, "model-b", "extra_call", 5)
    rows = cross_model_rows(store, [task.id, "no_such_task"], "model-a", "model-b")
    row = rows[0]
    assert row["verdict"] == "fail" and row["above_floor"] is True
    assert row["drift"] > row["floor_p95"] and "extra_calls" in row["taxonomy"]
    assert rows[1]["verdict"] == "n/a" and "no golden" in rows[1]["note"]
    assert store.export_goldens() == before
    store.close()


def test_example_project_passes_offline_and_goldens_stay_byte_identical(tmp_path):
    golden_file = ROOT / "examples" / "goldens.json"
    before = golden_file.read_bytes()
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "TRACE_REGRESS_DB")}
    start = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "examples", "-p", "no:cacheprovider", "-q",
         "--tr-db", str(tmp_path / "ex.db")],
        cwd=ROOT, capture_output=True, text=True, timeout=120, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "3 passed" in proc.stdout
    assert time.time() - start < 60
    assert golden_file.read_bytes() == before
