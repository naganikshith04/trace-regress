"""T11: the evaluation harness, offline with scripted backends."""

import json

import pytest

from trace_regress.eval import run as ev
from trace_regress.tasks import HELDOUT_IDS, TASKS, TUNING_IDS


def test_wilson_interval_on_known_values():
    lo, hi = ev.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = ev.wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = ev.wilson(10, 10)
    assert hi == pytest.approx(1.0, abs=1e-9) and lo == pytest.approx(0.7225, abs=1e-3)
    assert ev.wilson(0, 0) == (0.0, 1.0)


def test_confusion_metrics():
    c = ev.confusion([(True, True), (True, False), (False, True), (False, False), (False, False)])
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 1, 1, 2)
    assert c["precision"] == 0.5 and c["recall"] == 0.5
    assert c["false_alarm_rate"] == pytest.approx(0.3333, abs=1e-3)
    assert ev.confusion([])["precision"] is None


@pytest.fixture(scope="module")
def results():
    backend = ev.FakeBackend({"fake-a": "good", "fake-b": "extra_call"})
    return ev.run_eval(backend, ["fake-a", "fake-b"], runs=5)


def test_output_schema_and_sample_sizes(results):
    assert results["schema"] == 1
    meta = results["meta"]
    assert meta["runs_per_task"] == 5 and meta["tasks"] == 12
    p1 = results["phase1_pass_rate"]["fake-a"]
    assert p1["overall"]["n"] == 60 and p1["overall"]["k"] == 60
    assert set(p1["per_task"]) == {t.id for t in TASKS}
    assert p1["overall"]["lo"] < p1["overall"]["hi"] == 1.0
    json.dumps(results)  # serializable
    md = ev.render_md(results)
    assert "Wilson" in md and "N=5" in md and "fake-a" in md


def test_held_out_tasks_never_feed_calibration(results):
    meta = results["meta"]
    assert set(meta["calibrated_tasks"]) == set(TUNING_IDS)
    assert not set(meta["calibrated_tasks"]) & set(HELDOUT_IDS)
    floors = results["phase2_noise_floor"]["fake-a"]["noise_floor"]
    assert set(floors) == set(TUNING_IDS)
    assert all(f["pairs"] == 10 for f in floors.values())


def test_detector_phase_reports_counts_on_heldout(results):
    ph3 = results["phase3_detectors"]["fake-a"]
    assert ph3["tuned_margin"] in ev.MARGIN_GRID
    held = ph3["heldout"]
    assert set(held) == set(ev.DETECTORS)
    tol = held["tolerant_diff"]
    assert tol["tp"] > 0 and tol["n"] > 0
    assert tol["recall"] == 1.0 and tol["false_alarm_rate"] == 0.0
    assert held["strict_exact"]["false_alarm_rate"] > 0  # strict flags benign rewording
    assert held["final_output_only"]["recall"] < tol["recall"]


def test_cross_model_table_flags_drift_above_floor(results):
    p4 = results["phase4_cross_model"]
    assert p4["model_a"] == "fake-a" and p4["model_b"] == "fake-b"
    rows = {r["task"]: r for r in p4["per_task"]}
    assert rows["weather_paris"]["above_floor"] == 5 and rows["weather_paris"]["failed"] == 5
    assert rows["chat_irrelevant"]["failed"] == 0
    assert p4["taxonomy_counts"]["extra_calls"] > 0


def test_main_writes_files_with_fake_backend(tmp_path):
    out = tmp_path / "res"
    code = ev.main(["--models", "fake-a", "--runs", "5", "--out", str(out)],
                   backend=ev.FakeBackend({"fake-a": "good"}))
    assert code == 0
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert data["phase4_cross_model"] is None
    assert (out / "results.md").exists()


def test_clean_exit_when_ollama_unreachable_and_nothing_written(tmp_path, capsys):
    class Down:
        def available(self):
            return False

    out = tmp_path / "res"
    assert ev.main(["--models", "x", "--out", str(out)], backend=Down()) == 3
    assert "not reachable" in capsys.readouterr().err
    assert not out.exists()


def test_unpulled_model_and_too_few_runs(tmp_path, capsys):
    backend = ev.FakeBackend({"a": "good"})
    assert ev.main(["--models", "zzz", "--out", str(tmp_path / "o")], backend=backend) == 3
    assert "not available" in capsys.readouterr().err
    assert ev.main(["--models", "a", "--runs", "2", "--out", str(tmp_path / "o")],
                   backend=backend) == 2
    assert not (tmp_path / "o").exists()


@pytest.mark.live
def test_live_one_task_on_a_real_model():
    from trace_regress.agent import ollama_reachable, run_task
    from trace_regress.agent import OllamaChat
    from trace_regress.tasks import TASKS_BY_ID
    import os

    assert ollama_reachable()
    model = os.environ.get("TRACE_REGRESS_MODEL", "qwen3:8b")
    run = run_task(TASKS_BY_ID["weather_paris"], OllamaChat(), model=model)
    assert run.result.status in ("ok", "budget_exceeded")
