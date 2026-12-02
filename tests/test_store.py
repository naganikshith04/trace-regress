"""T4: SQLite store."""

import json
import sqlite3
import threading

import pytest

from trace_regress.schema import NormTrace, Step, Tolerance
from trace_regress.store import ApprovalRequired, GoldenExists, Store

TRACE = NormTrace(steps=(Step("get_weather", {"city": "Paris"}, tokens=5),), total_tokens=9)
TOL = Tolerance(required_tools=("get_weather",), threshold=0.1)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


def test_round_trip_and_utc_timestamp(store):
    store.save_golden("t1", "m", TRACE, TOL, approve=True, prompt_hash="p", tool_schema_hash="s")
    g = store.load_golden("t1", "m")
    assert g.trace == TRACE and g.tolerance == TOL
    assert g.approved_at.endswith("+00:00")


def test_migration_from_version_zero(tmp_path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    raw.close()
    s = Store(path)
    assert s.user_version == 1
    tables = {r[0] for r in s.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"golden", "runs", "cross_model_ok"} <= tables
    assert s.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    s.close()
    Store(path).close()  # reopening a migrated db is a no-op


def test_refuses_write_without_approve_and_silent_overwrite(store):
    with pytest.raises(ApprovalRequired):
        store.save_golden("t1", "m", TRACE, TOL)
    assert store.load_golden("t1", "m") is None
    store.save_golden("t1", "m", TRACE, TOL, approve=True)
    with pytest.raises(GoldenExists):
        store.save_golden("t1", "m", TRACE, TOL, approve=True)
    store.save_golden("t1", "m", TRACE, Tolerance(threshold=0.3), approve=True, replace=True)
    assert store.load_golden("t1", "m").tolerance.threshold == 0.3


def test_per_model_rows_for_one_task(store):
    store.save_golden("t1", "a", TRACE, TOL, approve=True)
    store.save_golden("t1", "b", TRACE, TOL, approve=True)
    assert [g.model_family for g in store.list_goldens()] == ["a", "b"]


def test_staleness_after_schema_hash_change(store):
    store.save_golden("t1", "m", TRACE, TOL, approve=True, prompt_hash="p1",
                      tool_schema_hash="s1", model_digest="d1")
    assert not store.is_stale("t1", "m", prompt_hash="p1", tool_schema_hash="s1",
                              model_digest="d1")
    assert store.stale_reasons("t1", "m", tool_schema_hash="s2") == ["tool schema hash changed"]
    assert store.is_stale("t1", "m", prompt_hash="other")
    assert store.is_stale("t1", "m", model_digest="d2")
    assert store.stale_reasons("missing", "m") == ["golden missing"]


def test_injection_looking_task_id_is_stored_safely(store):
    evil = "x'; DROP TABLE golden;--"
    store.save_golden(evil, "m", TRACE, TOL, approve=True)
    assert store.load_golden(evil, "m").task_id == evil
    store.save_run("r1", evil, "m", 0, TRACE, "ok")
    assert store.latest_run_id(evil, "m") == "r1"
    assert store.load_golden("other", "m") is None


def test_export_import_round_trip_is_sorted_and_stable(store, tmp_path):
    store.save_golden("b", "m", TRACE, TOL, approve=True)
    store.save_golden("a", "m", TRACE, TOL, approve=True)
    text = store.export_goldens()
    assert [g["task_id"] for g in json.loads(text)] == ["a", "b"]
    assert text.endswith("\n") and "\n  " in text
    other = Store(tmp_path / "o.db")
    assert other.import_goldens(text) == 2
    assert other.export_goldens() == text
    with pytest.raises(GoldenExists):
        other.import_goldens(text)
    assert other.import_goldens(text, skip_existing=True) == 0
    assert other.import_goldens(text, replace=True) == 2
    other.close()


def test_import_rejects_bad_input(store):
    with pytest.raises(ValueError):
        store.import_goldens('{"not": "a list"}')
    with pytest.raises(ValueError):
        store.import_goldens(json.dumps([{"schema_ver": 99}]))


def test_runs_batches_and_cross_model(store):
    for i in range(3):
        store.save_run("r1", "t", "m", i, TRACE, "ok")
    store.save_run("r2", "t", "m", 0, NormTrace(), "ok")
    assert store.latest_run_id("t", "m") == "r2"
    assert len(store.load_runs("r1")) == 3
    assert store.latest_run("t", "m") == NormTrace()
    assert store.latest_run("zzz", "m") is None
    assert not store.is_cross_model_ok("t", "a", "b")
    store.mark_cross_model_ok("t", "a", "b")
    store.mark_cross_model_ok("t", "a", "b")
    assert store.is_cross_model_ok("t", "a", "b")


def test_concurrent_reader_during_writes(tmp_path):
    path = tmp_path / "c.db"
    Store(path).close()
    errors = []

    def writer():
        try:
            s = Store(path)
            for i in range(60):
                s.save_run("w", "t", "m", i, TRACE, "ok")
            s.close()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            s = Store(path)
            for _ in range(60):
                s.latest_run("t", "m")
                s.list_goldens()
            s.close()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
