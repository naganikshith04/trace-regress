"""T8: the pytest plugin, exercised through pytester with the scripted client."""

import pytest
from helpers import make_golden_db

from trace_regress.store import Store

SRC = '''
import pytest
from trace_regress.tasks import TASKS_BY_ID, scripted_client

TASK = TASKS_BY_ID["weather_paris"]

@pytest.mark.golden("weather_paris", runs=3, min_pass=2)
def test_weather(trace_regress):
    trace_regress.check(TASK, client_factory=lambda i: scripted_client(TASK, VARIANT))
'''


def _args(db):
    return ["--tr-db", str(db), "--tr-model", "fake", "-p", "trace_regress.plugin",
            "-p", "no:cacheprovider"]


def test_passes_against_approved_golden(pytester, tmp_path):
    db = tmp_path / "g.db"
    make_golden_db(db).close()
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    result = pytester.runpytest(*_args(db))
    result.assert_outcomes(passed=1)


def test_fails_with_readable_diff_after_regression(pytester, tmp_path):
    db = tmp_path / "g.db"
    make_golden_db(db).close()
    pytester.makepyfile(SRC.replace("VARIANT", '"skip_tools"'))
    result = pytester.runpytest(*_args(db))
    result.assert_outcomes(failed=1)
    out = result.stdout.str()
    assert "missed_calls" in out and "Matched 0/1" in out and "noise floor" in out
    assert "legend:" in out and "0/3 runs passed" in out


def test_missing_golden_message(pytester, tmp_path):
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    result = pytester.runpytest(*_args(tmp_path / "empty.db"))
    result.assert_outcomes(failed=1)
    assert "Golden missing for task weather_paris. Run `trace-regress approve`." in \
        result.stdout.str()


def test_one_flaky_run_in_three_is_tolerated(pytester, tmp_path):
    db = tmp_path / "g.db"
    make_golden_db(db).close()
    pytester.makepyfile(SRC.replace("VARIANT", '"skip_tools" if i == 1 else "good"'))
    result = pytester.runpytest(*_args(db))
    result.assert_outcomes(passed=1)


def test_two_flaky_runs_fail_min_pass(pytester, tmp_path):
    db = tmp_path / "g.db"
    make_golden_db(db).close()
    pytester.makepyfile(SRC.replace("VARIANT", '"skip_tools" if i != 0 else "good"'))
    pytester.runpytest(*_args(db)).assert_outcomes(failed=1)


def test_never_writes_golden_without_flag(pytester, tmp_path):
    db = tmp_path / "g.db"
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    pytester.runpytest(*_args(db)).assert_outcomes(failed=1)
    store = Store(db)
    assert store.list_goldens() == []
    store.close()


def test_update_golden_refused_under_ci(pytester, tmp_path, monkeypatch):
    monkeypatch.setenv("CI", "1")
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    result = pytester.runpytest(*_args(tmp_path / "g.db"), "--tr-update-golden")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "Refusing --tr-update-golden" in result.stderr.str()


def test_update_golden_with_force_under_ci_and_without_ci(pytester, tmp_path, monkeypatch):
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    monkeypatch.setenv("CI", "1")
    db = tmp_path / "g.db"
    pytester.runpytest(*_args(db), "--tr-update-golden", "--tr-force").assert_outcomes(passed=1)
    store = Store(db)
    assert store.load_golden("weather_paris", "fake") is not None
    store.close()
    monkeypatch.delenv("CI")
    db2 = tmp_path / "g2.db"
    pytester.runpytest(*_args(db2), "--tr-update-golden").assert_outcomes(passed=1)


def test_stale_golden_fails_with_reason(pytester, tmp_path):
    db = tmp_path / "g.db"
    store = make_golden_db(db)
    store.conn.execute("UPDATE golden SET prompt_hash = 'old'")
    store.conn.commit()
    store.close()
    pytester.makepyfile(SRC.replace("VARIANT", '"good"'))
    result = pytester.runpytest(*_args(db))
    result.assert_outcomes(failed=1)
    assert "stale (prompt hash changed)" in result.stdout.str()


def test_marker_is_required(pytester, tmp_path):
    pytester.makepyfile("def test_x(trace_regress):\n    pass\n")
    result = pytester.runpytest(*_args(tmp_path / "g.db"))
    assert "mark the test with" in result.stdout.str()
