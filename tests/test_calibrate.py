"""T6: noise calibration."""

import pytest
from helpers import st, tr

from trace_regress.calibrate import calibrate, choose_golden, generic_tolerance, percentile
from trace_regress.diff import diff_traces
from trace_regress.tasks import TASKS_BY_ID


def _identical(n=5):
    return [tr(st("a", x=1), st("b", y=2), tokens=100) for _ in range(n)]


def test_identical_runs_give_strict_tolerance():
    tol = calibrate(_identical(), margin=0.05)
    assert tol.required_tools == ("a", "b")
    assert tol.stable_orderings == (("a", "b"),)
    assert tol.volatile_fields == ()
    assert tol.floor_p95 == 0.0 and tol.threshold == pytest.approx(0.05)
    assert tol.floor_n == 10
    assert tol.max_calls == 3 and tol.max_tokens == 125  # ceil(2 * 1.25), ceil(100 * 1.25)


def test_field_varying_in_three_of_five_runs_is_volatile():
    values = [1, 1, 2, 3, 4]
    runs = [tr(st("a", x=v, y=0)) for v in values]
    tol = calibrate(runs)
    assert tol.volatile_fields == ("a.x",)
    # the volatile field no longer causes drift between two runs
    assert diff_traces(runs[0], runs[3], tol).verdict == "pass"


def test_tool_in_four_of_five_runs_is_required_but_three_is_not():
    runs = [tr(st("a"), st("b")) for _ in range(4)] + [tr(st("a"))]
    assert "b" in calibrate(runs).required_tools
    runs = [tr(st("a"), st("b")) for _ in range(3)] + [tr(st("a")), tr(st("a"))]
    assert "b" not in calibrate(runs).required_tools


def test_unstable_ordering_is_not_recorded():
    runs = [tr(st("a"), st("b")) for _ in range(3)] + [tr(st("b"), st("a")) for _ in range(2)]
    assert calibrate(runs).stable_orderings == ()


def test_noisy_runs_give_looser_threshold_than_strict():
    strict = calibrate(_identical())
    noisy_runs = [tr(st("a"), st("b")), tr(st("a")), tr(st("a"), st("b"), st("c")),
                  tr(st("a"), st("b")), tr(st("a"), st("c"))]
    noisy = calibrate(noisy_runs)
    assert noisy.floor_p95 > 0 and noisy.threshold > strict.threshold


def test_calibration_is_deterministic_and_needs_five_runs():
    runs = [tr(st("a", x=i % 2), st("b")) for i in range(6)]
    assert calibrate(runs) == calibrate(runs)
    with pytest.raises(ValueError):
        calibrate(_identical(4))


def test_matchers_and_volatile_seeds_are_kept():
    tol = calibrate(_identical(), matchers={"a.x": {"type": "ignore"}}, volatile=("b.z",))
    assert tol.matchers == {"a.x": {"type": "ignore"}} and "b.z" in tol.volatile_fields


def test_expected_error_path_from_runs():
    run = tr(st("s", status="error", err="e1"), st("r"))
    assert calibrate([run] * 5).expected_error_path == ("e1", "r")
    assert calibrate(_identical()).expected_error_path is None


def test_zero_step_runs_get_zero_call_budget():
    tol = calibrate([tr() for _ in range(5)])
    assert tol.max_calls == 0 and tol.max_tokens is None and tol.required_tools == ()


def test_choose_golden_picks_medoid_and_prefers_ok_runs():
    runs = [tr(st("a")), tr(st("a")), tr(st("a"), st("z"))]
    assert choose_golden(runs, calibrate(runs * 2)) in (0, 1)
    bad = tr(st("a"), status="budget_exceeded")
    assert choose_golden([bad, tr(st("a"))], calibrate(_identical())) == 1


def test_generic_tolerance_from_one_reference():
    task = TASKS_BY_ID["weather_ticket"]
    ref = tr(st("get_weather", city="Oslo"), st("ticket_create", title="x", priority="low"),
             tokens=60)
    tol = generic_tolerance(ref, task, margin=0.1)
    assert tol.stable_orderings == (("get_weather", "ticket_create"),)
    assert tol.threshold == 0.1 and "ticket_create.reference" in tol.volatile_fields


def test_percentile():
    assert percentile([], 95) == 0.0
    assert percentile([0, 1], 50) == 0.5
    assert percentile([0.0] * 9 + [1.0], 95) == pytest.approx(0.55)
