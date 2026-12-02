"""T5: table-driven diff engine tests."""

import time

import pytest
from helpers import st, tr

from trace_regress.diff import (
    UnsafePattern,
    align,
    compile_safe,
    diff_traces,
    match_rate,
    match_value,
    render_text,
)
from trace_regress.schema import Tolerance

IGN = {"type": "ignore"}


def T(**kw):
    return Tolerance(**kw)


CASES = [
    # id, golden, candidate, tolerance, verdict, labels (subset), first_divergence
    ("identical", tr(st("a", x=1)), tr(st("a", x=1)), T(), "pass", (), None),
    ("both_empty", tr(), tr(), T(), "pass", (), None),
    ("drop", tr(st("a"), st("b")), tr(st("a")), T(), "fail", ("missed_calls",), 1),
    ("extra", tr(st("a")), tr(st("a"), st("b")), T(), "fail", ("extra_calls",), 1),
    ("swap_tool", tr(st("a"), st("b")), tr(st("a"), st("c")), T(), "fail", ("wrong_tool",), 1),
    ("order_change", tr(st("a"), st("b")), tr(st("b"), st("a")), T(), "fail",
     ("order_change",), 0),
    ("parallel_reorder", tr(st("a", 0), st("b", 0)), tr(st("b", 0), st("a", 0)), T(), "pass",
     (), None),
    ("loop", tr(st("a")), tr(st("a"), st("a"), st("a"), st("a")), T(), "fail",
     ("extra_calls",), 1),
    ("arg_mismatch", tr(st("a", x=1)), tr(st("a", x=2)), T(), "fail", ("bad_args",), 0),
    ("ignore_matcher", tr(st("a", x=1)), tr(st("a", x=2)), T(matchers={"a.x": IGN}), "pass",
     (), None),
    ("bare_field_ignore", tr(st("a", x=1)), tr(st("a", x=2)), T(matchers={"x": IGN}), "pass",
     (), None),
    ("nocase", tr(st("a", t="Hello  World")), tr(st("a", t="hello world")),
     T(matchers={"t": {"type": "nocase"}}), "pass", (), None),
    ("numeric_abs_ok", tr(st("a", x=1.0)), tr(st("a", x=1.4)),
     T(matchers={"a.x": {"type": "numeric", "abs": 0.5}}), "pass", (), None),
    ("numeric_abs_fail", tr(st("a", x=1.0)), tr(st("a", x=2.0)),
     T(matchers={"a.x": {"type": "numeric", "abs": 0.5}}), "fail", ("bad_args",), 0),
    ("numeric_rel_ok", tr(st("a", x=100)), tr(st("a", x=105)),
     T(matchers={"a.x": {"type": "numeric", "rel": 0.1}}), "pass", (), None),
    ("regex_ok", tr(st("a", id="XYZ-1")), tr(st("a", id="ABC-12")),
     T(matchers={"a.id": {"type": "regex", "pattern": r"[A-Z]{3}-\d+"}}), "pass", (), None),
    ("regex_mismatch", tr(st("a", id="XYZ-1")), tr(st("a", id="abc")),
     T(matchers={"a.id": {"type": "regex", "pattern": r"[A-Z]{3}-\d+"}}), "fail",
     ("bad_args",), 0),
    ("regex_catastrophic_rejected", tr(st("a", id="x")), tr(st("a", id="a" * 30 + "!")),
     T(matchers={"a.id": {"type": "regex", "pattern": "(a+)+$"}}), "fail", ("bad_args",), 0),
    ("regex_too_long_rejected", tr(st("a", id="x")), tr(st("a", id="a")),
     T(matchers={"a.id": {"type": "regex", "pattern": "a" * 70}}), "fail", ("bad_args",), 0),
    ("volatile_field", tr(st("a", id="1", q="z")), tr(st("a", id="2", q="z")),
     T(volatile_fields=("a.id",)), "pass", (), None),
    ("required_missing", tr(st("a"), st("b")), tr(st("a")), T(required_tools=("b",)), "fail",
     ("missed_calls",), 1),
    ("stable_order_violated", tr(st("a"), st("b")), tr(st("b"), st("a")),
     T(stable_orderings=(("a", "b"),)), "fail", ("order_change",), 0),
    ("budget_calls", tr(st("a")), tr(st("a"), st("a")), T(max_calls=1), "fail",
     ("budget_overrun", "extra_calls"), 1),
    ("budget_tokens", tr(st("a")), tr(st("a"), tokens=500), T(max_tokens=100), "fail",
     ("budget_overrun",), None),
    ("budget_status", tr(st("a")), tr(st("a"), status="budget_exceeded"), T(), "fail",
     ("budget_overrun",), None),
    ("latency_band", tr(st("a")), tr(st("a", latency=250)), T(latency_max_ms=100), "fail",
     ("budget_overrun",), None),
    ("error_path_present", tr(st("s", status="error", err="e1"), st("r")),
     tr(st("s", status="error", err="e1"), st("r")), T(expected_error_path=("e1", "r")),
     "pass", (), None),
    ("error_path_missed", tr(st("s", status="error", err="e1"), st("r")),
     tr(st("s"), st("r")), T(expected_error_path=("e1", "r")), "fail",
     ("missed_error_path",), 0),
    ("golden_none_is_na", None, tr(st("a")), T(), "n/a", (), None),
    ("candidate_none_is_na", tr(st("a")), None, T(), "n/a", (), None),
    ("golden_empty_cand_calls", tr(), tr(st("a")), T(), "fail", ("extra_calls",), 0),
    ("cand_empty", tr(st("a")), tr(), T(), "fail", ("missed_calls",), 0),
    ("new_error_step", tr(st("a")), tr(st("a", status="error", err="bad_args")), T(), "fail",
     ("bad_args",), 0),
    ("unknown_tool_step", tr(st("a")), tr(st("zzz", status="error", err="unknown_tool")),
     T(), "fail", ("wrong_tool",), 0),
    ("parallel_args_reordered", tr(st("w", 0, city="Paris"), st("w", 0, city="Tokyo")),
     tr(st("w", 0, city="Tokyo"), st("w", 0, city="Paris")), T(), "pass", (), None),
    ("parallel_args_wrong", tr(st("w", 0, city="Paris"), st("w", 0, city="Tokyo")),
     tr(st("w", 0, city="Tokyo"), st("w", 0, city="Oslo")), T(), "fail", ("bad_args",), 0),
    ("missing_field", tr(st("a", x=1, y=2)), tr(st("a", x=1)), T(), "fail", ("bad_args",), 0),
]


@pytest.mark.parametrize("cid,golden,cand,tol,verdict,labels,first", CASES,
                         ids=[c[0] for c in CASES])
def test_diff_cases(cid, golden, cand, tol, verdict, labels, first):
    res = diff_traces(golden, cand, tol)
    assert res.verdict == verdict
    for label in labels:
        assert label in res.taxonomy
    if verdict == "pass":
        assert res.taxonomy == ()
    if verdict != "n/a":
        assert res.first_divergence == first
    assert res.text


def _serial(n, bad=None):
    return tr(*[st("a", x=2 if i == bad else 1) for i in range(n)])


def test_threshold_tolerates_small_drift():
    g, c = _serial(10), _serial(10, bad=5)
    assert diff_traces(g, c, T(threshold=0.1)).verdict == "pass"
    res = diff_traces(g, c, T(threshold=0.0))
    assert res.verdict == "fail" and res.drift == pytest.approx(0.05)


def test_na_is_never_a_pass():
    assert not diff_traces(None, None).passed
    assert diff_traces(None, None).verdict == "n/a"


def test_align_prefers_earliest_match_and_params():
    assert align(["a"], ["a", "a", "a"]) == [(0, 0), (None, 1), (None, 2)]
    assert align(["a", "b"], ["b", "a"]) == [(0, 0), (1, 1)]
    # with a harsh substitution penalty, two gaps beat one substitution
    pairs = align(["a"], ["b"], match=2, sub=-10, gap=-1)
    assert pairs == [(0, None), (None, 0)]


@pytest.mark.parametrize("spec,g,c,expected", [
    ({"type": "exact"}, 1, 1.0, True),
    ({"type": "exact"}, "a", "b", False),
    ({"type": "nocase"}, " A b ", "a  B", True),
    ({"type": "numeric", "abs": 1}, 1, "x", False),
    ({"type": "numeric", "abs": 1}, True, 1, False),
    ({"type": "regex", "pattern": r"\d+"}, None, "123", True),
    ({"type": "regex", "pattern": r"\d+"}, None, "9" * 500, False),
    ({"type": "weird"}, 1, 1, False),
    ({"type": "ignore"}, 1, 2, True),
])
def test_match_value(spec, g, c, expected):
    assert match_value(spec, g, c) is expected


@pytest.mark.parametrize("pattern", ["(a+)+$", "(a|b)*c", "(.*)*", "x" * 65, "a$%", "[unclosed"])
def test_compile_safe_rejects(pattern):
    with pytest.raises(UnsafePattern):
        compile_safe(pattern)


def test_catastrophic_regex_returns_quickly():
    start = time.perf_counter()
    assert match_value({"type": "regex", "pattern": "(a+)+$"}, None, "a" * 40 + "!") is False
    assert time.perf_counter() - start < 1.0


def test_report_text_is_human_readable():
    res = diff_traces(tr(st("a"), st("b"), st("c")), tr(st("a"), st("c")), T())
    assert "Matched" in res.text and "gap" in res.text and "missed_calls" in res.text
    assert render_text(diff_traces(None, None)).startswith("n/a")
    assert render_text(diff_traces(tr(), tr())).startswith("No tool calls")


def test_match_rate():
    res = diff_traces(tr(st("a"), st("b")), tr(st("a"), st("c")))
    assert match_rate(res) == 0.5
    assert match_rate(diff_traces(tr(), tr())) == 1.0
    assert match_rate(diff_traces(None, None)) == 0.0
