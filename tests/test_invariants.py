"""T7: golden-free invariants."""

import pytest
from helpers import st, tr

from trace_regress import invariants as inv
from trace_regress.tools import tool_schemas

CTX = inv.InvContext(tool_schemas=tool_schemas(), max_steps=3, max_tokens=100, irrelevant=None)
IRR = inv.InvContext(irrelevant=True)

W = st("get_weather", city="Paris")
CASES = [
    (inv.valid_tool_name, tr(), CTX, "n/a", "no tool calls"),
    (inv.valid_tool_name, tr(W), CTX, "pass", "all 1 tool names valid"),
    (inv.valid_tool_name, tr(W, st("bogus")), CTX, "fail", "unknown tool 'bogus' at step 2"),
    (inv.valid_tool_name, tr(st("get_weather", status="error", err="unknown_tool")), inv.InvContext(),
     "fail", "unknown tool 'get_weather' at step 1"),
    (inv.args_match_schema, tr(), CTX, "n/a", "no tool calls"),
    (inv.args_match_schema, tr(W), inv.InvContext(), "n/a", "no tool schemas provided"),
    (inv.args_match_schema, tr(W), CTX, "pass", "all 1 calls match their schemas"),
    (inv.args_match_schema, tr(st("get_weather")), CTX, "fail",
     "step 1: get_weather: missing required field 'city'"),
    (inv.args_match_schema, tr(st("get_weather", status="error", err="bad_args", city="P")), CTX,
     "fail", "step 1: get_weather: reported bad_args"),
    (inv.no_retry_loop, tr(W, W), CTX, "n/a", "fewer than 3 tool calls"),
    (inv.no_retry_loop, tr(W, st("get_weather", city="Tokyo"), W), CTX, "pass",
     "no identical call repeated 3+ times in a row"),
    (inv.no_retry_loop, tr(W, W, W, W), CTX, "fail",
     "get_weather called 4 times in a row with identical args (steps 1-4)"),
    (inv.error_path_recovered, tr(W), CTX, "n/a", "no tool errors"),
    (inv.error_path_recovered,
     tr(st("flaky_search", status="error", err="search_unavailable", query="a"),
        st("flaky_search", query="b")), CTX, "pass",
     "all 1 tool errors were recovered or ended cleanly"),
    (inv.error_path_recovered,
     tr(st("flaky_search", status="error", err="search_unavailable", query="a")), CTX, "pass",
     "all 1 tool errors were recovered or ended cleanly"),
    (inv.error_path_recovered,
     tr(st("flaky_search", status="error", err="search_unavailable", query="a"),
        st("flaky_search", query="a")), CTX, "fail",
     "error at step 1 (search_unavailable) was retried with identical arguments"),
    (inv.error_path_recovered,
     tr(st("flaky_search", status="error", err="search_unavailable", query="a"),
        status="budget_exceeded"), CTX, "fail",
     "error at step 1 (search_unavailable) was not recovered: run ended with status "
     "budget_exceeded"),
    (inv.max_steps, tr(W), inv.InvContext(), "n/a", "no max_steps configured"),
    (inv.max_steps, tr(W), CTX, "pass", "1 tool calls within max_steps=3"),
    (inv.max_steps, tr(W, W, W, W), CTX, "fail", "4 tool calls exceed max_steps=3"),
    (inv.max_tokens, tr(W), inv.InvContext(), "n/a", "no max_tokens configured"),
    (inv.max_tokens, tr(W, tokens=50), CTX, "pass", "50 tokens within max_tokens=100"),
    (inv.max_tokens, tr(W, tokens=500), CTX, "fail", "500 tokens exceed max_tokens=100"),
    (inv.no_tool_when_irrelevant, tr(W), CTX, "n/a", "task is not marked irrelevant"),
    (inv.no_tool_when_irrelevant, tr(), IRR, "pass", "no tool calls on an irrelevant task"),
    (inv.no_tool_when_irrelevant, tr(W), IRR, "fail", "1 tool call(s) made on an irrelevant task"),
]


@pytest.mark.parametrize("fn,trace,ctx,status,reason", CASES)
def test_invariant_status_and_reason(fn, trace, ctx, status, reason):
    res = fn(trace, ctx)
    assert (res.status, res.reason) == (status, reason)
    assert res.name == fn.__name__


def test_every_invariant_has_pass_fail_and_na_fixtures():
    seen = {}
    for fn, _, _, status, _ in CASES:
        seen.setdefault(fn.__name__, set()).add(status)
    assert set(seen) == {c.__name__ for c in inv.CHECKS}
    assert all(s == {"pass", "fail", "n/a"} for s in seen.values())


def test_aggregate_fail_beats_pass_and_na_is_not_pass():
    r = inv.InvResult
    assert inv.aggregate([r("a", "pass", ""), r("b", "fail", "")]) == "fail"
    assert inv.aggregate([r("a", "pass", ""), r("b", "n/a", "")]) == "pass"
    assert inv.aggregate([r("a", "n/a", ""), r("b", "n/a", "")]) == "n/a"
    assert inv.aggregate([]) == "n/a"


def test_run_invariants_reports_all_checks_separately():
    results = inv.run_invariants(tr(W, st("bogus")), CTX)
    assert len(results) == len(inv.CHECKS)
    assert inv.aggregate(results) == "fail"
    assert sum(1 for x in results if x.status == "n/a") >= 1
