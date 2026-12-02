"""T10: the fixed 12-task suite and the regression injector."""

from collections import Counter

import pytest
from helpers import st, tr

from trace_regress import inject
from trace_regress.agent import run_task
from trace_regress.calibrate import calibrate
from trace_regress.diff import diff_traces
from trace_regress.tasks import (
    HELDOUT_IDS,
    TASKS,
    TASKS_BY_ID,
    TUNING_IDS,
    VARIANTS,
    scripted_client,
)


def test_twelve_tasks_with_documented_categories_and_split():
    assert len(TASKS) == 12 and len({t.id for t in TASKS}) == 12
    assert Counter(t.category for t in TASKS) == {
        "simple": 4, "multiple": 2, "parallel": 2, "dependent": 2,
        "error_recovery": 1, "irrelevance": 1}
    assert len(TUNING_IDS) == 8 and len(HELDOUT_IDS) == 4
    assert not set(TUNING_IDS) & set(HELDOUT_IDS)
    assert set(TUNING_IDS) | set(HELDOUT_IDS) == set(TASKS_BY_ID)


@pytest.mark.parametrize("task", TASKS, ids=[t.id for t in TASKS])
def test_scripted_solution_passes_its_own_success_check(task):
    run = run_task(task, scripted_client(task))
    assert run.success and run.result.status == "ok"
    again = run_task(task, scripted_client(task))
    assert again.trace.steps == run.trace.steps  # stubs are deterministic


def test_wrong_behaviour_fails_the_success_check():
    task = TASKS_BY_ID["weather_paris"]
    assert not run_task(task, scripted_client(task, "skip_tools")).success
    assert not run_task(task, scripted_client(task, "loop")).success


def test_variants_and_errors():
    assert set(VARIANTS) >= {"good", "skip_tools", "extra_call", "loop", "unknown_tool"}
    with pytest.raises(ValueError):
        scripted_client(TASKS_BY_ID["chat_irrelevant"], "loop")
    with pytest.raises(ValueError):
        scripted_client(TASKS_BY_ID["weather_paris"], "bogus")
    run = run_task(TASKS_BY_ID["weather_paris"],
                   scripted_client(TASKS_BY_ID["weather_paris"], "unknown_tool"))
    assert run.trace.steps[0].error_type == "unknown_tool"


BASE = tr(st("get_weather", city="Paris"), st("ticket_create", title="t", priority="low"),
          tokens=60)
PAR = tr(st("get_weather", 0, city="Paris"), st("get_weather", 0, city="Tokyo"))
TICKET = TASKS_BY_ID["ticket_bug"]


def test_each_regression_mutation_changes_the_trace_as_documented():
    assert inject.drop_tool(BASE).tools == ["get_weather"]
    assert inject.drop_tool(tr()) is None
    swapped = inject.swap_dependent(BASE)
    assert swapped.tools == ["ticket_create", "get_weather"]
    assert [s.group for s in swapped.steps] == [0, 1]
    assert inject.swap_dependent(PAR) is None
    looped = inject.add_loop(BASE)
    assert len(looped.steps) == 5 and looped.steps[-1] == looped.steps[-2].__class__(
        **{**looped.steps[-2].__dict__, "group": looped.steps[-1].group})
    err = inject.force_error(BASE)
    assert err.steps[0].status == "error" and err.steps[0].error_type == "bad_args"
    over = inject.budget_overrun(BASE)
    assert over.status == "budget_exceeded" and over.total_tokens > BASE.total_tokens
    assert inject.rename_tool(BASE).tools[0] == "get_weather_v2"


def test_each_benign_mutation_changes_the_trace_as_documented():
    assert inject.reorder_parallel(PAR).steps[0].args == {"city": "Tokyo"}
    assert inject.reorder_parallel(BASE) is None
    same = tr(st("get_weather", 0, city="Paris"), st("get_weather", 0, city="Paris"))
    assert inject.reorder_parallel(same) is None
    ticket = tr(st("ticket_create", title="Login page crashes", priority="high"))
    assert inject.reword_free_text(ticket, TICKET).steps[0].args["title"].endswith(" please")
    assert inject.reword_free_text(ticket, TASKS_BY_ID["weather_paris"]) is None
    assert inject.change_volatile_id(ticket, TICKET).steps[0].args["reference"].startswith("REF-")
    assert inject.change_volatile_id(ticket, TASKS_BY_ID["weather_paris"]) is None


def test_inject_all_labels_and_expected_taxonomy_match_the_diff():
    task = TASKS_BY_ID["weather_ticket"]
    golden = tr(st("get_weather", city="Oslo"),
                st("ticket_create", title="Bring a coat", priority="medium"), tokens=90)
    runs = [golden] * 5
    tol = calibrate(runs, matchers=task.matchers, volatile=task.volatile_fields)
    labelled = inject.inject_all(golden, task)
    kinds = {m.name: m.kind for m in labelled}
    assert kinds["drop_tool"] == "regression" and kinds["reword_free_text"] == "benign"
    for m in labelled:
        res = diff_traces(golden, m.trace, tol)
        if m.kind == "regression":
            assert res.verdict == "fail", m.name
            for label in m.expected:
                assert label in res.taxonomy, (m.name, res.taxonomy)
        else:
            assert res.verdict == "pass", m.name


def test_parallel_task_gets_benign_reorder():
    names = {m.name for m in inject.inject_all(PAR, TASKS_BY_ID["weather_two"])}
    assert "reorder_parallel" in names and "swap_dependent" not in names
