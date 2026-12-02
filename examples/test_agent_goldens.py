"""Example golden tests. The committed goldens.json was made with the scripted client.

Run offline:  pytest examples --tr-db :memory:
Run on a real model: use --tr-model <name> with goldens recorded by `trace-regress record`.
"""

import pytest

from trace_regress.tasks import TASKS_BY_ID, scripted_client


def _factory(task_id):
    task = TASKS_BY_ID[task_id]
    return task, lambda i: scripted_client(task)


@pytest.mark.golden("weather_paris", runs=3, min_pass=2)
def test_single_tool_call(trace_regress):
    task, factory = _factory("weather_paris")
    trace_regress.check(task, client_factory=factory)


@pytest.mark.golden("weather_two", runs=3, min_pass=2)
def test_parallel_calls_any_order(trace_regress):
    task, factory = _factory("weather_two")
    trace_regress.check(task, client_factory=factory)


@pytest.mark.golden("search_retry", runs=3, min_pass=2)
def test_error_path_is_recovered(trace_regress):
    task, factory = _factory("search_retry")
    trace_regress.check(task, client_factory=factory)
