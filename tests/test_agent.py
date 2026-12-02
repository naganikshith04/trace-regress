"""T2: the capped agent loop with a scripted client."""

from trace_regress.agent import Agent, AgentConfig, run_task
from trace_regress.fakes import FakeClient, turn
from trace_regress.tasks import TASKS, TASKS_BY_ID, scripted_client
from trace_regress.tools import ToolError, ToolState, build_tools, validate_args
from trace_regress.tracing import make_provider


def _run(script, cfg=None, cycle=False):
    provider, exporter = make_provider()
    client = FakeClient(script, cycle=cycle)
    state = ToolState()
    agent = Agent(client, build_tools(state), provider, cfg or AgentConfig())
    return agent.run("hi"), client, exporter, state


def test_single_call_completes():
    res, client, _, state = _run([turn([("get_weather", {"city": "Paris"})]), turn(text="done")])
    assert res.status == "ok" and res.final == "done" and res.steps == 1
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "get_weather"
    assert state.log[0][0] == "get_weather"


def test_parallel_calls_execute_in_order():
    res, client, _, state = _run([
        turn([("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Tokyo"})]),
        turn(text="ok")])
    assert [a["city"] for _, a in state.log] == ["Paris", "Tokyo"]
    assert res.steps == 2


def test_unknown_tool_is_an_error_step_and_loop_continues():
    res, client, _, _ = _run([turn([("nope", {})]), turn(text="recovered")])
    assert res.status == "ok" and res.final == "recovered"
    assert "unknown tool 'nope'" in client.calls[1]["messages"][-1]["content"]


def test_invalid_args_yield_bad_args():
    task = TASKS_BY_ID["weather_paris"]
    run = run_task(task, FakeClient([turn([("get_weather", {})]), turn(text="x")]))
    assert run.trace.steps[0].error_type == "bad_args"
    assert run.result.status == "ok"


def test_string_and_garbage_arguments_never_raise():
    res, _, _, _ = _run([turn([("get_weather", "{not json")]), turn([("get_weather", 5)]),
                         turn(text="end")])
    assert res.status == "ok" and res.steps == 2


def test_never_ending_loop_stops_at_max_steps():
    res, client, _, _ = _run([turn([("get_weather", {"city": "Paris"})])],
                             AgentConfig(max_steps=4), cycle=True)
    assert res.status == "budget_exceeded" and len(client.calls) == 4


def test_token_and_wall_caps():
    res, _, _, _ = _run([turn([("get_weather", {"city": "Paris"})])],
                        AgentConfig(max_tokens=10), cycle=True)
    assert res.status == "budget_exceeded"
    res, client, _, _ = _run([turn(text="x")], AgentConfig(max_wall_s=0))
    assert res.status == "budget_exceeded" and client.calls == []


def test_client_exception_becomes_model_error():
    class Boom:
        def chat(self, **kw):
            raise RuntimeError("secret detail")
    provider, _ = make_provider()
    res = Agent(Boom(), build_tools(ToolState()), provider).run("x")
    assert res.status == "model_error" and "secret" not in res.final


def test_no_tool_task_and_all_tasks_solvable():
    for task in TASKS:
        run = run_task(task, scripted_client(task))
        assert run.success, task.id


def test_error_recovery_task_uses_flaky_search():
    run = run_task(TASKS_BY_ID["search_retry"], scripted_client(TASKS_BY_ID["search_retry"]))
    assert [s.status for s in run.trace.steps] == ["error", "ok"]
    assert run.trace.steps[0].error_type == "search_unavailable"


def test_validate_args_and_tool_determinism():
    schema = build_tools(ToolState())["calculator"].schema
    assert validate_args(schema, {"op": "mul", "a": 1, "b": 2}) is None
    assert "enum" in "enum" and validate_args(schema, {"op": "pow", "a": 1, "b": 2})
    assert validate_args(schema, {"op": "add", "a": True, "b": 2})
    assert validate_args(schema, {"op": "add", "a": 1})
    t1, t2 = ToolState(), ToolState()
    r1 = build_tools(t1)["get_weather"].run({"city": "paris"})
    assert r1 == build_tools(t2)["get_weather"].run({"city": "PARIS"})


def test_tool_error_is_typed():
    tools = build_tools(ToolState())
    try:
        tools["calculator"].run({"op": "div", "a": 1, "b": 0})
    except ToolError as exc:
        assert exc.error_type == "math_error"
    else:
        raise AssertionError("expected ToolError")
