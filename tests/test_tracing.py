"""T3: spans, normalization, redaction, OTLP round trip."""

from opentelemetry import trace as otel_trace

from trace_regress import attrs as A
from trace_regress.agent import Agent, AgentConfig, run_task
from trace_regress.fakes import FakeClient, turn
from trace_regress.normalize import normalize
from trace_regress.tasks import TASKS_BY_ID, scripted_client
from trace_regress.tools import ToolState, build_tools
from trace_regress.tracing import (
    make_provider,
    read_jsonl,
    redact,
    spans_to_otlp_line,
    write_jsonl,
)


def _spans(task_id="weather_two", cfg=None):
    task = TASKS_BY_ID[task_id]
    provider, exporter = make_provider()
    Agent(scripted_client(task), build_tools(ToolState()), provider,
          cfg or AgentConfig()).run(task.prompt)
    return list(exporter.get_finished_spans())


def test_span_tree_shape():
    spans = _spans()
    names = [s.name for s in spans]
    assert names.count("agent.run") == 1 and names.count("chat") == 2
    assert names.count("execute_tool get_weather") == 2
    root = next(s for s in spans if s.name == "agent.run")
    assert all(s.parent is not None for s in spans if s is not root)
    tool = next(s for s in spans if s.name.startswith("execute_tool"))
    assert tool.attributes[A.TOOL_NAME] == "get_weather"
    assert A.TOOL_ARGS in tool.attributes


def test_repeated_runs_normalize_equal_despite_different_ids_and_times():
    a, b = _spans(), _spans()
    assert {s.context.span_id for s in a}.isdisjoint({s.context.span_id for s in b})
    assert normalize(a) == normalize(b)


def test_capture_content_off_drops_arguments():
    spans = _spans(cfg=AgentConfig(capture_content=False))
    assert all(A.TOOL_ARGS not in s.attributes for s in spans)
    assert normalize(spans).steps[0].args == {}


def test_redaction_masks_secrets_and_paths():
    out = redact({"api_key": "sk-123", "path": "C:\\Users\\bob\\notes.txt",
                  "nested": {"password": "x", "p": "/home/bob/a.txt"}, "ok": "notes/todo.txt",
                  "max_steps": 3})
    assert out["api_key"] == "<redacted>"
    assert out["path"] == "<path>"
    assert out["nested"] == {"password": "<redacted>", "p": "<path>"}
    assert out["ok"] == "notes/todo.txt" and out["max_steps"] == 3


def test_agent_redacts_by_default():
    provider, exporter = make_provider()
    client = FakeClient([turn([("lookup_file", {"path": "C:\\Users\\bob\\x.txt"})]),
                         turn(text="done")])
    Agent(client, build_tools(ToolState()), provider).run("go")
    tool = next(s for s in exporter.get_finished_spans() if s.name.startswith("execute_tool"))
    assert "bob" not in tool.attributes[A.TOOL_ARGS]


def test_otlp_roundtrip_is_lossless_on_normalized_fields(tmp_path):
    spans = _spans("search_retry")
    expected = normalize(spans)
    line = spans_to_otlp_line(spans)
    assert "\n" not in line
    path = tmp_path / "traces.jsonl"
    write_jsonl(path, [spans, _spans("weather_paris")])
    back = read_jsonl(path)
    assert len(back) == 2
    assert normalize(back[0]) == expected


def test_two_providers_do_not_leak_and_global_is_untouched():
    before = otel_trace.get_tracer_provider()
    p1, e1 = make_provider()
    p2, e2 = make_provider()
    t1, t2 = TASKS_BY_ID["weather_paris"], TASKS_BY_ID["calc_multiply"]
    Agent(scripted_client(t1), build_tools(ToolState()), p1).run(t1.prompt)
    Agent(scripted_client(t2), build_tools(ToolState()), p2).run(t2.prompt)
    assert {s.name for s in e1.get_finished_spans()}.isdisjoint(
        {"execute_tool calculator"})
    assert any(s.name == "execute_tool calculator" for s in e2.get_finished_spans())
    assert otel_trace.get_tracer_provider() is before


def test_attribute_keys_are_all_project_defined():
    assert A.TOOL_NAME == "gen_ai.tool.name" and A.TOOL_ARGS == "gen_ai.tool.call.arguments"
    assert set(A.PROJECT_DEFINED.values()) == {"project-defined"}


def test_run_task_trace_has_bucketed_latency_and_tokens():
    run = run_task(TASKS_BY_ID["weather_paris"], scripted_client(TASKS_BY_ID["weather_paris"]))
    step = run.trace.steps[0]
    assert step.tokens == 30 and run.trace.total_tokens == 60
    assert step.latency_ms in (50, 250, 1000, 5000, 30000, 60000)
