"""A small, hard-capped tool-calling loop over an injectable chat client."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from trace_regress import attrs as A
from trace_regress.normalize import normalize
from trace_regress.schema import SCHEMA_VER, NormTrace
from trace_regress.tools import ToolError, build_tools, tool_specs, validate_args
from trace_regress.tracing import make_provider, redact, redact_text

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_SYSTEM = (
    "You are a careful assistant. Use the provided tools when they are needed. "
    "If a tool returns an error, adapt your call or explain the problem. "
    "Do not call tools for requests that do not need them."
)


class ChatClient(Protocol):
    def chat(self, model: str, messages: list, tools: list | None = None,
             options: dict | None = None) -> Any: ...


def ollama_url() -> str:
    return os.environ.get("TRACE_REGRESS_OLLAMA_URL", DEFAULT_URL)


class OllamaChat:
    """Thin wrapper over ollama.Client so the rest of the code only sees ChatClient."""

    def __init__(self, host: str | None = None):
        import ollama

        self._client = ollama.Client(host=host or ollama_url())

    def chat(self, model, messages, tools=None, options=None):
        return self._client.chat(model=model, messages=messages, tools=tools, options=options)


def ollama_reachable(host: str | None = None) -> bool:
    try:
        import ollama

        ollama.Client(host=host or ollama_url(), timeout=3).list()
        return True
    except Exception:
        return False


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class AgentConfig:
    model: str = "fake"
    temperature: float = 0.2
    seed: int = 7
    max_steps: int = 8  # max model turns
    max_tokens: int = 8000
    max_wall_s: float = 120.0
    capture_content: bool = True
    redact: bool = True
    system_prompt: str = DEFAULT_SYSTEM


@dataclass
class RunResult:
    status: str  # ok | budget_exceeded | model_error
    final: str
    steps: int
    total_tokens: int


class Agent:
    def __init__(self, client: ChatClient, tools: dict, provider, config: AgentConfig | None = None):
        self.client = client
        self.tools = tools
        self.cfg = config or AgentConfig()
        self.tracer = provider.get_tracer("trace_regress", str(SCHEMA_VER))

    def run(self, prompt: str) -> RunResult:
        cfg = self.cfg
        started = time.monotonic()
        total = 0
        seq = 0
        n_steps = 0
        final = ""
        status = "budget_exceeded"
        messages = [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": prompt},
        ]
        specs = tool_specs(self.tools)
        options = {"temperature": cfg.temperature, "seed": cfg.seed}
        with self.tracer.start_as_current_span("agent.run") as root:
            root.set_attribute(A.SCHEMA, SCHEMA_VER)
            root.set_attribute(A.MODEL, cfg.model)
            for turn in range(cfg.max_steps):
                if time.monotonic() - started >= cfg.max_wall_s:
                    break
                resp = None
                tokens = 0
                with self.tracer.start_as_current_span("chat") as cs:
                    cs.set_attribute(A.OP_NAME, "chat")
                    cs.set_attribute(A.MODEL, cfg.model)
                    try:
                        resp = self.client.chat(
                            model=cfg.model, messages=list(messages), tools=specs, options=options
                        )
                        tokens = int(_get(resp, "prompt_eval_count", 0) or 0) + int(
                            _get(resp, "eval_count", 0) or 0
                        )
                        cs.set_attribute(A.CHAT_TOKENS, tokens)
                    except Exception as exc:  # the run must never crash on a model error
                        cs.set_attribute(A.ERROR_TYPE, type(exc).__name__)
                        status = "model_error"
                        final = type(exc).__name__
                if resp is None:
                    break
                total += tokens
                msg = _get(resp, "message")
                content = _get(msg, "content", "") or ""
                calls = list(_get(msg, "tool_calls", None) or [])
                if not calls:
                    final = content
                    status = "ok"
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {"function": {
                                "name": _get(_get(c, "function"), "name", ""),
                                "arguments": _get(_get(c, "function"), "arguments", {}),
                            }}
                            for c in calls
                        ],
                    }
                )
                if total > cfg.max_tokens:
                    break
                for call in calls:
                    seq += 1
                    n_steps += 1
                    messages.append(self._execute(call, turn, seq, tokens))
            root.set_attribute(A.RUN_STATUS, status)
            root.set_attribute(A.TOTAL_TOKENS, total)
            if cfg.capture_content:
                root.set_attribute(A.FINAL, redact_text(final) if cfg.redact else final)
        return RunResult(status=status, final=final, steps=n_steps, total_tokens=total)

    def _execute(self, call: Any, turn: int, seq: int, tokens: int) -> dict:
        fn = _get(call, "function", {})
        name = str(_get(fn, "name", "") or "")
        raw = _get(fn, "arguments", None)
        with self.tracer.start_as_current_span(f"execute_tool {name}") as span:
            span.set_attribute(A.OP_NAME, "execute_tool")
            span.set_attribute(A.TOOL_NAME, name)
            span.set_attribute(A.GROUP, turn)
            span.set_attribute(A.SEQ, seq)
            span.set_attribute(A.STEP_TOKENS, tokens)
            parsed_ok = True
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    parsed_ok = False
            if raw is None:
                raw = {}
            if parsed_ok and not isinstance(raw, Mapping):
                parsed_ok = False
            args = dict(raw) if parsed_ok else {}
            err_type = None
            tool = self.tools.get(name)
            if tool is None:
                err_type = "unknown_tool"
                text = (f"Error: unknown tool '{name}'. "
                        f"Available tools: {', '.join(sorted(self.tools))}.")
            elif not parsed_ok:
                err_type = "bad_args"
                text = f"Error: arguments for {name} must be a JSON object."
            else:
                problem = validate_args(tool.schema, args)
                if problem:
                    err_type = "bad_args"
                    text = f"Error: invalid arguments for {name}: {problem}."
                else:
                    try:
                        result = tool.run(args)
                        text = result if isinstance(result, str) else json.dumps(
                            result, sort_keys=True)
                    except ToolError as exc:
                        err_type = exc.error_type
                        text = f"Error ({exc.error_type}): {exc}"
                    except Exception as exc:
                        err_type = "tool_exception"
                        text = f"Error (tool_exception): {type(exc).__name__}"
            span.set_attribute(A.STEP_STATUS, "error" if err_type else "ok")
            if err_type:
                span.set_attribute(A.ERROR_TYPE, err_type)
            if self.cfg.capture_content:
                shown = redact(args) if self.cfg.redact else args
                span.set_attribute(A.TOOL_ARGS, json.dumps(shown, sort_keys=True, default=str))
        return {"role": "tool", "tool_name": name, "content": text}


@dataclass
class TaskRun:
    trace: NormTrace
    result: RunResult
    success: bool
    state: Any


def run_task(task, client: ChatClient, *, model: str = "fake", seed: int = 7,
             temperature: float = 0.2, max_steps: int | None = None,
             max_tokens: int = 8000, max_wall_s: float = 120.0) -> TaskRun:
    """Run one task end to end on a fresh stub state and return the normalized trace."""
    state = task.new_state()
    provider, exporter = make_provider()
    cfg = AgentConfig(model=model, temperature=temperature, seed=seed,
                      max_steps=max_steps or task.max_steps, max_tokens=max_tokens,
                      max_wall_s=max_wall_s)
    result = Agent(client, build_tools(state), provider, cfg).run(task.prompt)
    trace = normalize(exporter.get_finished_spans())
    ok = result.status == "ok" and bool(task.check(state, result.final))
    return TaskRun(trace=trace, result=result, success=ok, state=state)
