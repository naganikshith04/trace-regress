"""Deterministic stub tools with hand-written JSON schemas and argument validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from trace_regress.schema import stable_hash

WEATHER = {
    "Paris": (18, "cloudy"),
    "Tokyo": (24, "clear"),
    "Oslo": (3, "snow"),
    "Cairo": (33, "sunny"),
}

FILES = {
    "notes/todo.txt": "1. buy milk\n2. call dentist",
    "notes/ideas.txt": "- build a kite\n- learn chess",
    "data/prices.txt": "unit_price=4.5",
}


class ToolError(Exception):
    """A typed tool failure; ``error_type`` ends up on the step."""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


@dataclass
class ToolState:
    fail_on: tuple = (1,)  # flaky_search raises on these call numbers
    search_calls: int = 0
    tickets: list = field(default_factory=list)
    log: list = field(default_factory=list)  # (tool, args) for each successful call


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[[dict], Any]

    def run(self, args: dict) -> Any:
        return self.fn(args)

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.schema,
            },
        }


_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_args(schema: dict, args: Any) -> str | None:
    """Hand-rolled JSON-schema check (types, required, enum). Returns a problem or None."""
    if not isinstance(args, dict):
        return "arguments must be an object"
    props = schema.get("properties", {})
    for req in schema.get("required", []):
        if req not in args:
            return f"missing required field '{req}'"
    for key, value in args.items():
        if key not in props:
            return f"unexpected field '{key}'"
        spec = props[key]
        typ = spec.get("type")
        if typ:
            ok = isinstance(value, _TYPES[typ])
            if isinstance(value, bool) and typ in ("integer", "number"):
                ok = False
            if not ok:
                return f"field '{key}' must be of type {typ}"
        if "enum" in spec and value not in spec["enum"]:
            return f"field '{key}' must be one of {spec['enum']}"
    return None


def build_tools(state: ToolState) -> dict:
    def logged(name: str, fn: Callable[[dict], Any]) -> Callable[[dict], Any]:
        def inner(args: dict) -> Any:
            result = fn(args)
            state.log.append((name, dict(args)))
            return result

        return inner

    def weather(args: dict) -> Any:
        city = args["city"].strip().title()
        if city not in WEATHER:
            raise ToolError("not_found", f"no weather data for {args['city']}")
        temp, cond = WEATHER[city]
        return {"city": city, "temp_c": temp, "conditions": cond}

    def calculator(args: dict) -> Any:
        a, b, op = args["a"], args["b"], args["op"]
        if op == "add":
            value = a + b
        elif op == "sub":
            value = a - b
        elif op == "mul":
            value = a * b
        else:
            if b == 0:
                raise ToolError("math_error", "division by zero")
            value = a / b
        return {"result": round(float(value), 6)}

    def lookup_file(args: dict) -> Any:
        path = args["path"]
        if path not in FILES:
            raise ToolError("not_found", f"no such file: {path}")
        return {"path": path, "content": FILES[path]}

    def flaky_search(args: dict) -> Any:
        state.search_calls += 1
        if state.search_calls in state.fail_on:
            raise ToolError("search_unavailable", "search backend timed out")
        return {
            "results": [
                {
                    "title": "OpenTelemetry GenAI conventions",
                    "snippet": "The GenAI semantic conventions are still in development.",
                }
            ]
        }

    def ticket_create(args: dict) -> Any:
        ticket = {
            "id": f"TCK-{1001 + len(state.tickets)}",
            "title": args["title"],
            "priority": args["priority"],
            "reference": args.get("reference", ""),
        }
        state.tickets.append(ticket)
        return ticket

    def obj(props: dict, required: list) -> dict:
        return {"type": "object", "properties": props, "required": required}

    defs = [
        ("get_weather", "Get the current weather for a city.", weather,
         obj({"city": {"type": "string"}}, ["city"])),
        ("calculator", "Do arithmetic on two numbers.", calculator,
         obj({"op": {"type": "string", "enum": ["add", "sub", "mul", "div"]},
              "a": {"type": "number"}, "b": {"type": "number"}}, ["op", "a", "b"])),
        ("lookup_file", "Read a text file by relative path.", lookup_file,
         obj({"path": {"type": "string"}}, ["path"])),
        ("flaky_search", "Search the web for a query (may fail transiently).", flaky_search,
         obj({"query": {"type": "string"}}, ["query"])),
        ("ticket_create", "Create a support ticket.", ticket_create,
         obj({"title": {"type": "string"},
              "priority": {"type": "string", "enum": ["low", "medium", "high"]},
              "reference": {"type": "string"}}, ["title", "priority"])),
    ]
    tools = {}
    for name, desc, fn, schema in defs:
        tools[name] = Tool(name, desc, schema, logged(name, fn))
    return tools


def tool_schemas() -> dict:
    return {name: t.schema for name, t in build_tools(ToolState()).items()}


def tool_schema_hash() -> str:
    return stable_hash(tool_schemas())


def tool_specs(tools: dict) -> list:
    return [t.spec() for t in tools.values()]


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True)
