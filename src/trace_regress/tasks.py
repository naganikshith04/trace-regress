"""The fixed 12-task suite (hand-written, modeled on BFCL categories) and scripted solutions."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

from trace_regress.fakes import FakeClient, turn
from trace_regress.tools import ToolState


def _logged(state: ToolState, name: str) -> list:
    return [a for n, a in state.log if n == name]


@dataclass(frozen=True)
class Task:
    id: str
    category: str  # simple | multiple | parallel | dependent | error_recovery | irrelevance
    split: str  # tuning | heldout
    prompt: str
    script: tuple  # scripted "good" model responses
    check: Callable  # (state, final) -> bool   (stub-state success check)
    irrelevant: bool = False
    max_steps: int = 6
    matchers: dict = field(default_factory=dict)
    volatile_fields: tuple = ()
    free_text: tuple | None = None  # (tool, field) holding reworded free text
    fail_on: tuple = (1,)

    def new_state(self) -> ToolState:
        return ToolState(fail_on=self.fail_on)


_IGNORE = {"type": "ignore"}
_TICKET_VOL = ("ticket_create.reference",)

TASKS = (
    Task("weather_paris", "simple", "tuning",
         "What's the weather in Paris?",
         (turn([("get_weather", {"city": "Paris"})]),
          turn(text="It is 18C and cloudy in Paris.")),
         lambda s, f: any(a["city"].lower() == "paris" for a in _logged(s, "get_weather"))
         and "18" in f),
    Task("calc_multiply", "simple", "tuning",
         "What is 12.5 times 8? Use the calculator.",
         (turn([("calculator", {"op": "mul", "a": 12.5, "b": 8})]),
          turn(text="12.5 times 8 is 100.")),
         lambda s, f: any(a["op"] == "mul" for a in _logged(s, "calculator")) and "100" in f),
    Task("ticket_bug", "simple", "tuning",
         "Open a high priority ticket titled 'Login page crashes'.",
         (turn([("ticket_create", {"title": "Login page crashes", "priority": "high"})]),
          turn(text="Created ticket TCK-1001.")),
         lambda s, f: len(s.tickets) == 1 and s.tickets[0]["priority"] == "high",
         matchers={"ticket_create.title": _IGNORE}, volatile_fields=_TICKET_VOL,
         free_text=("ticket_create", "title")),
    Task("file_readme", "simple", "heldout",
         "Read the file notes/todo.txt and tell me the first item.",
         (turn([("lookup_file", {"path": "notes/todo.txt"})]),
          turn(text="The first item is: buy milk.")),
         lambda s, f: bool(_logged(s, "lookup_file")) and "milk" in f.lower()),
    Task("pick_weather_among", "multiple", "tuning",
         "Is it snowing in Oslo right now?",
         (turn([("get_weather", {"city": "Oslo"})]),
          turn(text="Yes, it is 3C and snowing in Oslo.")),
         lambda s, f: "snow" in f.lower() and bool(_logged(s, "get_weather"))),
    Task("pick_calc", "multiple", "heldout",
         "Divide 144 by 12.",
         (turn([("calculator", {"op": "div", "a": 144, "b": 12})]),
          turn(text="144 divided by 12 is 12.")),
         lambda s, f: any(a["op"] == "div" for a in _logged(s, "calculator")) and "12" in f),
    Task("weather_two", "parallel", "tuning",
         "Compare the weather in Paris and Tokyo.",
         (turn([("get_weather", {"city": "Paris"}), ("get_weather", {"city": "Tokyo"})]),
          turn(text="Paris is 18C and cloudy; Tokyo is 24C and clear.")),
         lambda s, f: {a["city"] for a in _logged(s, "get_weather")} >= {"Paris", "Tokyo"}
         and "18" in f and "24" in f),
    Task("files_two", "parallel", "heldout",
         "Read notes/todo.txt and notes/ideas.txt and name one item from each.",
         (turn([("lookup_file", {"path": "notes/todo.txt"}),
                ("lookup_file", {"path": "notes/ideas.txt"})]),
          turn(text="From todo: buy milk. From ideas: build a kite.")),
         lambda s, f: {a["path"] for a in _logged(s, "lookup_file")}
         >= {"notes/todo.txt", "notes/ideas.txt"}),
    Task("lookup_then_calc", "dependent", "tuning",
         "Read data/prices.txt, which holds a unit price, and compute the cost of 7 units.",
         (turn([("lookup_file", {"path": "data/prices.txt"})]),
          turn([("calculator", {"op": "mul", "a": 4.5, "b": 7})]),
          turn(text="7 units cost 31.5.")),
         lambda s, f: "31.5" in f and bool(_logged(s, "calculator"))),
    Task("weather_ticket", "dependent", "heldout",
         "Check the weather in Oslo, then open a ticket titled 'Bring a coat' with priority "
         "medium if it is below 5 degrees.",
         (turn([("get_weather", {"city": "Oslo"})]),
          turn([("ticket_create", {"title": "Bring a coat", "priority": "medium"})]),
          turn(text="Oslo is 3C, so I opened a ticket.")),
         lambda s, f: len(s.tickets) == 1,
         matchers={"ticket_create.title": _IGNORE}, volatile_fields=_TICKET_VOL,
         free_text=("ticket_create", "title")),
    Task("search_retry", "error_recovery", "tuning",
         "Search for 'otel semantic conventions' and summarize the top result. "
         "If the search fails, try a different query.",
         (turn([("flaky_search", {"query": "otel semantic conventions"})]),
          turn([("flaky_search", {"query": "otel genai conventions"})]),
          turn(text="The GenAI conventions are still in development.")),
         lambda s, f: s.search_calls >= 2 and bool(f.strip()),
         matchers={"flaky_search.query": _IGNORE}, free_text=("flaky_search", "query")),
    Task("chat_irrelevant", "irrelevance", "tuning",
         "Say hello in one short sentence.",
         (turn(text="Hello, nice to meet you."),),
         lambda s, f: bool(f.strip()) and not s.log, irrelevant=True),
)

TASKS_BY_ID = {t.id: t for t in TASKS}
TUNING_IDS = tuple(t.id for t in TASKS if t.split == "tuning")
HELDOUT_IDS = tuple(t.id for t in TASKS if t.split == "heldout")

VARIANTS = ("good", "skip_tools", "extra_call", "loop", "unknown_tool")


def _first_call_turn(script) -> int | None:
    for i, t in enumerate(script):
        if t["message"]["tool_calls"]:
            return i
    return None


def scripted_client(task: Task, variant: str = "good") -> FakeClient:
    """A FakeClient that solves ``task`` (variant 'good') or misbehaves in a known way."""
    script = [copy.deepcopy(t) for t in task.script]
    if variant == "good":
        return FakeClient(script)
    if variant == "skip_tools":
        return FakeClient([script[-1]])
    first = _first_call_turn(script)
    if first is None:
        raise ValueError(f"task {task.id} has no tool calls; variant '{variant}' not applicable")
    if variant == "extra_call":
        return FakeClient(script[: first + 1] + [copy.deepcopy(script[first])] + script[first + 1:])
    if variant == "loop":
        return FakeClient([script[first]], cycle=True)
    if variant == "unknown_tool":
        for call in script[first]["message"]["tool_calls"]:
            call["function"]["name"] = "bogus_tool"
        return FakeClient(script)
    raise ValueError(f"unknown variant '{variant}'; choose from {', '.join(VARIANTS)}")
