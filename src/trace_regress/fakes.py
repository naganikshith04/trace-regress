"""Scripted stand-in for an Ollama client (used by tests, --fake and the offline eval)."""

from __future__ import annotations

import copy


def turn(calls=(), text: str = "", prompt_tokens: int = 20, eval_tokens: int = 10) -> dict:
    """Build one model response. ``calls`` is a sequence of (tool_name, arguments)."""
    return {
        "message": {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {"function": {"name": name, "arguments": args}} for name, args in calls
            ],
        },
        "prompt_eval_count": prompt_tokens,
        "eval_count": eval_tokens,
    }


class FakeClient:
    """Replays a list of responses; records every request it receives."""

    def __init__(self, script, cycle: bool = False):
        self.script = list(script)
        self.cycle = cycle
        self.calls: list = []
        self._i = 0

    def chat(self, model, messages, tools=None, options=None):
        self.calls.append(
            {"model": model, "messages": [dict(m) for m in messages],
             "tools": tools, "options": options}
        )
        if self.cycle and self.script:
            resp = self.script[self._i % len(self.script)]
        elif self._i < len(self.script):
            resp = self.script[self._i]
        else:
            resp = turn(text="(script exhausted)")
        self._i += 1
        return copy.deepcopy(resp)
