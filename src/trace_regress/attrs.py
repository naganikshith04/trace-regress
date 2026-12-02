"""Single adapter for every span attribute name this project reads or writes.

The OpenTelemetry GenAI semantic conventions are still in flux, so every key is pinned here
and marked project-defined. Changing a name means changing it in this file only and bumping
``SCHEMA_VER``. No instrumentation package is used.
"""

from __future__ import annotations

TOOL_NAME = "gen_ai.tool.name"
TOOL_ARGS = "gen_ai.tool.call.arguments"
OP_NAME = "gen_ai.operation.name"

SCHEMA = "trace_regress.schema_ver"
MODEL = "trace_regress.model"
STEP_STATUS = "trace_regress.step.status"
ERROR_TYPE = "trace_regress.step.error_type"
GROUP = "trace_regress.step.group"
SEQ = "trace_regress.step.seq"
STEP_TOKENS = "trace_regress.step.tokens"
CHAT_TOKENS = "trace_regress.chat.tokens"
RUN_STATUS = "trace_regress.run.status"
TOTAL_TOKENS = "trace_regress.run.total_tokens"
FINAL = "trace_regress.run.final"

# Every key above is pinned by this project; none is claimed to be a stable upstream name.
PROJECT_DEFINED = {
    key: "project-defined"
    for key in (
        TOOL_NAME, TOOL_ARGS, OP_NAME, SCHEMA, MODEL, STEP_STATUS, ERROR_TYPE, GROUP, SEQ,
        STEP_TOKENS, CHAT_TOKENS, RUN_STATUS, TOTAL_TOKENS, FINAL,
    )
}
