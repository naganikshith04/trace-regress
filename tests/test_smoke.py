"""T1: scaffold, entry points, CLI help."""

import importlib
import subprocess
import sys
from importlib import metadata

import pytest

MODULES = ["schema", "attrs", "agent", "tools", "tracing", "normalize", "store", "diff",
           "calibrate", "invariants", "plugin", "cli", "report", "tasks", "inject", "fakes",
           "workflow", "eval", "eval.run"]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports(name):
    importlib.import_module(f"trace_regress.{name}")


def test_plugin_registered_via_entry_point():
    eps = metadata.entry_points(group="pytest11")
    assert any(ep.name == "trace_regress" and ep.value == "trace_regress.plugin" for ep in eps)


def test_console_script_registered():
    eps = metadata.entry_points(group="console_scripts")
    assert any(ep.name == "trace-regress" for ep in eps)


def test_schema_version_constant():
    from trace_regress.schema import SCHEMA_VER
    assert isinstance(SCHEMA_VER, int) and SCHEMA_VER >= 1


def test_cli_help_exits_zero_and_lists_subcommands():
    proc = subprocess.run([sys.executable, "-m", "trace_regress.cli", "--help"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0
    for cmd in ("record", "diff", "approve", "export", "import", "compare", "report"):
        assert cmd in proc.stdout


def test_frozen_dataclasses():
    from dataclasses import FrozenInstanceError

    from trace_regress.schema import DiffResult, NormTrace, Step, Tolerance
    for obj, attr in ((Step("a"), "tool"), (NormTrace(), "status"), (Tolerance(), "threshold"),
                      (DiffResult("pass"), "verdict")):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, "x")


def test_no_forbidden_dependencies():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    for banned in ("deepdiff", "fastapi", "pydantic"):
        assert banned not in text
