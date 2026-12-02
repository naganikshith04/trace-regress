"""T1: scaffold, entry points, CLI help."""

import importlib
import subprocess
import sys

import pytest

MODULES = ["schema", "attrs", "agent", "tools", "tracing", "normalize", "store", "diff",
           "calibrate", "invariants", "plugin", "cli", "report", "tasks", "inject", "fakes",
           "workflow", "eval", "eval.run"]


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports(name):
    importlib.import_module(f"trace_regress.{name}")


def test_plugin_registered_via_entry_point():
    # The project is not pip-installed in the sandbox, so check the declaration in pyproject.toml.
    from pathlib import Path
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.entry-points.pytest11]" in text
    assert 'trace_regress = "trace_regress.plugin"' in text


def test_console_script_registered():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project.scripts]" in text
    assert 'trace-regress = "trace_regress.cli:console_main"' in text
    from trace_regress.cli import console_main
    assert callable(console_main)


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
