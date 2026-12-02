"""T15 + T16: README claims and repository hygiene."""

import io
import json
import re
import shlex
from pathlib import Path

import pytest

from trace_regress.cli import main

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_has_required_sections_and_attribution():
    for heading in ("## What it does", "## Quickstart", "## Architecture",
                    "## Beyond the original", "## Evaluation", "## Limitations"):
        assert heading in README, heading
    assert "Built with AI assistance." in README
    for name in ("Agentest", "offtrack", "EvalView"):
        assert name in README


def test_quickstart_commands_run_with_fake(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    block = re.search(r"## Quickstart.*?```bash\n(.*?)```", README, re.S).group(1)
    commands = [ln for ln in block.splitlines() if ln.startswith("trace-regress ")]
    assert len(commands) >= 4
    for cmd in commands:
        argv = shlex.split(cmd)[1:]
        code = main(argv, out=io.StringIO(), stdin=io.StringIO(""))
        assert code in (0, 1), cmd  # 1 is the documented regression exit for the diff step


def test_readme_numbers_match_committed_results():
    path = ROOT / "eval" / "results" / "results.json"
    if not path.exists():
        assert "Results will be added after the first real run" in README
        assert not re.search(r"\|\s*(qwen3|llama3)[^|]*\|\s*\d", README)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    table = README.split("## Evaluation")[1]
    for model, v in data["phase1_pass_rate"].items():
        o = v["overall"]
        assert model in table and str(o["k"]) in table and str(o["n"]) in table


def test_env_example_covers_every_environment_variable():
    used = set()
    for p in (ROOT / "src" / "trace_regress").rglob("*.py"):
        used |= set(re.findall(r"TRACE_REGRESS_[A-Z_]+", p.read_text(encoding="utf-8")))
    declared = set(re.findall(r"^(TRACE_REGRESS_[A-Z_]+)=", (ROOT / ".env.example").read_text(
        encoding="utf-8"), re.M))
    assert used <= declared


def test_requirements_pinned_and_license():
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").split():
        assert "==" in line
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert lic.startswith("MIT License") and "naganikshith04" in lic


def test_ci_workflow_matrix_and_no_update_flags():
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "\t" not in text and "jobs:" in text and "steps:" in text
    for needle in ("windows-latest", "ubuntu-latest", '"3.10"', '"3.12"', "ruff check",
                   'pytest -m "not live"', "report --fake", "git diff --exit-code"):
        assert needle in text, needle
    assert "--tr-update-golden" not in text and "--tr-force" not in text


def test_gitignore_covers_db_files_and_contributing_explains_reapproval():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "*.db" in ignore and "*.db-wal" in ignore
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "Re-approving goldens" in contributing and "trace-regress approve" in contributing


@pytest.mark.parametrize("path", [p for p in (ROOT / "src").rglob("*.py")])
def test_no_todo_or_machine_paths_in_source(path):
    text = path.read_text(encoding="utf-8")
    assert "TODO" not in text and "FIXME" not in text
    assert "C:\\Users" not in text and "/home/" not in text
