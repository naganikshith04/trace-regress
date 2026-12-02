"""T9 + T13 (terminal): CLI cycle with --fake, exit codes, colour rules, strand snapshot."""

import io

import pytest
from helpers import st, tr

from trace_regress.cli import main
from trace_regress.diff import diff_traces
from trace_regress.report import LEGEND, ascii_strand


class TTY(io.StringIO):
    def isatty(self):
        return True


def run(argv, stdin="", out=None):
    buf = out or io.StringIO()
    code = main(argv, out=buf, stdin=io.StringIO(stdin))
    return code, buf.getvalue()


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "cli.db")


def record(db, variant="good", runs=5, task="weather_paris", model="m1"):
    return run(["record", "--fake", "--fake-variant", variant, "--task", task, "--model", model,
                "--runs", str(runs), "--db", db])


def test_full_cycle_record_approve_diff(db):
    code, text = record(db)
    assert code == 0 and "recorded 5 run(s)" in text
    code, text = run(["approve", "--task", "weather_paris", "--model", "m1", "--yes",
                      "--db", db])
    assert code == 0 and "approved golden" in text and "noise floor" in text
    record(db, runs=1)
    code, text = run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db])
    assert code == 0 and "[PASS]" in text
    record(db, variant="skip_tools", runs=1)
    code, text = run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db])
    assert code == 1 and "[FAIL]" in text and "missed_calls" in text and "legend:" in text


def test_approve_requires_confirmation(db):
    record(db)
    code, text = run(["approve", "--task", "weather_paris", "--model", "m1", "--db", db],
                     stdin="n\n")
    assert code == 1 and "Not approved" in text
    assert run(["export", "--db", db])[1].strip() == "[]"
    code, _ = run(["approve", "--task", "weather_paris", "--model", "m1", "--db", db],
                  stdin="y\n")
    assert code == 0
    assert run(["approve", "--task", "weather_paris", "--model", "m1", "--db", db],
               stdin="")[0] == 1  # EOF is not consent


def test_usage_errors_exit_two(db, capsys):
    assert main([], out=io.StringIO()) == 2
    assert main(["record"], out=io.StringIO()) == 2
    assert run(["record", "--fake", "--task", "nope", "--db", db])[0] == 2
    assert "Unknown task 'nope'" in capsys.readouterr().err
    assert run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db])[0] == 2
    assert "Golden missing for task weather_paris" in capsys.readouterr().err
    record(db, runs=2)
    assert run(["approve", "--task", "weather_paris", "--model", "m1", "--yes",
                "--db", db])[0] == 2
    assert "needs at least 5" in capsys.readouterr().err
    assert run(["compare", "--models", "only-one", "--db", db])[0] == 2
    assert run(["report", "--db", db])[0] == 2
    assert run(["import", "--file", "missing.json", "--db", db])[0] == 2


def test_help_exits_zero(capsys):
    assert main(["--help"]) == 0
    assert "record" in capsys.readouterr().out


def test_export_import_and_replace(db, tmp_path):
    record(db)
    run(["approve", "--task", "weather_paris", "--model", "m1", "--yes", "--db", db])
    out_file = tmp_path / "g.json"
    assert run(["export", "--out", str(out_file), "--db", db])[0] == 0
    other = str(tmp_path / "other.db")
    assert run(["import", "--file", str(out_file), "--db", other])[0] == 0
    assert run(["import", "--file", str(out_file), "--db", other])[0] == 2
    assert run(["import", "--file", str(out_file), "--replace", "--db", other])[0] == 0


def test_compare_models_and_report(db, tmp_path):
    record(db, model="a")
    run(["approve", "--task", "weather_paris", "--model", "a", "--yes", "--db", db])
    record(db, variant="extra_call", runs=1, model="b")
    code, text = run(["compare", "--models", "a", "b", "--task", "weather_paris", "--db", db])
    assert code == 1 and "extra_calls" in text and "above_floor" in text
    code, text = run(["compare", "--models", "a", "b", "--task", "weather_paris", "--json",
                      "--db", db])
    assert '"above_floor": true' in text
    out = tmp_path / "r.html"
    code, _ = run(["report", "--models", "a", "b", "--task", "weather_paris", "--out", str(out),
                   "--db", db])
    assert code == 0 and "<!doctype html>" in out.read_text(encoding="utf-8")


def test_report_fake_builds_artifact(tmp_path):
    out = tmp_path / "demo.html"
    code, text = run(["report", "--fake", "--out", str(out)])
    assert code == 0 and "12 task(s)" in text and out.stat().st_size > 5000


def test_no_color_and_tty_behaviour(db, monkeypatch):
    record(db)
    run(["approve", "--task", "weather_paris", "--model", "m1", "--yes", "--db", db])
    record(db, runs=1)
    monkeypatch.delenv("NO_COLOR", raising=False)
    _, colored = run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db],
                     out=TTY())
    assert "\x1b[32m" in colored and "[PASS]" in colored
    monkeypatch.setenv("NO_COLOR", "1")
    _, plain = run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db], out=TTY())
    assert "\x1b[" not in plain and "[PASS]" in plain
    monkeypatch.delenv("NO_COLOR")
    _, piped = run(["diff", "--task", "weather_paris", "--model", "m1", "--db", db])
    assert "\x1b[" not in piped


def test_ascii_strand_snapshot():
    res = diff_traces(tr(st("get_weather"), st("calculator")),
                      tr(st("get_weather"), st("lookup_file")))
    expected = "\n".join([
        "step    1" + " " * 16 + "2",
        "golden      get_weather      calculator",
        "run     (o) get_weather  <x> lookup_file",
        "",
        LEGEND,
    ])
    assert ascii_strand(res) == expected


def test_ascii_strand_gaps_and_edge_cases():
    res = diff_traces(tr(st("a"), st("b")), tr(st("a"), st("b"), st("c")))
    lines = ascii_strand(res).splitlines()
    assert lines[2].endswith("[+] c") and "--" in lines[1]
    res = diff_traces(tr(st("a"), st("b")), tr(st("a")))
    assert "( ) --" in ascii_strand(res)
    assert "no tool calls" in ascii_strand(diff_traces(tr(), tr()))
    assert "nothing to compare" in ascii_strand(diff_traces(None, None))
