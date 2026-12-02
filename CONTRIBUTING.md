# Contributing

## Setup

```bash
pip install -e .[dev]
pytest -m "not live"
```

Tests never need the network or Ollama. Tests marked `live` are skipped unless
`TRACE_REGRESS_LIVE=1` is set and Ollama is running.

## Re-approving goldens

Goldens are reviewed artifacts. Nothing writes one silently.

1. Record fresh runs: `trace-regress record --task weather_paris --model fake --fake --runs 5`
2. Review and approve: `trace-regress approve --task weather_paris --model fake` (type `y`, or pass `--yes`).
3. Export for git review: `trace-regress export --out examples/goldens.json`
4. Commit the diff of `examples/goldens.json` and explain in the PR why the baseline changed.

Inside pytest, `--tr-update-golden` re-records and approves. It is refused when the `CI`
environment variable is set unless `--tr-force` is also passed. CI never passes either flag,
and a test fails the build if the committed example goldens change during the run.

## Style

`ruff check .` must pass (config in `pyproject.toml`). Keep the core on the standard library
(dataclasses, sqlite3, argparse); do not add pydantic, fastapi or deepdiff.
