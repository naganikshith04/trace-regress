# trace-regress

A pytest plugin that catches regressions in a local LLM agent by diffing its tool-call traces against approved golden runs.

Built with AI assistance.

## What it does

A small tool-calling agent runs on a local Ollama model. Every run is instrumented with
OpenTelemetry spans (`agent.run`, `chat`, `execute_tool <name>`) and normalized into a trace of
steps: tool name, arguments, status, error type, tokens and bucketed latency. Span ids,
timestamps and durations are dropped, so two runs of the same behaviour compare equal.

- **Golden store (SQLite):** goldens are written only on explicit approval. They carry the model
  digest and the prompt and tool-schema hashes, so a golden is flagged stale when any of them
  change. Goldens export to sorted JSON for review in git.
- **Noise calibration:** from N>=5 recorded runs it derives required tools, stable orderings,
  volatile argument fields, budgets and the model's own noise floor (pairwise drift of the
  model against itself). The pass threshold is `floor_p95 + margin`.
- **Tolerant diff:** Needleman-Wunsch alignment of tool sequences, parallel batches treated as
  unordered sets, per-field matchers (exact, safe regex, numeric tolerance, case/whitespace
  insensitive, ignore), rule checks (required tools, orderings, budgets, expected error path) and
  a drift taxonomy: `wrong_tool`, `bad_args`, `extra_calls`, `missed_calls`,
  `missed_error_path`, `budget_overrun`, `order_change`. `n/a` is never a pass.
- **Local-model invariants (no golden needed):** valid tool name, args match the schema, no retry
  loop, error path recovered, max steps, max tokens, no tool call on an irrelevant task. They run
  first and are reported separately from drift.
- **pytest plugin:** `@pytest.mark.golden("task_id", runs=3, min_pass=2)` plus the `trace_regress`
  fixture. Failures print the aligned diff, the taxonomy and drift versus the noise floor.
- **Strand report:** one offline HTML file with a tolerance slider, keyboard navigation and a copyable
  `trace-regress approve ...` command.

## Quickstart

Offline, with the scripted client (no Ollama needed):

```bash
pip install -e .[dev]
trace-regress record --fake --task weather_paris --model demo --runs 5 --db demo.db
trace-regress approve --task weather_paris --model demo --yes --db demo.db
trace-regress record --fake --task weather_paris --model demo --runs 1 --db demo.db
trace-regress diff --task weather_paris --model demo --db demo.db
trace-regress record --fake --fake-variant skip_tools --task weather_paris --model demo --runs 1 --db demo.db
trace-regress diff --task weather_paris --model demo --db demo.db
trace-regress report --fake --out report.html
```

The first `diff` passes (exit 0). The second prints the aligned strands and `missed_calls`
(exit 1). Open `report.html` from disk.

With a real model:

```bash
ollama pull qwen3:8b
trace-regress record --task weather_paris --model qwen3:8b --runs 5
trace-regress approve --task weather_paris --model qwen3:8b
trace-regress diff --task weather_paris --model qwen3:8b
```

Exit codes: 0 pass, 1 regression (or declined approval), 2 usage error, 3 environment error
(for example Ollama unreachable). `NO_COLOR` is honoured and colour is used only on a tty.

In pytest (see `examples/`):

```python
@pytest.mark.golden("weather_paris", runs=3, min_pass=2)
def test_weather(trace_regress):
    trace_regress.check(TASK, client_factory=lambda i: scripted_client(TASK))
```

Options: `--tr-db`, `--tr-model`, `--tr-golden-file`, `--tr-update-golden` (explicit; refused when
`CI` is set unless `--tr-force` is also given). Environment variables are listed in `.env.example`;
the Ollama URL comes from `TRACE_REGRESS_OLLAMA_URL` (default `http://127.0.0.1:11434`).

## Architecture

```
agent.py     capped loop over a ChatClient (Ollama or scripted FakeClient)  -> OTel spans
tools.py     deterministic stub tools + hand-rolled JSON-schema validation
tracing.py   private TracerProvider, redaction, OTLP/JSON-lines import/export
attrs.py     every span attribute name, pinned in one place (project-defined)
normalize.py spans -> NormTrace
store.py     SQLite goldens, runs, staleness, JSON export/import
calibrate.py runs -> Tolerance + noise floor
diff.py      alignment, matchers, rules, taxonomy  (pure functions)
invariants.py golden-free checks
plugin.py    pytest plugin        cli.py  argparse CLI        report.py  Strand HTML + ASCII
tasks.py     the fixed 12 tasks   inject.py  known mutations   eval/run.py  evaluation harness
```

Core code uses only the standard library plus `ollama` and the OpenTelemetry API/SDK.

## Beyond the original

[Agentest](https://github.com/srpadmanabhuni/agentest) turns OpenTelemetry traces into offline
rule checks on a single trace. It has no approved baselines and does not compare models.

trace-regress adds:

- **Golden traces across model swaps.** A golden is approved per task and model; `compare`
  diffs model B against model A's golden and reports drift, first divergence and taxonomy.
- **Noise-calibrated tolerances.** Tolerances come from repeated runs instead of hand tuning,
  and verdicts show drift next to the model's own noise floor.
- **Local-model failure invariants** that need no golden: unknown tool names, schema-invalid
  arguments, retry loops and unrecovered errors.
- **Safe golden handling.** Goldens carry staleness metadata, are never written silently, and
  `--tr-update-golden` is refused in CI.
- **Detector evaluation.** The eval harness compares strict match, final-output-only and the
  tolerant diff on injected regressions, with held-out tasks.
- **Strand report.** An offline viewer whose slider shows how the tolerance rules decide a verdict.

To be plain about prior art: offtrack and EvalView already offer golden or baseline diffing. The
claimed contribution here is the combination of noise-calibrated tolerances, a cross-model drift
taxonomy, local-model failure invariants and the Strand report in one pytest plugin, not baseline
diffing by itself.

## Evaluation

Method (`python -m trace_regress.eval.run`):

1. Check that each model is pulled and reports the `tools` capability.
2. **Pass rate:** run 12 hand-written tasks N=5 times per model at temperature 0.7 with seeds
   `7..11`; success is a stub-state check. Counts are reported with Wilson 95% intervals.
3. **Noise floor:** calibrate and approve goldens from the 8 tuning tasks only; compute each
   model's self-versus-self pairwise drift.
4. **Detector quality:** inject regressions and benign mutations into the recorded traces and run
   three detectors (strict exact match, final-output-only, tolerant diff). The margin is tuned on
   the tuning tasks; precision, recall and false-alarm rate are reported with counts on the 4
   held-out tasks. Held-out tasks never feed calibration; they use a tolerance derived from one
   reference run plus the tuned margin.
5. **Cross-model drift:** drift of model B against model A's goldens, taxonomy counts and drift
   above the noise floor.

Reproduce:

```bash
python -m trace_regress.eval.run --models qwen3:8b llama3.1:8b --runs 5 --out eval/results
```

Results will be added after the first real run. This repository does not contain measured
results yet, so none are quoted here; the harness writes `eval/results/results.json` and
`results.md`, and the README table should be copied from those files. The offline tests exercise
the harness with scripted models only, which checks the code and not model quality.

## Limitations

- 12 tasks with N=5 runs each give wide confidence intervals.
- Tools are stubs with canned results. Real tool latency, flakiness and side effects are not modeled.
- Span attribute names are pinned by this project (`attrs.py`) because the OpenTelemetry GenAI
  conventions are still changing. OTLP files from other tools may need an adapter.
- Tolerances are heuristic (80% rules, a margin on the noise floor). Any field whose value varies
  across calibration runs is ignored, which can hide a real argument regression.
- Small models stay non-deterministic even with a fixed seed, so noise floors are per task and per model.
- SQLite on Windows is effectively single-writer. WAL lets readers continue while one writer works.
- There is no hosted dashboard. The report is a static file and cannot approve anything itself.
- The tasks are modeled on the BFCL categories but written by hand. No BFCL data was used.
- The final-output-only detector is compared on trace-level mutations that leave the final text
  unchanged, which favours the tolerant diff by construction.
- The screenshot of the report is not committed; generate it with `trace-regress report --fake`.
