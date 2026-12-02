from trace_regress.schema import NormTrace, Step
from trace_regress.store import Store
from trace_regress.tasks import TASKS_BY_ID, scripted_client
from trace_regress.workflow import approve_golden, record_runs


def st(tool, group=None, status="ok", err=None, tokens=0, latency=0, **args):
    return Step(tool=tool, args=args, status=status, error_type=err, tokens=tokens,
                latency_ms=latency, group=group if group is not None else -1)


def tr(*steps, status="ok", tokens=0, final=""):
    fixed = tuple(s if s.group >= 0 else Step(**{**s.__dict__, "group": i})
                  for i, s in enumerate(steps))
    return NormTrace(steps=fixed, status=status, total_tokens=tokens, final=final)


def make_golden_db(path, task_id="weather_paris", model="fake", variant="good", n=5):
    store = Store(path)
    task = TASKS_BY_ID[task_id]
    runs = record_runs(task, lambda i: scripted_client(task, variant), n, model)
    approve_golden(store, task, model, [r.trace for r in runs], approved_by="test",
                   replace_existing=True)
    return store
