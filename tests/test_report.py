"""T12 + T13 (HTML): the Strand report."""

import json
import re
import shutil
import subprocess

import pytest
from helpers import st, tr

from trace_regress.calibrate import calibrate
from trace_regress.report import (
    PALETTE,
    build_group,
    contrast_ratio,
    fake_groups,
    render_html,
)
from trace_regress.schema import Tolerance

HOSTILE = "</script><img src=x onerror=alert(1)>"


def _html(groups, **kw):
    return render_html(groups, **kw)


def _data(html):
    m = re.search(r'<script type="application/json" id="tr-data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def _group(golden=None, cand=None, tol=None, task="t1"):
    golden = golden or tr(st("a", x=1), st("b"))
    cand = cand or tr(st("a", x=1), st("c"), st("d"))
    lanes = [{"label": "m-a", "model": "m-a", "run_id": "r1", "trace": cand}]
    return build_group(task, golden, tol or Tolerance(threshold=0.05), lanes)


def test_embedded_json_parses_and_has_expected_shape():
    data = _data(_html([_group()]))
    g = data["groups"][0]
    lane = g["lanes"][0]
    assert g["task_id"] == "t1" and g["ncols"] >= 3
    assert len(lane["pos"]) == g["ncols"] and len(lane["drift_cells"]) == len(lane["cols"])
    assert lane["approve_cmd"].startswith("trace-regress approve --task t1 --model m-a")
    assert [c["op"] for c in lane["cols"]] == ["match", "sub", "extra"]


def test_hostile_tool_name_is_escaped_everywhere():
    golden = tr(st(HOSTILE, x=1))
    html = _html([_group(golden=golden, cand=tr(st(HOSTILE, x=2)), task=HOSTILE)])
    assert "</script><img" not in html and "<img" not in html
    assert "\\u003c/script\\u003e" in html
    assert _data(html)["groups"][0]["task_id"] == HOSTILE
    assert "innerHTML" not in html and "document.write" not in html and "eval(" not in html


def test_no_external_urls_and_self_contained():
    html = _html(fake_groups())
    assert not re.search(r"https?://", html)
    assert "<link" not in html and "src=" not in html and "@import" not in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html


def test_fake_report_covers_twelve_tasks_and_labels_source():
    html = _html(fake_groups(), source="scripted demo")
    data = _data(html)
    assert len(data["groups"]) == 12 and data["meta"]["task_count"] == 12
    assert data["meta"]["source"] == "scripted demo"


def test_missing_golden_group_is_an_error_group():
    g = build_group("t9", None, None, [])
    assert g["error"] == "Golden missing for task t9. Approve a baseline first."
    assert _data(_html([g]))["groups"][0]["error"]


def test_lane_without_trace_is_an_error_lane():
    g = build_group("t1", tr(st("a")), Tolerance(),
                    [{"label": "m", "model": "m", "run_id": "", "trace": None,
                      "error": "Model timed out"}])
    assert g["lanes"][0]["error"] == "Model timed out"


def test_accessibility_and_state_hooks_exist():
    html = _html([_group()])
    assert "aria-label" in html and 'role="status"' in html and "sr-only" in html
    assert "prefers-reduced-motion" in html and ":focus-visible" in html
    assert "No strands yet. Run one." in html and "aria-busy" in html
    assert "Matched " in html and "copy command" in html and 'e.key==="1"' in html
    assert "ArrowRight" in html and "ArrowDown" in html


def test_every_bead_type_has_a_distinct_shape_class():
    html = _html([_group()])
    css = html.split("</style>")[0]
    shapes = {}
    for cls in ("match", "sub", "gap", "extra", "error"):
        m = re.search(r"\.bead-%s::before\{([^}]*)\}" % cls, css)
        assert m, cls
        shapes[cls] = re.sub(r"background:[^;]*;?|border-color:[^;]*;?|transform:[^;]*;?", "",
                             m.group(1)).strip()
    assert len(set(shapes.values())) == 5


def test_palette_contrast_meets_aa():
    for fg in ("ink", "muted"):
        for bg in ("bg", "surface"):
            assert contrast_ratio(PALETTE[fg], PALETTE[bg]) >= 4.5, (fg, bg)
    assert contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)
    for key, value in PALETTE.items():
        assert value in _html([])


def test_empty_report_renders():
    data = _data(_html([]))
    assert data["groups"] == [] and data["meta"]["task_count"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_classification_logic_via_node(tmp_path):
    html = _html([_group()])
    logic = re.search(r'<script id="tr-logic">(.*?)</script>', html, re.S).group(1)
    checks = r"""
const lane={error:null,violations:[],drift_cells:[0,1,1],cols:[
 {op:'match',drift:0,g:'a',c:'a'},{op:'sub',drift:1,g:'b',c:'c'},{op:'extra',drift:1,g:null,c:'d'}]};
const assert=require('assert');
assert.strictEqual(TR.cellState(lane.cols[1],0.05),'sub');
assert.strictEqual(TR.cellState(lane.cols[1],1),'match');
assert.strictEqual(TR.cellState(lane.cols[2],0.5),'extra');
assert.strictEqual(TR.laneVerdict(lane,0.05),'fail');
assert.strictEqual(TR.laneVerdict(lane,0.7),'pass');
assert.strictEqual(TR.laneVerdict(Object.assign({},lane,{violations:['missed_calls']}),1),'fail');
assert.strictEqual(TR.laneVerdict(Object.assign({},lane,{error:'x'}),1),'error');
assert.strictEqual(TR.laneSummary(lane,0.05),'Matched 1/3. 1 gap at step 3. 1 substitution at step 2.');
assert.deepStrictEqual(TR.summarize([{lanes:[lane,lane]}],1),{pass:2,fail:0,error:0,total:2});
console.log('ok');
"""
    script = tmp_path / "logic_check.js"
    script.write_text(logic + checks, encoding="utf-8")
    proc = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_calibrated_tolerance_feeds_group_threshold():
    runs = [tr(st("a"), st("b")) for _ in range(5)]
    g = build_group("t", runs[0], calibrate(runs), [
        {"label": "x", "model": "x", "run_id": "1", "trace": runs[1], "error": None}])
    assert g["threshold"] == pytest.approx(0.05) and g["lanes"][0]["verdict"] == "pass"
