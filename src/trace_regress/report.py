"""Terminal strand view and the self-contained 'Strand' HTML report (no network, no npm)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from trace_regress.diff import canon_steps, diff_traces
from trace_regress.schema import DiffResult, NormTrace, Tolerance
from trace_regress.store import utc_now

PALETTE = {
    "bg": "#04060D", "surface": "#212126", "ink": "#E4ECF3", "muted": "#7494B0",
    "accent": "#7EE0B5", "accent2": "#F2B35E", "violet": "#B79CFF",
}


def _lum(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    chans = []
    for i in (0, 2, 4):
        v = int(h[i:i + 2], 16) / 255
        chans.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def contrast_ratio(a: str, b: str) -> float:
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# ---------------------------------------------------------------- terminal strand
SYMBOLS = {"match": "(o)", "sub": "<x>", "missing": "( )", "extra": "[+]"}
LEGEND = "legend: (o) match  <x> substitution  ( ) gap: golden step missing  [+] extra call"


def ascii_strand(res: DiffResult) -> str:
    """Aligned strands in plain ASCII: golden on top, the run below, one column per step."""
    if res.verdict == "n/a":
        return "(no strand: nothing to compare)\n" + LEGEND
    if not res.columns:
        return "(no tool calls on either side)\n" + LEGEND
    g_cells, c_cells = [], []
    for col in res.columns:
        g_cells.append("    " + (col["g"] or "--"))
        c_cells.append(f"{SYMBOLS[col['op']]} " + (col["c"] or "--"))
    widths = [max(len(a), len(b)) for a, b in zip(g_cells, c_cells)]

    def row(label: str, cells: list) -> str:
        return (label.ljust(8) + "  ".join(c.ljust(w) for c, w in zip(cells, widths))).rstrip()

    nums = [str(i + 1) for i in range(len(widths))]
    return "\n".join([row("step", nums), row("golden", g_cells), row("run", c_cells), "", LEGEND])


# ---------------------------------------------------------------- report data
def _lane_data(label, model, run_id, golden, tol, trace, approve_cmd, error=None) -> dict:
    base = {"label": label, "model": model, "run_id": run_id, "approve_cmd": approve_cmd,
            "error": error, "cols": [], "steps": [], "drift_cells": [], "violations": [],
            "taxonomy": [], "pos": [], "verdict": "error" if error else "n/a", "drift": 0.0}
    return base if trace is None else {**base, "_trace": trace}


def build_group(task_id: str, golden: NormTrace | None, tol: Tolerance | None,
                lanes: list, approve_cmd: str = "") -> dict:
    """lanes: dicts with label, model, run_id, trace (NormTrace|None), error (str|None)."""
    if golden is None:
        return {"task_id": task_id, "ncols": 0, "golden_steps": [], "golden_idx": [],
                "lanes": [], "error": f"Golden missing for task {task_id}. "
                                      "Approve a baseline first."}
    tol = tol or Tolerance()
    gsteps = canon_steps(golden.steps)
    keys = {(i, 0) for i in range(len(gsteps))}
    prepared = []
    for ln in lanes:
        if ln.get("trace") is None:
            prepared.append((ln, None, [], []))
            continue
        res = diff_traces(golden, ln["trace"], tol)
        keyed, last, extra = [], -1, 0
        for col in res.columns:
            if col["gi"] is not None:
                key, last, extra = (col["gi"], 0), col["gi"], 0
            else:
                extra += 1
                key = (last, extra)
            keyed.append(key)
            keys.add(key)
        prepared.append((ln, res, canon_steps(ln["trace"].steps), keyed))
    order = sorted(keys)
    where = {k: i for i, k in enumerate(order)}
    out_lanes = []
    for ln, res, steps, keyed in prepared:
        cmd = approve_cmd or (
            f"trace-regress approve --task {shlex.quote(task_id)} "
            f"--model {shlex.quote(str(ln['model']))} --runs-from {shlex.quote(str(ln['run_id']))}")
        if res is None:
            out_lanes.append({**_lane_data(ln["label"], ln["model"], ln["run_id"], golden, tol,
                                           None, cmd, ln.get("error") or "No run recorded."),
                              "pos": [-1] * len(order)})
            continue
        pos = [-1] * len(order)
        for k, key in enumerate(keyed):
            pos[where[key]] = k
        out_lanes.append({
            "label": ln["label"], "model": ln["model"], "run_id": ln["run_id"],
            "approve_cmd": cmd, "error": None, "pos": pos,
            "cols": [dict(c) for c in res.columns],
            "steps": [{"tool": s.tool, "args": json.dumps(s.args, sort_keys=True),
                       "status": s.status, "error_type": s.error_type} for s in steps],
            "drift_cells": [c["drift"] for c in res.columns],
            "violations": list(res.violations), "taxonomy": list(res.taxonomy),
            "verdict": res.verdict, "drift": res.drift, "threshold": res.threshold,
        })
    return {
        "task_id": task_id, "ncols": len(order), "error": None,
        "golden_steps": [{"tool": s.tool, "args": json.dumps(s.args, sort_keys=True)}
                         for s in gsteps],
        "golden_idx": [k[0] if k[1] == 0 else -1 for k in order],
        "lanes": out_lanes, "threshold": tol.threshold,
    }


def store_groups(store, task_ids, models) -> list:
    """Golden from models[0]; one lane per model (its latest recorded run)."""
    groups = []
    for tid in task_ids:
        base = store.load_golden(tid, models[0])
        lanes = []
        for m in models:
            run_id = store.latest_run_id(tid, m)
            trace = store.latest_run(tid, m)
            lanes.append({"label": m, "model": m, "run_id": run_id or "", "trace": trace,
                          "error": None if trace else f"No run recorded for {m}."})
        groups.append(build_group(tid, base.trace if base else None,
                                  base.tolerance if base else None, lanes))
    return groups


def fake_groups() -> list:
    """Scripted demo data: real scripted runs through the real pipeline, labelled as such."""
    from trace_regress.store import Store
    from trace_regress.tasks import TASKS, scripted_client
    from trace_regress.workflow import approve_golden, record_runs

    store = Store(":memory:")
    variants = ["good", "skip_tools", "extra_call", "unknown_tool"]
    groups = []
    for n, task in enumerate(TASKS):
        runs = record_runs(task, lambda i, t=task: scripted_client(t), 5, "model-a")
        golden, tol = approve_golden(store, task, "model-a", [r.trace for r in runs],
                                     replace_existing=True)
        lanes = [{"label": "model-a (good)", "model": "model-a", "run_id": "demo",
                  "trace": runs[0].trace}]
        variant = variants[n % len(variants)]
        try:
            alt = record_runs(task, lambda i, t=task, v=variant: scripted_client(t, v), 1,
                              "model-b")[0].trace
            lanes.append({"label": f"model-b ({variant})", "model": "model-b",
                          "run_id": "demo", "trace": alt})
        except ValueError:
            lanes.append({"label": "model-b (good)", "model": "model-b", "run_id": "demo",
                          "trace": runs[1].trace})
        groups.append(build_group(task.id, golden, tol, lanes))
    store.close()
    return groups


def _embed(data: dict) -> str:
    raw = json.dumps(data, sort_keys=True)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(groups: list, source: str = "recorded runs", default_threshold=None) -> str:
    if default_threshold is None:
        ths = [g.get("threshold") for g in groups if g.get("threshold") is not None]
        default_threshold = ths[0] if ths else 0.05
    data = {"meta": {"source": source, "generated": utc_now(),
                     "default_threshold": default_threshold, "task_count": len(groups)},
            "groups": groups}
    html = _TEMPLATE
    for key, val in PALETTE.items():
        html = html.replace(f"__{key.upper()}__", val)
    return html.replace("__DATA__", _embed(data))


def write_report(path, groups: list, source: str = "recorded runs") -> Path:
    p = Path(path)
    p.write_text(render_html(groups, source), encoding="utf-8")
    return p


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>trace-regress strands</title>
<style>
:root{--bg:__BG__;--surface:__SURFACE__;--ink:__INK__;--muted:__MUTED__;--accent:__ACCENT__;
--accent2:__ACCENT2__;--violet:__VIOLET__;--line:#2f323d;--ease:cubic-bezier(0.23,1,0.32,1);
--ui:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
--mono:ui-monospace,"Cascadia Code",Consolas,monospace}
*{box-sizing:border-box}
html{color-scheme:dark}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 var(--ui);
font-variant-numeric:tabular-nums}
::selection{background:var(--accent);color:var(--bg)}
a{text-underline-offset:3px}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.top{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);
padding:12px 20px;display:grid;gap:10px}
h1{font-size:20px;margin:0;font-weight:650;text-wrap:balance}
h2{font-size:16px;margin:0 0 8px;font-family:var(--mono);font-weight:600}
.meta{color:var(--muted);font-size:12px;margin:0}
.tol{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.tol label{font-size:12px;color:var(--muted)}
.tol input[type=range]{flex:1;min-width:160px;max-width:420px;accent-color:var(--accent)}
.tol output{font-family:var(--mono);min-width:3ch}
.note{color:var(--muted);font-size:12px}
.strip{display:grid;gap:6px}
.strip-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.strip-name{width:9rem;font-family:var(--mono);font-size:12px;overflow-wrap:anywhere}
.chip{display:inline-grid;place-items:center;width:22px;height:22px;font:600 11px var(--mono);
border-radius:6px;background:var(--surface);transition:background-color .2s var(--ease)}
.chip-pass{background:var(--accent);color:var(--bg);border-radius:50%}
.chip-fail{background:var(--violet);color:var(--bg);border-radius:3px;transform:rotate(0)}
.chip-error{background:var(--accent2);color:var(--bg);border-radius:2px 8px 2px 8px}
.chip-none{color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:20px;padding:20px;
align-items:start}
.group{background:var(--surface);border-radius:12px;padding:14px;margin:0 0 16px;
box-shadow:inset 0 2px 10px rgba(0,0,0,.45)}
.lanes{overflow-x:auto;padding-bottom:6px}
.lane{display:grid;grid-template-columns:9rem 1fr;gap:4px 10px;padding:8px 0;
border-top:1px solid var(--line);min-width:calc(9rem + var(--cols) * 4.5rem)}
.lane:first-child{border-top:0}
.lane-label{font-size:12px;font-family:var(--mono);overflow-wrap:anywhere}
.badge{display:inline-block;margin-left:6px;padding:0 6px;border-radius:4px;font-size:11px;
border:1px solid currentColor}
.badge-pass{color:var(--accent)}.badge-fail{color:var(--violet)}.badge-error{color:var(--accent2)}
.strand{display:grid;grid-template-columns:repeat(var(--cols),minmax(4.5rem,1fr))}
.cell{display:flex;flex-direction:column;align-items:center;min-height:52px}
.tool{font:11px var(--mono);color:var(--muted);text-align:center;overflow-wrap:anywhere;
max-width:4.5rem}
.hole{height:30px}
.summary{grid-column:2;margin:0;font-size:12px;color:var(--muted)}
.bead{position:relative;width:30px;height:30px;padding:0;border:0;background:none;cursor:pointer;
animation:rise .25s var(--ease) both;animation-delay:calc(var(--i,0) * 35ms)}
.bead::before{content:"";position:absolute;inset:5px;transition:background-color .2s var(--ease),
transform .2s var(--ease),border-color .2s var(--ease)}
.bead-match::before{border-radius:50%;background:var(--accent)}
.bead-sub::before{background:var(--violet);clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%);
transform:translateY(3px)}
.bead-gap::before{border-radius:50%;border:2px dashed var(--accent2);transform:translateY(3px)}
.bead-extra::before{background:var(--accent2);clip-path:polygon(50% 0,100% 100%,0 100%);
transform:translateY(3px)}
.bead-error::before{background:var(--accent2);
clip-path:polygon(0 15%,35% 0,50% 30%,65% 0,100% 15%,85% 50%,100% 85%,60% 100%,50% 70%,35% 100%,0 85%,15% 50%)}
.bead.sel::after{content:"";position:absolute;left:4px;right:4px;bottom:-4px;height:2px;
background:var(--ink)}
@keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.banner{margin:0 0 8px;padding:8px 10px;border-radius:8px;background:var(--bg);
color:var(--accent2);font-size:13px}
.pane{position:sticky;top:150px;background:var(--surface);border-radius:12px;padding:14px;
box-shadow:inset 0 2px 10px rgba(0,0,0,.45)}
.pane h3{margin:0 0 6px;font-size:14px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.panel{background:var(--bg);border-radius:8px;padding:8px;min-height:80px;
transition:opacity .2s var(--ease)}
.panel h4{margin:0 0 4px;font-size:12px;color:var(--muted);font-weight:600}
.panel ol{margin:0;padding-left:18px;font:12px var(--mono);overflow-wrap:anywhere}
.panel li.hit{color:var(--accent)}
.pane[data-front="golden"] .panel-cand{opacity:.45}
.pane[data-front="candidate"] .panel-gold{opacity:.45}
.cmd{display:block;margin:10px 0 6px;padding:8px;background:var(--bg);border-radius:8px;
font:12px var(--mono);overflow-wrap:anywhere;user-select:all}
button.act{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid var(--muted);
background:transparent;color:var(--ink);cursor:pointer;transition:transform .15s var(--ease)}
button.act:active{transform:scale(.97)}
@media (hover:hover){button.act:hover{border-color:var(--accent)}}
.empty{padding:24px;border:1px dashed var(--muted);border-radius:12px;color:var(--muted)}
.empty code{display:block;margin-top:8px;color:var(--ink);font-family:var(--mono)}
@media (max-width:860px){.layout{grid-template-columns:1fr;padding:12px}.pane{position:static}
.top{position:static}.strip-name{width:100%}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;
transition:none !important}}
</style>
</head>
<body>
<header class="top">
<h1>trace-regress strands</h1>
<p class="meta" id="meta"></p>
<div class="tol">
<label for="tol">tolerance</label>
<input id="tol" type="range" min="0" max="1" step="0.01" value="0.05" aria-label="tolerance slider">
<output id="tol-out" for="tol">0.05</output>
<span class="note">Moves the drift threshold only. Required tools, budgets and error paths stay hard rules.</span>
</div>
<div class="strip" id="strip" aria-label="drift summary by model"></div>
<p class="meta" id="counts" role="status"></p>
</header>
<noscript><p class="banner">This report needs JavaScript to draw strands.</p></noscript>
<main class="layout">
<div>
<p id="status" role="status" class="meta">Loading strands...</p>
<div id="groups" aria-busy="true"></div>
</div>
<aside class="pane" id="pane" data-front="candidate" aria-label="review pane">
<h3 id="rv-title">Review</h3>
<p class="meta" id="rv-hint">Select a bead, then press 1 to flip between golden and candidate.</p>
<div class="cols">
<div class="panel panel-gold"><h4>golden</h4><ol id="rv-gold"></ol></div>
<div class="panel panel-cand"><h4>candidate</h4><ol id="rv-cand"></ol></div>
</div>
<code class="cmd" id="cmd">trace-regress approve --task TASK --model MODEL</code>
<button type="button" class="act" id="copy">copy command</button>
<span class="meta" id="copied" role="status"></span>
</aside>
</main>
<script type="application/json" id="tr-data">__DATA__</script>
<script id="tr-logic">
var TR=(function(){
function cellState(cell,thr){
 if(!cell){return "empty";}
 if(cell.drift<=thr+1e-9){return "match";}
 if(cell.op==="missing"){return "gap";}
 if(cell.op==="extra"){return "extra";}
 return "sub";
}
function laneDrift(lane){
 var d=lane.drift_cells||[],s=0,i;
 if(!d.length){return 0;}
 for(i=0;i<d.length;i++){s+=d[i];}
 return s/d.length;
}
function laneVerdict(lane,thr){
 if(lane.error){return "error";}
 if(lane.violations&&lane.violations.length){return "fail";}
 return laneDrift(lane)<=thr+1e-9?"pass":"fail";
}
function laneSummary(lane,thr){
 var cols=lane.cols||[],m=0,gaps=0,subs=0,gapAt=-1,subAt=-1,i,st,t;
 for(i=0;i<cols.length;i++){
  st=cellState(cols[i],thr);
  if(st==="match"){m++;}
  else if(st==="gap"||st==="extra"){gaps++;if(gapAt<0){gapAt=i;}}
  else{subs++;if(subAt<0){subAt=i;}}
 }
 t="Matched "+m+"/"+cols.length+".";
 if(gaps){t+=" "+gaps+" gap"+(gaps===1?"":"s")+" at step "+(gapAt+1)+".";}
 if(subs){t+=" "+subs+" substitution"+(subs===1?"":"s")+" at step "+(subAt+1)+".";}
 if(lane.violations&&lane.violations.length){t+=" Rules broken: "+lane.violations.join(", ")+".";}
 return t;
}
function summarize(groups,thr){
 var out={pass:0,fail:0,error:0,total:0};
 groups.forEach(function(g){(g.lanes||[]).forEach(function(l){
  var v=laneVerdict(l,thr);out[v]++;out.total++;});});
 return out;
}
return {cellState:cellState,laneDrift:laneDrift,laneVerdict:laneVerdict,laneSummary:laneSummary,summarize:summarize};
})();
</script>
<script>
(function(){
"use strict";
var D=JSON.parse(document.getElementById("tr-data").textContent);
var reduced=!!(window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches);
var WORDS={match:"matched",sub:"substituted",gap:"missing from this run",extra:"extra call"};
function $(id){return document.getElementById(id);}
function el(tag,cls,text){var e=document.createElement(tag);if(cls){e.className=cls;}
 if(text!==undefined&&text!==null){e.textContent=text;}return e;}
var slider=$("tol"),tolOut=$("tol-out"),groupsEl=$("groups"),stripEl=$("strip");
var rows=[],navRows=[],chips=[],selected=null,front="candidate",beadCount=0;
slider.value=String(D.meta.default_threshold);
$("meta").textContent="source: "+D.meta.source+" | generated "+D.meta.generated;

function bead(state,col){
 var b=el("button","bead bead-"+state);b.type="button";
 b.style.setProperty("--i",reduced?0:Math.min(beadCount++,40));
 return b;
}
function makeRow(g,lane,label){
 var row=el("div","lane");var lab=el("div","lane-label",label);
 var badge=el("span","badge","");if(lane){lab.appendChild(badge);}
 row.appendChild(lab);
 var strand=el("div","strand");row.appendChild(strand);
 var summary=el("p","summary","");row.appendChild(summary);
 var table=el("table","sr-only");table.appendChild(el("caption",null,label+" strand"));
 var tb=el("tbody");table.appendChild(tb);row.appendChild(table);
 return {g:g,lane:lane,beads:[],badge:badge,summary:summary,strand:strand,tbody:tb,el:row};
}
function addBead(r,col,state,labelText,gi){
 var cell=el("div","cell");var b=bead(state,col);
 b.setAttribute("aria-label",labelText);
 var rec={btn:b,col:col,k:-1,row:r,gi:gi};b._b=rec;
 b.addEventListener("click",function(){select(r.g,r.lane,col);});
 cell.appendChild(b);r.beads.push(rec);r.strand.appendChild(cell);return {cell:cell,rec:rec};
}
function build(){
 if(!D.groups.length){
  var e=el("div","empty","No strands yet. Run one.");
  e.appendChild(el("code",null,"trace-regress record --task weather_paris --model qwen3:8b --runs 5"));
  groupsEl.appendChild(e);$("status").textContent="0 of 0 tasks";groupsEl.removeAttribute("aria-busy");return;
 }
 D.groups.forEach(function(g,gn){
  var sec=el("section","group");sec.appendChild(el("h2",null,g.task_id));
  if(g.error){
   sec.appendChild(el("p","banner",g.error));
   var er=makeRow(g,null,"golden");er.strand.style.setProperty("--cols",1);
   var eb=addBead(er,0,"error","golden missing for task "+g.task_id,-1);
   eb.cell.appendChild(el("span","tool","no golden"));
   sec.appendChild(er.el);groupsEl.appendChild(sec);navRows.push(er);return;
  }
  var wrap=el("div","lanes");wrap.style.setProperty("--cols",g.ncols);
  var gr=makeRow(g,null,"golden");gr.strand.style.setProperty("--cols",g.ncols);gr.el.style.setProperty("--cols",g.ncols);
  var c,gi;
  for(c=0;c<g.ncols;c++){
   gi=g.golden_idx[c];
   if(gi>=0){var x=addBead(gr,c,"match","golden step "+(gi+1)+": "+g.golden_steps[gi].tool,gi);
    x.cell.appendChild(el("span","tool",g.golden_steps[gi].tool));
    var tr0=el("tr");[String(gi+1),g.golden_steps[gi].tool,"golden"].forEach(function(t){tr0.appendChild(el("td",null,t));});
    gr.tbody.appendChild(tr0);}
   else{var cell=el("div","cell");cell.appendChild(el("div","hole"));gr.strand.appendChild(cell);}
  }
  wrap.appendChild(gr.el);navRows.push(gr);rows.push(gr);
  g.lanes.forEach(function(l){
   var r=makeRow(g,l,l.label);r.strand.style.setProperty("--cols",g.ncols);r.el.style.setProperty("--cols",g.ncols);
   if(l.error){
    r.strand.style.setProperty("--cols",1);
    var ex=addBead(r,0,"error","error: "+l.error,-1);ex.cell.appendChild(el("span","tool","stopped"));
   }else{
    for(c=0;c<g.ncols;c++){
     var k=l.pos[c];
     if(k<0){var h=el("div","cell");h.appendChild(el("div","hole"));r.strand.appendChild(h);continue;}
     var col=l.cols[k];var y=addBead(r,c,"match","",-1);y.rec.k=k;
     y.cell.appendChild(el("span","tool",col.c||col.g));
    }
   }
   wrap.appendChild(r.el);rows.push(r);navRows.push(r);
  });
  sec.appendChild(wrap);groupsEl.appendChild(sec);
 });
 buildStrip();
 $("status").textContent=D.groups.length+" of "+D.meta.task_count+" tasks";
 groupsEl.removeAttribute("aria-busy");
}
function buildStrip(){
 var models=[];
 D.groups.forEach(function(g){(g.lanes||[]).forEach(function(l){if(models.indexOf(l.model)<0){models.push(l.model);}});});
 models.forEach(function(m){
  var row=el("div","strip-row");row.appendChild(el("span","strip-name",m));
  var cnt=el("span","note","");var list=[];
  D.groups.forEach(function(g){
   var l=(g.lanes||[]).filter(function(x){return x.model===m;})[0];
   var chip=el("span","chip chip-none","-");chip.title=g.task_id;row.appendChild(chip);
   list.push({chip:chip,lane:l,task:g.task_id});
  });
  row.appendChild(cnt);stripEl.appendChild(row);chips.push({model:m,list:list,cnt:cnt});
 });
}
var LETTER={pass:"P",fail:"F",error:"E"};
function update(){
 var thr=parseFloat(slider.value);tolOut.textContent=thr.toFixed(2);
 rows.forEach(function(r){
  if(!r.lane){return;}
  var v=TR.laneVerdict(r.lane,thr);
  r.badge.textContent=v;r.badge.className="badge badge-"+v;
  r.summary.textContent=r.lane.error?r.lane.error:TR.laneSummary(r.lane,thr);
  while(r.tbody.firstChild){r.tbody.removeChild(r.tbody.firstChild);}
  r.beads.forEach(function(b){
   if(b.k<0){return;}
   var cell=r.lane.cols[b.k],st=TR.cellState(cell,thr),name=cell.c||cell.g;
   b.btn.className="bead bead-"+st+(b.btn.classList.contains("sel")?" sel":"");
   b.btn.setAttribute("aria-label","step "+(b.col+1)+": "+name+", "+WORDS[st]);
   var tr=el("tr");[String(b.col+1),name,WORDS[st]].forEach(function(t){tr.appendChild(el("td",null,t));});
   r.tbody.appendChild(tr);
  });
 });
 chips.forEach(function(m){
  var p=0;
  m.list.forEach(function(it){
   var v=it.lane?TR.laneVerdict(it.lane,thr):"none";
   it.chip.className="chip chip-"+v;it.chip.textContent=LETTER[v]||"-";
   it.chip.setAttribute("aria-label",it.task+": "+v);
   if(v==="pass"){p++;}
  });
  m.cnt.textContent=p+"/"+m.list.length+" pass";
 });
 var s=TR.summarize(D.groups,thr);
 $("counts").textContent="pass "+s.pass+" | fail "+s.fail+" | error "+s.error+" of "+s.total+" lanes at tolerance "+thr.toFixed(2);
}
function stepList(ol,steps,hit){
 while(ol.firstChild){ol.removeChild(ol.firstChild);}
 steps.forEach(function(s,i){
  var li=el("li",i===hit?"hit":"",s.tool+" "+s.args+(s.status==="error"?" ["+s.error_type+"]":""));
  ol.appendChild(li);
 });
}
function select(g,lane,col){
 selected={g:g,lane:lane,col:col};
 rows.concat(navRows).forEach(function(r){r.beads.forEach(function(b){b.btn.classList.toggle("sel",b.col===col&&r.g===g);});});
 var lane2=lane||(g.lanes&&g.lanes[0])||null;
 var gi=g.golden_idx?g.golden_idx[col]:-1;
 var k=lane2&&lane2.pos?lane2.pos[col]:-1;
 var ci=(lane2&&k>=0)?lane2.cols[k].ci:-1;
 $("rv-title").textContent=g.task_id+(lane2?" - "+lane2.label:"");
 stepList($("rv-gold"),g.golden_steps||[],gi);
 stepList($("rv-cand"),lane2?lane2.steps:[],ci===null?-1:ci);
 $("cmd").textContent=lane2?lane2.approve_cmd:"trace-regress approve --task "+g.task_id;
}
function flip(){
 front=front==="candidate"?"golden":"candidate";
 $("pane").setAttribute("data-front",front);
 $("rv-hint").textContent="Showing "+front+" first. Press 1 to flip.";
}
document.addEventListener("keydown",function(e){
 if(e.ctrlKey||e.metaKey||e.altKey){return;}
 if(e.key==="1"){flip();return;}
 var b=e.target&&e.target._b;if(!b){return;}
 var r=b.row,p=r.beads.indexOf(b),ri=navRows.indexOf(r),next=null,nr;
 if(e.key==="ArrowRight"){next=r.beads[p+1];}
 else if(e.key==="ArrowLeft"){next=r.beads[p-1];}
 else if(e.key==="Home"){next=r.beads[0];}
 else if(e.key==="End"){next=r.beads[r.beads.length-1];}
 else if(e.key==="ArrowDown"||e.key==="ArrowUp"){
  nr=navRows[ri+(e.key==="ArrowDown"?1:-1)];
  if(nr&&nr.beads.length){next=nr.beads.reduce(function(a,c){return Math.abs(c.col-b.col)<Math.abs(a.col-b.col)?c:a;});}
 }
 if(next){e.preventDefault();next.btn.focus();}
});
function copied(ok){$("copied").textContent=ok?"copied":"Press Ctrl+C to copy the selected command.";}
function fallbackCopy(){
 var r=document.createRange();r.selectNodeContents($("cmd"));
 var s=window.getSelection();s.removeAllRanges();s.addRange(r);
 var ok=false;try{ok=document.execCommand("copy");}catch(err){ok=false;}copied(ok);
}
$("copy").addEventListener("click",function(){
 var t=$("cmd").textContent;
 if(navigator.clipboard&&navigator.clipboard.writeText){
  navigator.clipboard.writeText(t).then(function(){copied(true);},fallbackCopy);
 }else{fallbackCopy();}
});
slider.addEventListener("input",update);
build();update();
})();
</script>
</body>
</html>
"""
