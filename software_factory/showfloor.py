"""Show floor: one offline page that replays a real factory run in 3D.

``record_run`` executes ``python -m software_factory demo`` and reads back what it
left on disk: state, gate results and sealed receipts. ``build_timeline`` turns that
into indexing steps of a dial machine. The dial is the carrier of the planetary
train from ``assembly.py``, so every station move is one gear-driven index.

The page holds no numbers of its own. Run facts come from the recorded run, gear
facts from a sealed train receipt, and the browser recomputes each work order's
SHA-256 from the exact bytes the factory hashed. Nothing on the page is signed:
a matching hash shows the bytes were not altered, not who wrote them.

Not literal: spacing and pace. The replay gives every step the same dwell; real
gate durations are printed next to each gate. The demo uses the mock runner, so
the coders are scripted and the token counts are estimates. The page says so.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
from array import array
from pathlib import Path
from typing import Any, Mapping, Sequence

from .assembly import (
    MATERIALS, PlanetarySpec, build_planetary, circle, drive_sun, loft, train_receipt, verify_train_receipt,
)
from .gates import verify_receipt_file
from .mesh import Mesh, beveled_box_mesh, shell_box_mesh, translate_mesh
from .scene import canonical_json_bytes, check_offline_safe

CODER, REVIEW, RECEIPT = "coder", "cold_review", "receipt"


class ShowfloorError(RuntimeError):
    """The run or the train is not fit to show."""


# ---------------------------------------------------------------------------
# The real run
# ---------------------------------------------------------------------------

def record_run(run_dir: Path) -> dict[str, Any]:
    """Run the demo command in ``run_dir`` (must be empty) and read it back."""
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ShowfloorError(f"{run_dir} is not empty")
    done = subprocess.run([sys.executable, "-m", "software_factory", "demo", "--dir", str(run_dir)],
                          capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
    if done.returncode != 0:
        raise ShowfloorError(f"demo exited {done.returncode}: {(done.stderr or done.stdout)[-600:]}")
    return load_run(run_dir)


def _reason(output: str) -> str:
    """The assertion that failed, without paths or traceback."""
    lines = [line.strip() for line in output.splitlines()]
    return next((line for line in lines if "Error" in line), "")


def load_run(run_dir: Path) -> dict[str, Any]:
    """Read a finished run. Refuses one whose receipts or proofs do not verify."""
    factory = Path(run_dir) / ".factory"
    state = json.loads((factory / "state.json").read_text(encoding="utf-8"))
    orders = []
    for o in state["orders"]:
        path = factory / "receipts" / f"{o['id']}.json"
        ok, errors = verify_receipt_file(path, verify_proofs=True)
        if not ok:
            raise ShowfloorError(f"{o['id']}: receipt does not verify: {errors}")
        receipt = json.loads(path.read_text(encoding="utf-8"))
        signed = {k: v for k, v in receipt.items() if k not in {"payload_sha256", "signature_hmac_sha256"}}
        orders.append({
            "id": o["id"], "title": o["title"], "status": o["status"], "depends_on": o["depends_on"],
            "attempts": [{
                "attempt": a["attempt"], "tier": a["tier"], "model": a["model_id"], "outcome": a["outcome"],
                "gates": [{"name": g["name"], "passed": g["passed"], "exit_code": g["exit_code"],
                           "duration_s": g["duration_s"],
                           "reason": "" if g["passed"] else _reason(g["output_tail"])} for g in a["gates"]],
            } for a in o["attempts"]],
            "review": {"model": receipt["review"]["model_id"], "decision": receipt["review"]["decision"]},
            "sha256": receipt["payload_sha256"],
            "canonical": canonical_json_bytes(signed).decode("ascii"),
        })
    return {"run_id": state["run_id"], "status": state["status"], "created_at": state["created_at"],
            "runner": "mock", "tokens": state["total_usage"]["total_tokens"], "orders": orders}


# ---------------------------------------------------------------------------
# From run to machine steps
# ---------------------------------------------------------------------------

def stations_of(run: Mapping[str, Any]) -> list[str]:
    """Coder, every gate the run used in the order it ran them, review, receipt."""
    longest = max((a["gates"] for o in run["orders"] for a in o["attempts"]), key=len)
    names = [g["name"] for g in longest]
    for o in run["orders"]:
        for a in o["attempts"]:
            names += [g["name"] for g in a["gates"] if g["name"] not in names]
    return [CODER, *names, REVIEW, RECEIPT]


def build_timeline(run: Mapping[str, Any]) -> dict[str, Any]:
    """One traveller per attempt. It is loaded after its dependencies ship, or after
    the previous attempt is thrown out, and stops at the first gate that fails.
    """
    stations = stations_of(run)
    travellers: list[dict[str, Any]] = []
    shipped: dict[str, int] = {}
    loaded: set[int] = set()
    waiting = list(run["orders"])
    while waiting:
        order = next((o for o in waiting if all(d in shipped for d in o["depends_on"])), None)
        if order is None:
            raise ShowfloorError("work orders depend on each other in a circle")
        waiting.remove(order)
        start = max((shipped[d] + 1 for d in order["depends_on"]), default=0)
        for a in order["attempts"]:
            while start in loaded:
                start += 1
            loaded.add(start)
            results = {g["name"]: g for g in a["gates"]}
            stops, end = [], start
            for i, name in enumerate(stations):
                end = start + i
                if name == CODER:
                    stops.append({"station": i, "result": "made"})
                elif name == REVIEW:
                    stops.append({"station": i, "result": "pass" if order["review"]["decision"] == "approve" else "fail"})
                elif name == RECEIPT:
                    stops.append({"station": i, "result": "sealed"})
                elif name in results:
                    stops.append({"station": i, "result": "pass" if results[name]["passed"] else "fail"})
                else:
                    stops.append({"station": i, "result": "not_required"})
                if stops[-1]["result"] == "fail":
                    break
            rejected = stops[-1]["result"] == "fail"
            if rejected == (a["outcome"] == "passed"):
                raise ShowfloorError(f"{order['id']} attempt {a['attempt']}: gates and outcome disagree")
            travellers.append({"order": order["id"], "attempt": a["attempt"], "load": start, "end": end,
                               "rejected": rejected, "stops": stops})
            start = end + 1
        shipped[order["id"]] = travellers[-1]["end"]
    return {"stations": stations, "travellers": travellers, "steps": max(t["end"] for t in travellers) + 1}


# ---------------------------------------------------------------------------
# Geometry payload
# ---------------------------------------------------------------------------

def pack_mesh(mesh: Mesh, crease_deg: float = 32.0) -> dict[str, Any]:
    """Quantise to 16-bit positions and 8-bit normals, keeping machined edges crisp."""
    limit, v = math.cos(math.radians(crease_deg)), mesh.vertices
    faces, around = [], [[] for _ in v]
    for f, (a, b, c) in enumerate(mesh.triangles):
        p, q, r = v[a], v[b], v[c]
        ux, uy, uz, wx, wy, wz = q[0] - p[0], q[1] - p[1], q[2] - p[2], r[0] - p[0], r[1] - p[1], r[2] - p[2]
        n = (uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx)
        size = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        faces.append((n, (n[0] / size, n[1] / size, n[2] / size)))
        for i in (a, b, c):
            around[i].append(f)
    scale = max(abs(c) for p in v for c in p) / 32767.0
    seen: dict[tuple[int, int, int, int], int] = {}
    pos, nor, idx = array("h"), array("b"), array("I")
    for f, tri in enumerate(mesh.triangles):
        unit = faces[f][1]
        for i in tri:
            total = [0.0, 0.0, 0.0]
            for g in around[i]:
                n, u = faces[g]
                if u[0] * unit[0] + u[1] * unit[1] + u[2] * unit[2] >= limit:
                    total = [total[k] + n[k] for k in range(3)]
            size = math.sqrt(sum(t * t for t in total)) or 1.0
            key = (i, *(round(127 * t / size) for t in total))
            if key not in seen:
                seen[key] = len(seen)
                pos.extend(round(c / scale) for c in v[i])
                nor.extend((*key[1:], 0))
            idx.append(seen[key])
    if sys.byteorder != "little":
        pos.byteswap()
        idx.byteswap()

    def b64(data: array) -> str:
        return base64.b64encode(data.tobytes()).decode("ascii")

    return {"scale": scale, "pos": b64(pos), "nor": b64(nor), "idx": b64(idx)}


def _hex_to_linear(color: str) -> list[float]:
    return [round(((int(color[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4, 4) for i in (1, 3, 5)]


def build_scene(spec: PlanetarySpec, stations: int) -> dict[str, Any]:
    """Solved poses, exploded offsets and meshes: train from the kernel, fixtures from primitives."""
    asm = build_planetary(spec)
    drive_sun(asm, 0.0)
    lift = asm.exploded(gap_mm=9.0)
    meshes: dict[str, Any] = {}
    parts, known = [], {}
    for name, part in asm.parts.items():
        key = known.setdefault(id(part.mesh), name)
        if key == name:
            meshes[name] = pack_mesh(part.mesh)
        pose, spec_ = asm.poses[name], MATERIALS[part.material]
        parts.append({"name": name, "mesh": key, "t": [round(c, 6) for c in pose.t], "phi": round(pose.z_angle(), 9),
                      "lift": round(lift[name][2], 4), "color": _hex_to_linear(spec_.color_hex), "rough": spec_.roughness})
    ring = asm.parts["ring"].gear
    assert ring is not None
    lane = ring.root_radius + 9.5 + 28.0  # middle of the dial
    fixtures = {
        "piece": loft([(_hexagon(9.4), 0.0), (_hexagon(10.4), 1.0), (_hexagon(10.4), 11.0), (_hexagon(9.2), 12.2)]),
        "pip": loft([(circle(1.7, 20), 0.0), (circle(1.7, 20), 0.7), (circle(1.3, 20), 1.0)]),
        "nest": loft([(circle(15.5, 48), 0.0), (circle(15.5, 48), 1.4), (circle(14.7, 48), 2.0),
                      (circle(12.8, 48), 2.0), (circle(12.4, 48), 0.6), (circle(12.4, 48), 0.0)], closed=True),
        "post": loft([(circle(9.0, 40), 0.0), (circle(9.0, 40), 2.4), (circle(8.2, 40), 3.2), (circle(4.6, 40), 3.2),
                      (circle(4.6, 40), 76.0), (circle(3.8, 40), 76.8)]),
        "arm": translate_mesh(beveled_box_mesh(44.0, 9.0, 8.0, 1.4), -16.0, 0.0, 0.0),
        "head": loft([(circle(6.6, 48), 0.0), (circle(7.4, 48), 0.8), (circle(7.4, 48), 7.0), (circle(6.4, 48), 8.0),
                      (circle(2.6, 48), 8.0), (circle(2.6, 48), 36.0)]),
        "lamp": loft([(circle(3.9, 32), 0.0), (circle(3.9, 32), 4.2), (circle(2.9, 32), 6.0), (circle(1.2, 32), 6.8)]),
        "tray": shell_box_mesh(64.0, 30.0, 16.0, 2.0),
    }
    meshes.update({k: pack_mesh(m) for k, m in fixtures.items()})
    return {"parts": parts, "meshes": meshes, "lane": lane, "dial_top": 27.0, "nests": stations}


def _hexagon(r: float) -> list[tuple[float, float]]:
    """A hexagon with eased corners, 18 points, counter-clockwise."""
    points = []
    for k in range(6):
        a = math.pi / 3 * k
        for d in (-0.1, 0.0, 0.1):
            points.append(((r - abs(d) * 2) * math.cos(a + d), (r - abs(d) * 2) * math.sin(a + d)))
    return points


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def _headline(run: Mapping[str, Any], line: Mapping[str, Any]) -> str:
    words = ["No", "One", "Two", "Three", "Four", "Five", "Six"]
    count = len(run["orders"])
    said = words[count] if count < len(words) else str(count)
    thrown = [t for t in line["travellers"] if t["rejected"]]
    text = f"{said} work order{'s' if count != 1 else ''} went in."
    if thrown:
        gate = line["stations"][thrown[0]["stops"][-1]["station"]]
        times = {1: "once", 2: "twice"}.get(len(thrown), f"{len(thrown)} times")
        text += f" The {gate} gate threw {thrown[0]['order']} out {times}."
    shipped = sum(o["status"] == "done" for o in run["orders"])
    return text + (" All of them shipped with a receipt." if shipped == count else f" {shipped} shipped.")


def build_page(run: Mapping[str, Any], train: Mapping[str, Any]) -> str:
    """Assemble the page. Refuses an unverified train and any outside URL or local path."""
    ok, errors = verify_train_receipt(train)
    if not ok or train["verdict"] != "pass":
        raise ShowfloorError(f"gear train is not verified: {errors or train['verdict']}")
    line = build_timeline(run)
    sweep = train["sweep"]
    spec = PlanetarySpec(**train["spec"])
    pairs = sweep["pairs"].values()
    data = {
        "run": run, "line": line, "headline": _headline(run, line),
        "scene": build_scene(spec, len(line["stations"])),
        "train_receipt": train,
        "train": {
            "teeth": sweep["teeth"], "ratio": sweep["ratio"], "sha256": train["payload_sha256"],
            "positions": sweep["positions"], "mobility": sweep["mobility"],
            "penetration_mm": max(p["penetration_mm"] for p in pairs),
            "backlash_mm": [min(p["backlash_min_mm"] for p in pairs), max(p["backlash_max_mm"] for p in pairs)],
        },
    }
    blob = json.dumps(data, separators=(",", ":"), sort_keys=True).replace("</", "<\\/")
    page = _PAGE.replace("__DATA__", blob)
    safe, violations = check_offline_safe(page)
    if not safe:
        raise ShowfloorError(f"page is not self-contained: {violations}")
    if str(Path.home()) in page:
        raise ShowfloorError("page would leak a local path")
    return page


def build_showfloor(out: Path, run_dir: Path, *, steps: int = 8) -> dict[str, Any]:
    """Record a fresh run, verify the train, write the page and its train receipt."""
    out = Path(out)
    run = record_run(run_dir)
    train = train_receipt(steps=steps)
    page = build_page(run, train)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return {"page": str(out), "bytes": len(page.encode("utf-8")), "run_id": run["run_id"],
            "receipts": {o["id"]: o["sha256"] for o in run["orders"]},
            "train_sha256": train["payload_sha256"], "train": train}


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Show floor: a recorded software factory run</title>
<style>
:root{--ink:#17211f;--soft:#51605c;--line:#b9bfb8;--paper:#f3f2ec;--ground:#dcdcd4;--no:#b9300f;--yes:#12664a;--focus:#0b57a4;
--sans:"Bahnschrift","DIN Alternate","Avenir Next Condensed","Roboto Condensed","Liberation Sans Narrow","Arial Narrow",sans-serif;
--mono:"Cascadia Mono","SF Mono",Menlo,Consolas,"DejaVu Sans Mono","Liberation Mono",monospace}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{background:var(--ground);color:var(--ink);font:16px/1.4 var(--sans);display:grid;grid-template-columns:minmax(0,1fr) 372px;grid-template-rows:minmax(0,1fr) auto;overflow:hidden}
#stage{position:relative;min-width:0;min-height:0;overflow:hidden}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
canvas:active{cursor:grabbing}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
canvas:focus-visible{outline-offset:-4px}
header{position:absolute;left:28px;bottom:24px;max-width:268px;pointer-events:none}
h1{font-size:25px;line-height:1.16;margin:0;font-weight:600;text-wrap:balance}
#labels{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.tag{position:absolute;left:0;top:0;font:12px/1.2 var(--mono);white-space:nowrap;color:var(--soft);padding:2px 5px;background:rgba(243,242,236,.86);will-change:transform}
.tag.pass{color:#fff;background:var(--yes)}.tag.fail{color:#fff;background:var(--no)}
.tag.piece{font:600 13px/1.2 var(--sans);color:var(--ink);background:none;padding:0;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 6px #fff}
aside{background:var(--paper);border-left:1px solid var(--line);padding:20px 22px;overflow:auto;grid-row:1/3;grid-column:2}
.orders{display:flex;gap:4px;margin:0 0 16px}
.orders button{flex:1}
button{font:15px/1 var(--sans);color:var(--ink);background:transparent;border:1px solid #808a85;border-radius:3px;min-height:40px;padding:0 12px;cursor:pointer}
button:hover{background:#e3e3db}
button[aria-pressed=true]{background:var(--ink);color:var(--paper);border-color:var(--ink)}
h2{font-size:20px;line-height:1.2;margin:0 0 2px;font-weight:600}
h3{font-size:15px;margin:20px 0 6px;font-weight:600;border-top:1px solid var(--line);padding-top:12px}
p{margin:0 0 8px;color:var(--soft)}
table{width:100%;border-collapse:collapse;font-size:14px}
td{padding:4px 0;border-bottom:1px solid #d8d9d1;vertical-align:top}
td:first-child{font:12.5px/1.6 var(--mono)}
td:nth-child(2){text-align:right;font-variant-numeric:tabular-nums;color:var(--soft);padding-right:12px;white-space:nowrap}
td:last-child{width:5.4em;text-align:right}
tr.pass td:last-child{color:var(--yes)}tr.fail td{color:var(--no);font-weight:600}
tr.todo td{color:#747f7a}
#why{color:var(--no);font:13px/1.4 var(--mono);min-height:1.4em;margin-top:6px}
.hash{font:13px/1.5 var(--mono);word-break:break-all;color:var(--ink);margin:0 0 6px}
#check{font-weight:600;min-height:1.4em}
#check.yes{color:var(--yes)}#check.no{color:var(--no)}
dl{display:grid;grid-template-columns:auto 1fr;gap:3px 14px;margin:0;font-size:14px}
dt{color:var(--soft)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
#bar{display:flex;gap:10px;align-items:center;padding:10px 20px 12px;background:var(--paper);border-top:1px solid var(--line);grid-column:1}
#scrubbox{position:relative;flex:1;min-width:80px}
#scrub{width:100%;height:36px;margin:0;accent-color:var(--ink);display:block}
#marks{position:absolute;left:8px;right:8px;top:0;height:7px;pointer-events:none}
#marks i{position:absolute;width:3px;height:9px;margin-left:-1px;background:var(--no)}
#marks i.ok{background:var(--yes)}
#clock{font-size:14px;color:var(--soft);min-width:6.6em;text-align:right;font-variant-numeric:tabular-nums}
#play{min-width:76px}
#nogl{position:absolute;inset:40% 28px auto;display:none}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
@media (max-width:860px){
body{display:block;height:auto;overflow:auto}html{height:auto}
#stage{height:62vh;min-height:380px}
header{left:16px;top:14px;bottom:auto;right:16px;max-width:none}h1{font-size:21px}
aside{border-left:0;border-top:1px solid var(--line);padding:18px 16px}
#bar{position:sticky;top:0;z-index:2;padding:8px 12px;flex-wrap:wrap}
#scrubbox{order:3;flex-basis:100%}#clock{flex:1}
.tag:not(.piece):not(.pass):not(.fail){display:none}
button{min-height:44px}}
</style>
</head>
<body>
<main id="stage">
<canvas id="gl" tabindex="0" role="img" aria-label="Machine replaying the run. Arrow keys orbit, plus and minus zoom."></canvas>
<div id="labels" aria-hidden="true"></div>
<header><h1 id="head"></h1></header>
<p id="nogl">This browser has no WebGL2, so the machine cannot be drawn. The record on this page is complete without it.</p>
<div class="sr" aria-live="polite" id="say"></div>
</main>
<div id="bar">
<button id="play" type="button">Play</button>
<div id="scrubbox"><label class="sr" for="scrub">Replay position</label><input id="scrub" type="range" min="0" step="0.01"><div id="marks"></div></div>
<span id="clock"></span>
<button id="explode" type="button" aria-pressed="false">Explode</button>
</div>
<aside>
<div class="orders" id="orders" role="group" aria-label="Work order"></div>
<h2 id="title"></h2>
<p id="route"></p>
<table><tbody id="gates"></tbody></table>
<div id="why"></div>
<h3>Receipt</h3>
<p class="hash" id="hash"></p>
<div id="check"></div>
<button id="tamper" type="button" aria-pressed="false">Change one gate result</button>
<h3>Gear train</h3>
<dl id="gear"></dl>
<h3>Run</h3>
<dl id="runfacts"></dl>
<p style="margin-top:10px">Coders are scripted by the mock runner. Git, gates and receipts are real. Pace is not to scale.</p>
</aside>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const {run,line,scene,train}=D,S=line.stations,N=S.length,T=line.travellers,TAU=Math.PI*2;
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches;
const orderOf=Object.fromEntries(run.orders.map(o=>[o.id,o]));

/* SHA-256, so the check needs no secure context and no library. */
function sha256(text){
 const K=[],H=[],m=new TextEncoder().encode(text),frac=x=>((x-Math.floor(x))*4294967296)|0;
 for(let n=2;K.length<64;n++){let p=true;for(let d=2;d*d<=n;d++)if(n%d===0){p=false;break}
  if(p){if(H.length<8)H.push(frac(Math.sqrt(n)));K.push(frac(Math.cbrt(n)))}}
 const len=((m.length+72)>>6)<<6,b=new Uint8Array(len),v=new DataView(b.buffer),w=new Int32Array(64);
 b.set(m);b[m.length]=128;v.setUint32(len-4,m.length*8);v.setUint32(len-8,Math.floor(m.length/536870912));
 const r=(x,n)=>(x>>>n)|(x<<(32-n));
 for(let o=0;o<len;o+=64){
  for(let i=0;i<64;i++)w[i]=i<16?v.getInt32(o+i*4):(w[i-16]+(r(w[i-15],7)^r(w[i-15],18)^(w[i-15]>>>3))+w[i-7]+(r(w[i-2],17)^r(w[i-2],19)^(w[i-2]>>>10)))|0;
  let [a,c,d,e,f,g,h,j]=H;
  for(let i=0;i<64;i++){
   const x=(j+(r(f,6)^r(f,11)^r(f,25))+((f&g)^(~f&h))+K[i]+w[i])|0,y=((r(a,2)^r(a,13)^r(a,22))+((a&c)^(a&d)^(c&d)))|0;
   j=h;h=g;g=f;f=(e+x)|0;e=d;d=c;c=a;a=(x+y)|0}
  [a,c,d,e,f,g,h,j].forEach((x,i)=>H[i]=(H[i]+x)|0)}
 return H.map(x=>(x>>>0).toString(16).padStart(8,'0')).join('')}

/* Replay clock: step index s plus phase p in 0..1. The first part of a step turns the dial. */
const TURN=.46,stepLen=[];
for(let s=0;s<line.steps;s++)stepLen.push(T.some(t=>t.rejected&&t.end===s)?2.3:s===line.steps-1?1.6:.72);
const startAt=stepLen.map((_,i)=>stepLen.slice(0,i).reduce((a,b)=>a+b,0)),total=stepLen.reduce((a,b)=>a+b,0);
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),ease=x=>{x=clamp(x,0,1);return x*x*(3-2*x)};
function at(time){let s=line.steps-1;while(s>0&&startAt[s]>time)s--;return{s,p:clamp((time-startAt[s])/stepLen[s],0,1)}}
let now=0,playing=false,explode=0,wantExplode=0,picked=null,tampered=false,dirty=true;
const turnSeconds=.34;
function phases(time){const {s,p}=at(time),sec=p*stepLen[s];
 return{s,turn:s===0?1:calm?1:ease(sec/turnSeconds),work:clamp((sec-turnSeconds)/(stepLen[s]-turnSeconds),0,1)}}

/* ---------- Panel ---------- */
$('head').textContent=D.headline.replace(/-(?=\d)/g,'\u2011');
$('scrub').max=total.toFixed(2);
T.forEach(t=>{if(t.rejected||S[t.stops[t.stops.length-1].station]==='receipt'){const i=document.createElement('i');
 i.style.left=100*(startAt[t.end]+turnSeconds)/total+'%';if(!t.rejected)i.className='ok';$('marks').append(i)}});
run.orders.forEach(o=>{const b=document.createElement('button');b.type='button';b.textContent=o.id;b.dataset.id=o.id;
 b.onclick=()=>{picked=picked===o.id?null:o.id;tampered=false;panel(true)};$('orders').append(b)});
const facts=(el,rows)=>{el.replaceChildren(...rows.flatMap(([k,v])=>{const a=document.createElement('dt'),b=document.createElement('dd');a.textContent=k;b.textContent=v;return[a,b]}))};
const tt=train.teeth;
facts($('gear'),[['Teeth, sun / planet / ring',`${tt.sun} / ${tt.planet} / ${tt.ring}`],['Sun turns per dial turn',String(train.ratio)],
 ['Degrees of freedom',String(train.mobility)],[`Overlap, ${train.positions} positions`,`${train.penetration_mm} mm`],
 ['Backlash measured',`${train.backlash_mm[0].toFixed(3)} to ${train.backlash_mm[1].toFixed(3)} mm`],['Train receipt',train.sha256.slice(0,16)]]);
facts($('runfacts'),[['Run',run.run_id],['Recorded',run.created_at.replace('T',' ').replace('Z',' UTC')],['Runner',run.runner],['Tokens (estimate)',String(run.tokens)]]);
const hashes={};
function hashOf(o){const key=o.id+(tampered?'!':'');if(!hashes[key])hashes[key]=sha256(tampered?o.canonical.replace('"passed":true','"passed":false'):o.canonical);return hashes[key]}
let panelKey='';
function current(s){return T.filter(t=>t.load<=s&&t.end>=s).sort((a,b)=>a.load-b.load)[0]||T[T.length-1]}
function panel(force){
 const f=phases(now);let t=current(f.s);
 if(picked)t=T.filter(x=>x.order===picked&&x.load<=f.s).pop()||T.find(x=>x.order===picked);
 const o=orderOf[t.order],a=o.attempts.find(x=>x.attempt===t.attempt);
 const reached=f.s<t.load?-1:Math.min(f.s-t.load,t.stops.length-1),live=f.s<=t.end&&f.work<.35;
 const key=[t.order,t.attempt,reached,live,tampered,picked].join();if(!force&&key===panelKey)return;panelKey=key;
 for(const b of $('orders').children)b.setAttribute('aria-pressed',b.dataset.id===t.order);
 $('title').textContent=o.title;
 $('route').textContent=`Attempt ${t.attempt} of ${o.attempts.length}, routed to ${a.model}`;
 let why='';
 $('gates').replaceChildren(...t.stops.slice(1).map((stop,i)=>{
  const name=S[stop.station],g=a.gates.find(x=>x.name===name),tr=document.createElement('tr');
  const seen=stop.station<reached||(stop.station===reached&&!live);
  const word={pass:name==='cold_review'?'approved':'pass',fail:'rejected',sealed:'sealed',not_required:'not needed'}[stop.result];
  tr.className=seen?({pass:'pass',sealed:'pass',fail:'fail'}[stop.result]||'todo'):'todo';
  if(seen&&stop.result==='fail'&&g)why=`exit ${g.exit_code}  ${g.reason}`;
  for(const text of [name,g?g.duration_s.toFixed(3)+' s':'',seen?word:'']){const td=document.createElement('td');td.textContent=text;tr.append(td)}
  return tr}));
 $('why').textContent=why;
 const sealed=f.s>T.filter(x=>x.order===o.id).pop().end||(!t.rejected&&reached===N-1&&!live);
 $('tamper').disabled=!sealed;$('tamper').setAttribute('aria-pressed',tampered);
 const c=$('check');
 if(!sealed){$('hash').textContent=t.rejected&&reached===t.stops.length-1&&!live?'None. A rejected attempt gets no receipt.':'Not sealed yet';c.textContent='';c.className=''}
 else{const h=hashOf(o),ok=h===o.sha256;$('hash').textContent=h;c.className=ok?'yes':'no';
  c.textContent=ok?'Matches the recorded SHA-256':'Does not match the recorded SHA-256'}
 if(why)$('say').textContent=`${o.id} attempt ${t.attempt} rejected. ${why}`;
 else if(sealed&&!tampered)$('say').textContent=`${o.id} sealed.`}
$('tamper').onclick=()=>{tampered=!tampered;panel(true)};

/* ---------- Transport ---------- */
function seek(t){now=clamp(t,0,total);$('scrub').value=now;const {s}=at(now);$('clock').textContent=`Step ${s+1} of ${line.steps}`;
 $('scrub').setAttribute('aria-valuetext',$('clock').textContent);panel();dirty=true}
function setPlay(on){if(on&&now>=total-.01)seek(0);playing=on;$('play').textContent=on?'Pause':'Play';if(on){picked=null;tampered=false;panel(true)}dirty=true}
function jump(d){setPlay(false);const {s}=at(now),n=clamp(s+d,0,line.steps-1);seek(startAt[n]+stepLen[n]*.99)}
$('play').onclick=()=>setPlay(!playing);
$('scrub').oninput=e=>{setPlay(false);seek(+e.target.value)};
$('scrub').onkeydown=e=>{const d={ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1}[e.key];if(d){e.preventDefault();jump(d)}};
$('explode').onclick=()=>{wantExplode=wantExplode?0:1;if(calm)explode=wantExplode;$('explode').setAttribute('aria-pressed',!!wantExplode);dirty=true};
addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const btn=e.target.tagName==='BUTTON';
 if(e.key===' '&&!btn){e.preventDefault();setPlay(!playing)}
 else if(e.key==='e')$('explode').click();else if(e.key==='Home'){e.preventDefault();setPlay(false);seek(0)}else if(e.key==='End'){e.preventDefault();setPlay(false);seek(total)}});

/* ---------- Matrices (column-major) ---------- */
const mul=(a,b)=>{const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o};
const place=(x,y,z,a=0,k=1)=>{const c=Math.cos(a)*k,s=Math.sin(a)*k;return new Float32Array([c,s,0,0,-s,c,0,0,0,0,k,0,x,y,z,1])};
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>{const l=Math.hypot(...a);return a.map(x=>x/l)};
function look(e,t){const f=norm(sub(t,e)),r=norm(cross(f,[0,0,1])),u=cross(r,f);
 return new Float32Array([r[0],u[0],-f[0],0,r[1],u[1],-f[1],0,r[2],u[2],-f[2],0,-dot(r,e),-dot(u,e),dot(f,e),1])}
const persp=(fy,asp,n,f)=>{const t=1/Math.tan(fy/2);return new Float32Array([t/asp,0,0,0,0,t,0,0,0,0,(f+n)/(n-f),-1,0,0,2*f*n/(n-f),0])};
const ortho=(h,n,f)=>new Float32Array([1/h,0,0,0,0,1/h,0,0,0,0,2/(n-f),0,0,0,(f+n)/(n-f),1]);

/* ---------- Renderer ---------- */
const canvas=$('gl'),gl=canvas.getContext('webgl2',{antialias:false,alpha:false,powerPreference:'high-performance'});
const view={home0:[-1.18,.78],yaw:-1.18,pitch:.78,dist:1,home(){[this.yaw,this.pitch]=this.home0;this.dist=1}};
const VS=`#version 300 es
layout(location=0) in vec3 p;layout(location=1) in vec3 n;uniform mat4 M,V,L;uniform float K;out vec3 w,wn,lp;out vec4 sp;
void main(){vec4 q=M*vec4(p*K,1.);w=q.xyz;wn=mat3(M)*n;lp=p*K;vec4 l=L*q;sp=vec4(l.xyz*.5+.5,1.);gl_Position=V*q;}`;
const FLAT=`#version 300 es
precision mediump float;void main(){}`;
const FS=`#version 300 es
precision highp float;precision highp sampler2DShadow;
in vec3 w,wn,lp;in vec4 sp;out vec4 o;
uniform vec3 C,E,sun;uniform float R,metal,glow,turned;uniform sampler2DShadow sh;uniform sampler2D ao;uniform vec2 px;
/* A studio: pale room, two softboxes and a strip, blurred by roughness. */
float box(float a,float half_,float s){return smoothstep(-half_-s,-half_+s,a)*(1.-smoothstep(half_-s,half_+s,a));}
vec3 room(vec3 d,float r){float s=.05+r*.55;
 vec3 c=mix(vec3(.26,.25,.235),vec3(.60,.62,.62),smoothstep(-.25-r*.3,.3+r*.3,d.z));
 c=mix(c,vec3(.36,.39,.40),smoothstep(.25,.95,d.z));
 float a=atan(d.y,d.x);
 c+=vec3(3.1,3.0,2.8)*box(a+2.1,.52,s)*box(d.z-.58,.24,s);
 c+=vec3(1.1,1.25,1.35)*box(a-.6,.36,s)*box(d.z-.45,.30,s);
 c+=vec3(1.8)*box(d.x*.8+d.y*.6,.10,s)*smoothstep(.72-s,.9,d.z);
 return c;}
void main(){
 vec3 n=normalize(wn),v=normalize(E-w);float rough=R,met=max(metal,0.);
 if(turned>0.&&n.z>.9){float r=length(lp.xy),f=fwidth(r);
  float g=sin(r*5.2)*.5+sin(r*11.7)*.3+sin(r*2.3)*.2;rough+=g*.07*turned*(1.-smoothstep(.12,.55,f));}
 float nv=max(dot(n,v),.02);vec3 l=sun,h=normalize(l+v);float nl=max(dot(n,l),0.),nh=max(dot(n,h),0.),vh=max(dot(v,h),0.);
 float s=0.;vec3 q=sp.xyz;q.z-=.0012+.0022*(1.-nl);
 for(int i=0;i<4;i++){vec2 k=vec2(float(i%2)-.5,float(i/2)-.5)*1.6/1536.;s+=texture(sh,vec3(q.xy+k,q.z));}
 s*=.25;if(any(lessThan(sp.xy,vec2(0.)))||any(greaterThan(sp.xy,vec2(1.))))s=1.;
 float occ=texture(ao,gl_FragCoord.xy*px).r;
 vec3 f0=mix(vec3(.04),C,met),dif=C*(1.-met);
 float a=rough*rough,a2=a*a,d=nh*nh*(a2-1.)+1.,D=a2/(3.14159*d*d),k=(rough+1.)*(rough+1.)/8.;
 float G=1./(4.*(nl*(1.-k)+k)*(nv*(1.-k)+k));vec3 F=f0+(1.-f0)*pow(1.-vh,5.);
 vec3 c=(dif/3.14159*(1.-F)+min(D,40.)*G*F)*nl*s*vec3(3.3,3.15,2.9);
 vec4 b=rough*vec4(-1.,-.0275,-.572,.022)+vec4(1.,.0425,1.04,-.04);float a4=min(b.x*b.x,exp2(-9.28*nv))*b.x+b.y;vec2 e=vec2(-1.04,1.04)*a4+b.zw;
 vec3 rd=reflect(-v,n);float so=clamp(pow(nv+occ,exp2(-16.*rough-1.))-1.+occ,0.,1.);
 c+=room(rd,rough)*(f0*e.x+e.y)*so*mix(.62,1.,s)+dif*room(n,1.)*occ*1.02;
 c+=C*glow;
 c=(c*(2.51*c+.03))/(c*(2.43*c+.59)+.14);c=pow(clamp(c,0.,1.),vec3(1./2.2));
 if(metal<-.5){float r=length(w.xy);c=mix(c,vec3(.863,.863,.831),smoothstep(230.,430.,r));}
 o=vec4(c,1.);}`;
const QUAD=`#version 300 es
void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1)*4.-1.;gl_Position=vec4(p,0.,1.);}`;
/* Ambient occlusion from the depth prepass: normal from depth, 10 taps on a turned spiral. */
const AO=`#version 300 es
precision highp float;uniform highp sampler2D z;uniform vec4 P;uniform vec2 px;out vec4 o;
vec3 at(vec2 u){float d=texture(z,u).r*2.-1.,e=P.w/(d+P.z);return vec3((u*2.-1.)*e/P.xy,-e);}
void main(){vec2 u=gl_FragCoord.xy*px;if(texture(z,u).r>=1.){o=vec4(1.);return;}
 vec3 p=at(u),xa=at(u+vec2(px.x,0.))-p,xb=p-at(u-vec2(px.x,0.)),ya=at(u+vec2(0.,px.y))-p,yb=p-at(u-vec2(0.,px.y));
 vec3 n=normalize(cross(abs(xa.z)<abs(xb.z)?xa:xb,abs(ya.z)<abs(yb.z)?ya:yb));
 float t=fract(52.98*fract(dot(gl_FragCoord.xy,vec2(.0671,.00584))))*6.283,sum=0.;
 for(int i=0;i<10;i++){float f=(float(i)+.5)/10.,a=t+float(i)*2.4;
  vec2 s=vec2(cos(a),sin(a))*f*13.*P.xy/(-p.z)*.5;vec3 d=at(u+s)-p;float m=dot(d,d);
  sum+=max(0.,dot(d,n)-.35)/(m+6.)*sqrt(m+1.)*(1.-smoothstep(200.,420.,m));}
 o=vec4(vec3(clamp(1.-sum*.27,0.,1.)),1.);}`;
const BLUR=`#version 300 es
precision mediump float;uniform sampler2D z;uniform vec2 px;out vec4 o;
void main(){float s=0.;for(int y=-1;y<=2;y++)for(int x=-1;x<=2;x++)s+=texture(z,(gl_FragCoord.xy+vec2(x,y)-.5)*px).r;o=vec4(vec3(s/16.),1.);}`;
let G=null;
function initGL(){
 const program=(v,f)=>{const p=gl.createProgram();for(const [k,s] of [[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(k);gl.shaderSource(h,s);gl.compileShader(h);
   if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}
  gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
  const u={};for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const n=gl.getActiveUniform(p,i).name;u[n]=gl.getUniformLocation(p,n)}return{p,u}};
 const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
 const meshes={};
 const upload=(pos,nor,idx,scale)=>{const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  const buf=(t,d)=>{gl.bindBuffer(t,gl.createBuffer());gl.bufferData(t,d,gl.STATIC_DRAW)};
  buf(gl.ARRAY_BUFFER,pos);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.SHORT,false,0,0);
  buf(gl.ARRAY_BUFFER,nor);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,3,gl.BYTE,true,4,0);
  buf(gl.ELEMENT_ARRAY_BUFFER,idx);gl.bindVertexArray(null);return{vao,count:idx.byteLength/4,scale}};
 for(const [k,m] of Object.entries(scene.meshes))meshes[k]=upload(bytes(m.pos),bytes(m.nor),bytes(m.idx),m.scale);
 meshes.floor=upload(new Int16Array([-1,-1,0,1,-1,0,1,1,0,-1,1,0]),new Int8Array([0,0,127,0,0,0,127,0,0,0,127,0,0,0,127,0]),new Uint32Array([0,1,2,0,2,3]),900);
 const target=(depth)=>({fb:gl.createFramebuffer(),tex:gl.createTexture(),depth,w:0,h:0});
 const size=(t,w,h)=>{if(t.w===w&&t.h===h)return;t.w=w;t.h=h;gl.bindTexture(gl.TEXTURE_2D,t.tex);
  if(t.depth)gl.texImage2D(gl.TEXTURE_2D,0,gl.DEPTH_COMPONENT24,w,h,0,gl.DEPTH_COMPONENT,gl.UNSIGNED_INT,null);
  else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,w,h,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
  const f=t.depth==='shadow'||!t.depth?gl.LINEAR:gl.NEAREST;
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,f);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,f);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  if(t.depth==='shadow')gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE);
  gl.bindFramebuffer(gl.FRAMEBUFFER,t.fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,t.depth?gl.DEPTH_ATTACHMENT:gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t.tex,0)};
 G={main:program(VS,FS),flat:program(VS,FLAT),ao:program(QUAD,AO),blur:program(QUAD,BLUR),meshes,size,
  shadow:target('shadow'),pre:target('depth'),raw:target(null),soft:target(null),empty:gl.createVertexArray()};
 gl.enable(gl.DEPTH_TEST);gl.enable(gl.CULL_FACE)}

/* ---------- Scene for one moment ---------- */
const PASS=[.035,.42,.24],FAIL=[.80,.075,.02],IDLE=[.34,.35,.33],PAINT=[.035,.075,.072],STEEL=[.50,.53,.56],BRASS=[.60,.36,.11];
const stationAngle=i=>-Math.PI/2-i*TAU/N; /* pieces travel clockwise seen from above, first station at the front */
function moment(time){
 const f=phases(time),list=[],tags=[],index=f.s-1+f.turn+(f.s===0?0:0),dial=-(f.s===0?0:index)*TAU/N,sun=dial*train.ratio;
 const spin=-dial*(tt.ring/tt.planet-1),x=ease(explode),c=Math.cos(dial),s=Math.sin(dial);
 const add=(mesh,M,color,rough,metal=1,glow=0,turned=0)=>list.push({mesh,M,color,rough,metal,glow,turned});
 for(const p of scene.parts){let [px,py,pz]=p.t,a=p.phi;
  if(p.name==='sun')a+=sun;else if(p.name==='carrier'||p.name==='dial')a+=dial;
  else if(p.name.startsWith('p')){[px,py]=[px*c-py*s,px*s+py*c];a+=p.name.startsWith('planet')?spin:dial}
  add(p.mesh,place(px,py,pz+p.lift*x,a),p.color,p.rough,1,0,/base|dial/.test(p.name)?1:0)}
 const lift=scene.parts.find(p=>p.name==='dial').lift*x,R=scene.lane,top=scene.dial_top+lift;
 for(let i=0;i<N;i++){const a=stationAngle(i)+dial;add('nest',place(R*Math.cos(a),R*Math.sin(a),top,a),STEEL,.36)}
 const busy=S.map(()=>null);
 T.forEach(t=>{const k=f.s-t.load;if(k>=0&&k<t.stops.length)busy[k]={t,stop:t.stops[k]}});
 S.forEach((name,i)=>{const a=stationAngle(i),b=busy[i],act=b&&b.stop.result!=='not_required',rad=R+36,ux=Math.cos(a),uy=Math.sin(a);
  const press=act&&f.turn>=1?Math.sin(Math.PI*clamp(f.work/.42,0,1)):0,done=act&&f.work>.2;
  const col=done?(b.stop.result==='fail'?FAIL:PASS):IDLE,up=lift*1.02;
  add('post',place(rad*ux,rad*uy,up*.0,a),PAINT,.42,0);
  add('arm',place(rad*ux,rad*uy,70,a),PAINT,.42,0);
  const headZ=51-press*12;
  if(x<.02)add('head',place(R*ux,R*uy,headZ,a),STEEL,.26);
  add('lamp',place(rad*ux,rad*uy,76.4,a),col,.35,0,done?1.5:.12);
  tags.push({key:name,text:name,cls:done?(b.stop.result==='fail'?'fail':'pass'):'',p:[(rad+4)*ux,(rad+4)*uy,92]})});
 const trays={no:T.find(t=>t.rejected),ok:true},out=R+72;
 const trayAt=i=>{const a=stationAngle(i)+(i===N-1?0:.54);return[(out+8)*Math.cos(a),(out+8)*Math.sin(a),a+Math.PI/2]};
 const failStation=trays.no?trays.no.stops[trays.no.stops.length-1].station:-1;
 for(const [i,col] of [[failStation,FAIL],[N-1,PASS]])if(i>=0){const [tx,ty,ta]=trayAt(i);add('tray',place(tx,ty,-3.9,ta),col===FAIL?[.36,.055,.025]:[.03,.15,.095],.5,0)}
 const slot={};
 T.forEach(t=>{if(f.s<t.load)return;
  const k=Math.min(f.s,t.end)-t.load,last=f.s>=t.end,st=t.stops[k].station,key=t.rejected?'no':'ok',n=slot[key]=(slot[key]??-1)+(last?1:0);
  let a=stationAngle(0)+dial+t.load*TAU/N,r=R,z=top+.6,tilt=a,px,py;
  if(f.s===t.load&&f.s!==0&&f.turn<1){z+=60*(1-f.turn)}
  if(f.s===0)z+=46*(1-ease(f.work*2));
  px=r*Math.cos(a);py=r*Math.sin(a);
  if(last){const go=f.s>t.end?1:ease((f.work-.5)/.42);
   if(go>0){const [tx,ty,ta]=trayAt(st),off=(n-1+(t.rejected?.5:0))*20,ex=tx+Math.cos(ta)*off,ey=ty+Math.sin(ta)*off,a0=stationAngle(st);
    px=R*Math.cos(a0)*(1-go)+ex*go;py=R*Math.sin(a0)*(1-go)+ey*go;z=(top+.6)*(1-go)+(-9.8)*go+Math.sin(Math.PI*go)*17;tilt=a0*(1-go)+ta*go}}
  const bad=t.rejected&&last&&(f.s>t.end||f.work>.2);
  add('piece',place(px,py,z,tilt),bad?FAIL:[.62,.64,.66],bad?.45:.3,bad?0:1,bad?.12:0);
  const passed=t.stops.slice(1,k+1).filter((q,i)=>q.result==='pass'&&(i+1<k||f.s>t.end||f.work>.3)).length;
  for(let i=0;i<passed;i++){const b=tilt+i*TAU/6;add('pip',place(px+5.6*Math.cos(b),py+5.6*Math.sin(b),z+12.1,b),BRASS,.28)}
  if(!last||f.s===t.end)tags.push({key:'t'+t.order+t.attempt,text:t.attempt>1?`${t.order}, try ${t.attempt}`:t.order,cls:'piece',p:[px,py,z+20]})});
 add('floor',place(0,0,-12.02),[.60,.60,.555],.95,-1);
 return{list,tags,trays:[failStation,N-1].filter(i=>i>=0).map(trayAt)}}

/* ---------- Draw ---------- */
let quality=1,cam=null,cheap=true,odd=0,sunMatrix=null;
const tagEls={};
/* Fit: the closest view that keeps the base, both trays and every label inside the stage
   and out of the headline's box. Solved once per stage size for the home angle. */
const FY=.5,GAP=8,fits=new Map();
function eyeAt(yaw,pitch,d,z){const c=Math.cos(pitch);return[d*c*Math.cos(yaw),d*c*Math.sin(yaw),z+d*Math.sin(pitch)]}
const trayCorners=t=>[-32,32].flatMap(u=>[-15,15].flatMap(v=>[-12,4].map(z=>[t[0]+Math.cos(t[2])*u-Math.sin(t[2])*v,t[1]+Math.sin(t[2])*u+Math.cos(t[2])*v,z])));
const box2=ps=>[Math.min(...ps.map(p=>p[0])),Math.min(...ps.map(p=>p[1])),Math.max(...ps.map(p=>p[0])),Math.max(...ps.map(p=>p[1]))];
const hit=(a,b,g=0)=>a[0]<b[2]+g&&b[0]<a[2]+g&&a[1]<b[3]+g&&b[1]<a[3]+g;
function headBox(){const c=canvas.getBoundingClientRect(),h=$('head').getBoundingClientRect();return[h.left-c.left,h.top-c.top,h.right-c.left,h.bottom-c.top]}
function fit(w,h,open){
 const key=[w,h,open].join();if(fits.has(key))return fits.get(key);
 const m=moment(0),top=open?Math.max(...scene.parts.map(p=>p.lift))+40:0,narrow=w<700,z0=open?70:16,solid=m.trays.flatMap(trayCorners);
 for(let i=0;i<24;i++)solid.push([150*Math.cos(i/24*TAU),150*Math.sin(i/24*TAU),-12]);
 if(open)for(let i=0;i<12;i++)solid.push([131*Math.cos(i/12*TAU),131*Math.sin(i/12*TAU),top]);
 const tags=m.tags.filter(t=>t.cls!=='piece').map(t=>({p:t.p,w:narrow?24:tagEls[t.key]?.offsetWidth||8+7.3*t.text.length}));
 const head=headBox();if(narrow)head[2]=w;
 let best={d:2400,x:0,y:0};
 for(let d=420;d<2400;d*=1.018){
  const V=mul(persp(FY,w/h,40,3600),look(eyeAt(view.home0[0],view.home0[1],d,z0),[0,0,z0]));
  const at=p=>{const q=V[3]*p[0]+V[7]*p[1]+V[11]*p[2]+V[15];return[((V[0]*p[0]+V[4]*p[1]+V[8]*p[2]+V[12])/q*.5+.5)*w,(.5-(V[1]*p[0]+V[5]*p[1]+V[9]*p[2]+V[13])/q*.5)*h]};
  const pts=solid.map(at),body=box2(pts),rects=tags.map(t=>{const [x,y]=at(t.p);return[x-t.w/2,y-20,x+t.w/2,y]}),all=box2([[body[0],body[1]],[body[2],body[3]],...rects.flatMap(q=>[[q[0],q[1]],[q[2],q[3]]])]);
  const rx=w-2*GAP-(all[2]-all[0]),ry=h-2*GAP-(all[3]-all[1]);if(rx<0||ry<0)continue;
  let found=null,score=1e9;
  for(let i=0;i<=16;i++)for(let j=0;j<=12;j++){const x=GAP-all[0]+rx*i/16,y=GAP-all[1]+ry*j/12,mv=q=>[q[0]+x,q[1]+y,q[2]+x,q[3]+y];
   if(rects.some(q=>hit(mv(q),head,GAP))||(narrow&&hit(mv(body),head,0))||pts.some(q=>hit([q[0]+x,q[1]+y,q[0]+x,q[1]+y],head,14)))continue;
   const s=Math.abs(i/16-.5)*rx+Math.abs(j/12-.5)*ry;if(s<score){score=s;found={d,x:2*x/w,y:-2*y/h}}}
  if(found){best=found;break}}
 fits.set(key,best);return best}
function camera(w,h){
 const e=ease(explode),a=fit(w,h,false),b=e>0?fit(w,h,true):a,lerp=(p,q)=>p+(q-p)*e,z=lerp(16,70);
 const eye=eyeAt(view.yaw,view.pitch,lerp(a.d,b.d)*view.dist,z),pr=persp(FY,w/h,40,3600);
 pr[8]=-lerp(a.x,b.x);pr[9]=-lerp(a.y,b.y);
 return{eye,pr,V:mul(pr,look(eye,[0,0,z]))}}
/* Measured from the live page: which boxes overlap or leave the stage. */
function layout(){
 const c=canvas.getBoundingClientRect(),rel=q=>[q.left-c.left,q.top-c.top,q.right-c.left,q.bottom-c.top],m=moment(now),V=cam.V;
 const at=p=>{const q=V[3]*p[0]+V[7]*p[1]+V[11]*p[2]+V[15];return[((V[0]*p[0]+V[4]*p[1]+V[8]*p[2]+V[12])/q*.5+.5)*c.width,(.5-(V[1]*p[0]+V[5]*p[1]+V[9]*p[2]+V[13])/q*.5)*c.height]};
 const head=headBox(),labels=[...$('labels').children].filter(q=>q.offsetWidth).map(q=>({text:q.textContent,piece:q.classList.contains('piece'),box:rel(q.getBoundingClientRect())}));
 const trays=m.trays.map(t=>box2(trayCorners(t).map(at))),rim=[];for(let i=0;i<48;i++)rim.push(at([150*Math.cos(i/48*TAU),150*Math.sin(i/48*TAU),-12]));
 const base=box2(rim),out=q=>q[0]<0||q[1]<0||q[2]>c.width||q[3]>c.height,bad=[];
 labels.forEach((l,i)=>{if(hit(l.box,head))bad.push(l.text+' / headline');if(out(l.box))bad.push(l.text+' off stage');
  if(!l.piece)trays.forEach((t,k)=>{if(hit(l.box,t))bad.push(l.text+' / tray '+k)});
  labels.slice(i+1).forEach(o=>{if(hit(l.box,o.box))bad.push(l.text+' / '+o.text)})});
 trays.forEach((t,k)=>{if(out(t))bad.push('tray '+k+' off stage');if(hit(t,head))bad.push('tray '+k+' / headline')});if(out(base))bad.push('base off stage');
 return{stage:[c.width,c.height],labels:labels.length,base_width:+((base[2]-base[0])/c.width).toFixed(3),bad}}
function draw(){
 const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
 const k=Math.min(2,(devicePixelRatio||1)*quality),W=Math.max(1,Math.round(w*k)),H=Math.max(1,Math.round(h*k));
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
 cam=camera(w,h);const m=moment(now),sun=norm([-.42,-.50,.95]),fast=quality<1; /* moving on a slow machine */
 const newShadow=!fast||!sunMatrix||(odd^=1);if(newShadow)sunMatrix=mul(ortho(265,100,1100),look(sun.map(x=>x*600),[0,0,0]));const L=sunMatrix;
 const {main,flat,ao,blur,meshes}=G;
 const each=(prog,V,floor)=>{gl.useProgram(prog.p);gl.uniformMatrix4fv(prog.u.V,false,V);if(prog.u.L)gl.uniformMatrix4fv(prog.u.L,false,L);
  for(const q of m.list){if(q.mesh==='floor'&&!floor)continue;const g=meshes[q.mesh];gl.uniformMatrix4fv(prog.u.M,false,q.M);gl.uniform1f(prog.u.K,g.scale*(q.mesh==='floor'?1:32767/32767));
   if(prog===main){gl.uniform3fv(main.u.C,q.color);gl.uniform1f(main.u.R,q.rough);gl.uniform1f(main.u.metal,q.metal);gl.uniform1f(main.u.glow,q.glow);gl.uniform1f(main.u.turned,q.turned)}
   gl.bindVertexArray(g.vao);gl.drawElements(gl.TRIANGLES,g.count,gl.UNSIGNED_INT,0)}};
 if(newShadow){const sm=fast?1024:1536;G.size(G.shadow,sm,sm);gl.bindFramebuffer(gl.FRAMEBUFFER,G.shadow.fb);gl.viewport(0,0,sm,sm);gl.clear(gl.DEPTH_BUFFER_BIT);each(flat,L,false)}
 const hw=Math.ceil(W/2),hh=Math.ceil(H/2);
 if(fast){G.size(G.soft,hw,hh);gl.bindFramebuffer(gl.FRAMEBUFFER,G.soft.fb);gl.clearColor(1,1,1,1);gl.clear(gl.COLOR_BUFFER_BIT)}else{
 G.size(G.pre,hw,hh);gl.bindFramebuffer(gl.FRAMEBUFFER,G.pre.fb);gl.viewport(0,0,hw,hh);gl.clear(gl.DEPTH_BUFFER_BIT);each(flat,cam.V,true);
 gl.disable(gl.DEPTH_TEST);gl.bindVertexArray(G.empty);gl.activeTexture(gl.TEXTURE0);
 G.size(G.raw,hw,hh);gl.bindFramebuffer(gl.FRAMEBUFFER,G.raw.fb);gl.useProgram(ao.p);gl.bindTexture(gl.TEXTURE_2D,G.pre.tex);
 gl.uniform4f(ao.u.P,cam.pr[0],cam.pr[5],cam.pr[10],cam.pr[14]);gl.uniform2f(ao.u.px,1/hw,1/hh);gl.drawArrays(gl.TRIANGLES,0,3);
 G.size(G.soft,hw,hh);gl.bindFramebuffer(gl.FRAMEBUFFER,G.soft.fb);gl.useProgram(blur.p);gl.bindTexture(gl.TEXTURE_2D,G.raw.tex);gl.uniform2f(blur.u.px,1/hw,1/hh);gl.drawArrays(gl.TRIANGLES,0,3);
 gl.enable(gl.DEPTH_TEST)}
 gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,W,H);gl.clearColor(.863,.863,.831,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 gl.useProgram(main.p);gl.uniform1i(main.u.sh,1);gl.uniform1i(main.u.ao,0);gl.uniform2f(main.u.px,1/W,1/H);gl.uniform3fv(main.u.E,cam.eye);gl.uniform3fv(main.u.sun,sun);
 gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,G.shadow.tex);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,G.soft.tex);
 each(main,cam.V,true);
 const live=new Set();
 for(const t of m.tags){let el=tagEls[t.key];if(!el){el=tagEls[t.key]=document.createElement('div');$('labels').append(el)}
  live.add(t.key);const [x,y,z]=t.p,V=cam.V,q=V[3]*x+V[7]*y+V[11]*z+V[15],sx=(V[0]*x+V[4]*y+V[8]*z+V[12])/q,sy=(V[1]*x+V[5]*y+V[9]*z+V[13])/q;
  el.hidden=explode>.02;if(el.textContent!==t.text)el.textContent=t.text;el.className='tag '+t.cls;
  el.style.transform=`translate(${((sx*.5+.5)*w).toFixed(1)}px,${((.5-sy*.5)*h).toFixed(1)}px) translate(-50%,-100%)`}
 for(const k in tagEls)if(!live.has(k))tagEls[k].hidden=true}
let last=0,slow=0,settle=0;
function frame(t){
 const dt=Math.min(.4,(t-last)/1000||0);last=t;
 if(playing){seek(now+dt);if(now>=total)setPlay(false)}
 if(explode!==wantExplode){explode=clamp(explode+Math.sign(wantExplode-explode)*dt*1.6,0,1);dirty=true}
 if(playing||explode!==wantExplode){ /* drop resolution only while moving */
  if(quality>1)quality=1;slow=slow*.7+dt*.3;if(slow>.045&&quality>.4){quality=Math.max(.4,quality*.8);slow=.03;cheap=false}settle=t+300}
 else if(t>settle&&quality!==(cheap?1.5:1)){quality=cheap?1.5:1;dirty=true}
 if(dirty&&G){dirty=false;draw()}
 requestAnimationFrame(frame)}

/* ---------- Orbit ---------- */
const pointers=new Map();let pinch=0;
const bound=()=>{view.pitch=clamp(view.pitch,.12,1.5);view.dist=clamp(view.dist,.35,1.7);settle=performance.now()+250;dirty=true};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,[e.clientX,e.clientY])};
canvas.onpointermove=e=>{const p=pointers.get(e.pointerId);if(!p)return;
 if(pointers.size===1){view.yaw-=(e.clientX-p[0])*.006;view.pitch+=(e.clientY-p[1])*.005}
 p[0]=e.clientX;p[1]=e.clientY;
 if(pointers.size===2){const [a,b]=[...pointers.values()],d=Math.hypot(a[0]-b[0],a[1]-b[1]);if(pinch)view.dist*=pinch/d;pinch=d}bound()};
canvas.onpointerup=canvas.onpointercancel=e=>{pointers.delete(e.pointerId);pinch=0};
canvas.addEventListener('wheel',e=>{e.preventDefault();view.dist*=Math.exp(e.deltaY*.0011);bound()},{passive:false});
canvas.ondblclick=()=>{view.home();bound()};
canvas.onkeydown=e=>{const k=e.key;if(k==='ArrowLeft')view.yaw-=.1;else if(k==='ArrowRight')view.yaw+=.1;else if(k==='ArrowUp')view.pitch+=.08;else if(k==='ArrowDown')view.pitch-=.08;
 else if(k==='+'||k==='=')view.dist*=.9;else if(k==='-')view.dist*=1.1;else if(k==='0')view.home();else return;e.preventDefault();bound()};
new ResizeObserver(()=>dirty=true).observe(canvas);
document.addEventListener('visibilitychange',()=>{if(document.hidden)setPlay(false)});
canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();G=null});
canvas.addEventListener('webglcontextrestored',()=>{initGL();dirty=true});
window.showfloor={layout,seek:t=>{setPlay(false);seek(t)},step:(s,p=.99)=>{setPlay(false);seek(startAt[s]+stepLen[s]*p)},play:setPlay,view,
 explode:v=>{explode=wantExplode=v;dirty=true},kick:()=>{dirty=true},moment,hashOf:id=>hashOf(orderOf[id]),
 state:()=>({now,total,quality,playing,step:at(now).s}),angles:()=>{const f=phases(now),d=-(f.s===0?0:f.s-1+f.turn)*TAU/N;return{dial:d,sun:d*train.ratio}}};
if(gl){initGL()}else{$('nogl').style.display='block'}
const firstReject=T.find(t=>t.rejected);
if(calm){const s=firstReject?firstReject.end:0;seek(startAt[s]+stepLen[s]*.99)}else{seek(0);setPlay(true)}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""
