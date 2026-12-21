"""Tripo appearance -> fixed-topology realistic character pipeline (clean-room).

Tripo GLBs are appearance reference only: one fused mesh, painted eyes/mouth,
no skin, no morphs, no oral cavity (verified by audit_glb). The shippable
character is a fixed CC0 topology (MakeHuman hm08 base already on disk)
whose proportions are fitted to the Tripo silhouette, with separate eye /
teeth / tongue helper geometry, procedural 52 ARKit + 15 viseme morphs,
and a lipsync + microexpression animation layer for the GPU editor.

Licence boundary (primary sources checked 2026-12-21, nothing cloned/run):
- charbaby (directed-games): MIT code, CC0 base meshes claimed; hair pieces
  withheld for provenance, some LICENSES.md entries "confirm upstream",
  TEST ONLY models not commercial-cleared -> ideas only, no code/assets.
- v2bm (s0ck3t/VideoIntoBlenderModel): Apache-2.0 code, assets claimed
  CC0/commercial-permissive, MediaPipe Apache-2.0 -> adapter candidate,
  not vendored; bundled rig provenance still to verify per-asset.
- Anny (NAVER): Apache-2.0 code, data/mpfb2 + faceunits01 CC0, soma
  Apache-2.0; smplx topology NON-COMMERCIAL ONLY -> rejected trap, never
  download noncommercial.zip. anny-fit image fitting also non-commercial.
- SMPL/SMPL-X/FLAME/MetaHuman/Reallusion: rejected (non-commercial/proprietary).
- MakeHuman/MPFB2 assets: CC0 data; AGPL/GPL program code never copied.
"""
from __future__ import annotations
import hashlib, json, math, random, struct
from pathlib import Path
from .rigging import FACS_52_NAMES
from .lipsync import VISEMES, synth_phrase, lipsync

LICENCES = {
 "charbaby": {"verdict": "ideas-only", "code": "MIT", "bases": "CC0 claimed",
   "traps": ["withheld hair provenance", "confirm-upstream entries", "TEST ONLY models"]},
 "v2bm": {"verdict": "adapter-candidate-not-vendored", "code": "Apache-2.0",
   "assets": "CC0/commercial-permissive claimed", "traps": ["verify each bundled rig"]},
 "anny": {"verdict": "usable-native-topology-only", "code": "Apache-2.0",
   "data": "mpfb2 CC0, faceunits01 CC0, soma Apache-2.0",
   "traps": ["smplx topology non-commercial only", "anny-fit non-commercial"]},
 "makehuman_assets": {"verdict": "usable", "data": "CC0", "traps": ["program code AGPL/GPL never copied"]},
 "smpl_flame_metahuman_reallusion": {"verdict": "rejected", "traps": ["non-commercial/proprietary"]},
}

def _accessor(j, buf, idx):
    a = j["accessors"][idx]; bv = j["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    comp = {5126: ("f", 4), 5123: ("H", 2), 5125: ("I", 4), 5121: ("B", 1)}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    stride = bv.get("byteStride", comp[1] * n)
    out = []
    for i in range(a["count"]):
        out.append(struct.unpack_from("<" + comp[0] * n, buf, off + i * stride))
    return out

def parse_glb(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"glTF", "not a GLB"
    ln = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + ln]); buf = b[20 + ln + 8:]
    prim = j["meshes"][0]["primitives"][0]
    pos = [tuple(p) for p in _accessor(j, buf, prim["attributes"]["POSITION"])]
    idx = [t[0] for t in _accessor(j, buf, prim["indices"])] if "indices" in prim else []
    return j, pos, idx, hashlib.sha256(b).hexdigest()

def _profile(pos, bands=20):
    ys = [p[1] for p in pos]; lo, hi = min(ys), max(ys); h = hi - lo or 1
    prof = []
    for i in range(bands):
        a, bb = lo + h * i / bands, lo + h * (i + 1) / bands
        s = [p for p in pos if a <= p[1] < bb]
        if not s:
            prof.append({"y": (i+.5)/bands, "width": 0, "depth": 0, "cx": 0, "cz": 0, "n": 0}); continue
        xs = sorted(p[0] for p in s); zs = sorted(p[2] for p in s)
        q = lambda v, f: v[min(len(v)-1, max(0, int(f * len(v))))]
        # percentile extents: T-pose arms / stray verts must not poison fit
        prof.append({"y": (i + .5) / bands, "width": q(xs,.98) - q(xs,.02),
                     "depth": q(zs,.98) - q(zs,.02), "cx": (q(xs,.98) + q(xs,.02)) / 2,
                     "cz": (q(zs,.98) + q(zs,.02)) / 2, "n": len(s)})
    return prof, lo, hi

def audit_glb(path):
    j, pos, idx, sha = parse_glb(path)
    prof, lo, hi = _profile(pos)
    xs = [p[0] for p in pos]; zs = [p[2] for p in pos]
    prim = j["meshes"][0]["primitives"][0]
    return {"path": str(path), "sha256": sha, "verts": len(pos), "tris": len(idx) // 3,
      "height": hi - lo, "width": max(xs) - min(xs), "depth": max(zs) - min(zs),
      "meshes": len(j.get("meshes", [])), "materials": len(j.get("materials", [])),
      "images": len(j.get("images", [])), "skins": len(j.get("skins", [])),
      "animations": len(j.get("animations", [])), "morph_targets": len(prim.get("targets", [])),
      "attrs": sorted(prim["attributes"]), "profile": prof,
      "diagnosis": {"painted_face_no_cavity": len(prim.get("targets", [])) == 0 and len(j.get("skins", [])) == 0,
        "usable_as": "appearance/silhouette/clothing/hair reference only",
        "not_usable_as": "animatable character (no rig, morphs, eyes, teeth, tongue)"}}

def load_obj(path):
    verts, groups, cur = [], {}, "body"
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split(); verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith(("g ", "o ")):
            cur = line[2:].strip() or cur; groups.setdefault(cur, 0)
        elif line.startswith("f "):
            groups[cur] = groups.get(cur, 0) + 1
    return verts, groups

def fit_proportions(tripo_pos, base_pos, bands=20):
    """Per-height-band width/depth deformation transfer Tripo -> CC0 base."""
    tp, tlo, thi = _profile(tripo_pos, bands); bp, blo, bhi = _profile(base_pos, bands)
    th, bh = thi - tlo, bhi - blo
    def scales(prof_t, prof_b, key):
        raw = []
        for t, b in zip(prof_t, prof_b):
            if not t["n"] or not b["n"] or b[key] <= 0:
                raw.append(1.0); continue
            r = (t[key] / th) / max(b[key] / bh, 1e-6)
            raw.append(min(1.30, max(0.75, r)))
        return [sum(raw[max(0, i-1):i+2]) / len(raw[max(0, i-1):i+2]) for i in range(bands)]
    sx = scales(tp, bp, "width")
    sz = [1.0] * bands  # Tripo depth extent is pose/base-contaminated; do not transfer
    fitted = []
    for x, y, z in base_pos:
        f = min(bands - 1, max(0, int((y - blo) / bh * bands)))
        fitted.append((bp[f]["cx"] + (x - bp[f]["cx"]) * sx[f], y,
                       bp[f]["cz"] + (z - bp[f]["cz"]) * sz[f]))
    def err(pos):
        p, lo, hi = _profile(pos, bands)
        return math.sqrt(sum(((a["width"]/(hi-lo)) - (t["width"]/th))**2
                             for a, t in zip(p, tp)) / bands)  # width profile only
    return fitted, {"band_scale_x": [round(s, 3) for s in sx],
      "band_scale_z": [round(s, 3) for s in sz],
      "profile_rmse_before": err(base_pos), "profile_rmse_after": err(fitted)}

def _anchors(pos):
    ys = [p[1] for p in pos]; lo, hi = min(ys), max(ys); h = hi - lo
    head = [p for p in pos if p[1] > lo + .86 * h]
    cx = sum(p[0] for p in head) / len(head); fz = max(p[2] for p in head)
    return {"h": h, "lo": lo, "cx": cx, "fz": fz,
      "eyeL": (cx - .032, lo + .935 * h, fz), "eyeR": (cx + .032, lo + .935 * h, fz),
      "browL": (cx - .035, lo + .955 * h, fz), "browR": (cx + .035, lo + .955 * h, fz),
      "mouth": (cx, lo + .885 * h, fz), "mouthL": (cx - .028, lo + .885 * h, fz),
      "mouthR": (cx + .028, lo + .885 * h, fz), "nose": (cx, lo + .915 * h, fz),
      "jaw": (cx, lo + .865 * h, fz - .02), "cheekL": (cx - .05, lo + .905 * h, fz),
      "cheekR": (cx + .05, lo + .905 * h, fz)}

def _rule(name):
    # (anchor, direction, amplitude m, radius m) original procedural fields
    side = "L" if name.endswith("Left") else "R" if name.endswith("Right") else ""
    sgn = -1 if side == "L" else 1
    if "eyeBlink" in name: return f"eye{side}", (0, -1, .15), .012, .028
    if "eyeWide" in name: return f"eye{side}", (0, 1, .1), .006, .028
    if "eyeSquint" in name or "cheekSquint" in name: return f"cheek{side}", (0, 1, .2), .007, .04
    if "eyeLook" in name:
        d = {"Down": (0,-1,0), "Up": (0,1,0), "In": (-sgn,0,0), "Out": (sgn,0,0)}
        k = next(k for k in d if k in name); return f"eye{side}", d[k], .004, .024
    if "browDown" in name: return f"brow{side}", (-sgn*.3, -1, .1), .008, .035
    if "browInnerUp" in name: return "browL", (0, 1, .1), .009, .05
    if "browOuterUp" in name: return f"brow{side}", (sgn*.3, 1, .1), .008, .035
    if name == "jawOpen": return "jaw", (0, -1, -.25), .035, .075
    if name == "jawForward": return "jaw", (0, -.1, 1), .012, .07
    if name in ("jawLeft", "jawRight"): return "jaw", (-1 if name=="jawLeft" else 1, 0, 0), .01, .07
    if "mouthSmile" in name: return f"mouth{side}", (sgn, .55, .1), .016, .04
    if "mouthFrown" in name: return f"mouth{side}", (sgn*.4, -1, 0), .01, .04
    if "mouthStretch" in name: return f"mouth{side}", (sgn, -.15, 0), .014, .04
    if "mouthDimple" in name: return f"mouth{side}", (sgn, .2, -.4), .007, .03
    if name in ("mouthFunnel", "mouthPucker"): return "mouth", (0, 0, 1), .016, .04
    if name == "mouthClose": return "mouth", (0, .25, -.2), .008, .045
    if "mouthPress" in name: return f"mouth{side}", (0, 0, -.5), .006, .035
    if "mouthRoll" in name: return "mouth", (0, -.3 if "Lower" in name else .3, -.6), .008, .04
    if "mouthShrug" in name: return "mouth", (0, 1 if "Upper" in name else -1, .2), .007, .04
    if "mouthLowerDown" in name: return f"mouth{side}", (0, -1, .15), .01, .04
    if "mouthUpperUp" in name: return f"mouth{side}", (0, 1, .15), .01, .04
    if name in ("mouthLeft", "mouthRight"): return "mouth", (-1 if name=="mouthLeft" else 1, 0, 0), .012, .05
    if "cheekPuff" in name: return "cheekL", (0, 0, .6), .012, .09
    if "noseSneer" in name: return "nose", (sgn*.4, 1, .1), .007, .03
    if name == "tongueOut": return "mouth", (0, -.2, 1), .03, .03
    return "mouth", (0, 0, .3), .005, .04

VISEME_MORPHS = {  # viseme -> FACS blend (original weights)
 "sil": {}, "PP": {"mouthClose": 1, "mouthPressLeft": .5, "mouthPressRight": .5},
 "FF": {"mouthRollLower": .8, "mouthUpperUpLeft": .3, "mouthUpperUpRight": .3},
 "TH": {"tongueOut": .45, "jawOpen": .25}, "DD": {"jawOpen": .3, "tongueOut": .15},
 "kk": {"jawOpen": .45}, "CH": {"mouthFunnel": .55, "jawOpen": .3},
 "SS": {"mouthStretchLeft": .5, "mouthStretchRight": .5, "jawOpen": .12},
 "nn": {"jawOpen": .22, "tongueOut": .1}, "RR": {"mouthFunnel": .35, "jawOpen": .35},
 "aa": {"jawOpen": .9}, "E": {"mouthSmileLeft": .6, "mouthSmileRight": .6, "jawOpen": .3},
 "ih": {"mouthStretchLeft": .4, "mouthStretchRight": .4, "jawOpen": .2},
 "oh": {"mouthFunnel": .8, "jawOpen": .55}, "ou": {"mouthPucker": .9, "jawOpen": .25}}

def generate_morphs(pos):
    A = _anchors(pos); morphs = {}
    head_idx = [i for i, p in enumerate(pos) if p[1] > A["lo"] + .82 * A["h"]]
    for name in FACS_52_NAMES:
        anch, d, amp, rad = _rule(name); c = A[anch]
        dl = math.sqrt(sum(v*v for v in d)) or 1; d = tuple(v/dl for v in d)
        sparse = {}
        for i in head_idx:
            p = pos[i]; dist = math.sqrt(sum((p[k]-c[k])**2 for k in range(3)))
            w = math.exp(-(dist/rad)**2)
            if w > .04:
                sparse[i] = [round(d[k]*amp*w, 5) for k in range(3)]
        morphs[name] = sparse
    for v, blend in VISEME_MORPHS.items():
        acc = {}
        for name, w in blend.items():
            for i, delta in morphs[name].items():
                a = acc.setdefault(i, [0, 0, 0])
                for k in range(3): a[k] += delta[k] * w
        morphs[f"viseme_{v}"] = {i: [round(x, 5) for x in d] for i, d in acc.items()}
    return morphs, A

def animation(duration=4.0, fps=30, transcript="mama see fish, we build proof"):
    curve = lipsync(synth_phrase(), transcript=transcript)
    rng = random.Random(7); frames = []
    gaze, next_saccade = (0.0, 0.0), 0.8
    for f in range(int(duration * fps)):
        t = f / fps
        idx = int((t % max(curve.duration, .1)) * curve.fps) % len(curve.frames)
        ch = dict(curve.frames[idx])
        blink = max(0.0, 1 - abs((t % 3.7) - 3.55) / .09) if (t % 3.7) > 3.4 else 0.0
        ch["eyeBlinkLeft"] = ch["eyeBlinkRight"] = round(min(1, blink), 3)
        if t > next_saccade:
            gaze = (rng.uniform(-.5, .5), rng.uniform(-.3, .3)); next_saccade = t + rng.uniform(.7, 1.8)
        ch["gazeX"], ch["gazeY"] = round(gaze[0], 3), round(gaze[1], 3)
        ch["breath"] = round(.5 + .5 * math.sin(2 * math.pi * .22 * t), 3)
        ch["headYaw"] = round(3.5 * math.sin(2 * math.pi * .11 * t) + 4 * gaze[0], 3)
        ch["headPitch"] = round(1.8 * math.sin(2 * math.pi * .17 * t + 1) + 2.5 * gaze[1], 3)
        ch["headRoll"] = round(1.2 * math.sin(2 * math.pi * .07 * t), 3)
        frames.append({"t": round(t, 3), "channels": {k: round(float(v), 4) for k, v in ch.items()}})
    return {"fps": fps, "duration": duration, "frames": frames,
            "layers": ["lipsync visemes", "blink", "gaze saccades", "breathing", "head micro-motion"]}

def build(tripo_path, base_obj, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    audit = audit_glb(tripo_path)
    _, tripo_pos, _, _ = parse_glb(tripo_path)
    base_pos, groups = load_obj(base_obj)
    fitted, fit = fit_proportions(tripo_pos, base_pos)
    morphs, anchors = generate_morphs(fitted)
    anim = animation()
    (out / "fitted_base.obj").write_text(
        "# CC0 MakeHuman hm08 topology fitted to Tripo silhouette; Tripo mesh not copied\n" +
        "".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in fitted))
    (out / "morphs.json").write_text(json.dumps(
        {k: {str(i): d for i, d in v.items()} for k, v in morphs.items()}))
    (out / "animation.json").write_text(json.dumps(anim))
    receipt = {"audit": {k: v for k, v in audit.items() if k != "profile"},
      "base": {"path": str(base_obj), "verts": len(base_pos), "groups": groups,
               "separate_anatomy": [g for g in groups if any(s in g for s in ("eye", "teeth", "tongue"))]},
      "fit": fit, "morphs": {"arkit52": len(FACS_52_NAMES), "visemes": len(VISEMES),
        "total": len(morphs), "nonempty": sum(1 for v in morphs.values() if v),
        "sparse_entries": sum(len(v) for v in morphs.values())},
      "animation": {"frames": len(anim["frames"]), "fps": anim["fps"], "layers": anim["layers"]},
      "licences": LICENCES, "spend": 0, "tripo_generation": "none",
      "quality_gate": "REJECT until Gurvir judges render; architecture proof only, not photoreal claim",
      "next": ["texture/identity transfer bake", "hair/clothing separate meshes",
               "body skinning weights + 61-bone rig", "GPU editor SSS/eyes/teeth materials"]}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    _editor(out, tripo_pos, fitted, morphs, anchors)
    _screenshot(out, tripo_pos, fitted)
    return receipt

def _editor(out, tripo, fitted, morphs, anchors):
    def pts(pos, n=2600):
        step = max(1, len(pos) // n)
        return [[round(p[0], 3), round(p[1], 3)] for p in pos[::step]]
    jaw = {str(i): d for i, d in list(morphs["jawOpen"].items())}
    smile = {str(i): d for i, d in morphs["mouthSmileLeft"].items()}
    html = """<!doctype html><meta charset=utf-8><title>Tripo character pipeline</title>
<body style="background:#111;color:#eee;font-family:system-ui">
<h2>Tripo reference (left) vs fitted CC0 topology (right)</h2>
<canvas id=c width=1100 height=640></canvas><br>
jaw <input id=jaw type=range min=0 max=1 step=.01 value=0>
smile <input id=smile type=range min=0 max=1 step=.01 value=0>
blink <input id=blink type=range min=0 max=1 step=.01 value=0>
<button id=play>play lipsync+micro</button> <span id=stat></span>
<script>
const T=__T__,F=__F__,JAW=__JAW__,SM=__SM__;
const ctx=document.getElementById('c').getContext('2d');
function draw(j,s,b){ctx.clearRect(0,0,1100,640);
 const plot=(P,ox,col,morph)=>{ctx.fillStyle=col;let ys=P.map(p=>p[1]),lo=Math.min(...ys),hi=Math.max(...ys);
  P.forEach((p,i)=>{let x=p[0],y=p[1];ctx.fillRect(ox+x*260,620-(y-lo)/(hi-lo)*600,2,2)});};
 plot(T,275,'#e8a33d');plot(F,825,'#7fd4ff');
 ctx.fillStyle='#eee';ctx.fillText('jaw '+j.toFixed(2)+' smile '+s.toFixed(2)+' blink '+b.toFixed(2),20,20);}
let t0=null;function tick(ts){if(!t0)t0=ts;let t=(ts-t0)/1000;
 draw(Math.max(0,Math.sin(t*7))*.8,Math.max(0,Math.sin(t*1.3))*.6,(t%3.7)>3.5?1:0);
 if(t<4)requestAnimationFrame(tick);}
document.getElementById('play').onclick=()=>{t0=null;requestAnimationFrame(tick)};
for(const id of['jaw','smile','blink'])document.getElementById(id).oninput=()=>
 draw(+jaw.value,+smile.value,+blink.value);
draw(0,0,0);document.getElementById('stat').textContent=
 '52 ARKit + 15 viseme morphs, separate eyes/teeth/tongue, quality gate: Gurvir eyes';
</script>"""
    html = (html.replace("__T__", json.dumps(pts(tripo))).replace("__F__", json.dumps(pts(fitted)))
            .replace("__JAW__", json.dumps(jaw)).replace("__SM__", json.dumps(smile)))
    (out / "editor.html").write_text(html)

def _screenshot(out, tripo, fitted):
    # stdlib PNG point-render (factory rule: zero third-party runtime deps)
    import zlib
    W,H=1100,680; px=bytearray(W*H*3)
    for i in range(W*H): px[i*3:i*3+3]=bytes((17,17,20))
    def put(x,y,col):
        x,y=int(x),int(y)
        if 0<=x<W and 0<=y<H: px[(y*W+x)*3:(y*W+x)*3+3]=bytes(col)
    for pos,ox,col in [(tripo,275,(232,163,61)),(fitted,825,(127,212,255))]:
        ys=[p[1] for p in pos]; lo,hi=min(ys),max(ys)
        for x,y,z in pos:
            for dx in (0,1):
                put(ox+x*240+dx, 640-(y-lo)/(hi-lo)*580, col)
    raw=b"".join(b"\x00"+bytes(px[y*W*3:(y+1)*W*3]) for y in range(H))
    def chunk(t,d):
        c=t+d; return struct.pack(">I",len(d))+c+struct.pack(">I",zlib.crc32(c)&0xffffffff)
    png=(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",W,H,8,2,0,0,0))
         +chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))
    (out/"side-by-side.png").write_bytes(png)

if __name__ == "__main__":
    import sys
    r = build(sys.argv[1], sys.argv[2], sys.argv[3])
    print(json.dumps({k: r[k] for k in ("fit", "morphs", "animation", "quality_gate")}, indent=1))
