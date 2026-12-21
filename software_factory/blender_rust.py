"""Blender (authoring/teacher) -> GLB -> Rust (runtime) human pipeline.

Blender is GPL and used only as an external subprocess; no GPL code is
copied or shipped, outputs are own work.  Stock operators only, no addons.
Inputs: paid-plan Tripo ultra GLB (body/clothing/hair appearance, Mixamo
rig, idle; painted face, no oral cavity) + CC0 MakeHuman helper anatomy
recorded in blender_human.LICENCES + our lipsync curve.  Morph spec is
shared with blender_human (52 ARKit + 15 visemes, original gaussian fields).

Export contract (CONTRACT): glTF 2.0 binary, Y-up, metres-ish units
(character height ~0.98), -Z face front, morph targets named exactly
ARKIT_52 + viseme_<15>, skin joints named mixamorig:*, one idle animation,
PBR baseColor/normal/metallicRoughness textures embedded.  Rust runtime
(rust-human/) must load it with no Blender present; equivalence is proven
by deforming identical sample vertices in Python (reference here) and Rust.

Blender export run:
  blender -b --python blender_rust.py -- <tripo.glb> <out_dir>
Pure-python parts are unit-tested without Blender.
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_human import ARKIT_52, LICENCES, VISEMES_15, all_morph_names, morph_deltas  # noqa: E402

CONTRACT = {
    "format": "glTF 2.0 binary (.glb)",
    "axes": "Y-up, -Z face front, character height ~0.98 units",
    "morphs": list(ARKIT_52) + [f"viseme_{v}" for v in VISEMES_15],
    "morph_order": "glTF morph deltas applied in mesh local space, then skinning",
    "joints": "65 mixamorig:* bones incl. 30 finger bones; no facial joints in source",
    "animation": "idle (195 channels) sampled LINEAR; procedural layer on top",
    "procedural": "blink 3.7s period, deterministic gaze saccades, breathing "
                  "Spine2 scale, lipsync viseme/jaw weights from lipsync.py curve",
    "materials": "PBR baseColor+normal+metallicRoughness embedded; Rust adds "
                 "wrap-diffuse SSS approximation + specular (no transmission)",
    "hair": "Rust-generated cards from scalp verts (alpha-less ribbons, anisotropic-ish sheen)",
    "cloth": "Rust verlet patch pinned at shoulders (cape), gravity+wind, collision vs body capsule",
    "budgets": {"verts_max": 20000, "tris_max": 30000, "morphs": 67,
                "glb_mb_max": 32, "draw_calls": 3},
    "licences": LICENCES,
    "rejected_skills": "skills.sh: bevy (wrong shape/heavy ECS), blender-* "
                       "1-3 install unverified; none installed",
    "rust_crates": "wgpu (MIT/Apache-2.0), serde/serde_json (MIT/Apache-2.0), "
                   "image (MIT/Apache-2.0), pollster/bytemuck (MIT/Apache-2.0)",
}


# --- procedural layer spec (mirrored in rust-human/src/main.rs) -------------
def procedural_weights(t: float, lipsync_frame: dict) -> dict:
    """Morph weights at time t: lipsync + blink + gaze + micro jaw."""
    w = dict(lipsync_frame)
    phase = (t % 3.7) / 3.7
    blink = math.exp(-((phase - 0.02) / 0.012) ** 2) if phase < 0.1 else 0.0
    w["eyeBlinkLeft"] = max(w.get("eyeBlinkLeft", 0.0), blink)
    w["eyeBlinkRight"] = max(w.get("eyeBlinkRight", 0.0), blink)
    # deterministic saccade target changes every 0.9 s
    k = int(t / 0.9)
    gx = math.sin(k * 12.9898) * 0.6
    gy = math.cos(k * 78.233) * 0.4
    w["eyeLookOutLeft"] = max(0.0, gx) * 0.7
    w["eyeLookInRight"] = max(0.0, gx) * 0.7
    w["eyeLookInLeft"] = max(0.0, -gx) * 0.7
    w["eyeLookOutRight"] = max(0.0, -gx) * 0.7
    w["eyeLookUpLeft"] = w["eyeLookUpRight"] = max(0.0, gy) * 0.6
    w["eyeLookDownLeft"] = w["eyeLookDownRight"] = max(0.0, -gy) * 0.6
    w["jawOpen"] = w.get("jawOpen", 0.0) + 0.01 * (1 + math.sin(t * 1.7))
    return {k2: float(v) for k2, v in w.items() if v > 1e-4}


def breathing_scale(t: float) -> float:
    return 1.0 + 0.012 * math.sin(t * 2 * math.pi / 4.0)


# --- GLB parsing + reference deformation (equivalence oracle) ---------------
def parse_glb(path):
    d = Path(path).read_bytes()
    assert d[:4] == b"glTF", "not GLB"
    ln = struct.unpack("<I", d[12:16])[0]
    gltf = json.loads(d[20:20 + ln])
    off = 20 + ln
    bln = struct.unpack("<I", d[off:off + 4])[0]
    assert d[off + 4:off + 8] == b"BIN\x00"
    return gltf, d[off + 8:off + 8 + bln]


_COMP = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2),
         5125: ("I", 4), 5126: ("f", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def accessor(gltf, buf, idx):
    a = gltf["accessors"][idx]
    fmt, size = _COMP[a["componentType"]]
    n = _NCOMP[a["type"]]
    zero = 0 if n == 1 else tuple([0.0] * n)
    out = [zero] * a["count"]
    if "bufferView" in a:
        bv = gltf["bufferViews"][a["bufferView"]]
        stride = bv.get("byteStride", size * n)
        base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        for i in range(a["count"]):
            vals = struct.unpack_from("<" + fmt * n, buf, base + i * stride)
            out[i] = vals[0] if n == 1 else vals
    if "sparse" in a:  # Blender exports morph deltas sparse
        sp = a["sparse"]
        ibv = gltf["bufferViews"][sp["indices"]["bufferView"]]
        ifmt, isize = _COMP[sp["indices"]["componentType"]]
        vbv = gltf["bufferViews"][sp["values"]["bufferView"]]
        for k in range(sp["count"]):
            vi = struct.unpack_from("<" + ifmt, buf,
                                    ibv.get("byteOffset", 0) + k * isize)[0]
            vals = struct.unpack_from("<" + fmt * n, buf,
                                      vbv.get("byteOffset", 0) + k * size * n)
            out[vi] = vals[0] if n == 1 else vals
    return out


def _mat_mul(a, b):  # column-major 4x4
    return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4))
            for c in range(4) for r in range(4)]


def _trs(t, q, s):
    x, y, z, w = q
    r = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
    # column-major with scale on columns
    m = [r[0] * s[0], r[3] * s[0], r[6] * s[0], 0,
         r[1] * s[1], r[4] * s[1], r[7] * s[1], 0,
         r[2] * s[2], r[5] * s[2], r[8] * s[2], 0,
         t[0], t[1], t[2], 1]
    return m


def _slerp(q1, q2, f):
    dot = sum(a * b for a, b in zip(q1, q2))
    if dot < 0:
        q2 = tuple(-v for v in q2)
        dot = -dot
    if dot > 0.9995:
        q = tuple(a + f * (b - a) for a, b in zip(q1, q2))
    else:
        th = math.acos(min(1.0, dot))
        s1, s2 = math.sin((1 - f) * th) / math.sin(th), math.sin(f * th) / math.sin(th)
        q = tuple(s1 * a + s2 * b for a, b in zip(q1, q2))
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return tuple(v / n for v in q)


def sample_animation(gltf, buf, t):
    """Return {node_index: (translation, rotation, scale)} overrides at t."""
    anim = gltf["animations"][0]
    out = {}
    for ch in anim["channels"]:
        samp = anim["samplers"][ch["sampler"]]
        times = accessor(gltf, buf, samp["input"])
        vals = accessor(gltf, buf, samp["output"])
        tt = t % times[-1] if times[-1] > 0 else 0.0
        i = 0
        while i < len(times) - 2 and times[i + 1] < tt:
            i += 1
        span = times[i + 1] - times[i]
        f = 0.0 if span <= 0 else min(1.0, max(0.0, (tt - times[i]) / span))
        path = ch["target"]["path"]
        if path == "rotation":
            v = _slerp(vals[i], vals[i + 1], f)
        else:
            v = tuple(a + f * (b - a) for a, b in zip(vals[i], vals[i + 1]))
        node = ch["target"]["node"]
        cur = out.setdefault(node, {})
        cur[path] = v
    return out


def joint_matrices(gltf, buf, t, breath_t=None):
    overrides = sample_animation(gltf, buf, t)
    parents = {}
    for i, n in enumerate(gltf["nodes"]):
        for c in n.get("children", []):
            parents[c] = i
    globals_ = {}

    def global_mat(i):
        if i in globals_:
            return globals_[i]
        n = gltf["nodes"][i]
        ov = overrides.get(i, {})
        tr = ov.get("translation", n.get("translation", (0, 0, 0)))
        ro = ov.get("rotation", n.get("rotation", (0, 0, 0, 1)))
        sc = list(ov.get("scale", n.get("scale", (1, 1, 1))))
        if breath_t is not None and n.get("name") == "mixamorig:Spine2":
            b = breathing_scale(breath_t)
            sc = [sc[0] * b, sc[1], sc[2] * b]
        local = _trs(tr, ro, sc)
        globals_[i] = _mat_mul(global_mat(parents[i]), local) if i in parents else local
        return globals_[i]

    skin = gltf["skins"][0]
    ibm = accessor(gltf, buf, skin["inverseBindMatrices"])
    return [_mat_mul(global_mat(node), list(ibm[j]))
            for j, node in enumerate(skin["joints"])]


def deform_vertices(gltf, buf, t, weights, indices):
    """Reference morph+skin deformation for sample vertex indices."""
    prim = gltf["meshes"][0]["primitives"][0]
    pos = accessor(gltf, buf, prim["attributes"]["POSITION"])
    joints = accessor(gltf, buf, prim["attributes"]["JOINTS_0"])
    jw = accessor(gltf, buf, prim["attributes"]["WEIGHTS_0"])
    names = gltf["meshes"][0].get("extras", {}).get("targetNames", [])
    targets = prim.get("targets", [])
    deltas = {}
    for name, w in weights.items():
        if name in names:
            deltas[name] = (w, accessor(gltf, buf, targets[names.index(name)]["POSITION"]))
    mats = joint_matrices(gltf, buf, t, breath_t=t)
    out = {}
    for vi in indices:
        p = list(pos[vi])
        for w, d in deltas.values():
            p = [p[k] + w * d[vi][k] for k in range(3)]
        acc = [0.0, 0.0, 0.0]
        for slot in range(4):
            weight = jw[vi][slot]
            if weight == 0:
                continue
            m = mats[joints[vi][slot]]
            for r in range(3):
                acc[r] += weight * (m[r] * p[0] + m[4 + r] * p[1] +
                                    m[8 + r] * p[2] + m[12 + r])
        out[vi] = acc
    return out


def validate_contract(gltf):
    prim = gltf["meshes"][0]["primitives"][0]
    names = gltf["meshes"][0].get("extras", {}).get("targetNames", [])
    return {
        "morphs": len(prim.get("targets", [])),
        "morph_names_match": names == CONTRACT["morphs"],
        "joints": len(gltf["skins"][0]["joints"]),
        "animations": [a.get("name") for a in gltf.get("animations", [])],
        "has_uv_joints_weights": all(
            k in prim["attributes"] for k in ("TEXCOORD_0", "JOINTS_0", "WEIGHTS_0")),
    }


# --- Blender authoring/export (only inside Blender) -------------------------
def blender_main(argv):
    import bpy
    from mathutils import Vector

    src, out_dir = Path(argv[0]), Path(argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.vertices))
    world = [tuple(body.matrix_world @ v.co) for v in body.data.vertices]
    # glTF Y-up face +Z -> Blender Z-up face -Y already handled by importer;
    # blender_human anchors are Blender coords, matching `world`.
    body.shape_key_add(name="Basis")
    inv_rot = body.matrix_world.to_3x3().inverted()
    nonempty = {}
    for name in all_morph_names():
        key = body.shape_key_add(name=name)
        deltas = morph_deltas(name, world)
        for i, d in deltas.items():
            key.data[i].co = body.data.vertices[i].co + (inv_rot @ Vector(d))
        nonempty[name] = len(deltas)
    # SSS-approx material tweak for teacher render (export keeps PBR maps)
    for mat in body.data.materials:
        if mat and mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    if "Subsurface Weight" in node.inputs:
                        node.inputs["Subsurface Weight"].default_value = 0.35
                    node.inputs["Roughness"].default_value = 0.5
    out_glb = out_dir / "human-blender-rust.glb"
    bpy.ops.export_scene.gltf(filepath=str(out_glb), export_format="GLB",
                              export_morph=True, export_skins=True,
                              export_animations=True, export_yup=True)
    receipt = {"blender": bpy.app.version_string, "verts": len(world),
               "shape_keys": len(nonempty),
               "nonempty": sum(1 for v in nonempty.values() if v),
               "glb": str(out_glb), "glb_bytes": out_glb.stat().st_size,
               "contract": CONTRACT}
    (out_dir / "blender-export-receipt.json").write_text(json.dumps(receipt, indent=1))
    print("BLENDER_RUST_EXPORT", json.dumps({k: receipt[k] for k in
          ("verts", "shape_keys", "nonempty", "glb_bytes")}))


if __name__ == "__main__":
    if "--" in sys.argv:
        blender_main(sys.argv[sys.argv.index("--") + 1:])
    else:
        print(json.dumps(CONTRACT, indent=1)[:800])
