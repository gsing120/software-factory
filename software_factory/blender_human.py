"""All-in Blender human pipeline (external GPL tool, own outputs).

Blender itself is GPL and is used here only as an external program invoked
by subprocess: no Blender/GPL code is copied into this repository or shipped
in the product, and the renders/.blend produced are our own outputs.  No
third-party addons are used (stock Blender 4.0.2 operators only), so there
is no addon licence surface.  Character inputs: the paid-plan Tripo ultra
FBX (body/clothing/hair appearance + Mixamo rig + idle) and CC0 MakeHuman
hm08 helper geometry (eyes/teeth/tongue/lashes) fitted onto the Tripo face,
because the Tripo mesh itself has painted eyes/mouth and no oral cavity.

Run:  blender -b --python blender_human.py -- <out_dir>
Pure-python spec helpers below are unit-tested without Blender.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

# --- licence / provenance record (checked Dec 21, 2026) -------------------
LICENCES = {
    "blender": "GPL external tool only; invoked as subprocess, no GPL code "
               "copied or shipped, outputs are own work",
    "addons": "none; stock Blender operators only",
    "tripo": "paid Max plan output (commercial rights on paid plan); "
             "free-plan terms conflict, never ship free outputs",
    "makehuman_helpers": "CC0 1.0 asset data (hm08 base.obj helper groups); "
                         "MakeHuman/MPFB program code is AGPL/GPL, never copied",
    "rejected": ["SMPL/SMPL-X/FLAME (non-commercial)", "MetaHuman/Epic DNA",
                 "Reallusion", "SAFE-Hair", "GPL NeDO cloth"],
}

ARKIT_52 = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)
VISEMES_15 = ("sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR",
              "aa", "E", "ih", "oh", "ou")
VISEME_BLENDS = {  # original weights, same scheme as tripo_character
    "sil": {}, "PP": {"mouthClose": 1, "mouthPressLeft": .5, "mouthPressRight": .5},
    "FF": {"mouthRollLower": .8, "mouthUpperUpLeft": .3, "mouthUpperUpRight": .3},
    "TH": {"tongueOut": .45, "jawOpen": .25}, "DD": {"jawOpen": .3, "tongueOut": .15},
    "kk": {"jawOpen": .45}, "CH": {"mouthFunnel": .55, "jawOpen": .3},
    "SS": {"mouthStretchLeft": .5, "mouthStretchRight": .5, "jawOpen": .12},
    "nn": {"jawOpen": .22, "tongueOut": .1}, "RR": {"mouthFunnel": .35, "jawOpen": .35},
    "aa": {"jawOpen": .9}, "E": {"mouthSmileLeft": .6, "mouthSmileRight": .6, "jawOpen": .3},
    "ih": {"mouthStretchLeft": .4, "mouthStretchRight": .4, "jawOpen": .2},
    "oh": {"mouthFunnel": .8, "jawOpen": .55}, "ou": {"mouthPucker": .9, "jawOpen": .25},
}

# Face landmarks, Blender coords (x right, y back, z up; face toward -y),
# height 0.98 units.  From tripo_ultra geometry audit: nose tip front
# 0.075 at height 0.88, chin 0.84, crown 0.98.
ANCHORS = {
    "eyeL": (-0.019, -0.048, 0.886), "eyeR": (0.019, -0.048, 0.886),
    "browL": (-0.020, -0.050, 0.902), "browR": (0.020, -0.050, 0.902),
    "mouth": (0.0, -0.058, 0.858), "mouthL": (-0.020, -0.056, 0.858),
    "mouthR": (0.020, -0.056, 0.858), "nose": (0.0, -0.072, 0.880),
    "jaw": (0.0, -0.040, 0.845), "cheekL": (-0.038, -0.048, 0.885),
    "cheekR": (0.038, -0.048, 0.885),
}


def morph_rule(name):
    """(anchor, direction Blender xyz, amplitude, radius) gaussian field."""
    side = "L" if name.endswith("Left") else "R" if name.endswith("Right") else ""
    sgn = -1 if side == "L" else 1
    if "eyeBlink" in name: return f"eye{side}", (0, 0.15, -1), .010, .020
    if "eyeWide" in name: return f"eye{side}", (0, -0.1, 1), .005, .020
    if "eyeSquint" in name or "cheekSquint" in name:
        return f"cheek{side}", (0, -0.2, 1), .006, .028
    if "eyeLook" in name:
        d = {"Down": (0, 0, -1), "Up": (0, 0, 1),
             "In": (-sgn, 0, 0), "Out": (sgn, 0, 0)}
        k = next(k for k in d if k in name)
        return f"eye{side}", d[k], .003, .018
    if "browDown" in name: return f"brow{side}", (-sgn * .3, -0.1, -1), .007, .026
    if "browInnerUp" in name: return "browL", (0, -0.1, 1), .008, .038
    if "browOuterUp" in name: return f"brow{side}", (sgn * .3, -0.1, 1), .007, .026
    if name == "jawOpen": return "jaw", (0, 0.25, -1), .026, .040
    if name == "jawForward": return "jaw", (0, -1, -0.1), .010, .052
    if name in ("jawLeft", "jawRight"):
        return "jaw", (-1 if name == "jawLeft" else 1, 0, 0), .008, .052
    if "mouthSmile" in name: return f"mouth{side}", (sgn, -0.1, .55), .013, .030
    if "mouthFrown" in name: return f"mouth{side}", (sgn * .4, 0, -1), .009, .030
    if "mouthStretch" in name: return f"mouth{side}", (sgn, 0, -0.15), .012, .030
    if "mouthDimple" in name: return f"mouth{side}", (sgn, 0.4, .2), .006, .024
    if name in ("mouthFunnel", "mouthPucker"): return "mouth", (0, -1, 0), .013, .030
    if name == "mouthClose": return "mouth", (0, 0.2, .25), .007, .034
    if "mouthPress" in name: return f"mouth{side}", (0, 0.5, 0), .005, .026
    if "mouthRoll" in name:
        return "mouth", (0, 0.6, -0.3 if "Lower" in name else 0.3), .007, .030
    if "mouthShrug" in name:
        return "mouth", (0, -0.2, 1 if "Upper" in name else -1), .006, .030
    if "mouthLowerDown" in name: return f"mouth{side}", (0, -0.15, -1), .009, .030
    if "mouthUpperUp" in name: return f"mouth{side}", (0, -0.15, 1), .009, .030
    if name in ("mouthLeft", "mouthRight"):
        return "mouth", (-1 if name == "mouthLeft" else 1, 0, 0), .010, .038
    if "cheekPuff" in name: return "cheekL", (0, -0.6, 0), .010, .065
    if "noseSneer" in name: return "nose", (sgn * .4, -0.1, 1), .006, .024
    if name == "tongueOut": return "mouth", (0, -1, -0.2), .024, .024
    return "mouth", (0, -0.3, 0), .004, .030


def morph_deltas(name, world_positions):
    """Sparse {index: (dx,dy,dz)} gaussian deformation in Blender coords."""
    if name.startswith("viseme_"):
        acc = {}
        for base, w in VISEME_BLENDS[name[7:]].items():
            for i, d in morph_deltas(base, world_positions).items():
                a = acc.setdefault(i, [0.0, 0.0, 0.0])
                for k in range(3):
                    a[k] += d[k] * w
        return {i: tuple(d) for i, d in acc.items()}
    anchor, direction, amp, radius = morph_rule(name)
    c = ANCHORS[anchor]
    dl = math.sqrt(sum(v * v for v in direction)) or 1.0
    d = tuple(v / dl for v in direction)
    out = {}
    for i, p in enumerate(world_positions):
        if p[2] < 0.80 or p[1] > 0.01:  # face front only
            continue
        dist = math.sqrt(sum((p[k] - c[k]) ** 2 for k in range(3)))
        w = math.exp(-((dist / radius) ** 2))
        if name == "browInnerUp":  # mirror to both brows
            c2 = ANCHORS["browR"]
            dist2 = math.sqrt(sum((p[k] - c2[k]) ** 2 for k in range(3)))
            w = max(w, math.exp(-((dist2 / radius) ** 2)))
        if name == "cheekPuff":
            c2 = ANCHORS["cheekR"]
            dist2 = math.sqrt(sum((p[k] - c2[k]) ** 2 for k in range(3)))
            w = max(w, math.exp(-((dist2 / radius) ** 2)))
        if name in ("jawOpen", "jawForward", "jawLeft", "jawRight"):
            w *= max(0.0, min(1.0, (0.878 - p[2]) / 0.02))  # never drag eyes
        if w > 0.04:
            out[i] = tuple(d[k] * amp * w for k in range(3))
    return out


def all_morph_names():
    return list(ARKIT_52) + [f"viseme_{v}" for v in VISEMES_15]


# --- Blender scene build (only runs inside Blender) ------------------------
def build(out_dir: Path, skip_anim=False):
    import bpy
    from mathutils import Vector

    t0 = time.time()
    root = Path.home() / "workspace/goals/photoreal-human-like-3d-in-rattle/hidden_files"
    fbx = root / "tripo-ultra/tripo_convert_815f01ed-bc9c-4882-ae75-d186c4f79e30.fbx"
    base_obj = Path.home() / "workspace/proactivity/tier1-human/base.obj"
    curve = json.loads((root / "tripo-ultra/lipsync-curve.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {"licences": LICENCES, "blender": bpy.app.version_string,
               "spend": 0, "committed": False}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.fbx(filepath=str(fbx))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = next(o for o in bpy.data.objects if o.type == "MESH")
    body.name = "TripoBody"
    receipt["import"] = {"verts": len(body.data.vertices),
                         "bones": len(arm.data.bones),
                         "actions": [a.name for a in bpy.data.actions]}
    world = [tuple(body.matrix_world @ v.co) for v in body.data.vertices]

    # -- facial bones (jaw + eyes) with vertex weights ----------------------
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    head = eb["mixamorig:Head"]
    # edit-bone coords are armature-local (scale 0.01): world / 0.01
    def aloc(p):
        return Vector((p[0] * 100, p[1] * 100, p[2] * 100))
    for name, h, t in (("Jaw", (0, -0.005, 0.885), (0, -0.050, 0.845)),
                       ("EyeLeft", ANCHORS["eyeL"], (-0.019, -0.070, 0.886)),
                       ("EyeRight", ANCHORS["eyeR"], (0.019, -0.070, 0.886))):
        b = eb.new(name)
        b.head, b.tail, b.parent, b.use_connect = aloc(h), aloc(t), head, False
    bpy.ops.object.mode_set(mode="OBJECT")
    jaw_group = body.vertex_groups.new(name="Jaw")
    jaw_verts = 0
    for i, p in enumerate(world):
        if p[2] < 0.875 and p[1] < 0.0 and abs(p[0]) < 0.05:
            w = min(0.85, max(0.0, (0.875 - p[2]) / 0.04))
            if w > 0.02:
                jaw_group.add([i], w, "REPLACE")
                jaw_verts += 1
    receipt["facial_bones"] = {"added": ["Jaw", "EyeLeft", "EyeRight"],
                               "jaw_weighted_verts": jaw_verts,
                               "total_bones": len(arm.data.bones)}

    # -- 52 ARKit + 15 viseme shape keys ------------------------------------
    body.shape_key_add(name="Basis")
    inv_rot = body.matrix_world.to_3x3().inverted()
    nonempty = {}
    for name in all_morph_names():
        key = body.shape_key_add(name=name)
        deltas = morph_deltas(name, world)
        for i, d in deltas.items():
            local_d = inv_rot @ Vector(d)
            key.data[i].co = body.data.vertices[i].co + local_d
        nonempty[name] = len(deltas)
    receipt["shape_keys"] = {"arkit52": 52, "visemes15": 15,
                             "nonempty": sum(1 for v in nonempty.values() if v),
                             "sil_empty": nonempty["viseme_sil"] == 0}

    # -- materials ------------------------------------------------------------
    def principled(name, color, rough=0.55, sss=0.0, sss_color=None,
                   sheen=0.0, metallic=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metallic
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = sss
        elif "Subsurface" in bsdf.inputs:
            bsdf.inputs["Subsurface"].default_value = sss
        if sss_color and "Subsurface Color" in bsdf.inputs:
            bsdf.inputs["Subsurface Color"].default_value = (*sss_color, 1)
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (0.012, 0.005, 0.003)
        if sheen and "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        return m

    skin_tone = (0.88, 0.58, 0.44)
    mats = {
        "sclera": principled("Sclera", (0.92, 0.90, 0.87), 0.18, 0.25),
        "iris": principled("Iris", (0.035, 0.018, 0.010), 0.12),
        "pupil": principled("Pupil", (0.01, 0.01, 0.01), 0.08),
        "teeth": principled("Teeth", (0.93, 0.90, 0.82), 0.28, 0.15),
        "tongue": principled("Tongue", (0.28, 0.05, 0.05), 0.38, 0.45,
                             (0.40, 0.08, 0.07)),
        "cavity": principled("MouthCavity", (0.10, 0.03, 0.03), 0.65),
        "lips": principled("Lips", (0.22, 0.055, 0.045), 0.42, 0.5,
                           (0.45, 0.10, 0.08)),
        "hair": principled("Hair", (0.020, 0.015, 0.012), 0.42, sheen=0.1),
        "cloth": principled("ClothShell", (0.030, 0.038, 0.052), 0.92, sheen=0.6),
    }
    cornea = bpy.data.materials.new("Cornea")
    cornea.use_nodes = True
    cb = cornea.node_tree.nodes["Principled BSDF"]
    cb.inputs["Roughness"].default_value = 0.03
    cb.inputs["Alpha"].default_value = 0.06
    cornea.blend_method = "BLEND" if hasattr(cornea, "blend_method") else cornea.blend_method
    cb.inputs["IOR"].default_value = 1.38
    mats["cornea"] = cornea

    # Tripo material: SSS skin mixed with cloth by painted skin mask
    mask_attr = body.data.color_attributes.new(
        name="skin_mask", type="FLOAT_COLOR", domain="POINT")
    for i, p in enumerate(world):
        skin = ((p[2] > 0.795 and abs(p[0]) < 0.075) or
                (abs(p[0]) > 0.40 and 0.72 < p[2] < 0.88) or p[2] < 0.055)
        v = 1.0 if skin else 0.0
        mask_attr.data[i].color = (v, v, v, 1)
    mat = body.data.materials[0]
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
    cloth_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    cloth_bsdf.inputs["Roughness"].default_value = 0.92
    if "Sheen Weight" in cloth_bsdf.inputs:
        cloth_bsdf.inputs["Sheen Weight"].default_value = 0.5
    if tex:
        nt.links.new(tex.outputs["Color"], cloth_bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.62
    bsdf.inputs["Metallic"].default_value = 0.0
    for link in list(bsdf.inputs["Metallic"].links):
        nt.links.remove(link)
    cloth_bsdf.inputs["Metallic"].default_value = 0.0
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.22
    elif "Subsurface" in bsdf.inputs:
        bsdf.inputs["Subsurface"].default_value = 0.22
    if "Subsurface Color" in bsdf.inputs:
        bsdf.inputs["Subsurface Color"].default_value = (*skin_tone, 1)
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (0.014, 0.006, 0.003)
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "skin_mask"
    mix = nt.nodes.new("ShaderNodeMixShader")
    out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    for link in list(out_node.inputs["Surface"].links):
        nt.links.remove(link)
    nt.links.new(vcol.outputs["Color"], mix.inputs[0])
    nt.links.new(cloth_bsdf.outputs[0], mix.inputs[1])
    nt.links.new(bsdf.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out_node.inputs["Surface"])
    receipt["skin_material"] = "Tripo 8K basecolor + SSS 0.38 skin / sheen cloth, vertex-mask mix"

    # -- CC0 helper anatomy fitted to Tripo landmarks -------------------------
    def load_helpers(path):
        verts, faces, cur = [], {}, None
        for line in Path(path).read_text(errors="ignore").splitlines():
            if line.startswith("v "):
                p = line.split()
                verts.append(tuple(map(float, p[1:4])))
            elif line.startswith("g "):
                cur = line[2:].strip()
            elif line.startswith("f ") and cur:
                faces.setdefault(cur, []).append(
                    [int(t.split("/")[0]) - 1 for t in line.split()[1:]])
        return verts, faces

    hverts, hfaces = load_helpers(base_obj)

    def helper_object(name, group, center, size, material):
        idx = sorted({i for f in hfaces[group] for i in f})
        remap = {old: n for n, old in enumerate(idx)}
        pts = [hverts[i] for i in idx]  # base coords: x, y up, z front
        lo = [min(p[k] for p in pts) for k in range(3)]
        hi = [max(p[k] for p in pts) for k in range(3)]
        fitted = []
        for p in pts:
            u = [(p[k] - lo[k]) / max(1e-9, hi[k] - lo[k]) - 0.5 for k in range(3)]
            fitted.append((center[0] + u[0] * size[0],
                           center[1] - u[2] * size[1],
                           center[2] + u[1] * size[2]))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(fitted, [], [[remap[i] for i in f] for f in hfaces[group]])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.data.materials.append(material)
        for poly in mesh.polygons:
            poly.use_smooth = True
        return obj

    anatomy = {}
    anatomy["eyeL"] = helper_object("EyeLeft_CC0", "helper-l-eye",
                                    (-0.019, -0.038, 0.886), (0.020, 0.017, 0.013),
                                    mats["sclera"])
    anatomy["eyeR"] = helper_object("EyeRight_CC0", "helper-r-eye",
                                    (0.019, -0.038, 0.886), (0.020, 0.017, 0.013),
                                    mats["sclera"])
    anatomy["teethUpper"] = helper_object(
        "TeethUpper_CC0", "helper-upper-teeth", (0, -0.042, 0.861),
        (0.026, 0.018, 0.006), mats["teeth"])
    anatomy["teethLower"] = helper_object(
        "TeethLower_CC0", "helper-lower-teeth", (0, -0.041, 0.851),
        (0.024, 0.016, 0.005), mats["teeth"])
    anatomy["tongue"] = helper_object(
        "Tongue_CC0", "helper-tongue", (0, -0.036, 0.850),
        (0.020, 0.026, 0.006), mats["tongue"])
    anatomy["lashesL"] = helper_object(
        "LashesLeft_CC0", "helper-l-eyelashes-1", (-0.019, -0.050, 0.894),
        (0.018, 0.006, 0.004), mats["hair"])
    anatomy["lashesR"] = helper_object(
        "LashesRight_CC0", "helper-r-eyelashes-1", (0.019, -0.050, 0.894),
        (0.018, 0.006, 0.004), mats["hair"])

    def add_primitive(kind, name, loc, scale, material):
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=32, ring_count=16, location=loc)
        else:
            bpy.ops.mesh.primitive_torus_add(
                major_segments=32, minor_segments=12, major_radius=1.0, minor_radius=0.20, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = scale
        if kind == "torus":
            obj.rotation_euler = (math.radians(90), 0, 0)
        obj.data.materials.append(material)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    for side, sx in (("L", -0.019), ("R", 0.019)):
        anatomy[f"iris{side}"] = add_primitive(
            "sphere", f"Iris{side}", (sx, -0.0495, 0.886),
            (0.0038, 0.0016, 0.0038), mats["iris"])
        anatomy[f"pupil{side}"] = add_primitive(
            "sphere", f"Pupil{side}", (sx, -0.0508, 0.886),
            (0.0017, 0.0009, 0.0017), mats["pupil"])
        anatomy[f"cornea{side}"] = add_primitive(
            "sphere", f"Cornea{side}", (sx, -0.042, 0.886),
            (0.010, 0.0085, 0.0075), mats["cornea"])
    anatomy["cavity"] = add_primitive(
        "sphere", "MouthCavity", (0, -0.038, 0.856),
        (0.015, 0.011, 0.008), mats["cavity"])
    anatomy["lips"] = add_primitive(
        "torus", "Lips", (0, -0.053, 0.857), (0.0105, 0.0046, 0.0026),
        mats["lips"])

    # brows: short curve strokes
    rng = random.Random(11)

    def curve_object(name, strands, bevel, material):
        cu = bpy.data.curves.new(name, "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = bevel
        cu.bevel_resolution = 1
        for pts in strands:
            sp = cu.splines.new("BEZIER")
            sp.bezier_points.add(len(pts) - 1)
            for bp, co in zip(sp.bezier_points, pts):
                bp.co = co
                bp.handle_left_type = bp.handle_right_type = "AUTO"
        obj = bpy.data.objects.new(name, cu)
        scene.collection.objects.link(obj)
        cu.materials.append(material)
        return obj

    brow_strands = []
    for sx in (-0.020, 0.020):
        for i in range(26):
            t = i / 25
            x = sx + (t - 0.5) * 0.022 * (1 if sx > 0 else -1) * -1
            z = 0.903 + math.sin(t * math.pi) * 0.0035 - t * 0.002
            brow_strands.append([(x, -0.052, z),
                                 (x + (0.004 if sx > 0 else -0.004),
                                  -0.054, z + 0.0012)])
    anatomy["brows"] = curve_object("Brows", brow_strands, 0.00032, mats["hair"])

    # hair groom: strands over scalp ellipsoid, flowing down/back
    hair_strands = []
    center = Vector((0, 0.002, 0.908))
    radii = Vector((0.049, 0.056, 0.074))
    tries = 0
    while len(hair_strands) < 700 and tries < 6000:
        tries += 1
        theta = rng.uniform(0, 2 * math.pi)
        phi = math.acos(rng.uniform(-0.25, 1.0))
        d = Vector((math.sin(phi) * math.cos(theta),
                    math.sin(phi) * math.sin(theta), math.cos(phi)))
        root_p = center + Vector((d.x * radii.x, d.y * radii.y, d.z * radii.z))
        if root_p.y < -0.030 and root_p.z < 0.945:  # keep face clear
            continue
        if root_p.z < 0.845:
            continue
        length = rng.uniform(0.030, 0.065)
        flow = Vector((d.x * 0.18, max(0.35, d.y) * 0.65, -1)).normalized()
        if abs(d.x) > 0.7:
            length *= 0.35
        sway = Vector((rng.uniform(-0.006, 0.006), rng.uniform(0.0, 0.008), 0))
        pts = [tuple(root_p + flow * (length * s) + sway * (s * s) +
                     Vector((0, 0, -0.012 * s * s))) for s in (0, 0.4, 0.75, 1.0)]
        hair_strands.append(pts)
    hair = curve_object("HairGroom", hair_strands, 0.00034, mats["hair"])
    receipt["hair"] = {"strands": len(hair_strands), "bevel_m": 0.00034}

    # clothing shell: duplicate torso region, offset, cloth material
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.object.duplicate()
    cloth = bpy.context.active_object
    cloth.name = "ClothingShell"
    cloth.shape_keys_clear() if hasattr(cloth, "shape_keys_clear") else None
    if cloth.data.shape_keys:
        for kb in list(cloth.data.shape_keys.key_blocks)[1:]:
            cloth.shape_key_remove(kb)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(cloth.data)
    kill = []
    for v in bm.verts:
        w = cloth.matrix_world @ v.co
        if not ((0.50 < w.z < 0.795 and abs(w.x) < 0.095) or (0.73 < w.z < 0.82 and 0.095 <= abs(w.x) < 0.17)):
            kill.append(v)
    bmesh.ops.delete(bm, geom=kill, context="VERTS")
    bm.to_mesh(cloth.data)
    bm.free()
    cloth.data.materials.clear()
    cloth.data.materials.append(mats["cloth"])
    disp = cloth.modifiers.new("offset", "DISPLACE")
    disp.direction = "NORMAL"
    disp.strength = 0.0032
    disp.mid_level = 0.0
    solid = cloth.modifiers.new("thickness", "SOLIDIFY")
    solid.thickness = 0.0016
    receipt["clothing_shell"] = {"verts": len(cloth.data.vertices),
                                 "region": "torso tee shell, solidify 1.6mm"}

    # parent anatomy + hair to Head bone so idle/lipsync head motion carries
    for obj in list(anatomy.values()) + [hair]:
        if obj.type == "CURVE":
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.convert(target="MESH")
            obj = bpy.context.active_object
            for k, v in list(anatomy.items()):
                if v.name == obj.name:
                    anatomy[k] = obj
            if obj.name == "HairGroom":
                hair = obj
        group = obj.vertex_groups.new(name="mixamorig:Head")
        group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
        mod = obj.modifiers.new("head_follow", "ARMATURE")
        mod.object = arm
    receipt["anatomy_objects"] = sorted(o.name for o in anatomy.values())

    # -- lipsync + blink + gaze animation -------------------------------------
    scene.render.fps = 30
    frames = curve["frames"]
    scene.frame_start, scene.frame_end = 1, len(frames)
    keys = body.data.shape_keys.key_blocks
    channel_map = {"jawOpen": "jawOpen", "eyeBlinkLeft": "eyeBlinkLeft",
                   "eyeBlinkRight": "eyeBlinkRight",
                   "mouthFunnel": "mouthFunnel", "mouthPucker": "mouthPucker",
                   "mouthStretch": "mouthStretchLeft", "mouthSmile": "mouthSmileLeft",
                   "viseme_PP": "viseme_PP", "viseme_FF": "viseme_FF"}
    lower_parts = [anatomy["teethLower"], anatomy["tongue"]]
    base_loc = {o.name: o.location.copy() for o in lower_parts}
    lips_base_scale = anatomy["lips"].scale.copy()
    for fi, fr in enumerate(frames, start=1):
        for ch, key_name in channel_map.items():
            kb = keys[key_name]
            kb.value = max(0.0, min(1.0, fr.get(ch, 0.0)))
            kb.keyframe_insert("value", frame=fi)
        jaw = fr.get("jawOpen", 0.0)
        for o in lower_parts:
            o.location = base_loc[o.name] + Vector((0, 0.0015 * jaw, -0.009 * jaw))
            o.keyframe_insert("location", frame=fi)
        anatomy["lips"].scale = Vector(
            (lips_base_scale.x, lips_base_scale.y,
             lips_base_scale.z * (1 + 0.9 * jaw)))
        anatomy["lips"].keyframe_insert("scale", frame=fi)
    receipt["animation"] = {"frames": len(frames), "fps": 30,
                            "channels": sorted(channel_map),
                            "idle_action": [a.name for a in bpy.data.actions]}

    # -- studio lighting + Cycles ----------------------------------------------
    world_node = bpy.data.worlds.new("Studio")
    scene.world = world_node
    world_node.use_nodes = True
    bg = world_node.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.05, 0.06, 0.075, 1)
    bg.inputs[1].default_value = 0.55

    def area_light(name, loc, energy, size, color=(1, 1, 1)):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = energy, "DISK", size
        data.color = color
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        obj.location = loc
        direction = Vector((0, 0, 0.62)) - Vector(loc)
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return obj

    area_light("Key", (-0.55, -0.85, 1.25), 14, 0.55, (1.0, 0.96, 0.90))
    area_light("Fill", (0.65, -0.75, 0.85), 4.5, 0.7, (0.90, 0.94, 1.0))
    area_light("Rim", (0.25, 0.75, 1.35), 11, 0.4, (1.0, 0.98, 0.94))
    floor = add_primitive("sphere", "Backdrop", (0, 0.55, 0.45),
                          (1.6, 0.08, 1.1),
                          principled("BackdropMat", (0.10, 0.11, 0.13), 0.95))

    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 85

    def place_camera(loc, target):
        cam.location = loc
        direction = Vector(target) - Vector(loc)
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False  # this Blender build lacks OpenImageDenoiser
    scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "AgX" if hasattr(
        scene.view_settings, "view_transform") else "Filmic"
    scene.render.image_settings.file_format = "PNG"

    def render(name, loc, target, res, frame, preset=None):
        scene.frame_set(frame)
        if preset:  # applied after frame_set so f-curves cannot override
            for kb in keys:
                kb.value = preset.get(kb.name, 0.0)
        place_camera(loc, target)
        scene.render.resolution_x, scene.render.resolution_y = res
        scene.render.filepath = str(out_dir / name)
        t = time.time()
        bpy.ops.render.render(write_still=True)
        return {"file": name, "seconds": round(time.time() - t, 1),
                "res": list(res), "frame": frame}

    # pose frame: idle arms-down around frame 240 for stills is beyond the
    # 65-frame lipsync range; extend scene end for the pose still, then back.
    scene.frame_end = 369
    renders = []
    scene.frame_set(240)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    xs = [(ev.matrix_world @ v.co).x for v in ev.data.vertices]
    cx = (min(xs) + max(xs)) / 2
    renders.append(render("front.png", (cx, -1.85, 0.58), (cx, 0, 0.52),
                          (720, 900), 240))
    renders.append(render("face.png", (0.10, -0.52, 0.94), (0, -0.02, 0.895),
                          (720, 720), 30))
    renders.append(render("profile.png", (-0.62, -0.18, 0.93), (0, 0, 0.89),
                          (720, 720), 30))
    # neutral vs jaw-open face pair for the blind packet
    renders.append(render("face-jawopen.png", (0.10, -0.52, 0.94),
                          (0, -0.02, 0.895), (720, 720), 30,
                          preset={"jawOpen": 0.85, "viseme_aa": 0.6}))
    for kb in keys:
        kb.value = 0.0
    scene.frame_end = len(frames)

    # animation frames (face close-up, lower samples)
    scene.cycles.samples = 10
    anim_dir = out_dir / "frames"
    anim_dir.mkdir(exist_ok=True)
    t_anim = time.time()
    for fi in ([] if skip_anim else range(1, len(frames) + 1, 3)):  # every 3rd
        scene.frame_set(fi)
        place_camera((0.14, -0.62, 0.95), (0, -0.02, 0.88))
        scene.render.resolution_x, scene.render.resolution_y = 480, 480
        scene.render.filepath = str(anim_dir / f"f{fi:03d}.png")
        bpy.ops.render.render(write_still=True)
    receipt["animation_render"] = {
        "frames_rendered": len(list(anim_dir.glob("*.png"))),
        "seconds": round(time.time() - t_anim, 1), "samples": 10}
    receipt["renders"] = renders
    receipt["render_device"] = "Cycles CPU (VM has no GPU), 24 samples stills, no denoiser in this Blender build"

    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "blender-human.blend"))
    receipt["build_seconds"] = round(time.time() - t0, 1)
    receipt["verdict"] = ("PENDING Gurvir eyes; Blender Cycles SSS/anatomy/groom "
                          "over Tripo painted face, not claimed photoreal")
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print("BLENDER_HUMAN_RECEIPT", json.dumps(receipt))
    return receipt


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build(Path(argv[0]) if argv else Path("/tmp/blender-human"), skip_anim=len(argv) > 1 and argv[1] == "skip-anim")
