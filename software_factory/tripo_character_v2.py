"""Tripo identity -> fixed-topology character, v2 all-in cycles (clean-room).

Cycles built here:
1. Identity/texture bake: Tripo vertex colours (sampled through its own UVs)
   transferred in anatomical space onto the CC0 hm08 fixed topology, then
   rasterised into that topology's UV atlas and blended with CC0 pore detail.
   Painted eyes/mouth are masked out of the bake (they must not ghost onto
   the real eye/teeth/tongue anatomy).
2. Separate hair (scalp shell + strand ribbons) and clothing (torso/sleeve
   shell) meshes, coloured from the Tripo palette.
3. 61-bone humanoid rig + top-4 skinning weights, pose deformation tests.
4. GPU WebGL2 editor: SSS skin, procedural iris eyes, teeth/tongue/lashes,
   anisotropic-ish hair, cloth weave, 52 ARKit + 15 viseme morphs driven by
   the lipsync/microexpression animation, bone skinning in shader, bench mode.
5. Animation frames, side-by-side, blind A/B packet, receipts.

Licence boundary: existing Tripo asset is appearance reference only; future
Tripo generation must be on a paid plan (commercial rights) and is NOT done
here (no spend/generation). Base topology/textures CC0 MakeHuman data, AGPL
program code never copied. charbaby ideas-only, Anny smplx/anny-fit
non-commercial rejected, SMPL/FLAME/MetaHuman/Reallusion rejected.
Quality gate: REJECT until Gurvir judges; no photoreal claim.
"""
from __future__ import annotations

import base64, hashlib, json, math, random, struct, subprocess, tempfile, time, zlib
from pathlib import Path

from .materials import decode_png_rgba, encode_png_rgba
from .rigging import FACS_52_NAMES
from .lipsync import VISEMES
from .tripo_character import LICENCES, _accessor, animation, audit_glb, generate_morphs

# ---------------------------------------------------------------- GLB / OBJ

def parse_glb_full(path):
    b = Path(path).read_bytes()
    assert b[:4] == b"glTF", "not a GLB"
    ln = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + ln]); buf = b[20 + ln + 8:]
    prim = j["meshes"][0]["primitives"][0]
    pos = [tuple(p) for p in _accessor(j, buf, prim["attributes"]["POSITION"])]
    uv = [tuple(p) for p in _accessor(j, buf, prim["attributes"]["TEXCOORD_0"])]
    idx = [t[0] for t in _accessor(j, buf, prim["indices"])]
    img = None
    if j.get("images"):
        bv = j["bufferViews"][j["images"][0]["bufferView"]]
        off = bv.get("byteOffset", 0)
        img = buf[off:off + bv["byteLength"]]
    return {"json": j, "pos": pos, "uv": uv, "idx": idx, "image": img,
            "sha256": hashlib.sha256(b).hexdigest()}


def parse_obj_full(path):
    verts, uvs, faces, group = [], [], [], "body"
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("g "):
            group = line[2:].strip() or group
        elif line.startswith("v "):
            p = line.split(); verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("vt "):
            p = line.split(); uvs.append((float(p[1]), float(p[2])))
        elif line.startswith("f "):
            idx = []
            for tok in line.split()[1:]:
                a = tok.split("/")
                idx.append((int(a[0]) - 1, int(a[1]) - 1 if len(a) > 1 and a[1] else -1))
            for k in range(1, len(idx) - 1):
                faces.append((group, idx[0], idx[k], idx[k + 1]))
    return verts, uvs, faces


def decode_image_ppm(data: bytes, max_dim=1024):
    """Decode JPEG/PNG via ffmpeg (Tier-1 optional tool) to (w,h,rgb bytes)."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.img"; src.write_bytes(data)
        out = Path(td) / "out.ppm"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                        "-vf", f"scale='min({max_dim},iw)':-2", str(out)],
                       check=True, capture_output=True, timeout=120)
        raw = out.read_bytes()
    # P6 header: magic, w, h, maxval, single whitespace
    parts, i = [], 0
    while len(parts) < 4:
        while raw[i:i+1].isspace():
            i += 1
        if raw[i:i+1] == b"#":
            while raw[i:i+1] != b"\n":
                i += 1
            continue
        j = i
        while not raw[j:j+1].isspace():
            j += 1
        parts.append(raw[i:j]); i = j
    i += 1
    w, h = int(parts[1]), int(parts[2])
    return w, h, raw[i:i + w * h * 3]


def sample_rgb(w, h, rgb, u, v):
    x = min(w - 1, max(0, int(u * w))); y = min(h - 1, max(0, int(v * h)))
    o = (y * w + x) * 3
    return (rgb[o], rgb[o + 1], rgb[o + 2])

# ------------------------------------------------------- identity bake

def _is_skin(c):
    return c[0] > 120 and c[0] > c[1] > c[2] and c[0] - c[2] > 28

def _is_dark(c):
    return sum(c) < 170

def tripo_palette(pos, cols):
    """Region palette from Tripo vertex colours; bust crop y>=0.18 removes
    the platform/base contamination in the lower bands."""
    def avg(sel, default):
        s = [cols[i] for i in range(len(pos)) if sel(pos[i], cols[i])]
        if not s:
            return default
        return tuple(round(sum(c[k] for c in s) / len(s)) for k in range(3))
    return {
        "skin": avg(lambda p, c: p[1] > .62 and _is_skin(c), (216, 164, 130)),
        "hair": avg(lambda p, c: p[1] > .78 and _is_dark(c), (32, 24, 20)),
        "cloth": avg(lambda p, c: .25 < p[1] < .60 and c[2] >= c[0], (28, 34, 62)),
        "cloth_accent": avg(lambda p, c: .18 < p[1] < .55 and c[0] > 140 and c[1] > 100,
                            (178, 150, 112)),
        "lip": avg(lambda p, c: .68 < p[1] < .76 and c[0] > 130 and c[0] - c[1] > 45,
                   (168, 92, 84)),
    }


def _anat_tripo(p):
    """Tripo bust -> anatomical coords: x width, y head/torso, z front(+)."""
    return (p[0] / .22, (p[1] - .18) / .82, p[2] / .30)

def _anat_base(p):
    """CC0 base (y -0.845..0.931) -> same anatomical space for head/torso."""
    return (p[0] / .22, (p[1] + .845) / 1.776, (p[2] - .02) / .30)


def bake_vertex_colours(tripo, base_pos, palette):
    """Grid-averaged Tripo colours in anatomical space -> base vertex colours.
    Painted-feature mask: Tripo samples in the eye/mouth front band with
    non-skin colour are dropped so painted eyes/lips cannot ghost."""
    w, h, rgb = decode_image_ppm(tripo["image"], 1024)
    cols = [sample_rgb(w, h, rgb, u, v) for u, v in tripo["uv"]]
    grid, kept, masked = {}, 0, 0
    for p, c in zip(tripo["pos"], cols):
        if p[1] < .18:
            continue
        a = _anat_tripo(p)
        # painted eye/mouth band: front of head, non-skin -> mask out
        if a[1] > .80 and a[2] > .28 and abs(a[0]) < .45 and not _is_skin(c):
            masked += 1
            continue
        key = (round(a[0] * 14), round(a[1] * 22), round(a[2] * 10))
        cell = grid.setdefault(key, [0, 0, 0, 0])
        for k in range(3):
            cell[k] += c[k]
        cell[3] += 1
        kept += 1
    out = []
    for p in base_pos:
        a = _anat_base(p)
        base_key = (round(a[0] * 14), round(a[1] * 22), round(a[2] * 10))
        found = None
        for r in range(0, 5):
            acc = [0, 0, 0, 0]
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        cell = grid.get((base_key[0] + dx, base_key[1] + dy,
                                         base_key[2] + dz))
                        if cell:
                            for k in range(4):
                                acc[k] += cell[k]
            if acc[3]:
                found = tuple(round(acc[k] / acc[3]) for k in range(3))
                break
        if found is None or p[1] < -.05:  # legs: Tripo bust has no data
            found = palette["cloth"] if p[1] < .05 else palette["skin"]
        if .732 < p[1] < .768 and p[2] > .115 and abs(p[0]) < .038:
            found = tuple(round(found[k] * .35 + palette["lip"][k] * .65)
                          for k in range(3))
        if p[1] > .60:  # head/neck: decontaminate toward Tripo skin palette
            found = tuple(round(found[k] * .45 + palette["skin"][k] * .55)
                          for k in range(3))
        out.append(found)
    return out, {"tripo_samples_kept": kept, "painted_masked": masked,
                 "grid_cells": len(grid), "texture_px": [w, h]}


def rasterise_uv_texture(faces, uvs, vert_cols, size=1024, detail=None):
    """Rasterise vertex colours into the fixed UV atlas; blend CC0 detail
    (pore albedo) as luminance ratio so identity tint + pore detail coexist."""
    img = bytearray(size * size * 4)
    hit = bytearray(size * size)
    body = [f for f in faces if f[0] == "body"]
    for _, a, b, c in body:
        tri = [a, b, c]
        if any(t[1] < 0 for t in tri):
            continue
        pts = [(uvs[t[1]][0] * (size - 1), (1 - uvs[t[1]][1]) * (size - 1)) for t in tri]
        cols = [vert_cols[t[0]] for t in tri]
        minx = max(0, int(min(p[0] for p in pts))); maxx = min(size - 1, int(max(p[0] for p in pts)) + 1)
        miny = max(0, int(min(p[1] for p in pts))); maxy = min(size - 1, int(max(p[1] for p in pts)) + 1)
        (x0, y0), (x1, y1), (x2, y2) = pts
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        for y in range(miny, maxy + 1):
            for x in range(minx, maxx + 1):
                w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
                w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
                w2 = 1 - w0 - w1
                if w0 < -.02 or w1 < -.02 or w2 < -.02:
                    continue
                o = (y * size + x) * 4
                for k in range(3):
                    img[o + k] = max(0, min(255, round(
                        cols[0][k] * w0 + cols[1][k] * w1 + cols[2][k] * w2)))
                img[o + 3] = 255
                hit[y * size + x] = 1
    coverage = sum(hit) / (size * size)
    # dilate holes (UV seams) 6 passes
    for _ in range(6):
        src, src_hit = bytes(img), bytes(hit)
        for y in range(size):
            for x in range(size):
                if src_hit[y * size + x]:
                    continue
                acc, n = [0, 0, 0], 0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < size and 0 <= ny < size and src_hit[ny * size + nx]:
                        o = (ny * size + nx) * 4
                        for k in range(3):
                            acc[k] += src[o + k]
                        n += 1
                if n:
                    o = (y * size + x) * 4
                    for k in range(3):
                        img[o + k] = acc[k] // n
                    img[o + 3] = 255
                    hit[y * size + x] = 1
    if detail is not None:
        dw, dh, drgba = detail
        for y in range(size):
            for x in range(size):
                if not hit[y * size + x]:
                    continue
                dx = min(dw - 1, x * dw // size); dy = min(dh - 1, y * dh // size)
                do = (dy * dw + dx) * 4
                lum = (drgba[do] * .35 + drgba[do + 1] * .45 + drgba[do + 2] * .2) / 255
                ratio = .78 + .44 * lum  # pore detail modulation, identity kept
                o = (y * size + x) * 4
                for k in range(3):
                    img[o + k] = max(0, min(255, round(img[o + k] * ratio)))
    return bytes(img), coverage

# ------------------------------------------------------------- rig (61)

def build_skeleton():
    """61-bone humanoid: core 9 + arms 8 + fingers 30 + legs 8 + twists 6.
    Joint positions inferred from hm08 anatomy (y up, z front)."""
    B = []
    def add(name, parent, pos):
        B.append({"name": name, "parent": parent, "pos": pos})
        return len(B) - 1
    pelvis = add("pelvis", -1, (0, .02, .02))
    spine = add("spine", pelvis, (0, .16, .02))
    spine1 = add("spine1", spine, (0, .30, .02))
    chest = add("chest", spine1, (0, .46, .02))
    neck = add("neck", chest, (0, .64, .03))
    head = add("head", neck, (0, .74, .04))
    jaw = add("jaw", head, (0, .745, .07))
    add("eyeL", head, (.030, .822, .13))
    add("eyeR", head, (-.030, .822, .13))
    for side, s in (("L", 1), ("R", -1)):
        clav = add(f"clavicle{side}", chest, (s * .07, .58, .03))
        upper = add(f"upperArm{side}", clav, (s * .20, .56, .03))
        add(f"upperArmTwist{side}", upper, (s * .30, .44, .06))
        fore = add(f"forearm{side}", upper, (s * .40, .32, .10))
        add(f"forearmTwist{side}", fore, (s * .47, .23, .16))
        hand = add(f"hand{side}", fore, (s * .53, .15, .24))
        for fi, fname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            prev, base = hand, (s * (.545 + .004 * fi), .12 - .006 * fi, .30 + .012 * (2 - abs(fi - 2)))
            for seg in range(3):
                p = (base[0] + s * .004 * seg, base[1] - .028 * (seg + 1),
                     base[2] + .018 * (seg + 1))
                prev = add(f"{fname}{seg+1}{side}", prev, p)
    for side, s in (("L", 1), ("R", -1)):
        thigh = add(f"thigh{side}", pelvis, (s * .10, -.02, .02))
        add(f"thighTwist{side}", thigh, (s * .11, -.22, .02))
        shin = add(f"shin{side}", thigh, (s * .12, -.42, .02))
        foot = add(f"foot{side}", shin, (s * .12, -.80, .03))
        add(f"toe{side}", foot, (s * .12, -.835, .16))
    assert len(B) == 61, len(B)
    return B


def _seg_dist(p, a, b):
    ab = [b[k] - a[k] for k in range(3)]
    t = sum((p[k] - a[k]) * ab[k] for k in range(3)) / max(1e-9, sum(v * v for v in ab))
    t = max(0.0, min(1.0, t))
    q = [a[k] + ab[k] * t for k in range(3)]
    return math.sqrt(sum((p[k] - q[k]) ** 2 for k in range(3)))


def skin_weights(pos_list, bones, group_of=None):
    """Top-4 weights by inverse distance to bone segments, region-gated so
    arms do not pull torso and legs do not pull arms."""
    by_name = {b["name"]: i for i, b in enumerate(bones)}
    segs = []
    for i, b in enumerate(bones):
        child = [c for c in bones if c["parent"] == i]
        end = child[0]["pos"] if child else tuple(b["pos"][k] + (0, .05, 0)[k] for k in range(3))
        segs.append((b["pos"], end))
    out = []
    for vi, p in enumerate(pos_list):
        g = group_of(vi) if group_of else "body"
        if "upper-teeth" in g:
            cand = [by_name["head"]]
        elif "lower-teeth" in g or "tongue" in g:
            cand = [by_name["jaw"]]
        elif "l-eye" in g:
            cand = [by_name["eyeL"]]
        elif "r-eye" in g:
            cand = [by_name["eyeR"]]
        elif "eyelash" in g:
            cand = [by_name["head"]]
        else:
            cand = []
            for i, b in enumerate(bones):
                n = b["name"]
                if p[1] > .66 and any(s in n for s in ("Arm", "forearm", "hand", "thumb",
                        "index", "middle", "ring", "pinky", "thigh", "shin", "foot", "toe")):
                    continue
                if abs(p[0]) > .24 and p[1] < .66 and not any(
                        s in n for s in ("Arm", "forearm", "hand", "clavicle", "thumb",
                                         "index", "middle", "ring", "pinky")):
                    continue
                if p[1] < -.02 and any(s in n for s in ("Arm", "forearm", "hand", "head",
                        "jaw", "eye", "chest", "neck", "thumb", "index", "middle",
                        "ring", "pinky")):
                    continue
                # side gate for paired bones
                if n.endswith("L") and p[0] < -.03:
                    continue
                if n.endswith("R") and p[0] > .03:
                    continue
                cand.append(i)
        scored = sorted(((1.0 / (_seg_dist(p, *segs[i]) + .012) ** 2, i) for i in cand),
                        reverse=True)[:4]
        tot = sum(s for s, _ in scored) or 1
        out.append([(i, round(s / tot, 4)) for s, i in scored])
    return out


def pose_displacement(pos_list, weights, bones, bone_name, axis, degrees):
    """CPU linear-blend pose test: rotate one bone about its joint."""
    bi = next(i for i, b in enumerate(bones) if b["name"] == bone_name)
    # descendants move rigidly with the bone
    desc = {bi}
    changed = True
    while changed:
        changed = False
        for i, b in enumerate(bones):
            if b["parent"] in desc and i not in desc:
                desc.add(i); changed = True
    pivot = bones[bi]["pos"]; th = math.radians(degrees)
    c, s = math.cos(th), math.sin(th)
    maxd, moved = 0.0, 0
    for p, w in zip(pos_list, weights):
        frac = sum(wt for i, wt in w if i in desc)
        if frac <= 0:
            continue
        q = [p[k] - pivot[k] for k in range(3)]
        if axis == "y":
            r = (q[0] * c + q[2] * s, q[1], -q[0] * s + q[2] * c)
        elif axis == "x":
            r = (q[0], q[1] * c - q[2] * s, q[1] * s + q[2] * c)
        else:
            r = (q[0] * c - q[1] * s, q[0] * s + q[1] * c, q[2])
        d = frac * math.sqrt(sum((r[k] - q[k]) ** 2 for k in range(3)))
        maxd = max(maxd, d)
        if d > .001:
            moved += 1
    return {"bone": bone_name, "axis": axis, "degrees": degrees,
            "max_displacement_m": round(maxd, 4), "verts_moved": moved}

# ------------------------------------------------- hair / clothing meshes

def _normals(pos, faces):
    n = [[0.0, 0.0, 0.0] for _ in pos]
    for a, b, c in faces:
        u = [pos[b][k] - pos[a][k] for k in range(3)]
        v = [pos[c][k] - pos[a][k] for k in range(3)]
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
              u[0] * v[1] - u[1] * v[0])
        for i in (a, b, c):
            for k in range(3):
                n[i][k] += cr[k]
    out = []
    for v in n:
        l = math.sqrt(sum(x * x for x in v)) or 1
        out.append(tuple(x / l for x in v))
    return out


def build_hair(base_pos, faces, palette, strands=4200, seed=11):
    """Scalp shell (offset body triangles) + strand ribbons following a
    side-part groom field, collision-pushed off the head ellipsoid."""
    body_faces = [(a[0], b[0], c[0]) for g, a, b, c in faces if g == "body"]
    normals = _normals(base_pos, body_faces)
    def is_scalp(p):
        if p[1] > .862:
            return True
        if p[1] > .80 and p[2] < .045:      # back/sides
            return True
        if p[1] > .835 and abs(p[0]) > .055:  # temples
            return True
        return False
    shell_faces = []
    for f in body_faces:
        if not all(is_scalp(base_pos[i]) for i in f):
            continue
        cy = sum(base_pos[i][1] for i in f) / 3
        cz = sum(base_pos[i][2] for i in f) / 3
        # feathered hairline: deterministic dropout near front boundary
        if cz > .07 and cy < .880 and (hash(f) % 100) < int((.880 - cy) * 900):
            continue
        shell_faces.append(f)
    used = sorted({i for f in shell_faces for i in f})
    remap = {v: i for i, v in enumerate(used)}
    pos = [tuple(base_pos[i][k] + normals[i][k] * .006 for k in range(3)) for i in used]
    tris = [tuple(remap[i] for i in f) for f in shell_faces]
    cols = [palette["hair"]] * len(pos)
    # strand ribbons from scalp roots
    rng = random.Random(seed)
    roots = [i for i in used if base_pos[i][1] > .845 and not (base_pos[i][2] > .105 and base_pos[i][1] < .895)]
    centre = (0.0, .815, .045); radii = (.098, .125, .105)
    for s in range(strands):
        ri = roots[rng.randrange(len(roots))]
        p = [pos[remap[ri]][k] + normals[ri][k] * .010 for k in range(3)]
        # groom: crown back, fringe sweep to subject-left, sides down
        front = max(0.0, (p[2] - .06) / .08)
        direction = [(-.85 * front + .30 * (1 if p[0] > 0 else -1) * (1 - front)),
                     -.10 - .45 * (1 - front), (-.85 * (1 - front) - .25 * front)]
        length = (.030 + rng.random() * .035) if front > .35 else (.055 + rng.random() * .060)
        steps = 4
        prev = None
        for st in range(steps + 1):
            t = st / steps
            q = [p[k] + direction[k] * length * t for k in range(3)]
            q[1] -= .028 * t * t  # gravity droop
            # ellipsoid collision: push out of head volume
            e = sum(((q[k] - centre[k]) / radii[k]) ** 2 for k in range(3))
            if e < 1.0 and st > 0:
                f = 1.02 / math.sqrt(max(e, 1e-6))
                q = [centre[k] + (q[k] - centre[k]) * f for k in range(3)]
            side = (.0023 * (1 - t * .6), 0, 0)
            a = len(pos); pos.append((q[0] - side[0], q[1], q[2]))
            pos.append((q[0] + side[0], q[1], q[2]))
            shade = .75 + .5 * t
            c = tuple(min(255, round(palette["hair"][k] * shade)) for k in range(3))
            cols.extend([c, c])
            if prev is not None:
                tris.append((prev, a, prev + 1)); tris.append((prev + 1, a, a + 1))
            prev = a
    # brow ribbons (separate geometry, follows head skinning)
    for side in (1, -1):
        prev = None
        for i in range(13):
            t = i / 12
            x = side * (.008 + .040 * t)
            y = .840 + .006 * math.sin(math.pi * t) - .003 * t
            z = .162 - .018 * t * t
            a = len(pos)
            pos.append((x, y - .0020, z)); pos.append((x, y + .0020, z - .002))
            cols.extend([palette["hair"], palette["hair"]])
            if prev is not None:
                tris.append((prev, a, prev + 1)); tris.append((prev + 1, a, a + 1))
            prev = a
    return {"pos": pos, "tris": tris, "cols": cols, "shell_tris": len(shell_faces),
            "strands": strands}


def build_clothing(base_pos, faces, palette):
    """Torso + sleeve shell offset along normals, crew neckline."""
    body_faces = [(a[0], b[0], c[0]) for g, a, b, c in faces if g == "body"]
    normals = _normals(base_pos, body_faces)
    def is_cloth(p):
        torso = -.03 < p[1] < .635 - .22 * max(0.0, abs(p[0]) - .06) and abs(p[0]) < .235
        sleeve = .30 < p[1] < .60 and .20 < abs(p[0]) < .42
        return torso or sleeve
    shell = [f for f in body_faces if sum(is_cloth(base_pos[i]) for i in f) >= 2]
    used = sorted({i for f in shell for i in f})
    remap = {v: i for i, v in enumerate(used)}
    pos = [tuple(base_pos[i][k] + normals[i][k] * .009 for k in range(3)) for i in used]
    tris = [tuple(remap[i] for i in f) for f in shell]
    cols = []
    for i in used:
        p = base_pos[i]
        accent = abs(p[0]) > .385  # sleeve cuff only; chest stays cloth colour
        cols.append(palette["cloth_accent"] if accent else palette["cloth"])
    return {"pos": pos, "tris": tris, "cols": cols}

# ---------------------------------------------------------------- editor

MAT = {"skin": 0, "hair": 1, "cloth": 2, "eye": 3, "teeth": 4, "tongue": 5, "lash": 6}

def _pack_editor(base_pos, base_uvs, faces, vert_cols, hair, cloth, bones,
                 weights, morphs, anim, identity_png, detail_pngs, palette):
    # unique packed verts for body+helpers (vi,ti), then hair, then cloth
    remap, pos, uv, col, mat, joints, wts, src_vert = {}, [], [], [], [], [], [], []
    tris = []
    group_mat = {"body": 0, "helper-l-eye": 3, "helper-r-eye": 3,
                 "helper-upper-teeth": 4, "helper-lower-teeth": 4,
                 "helper-tongue": 5}
    def eye_colour(p, side):
        c = (.030 if side == "l" else -.030, .822, .13)
        d = [p[k] - c[k] for k in range(3)]
        ang = d[2] / max(1e-6, math.sqrt(sum(x * x for x in d)))
        radial = math.sqrt(d[0] ** 2 + d[1] ** 2)
        if ang > .93 and radial < .006:
            return (8, 6, 6)                      # pupil
        if ang > .82 and radial < .013:
            return (74, 44, 26)                   # iris
        if ang > .78 and radial < .0155:
            return (30, 22, 18)                   # limbal ring
        return (238, 234, 228)                    # sclera
    for g, a, b, c in faces:
        tri = []
        for vi, ti in (a, b, c):
            key = (vi, ti, g)
            if key not in remap:
                remap[key] = len(pos)
                p = base_pos[vi]; pos.append(p)
                uv.append(base_uvs[ti] if 0 <= ti < len(base_uvs) else (0, 0))
                if "eye" in g:
                    col.append(eye_colour(p, "l" if "l-eye" in g else "r"))
                elif "teeth" in g:
                    col.append((242, 238, 226))
                elif "tongue" in g:
                    col.append((176, 96, 104))
                elif "eyelash" in g:
                    col.append((24, 18, 16))
                else:
                    col.append(vert_cols[vi])
                mat.append(group_mat.get(g, 6 if "eyelash" in g else 0))
                w = weights[vi]
                joints.append([i for i, _ in w] + [0] * (4 - len(w)))
                wts.append([wt for _, wt in w] + [0] * (4 - len(w)))
                src_vert.append(vi)
            tri.append(remap[key])
        tris.append(tuple(tri))
    body_count = len(pos)
    for mesh, m in ((hair, 1), (cloth, 2)):
        off = len(pos)
        mw = skin_weights(mesh["pos"], bones)
        for i, p in enumerate(mesh["pos"]):
            pos.append(p); uv.append((0, 0)); col.append(mesh["cols"][i])
            mat.append(m)
            w = mw[i]
            joints.append([j for j, _ in w] + [0] * (4 - len(w)))
            wts.append([wt for _, wt in w] + [0] * (4 - len(w)))
            src_vert.append(-1)
        tris.extend(tuple(off + i for i in t) for t in mesh["tris"])
    normals = _normals(pos, tris)
    # morphs expanded to packed verts
    packed_of_src = {}
    for pi, vi in enumerate(src_vert):
        if vi >= 0:
            packed_of_src.setdefault(vi, []).append(pi)
    morph_pack = {}
    for name, sparse in morphs.items():
        entries = []
        for vi, d in sparse.items():
            for pi in packed_of_src.get(vi, []):
                entries.append([pi, d[0], d[1], d[2]])
        morph_pack[name] = entries
    lo = [min(p[k] for p in pos) for k in range(3)]
    hi = [max(p[k] for p in pos) for k in range(3)]
    span = [max(hi[k] - lo[k], 1e-9) for k in range(3)]
    qpos = b"".join(struct.pack("<hhh", *(round((p[k] - lo[k]) / span[k] * 65534) - 32767
                                          for k in range(3))) for p in pos)
    qnor = b"".join(struct.pack("<bbb", *(round(max(-1, min(1, n[k])) * 127)
                                          for k in range(3))) for n in normals)
    quv = b"".join(struct.pack("<HH", *(max(0, min(65535, round(c * 65535))) for c in u))
                   for u in uv)
    qcol = bytes(v for c in col for v in c)
    qmat = bytes(mat)
    qjoint = bytes(v for j in joints for v in j)
    qwt = bytes(round(max(0, min(1, v)) * 255) for w in wts for v in w)
    qidx = b"".join(struct.pack("<I", i) for t in tris for i in t)
    b64 = lambda b: base64.b64encode(b).decode()
    data = {"pos": b64(qpos), "nor": b64(qnor), "uv": b64(quv), "col": b64(qcol),
            "mat": b64(qmat), "joint": b64(qjoint), "wt": b64(qwt), "idx": b64(qidx),
            "lo": lo, "span": span, "verts": len(pos), "tris": len(tris),
            "bodyVerts": body_count,
            "bones": [{"name": b["name"], "parent": b["parent"], "pos": list(b["pos"])}
                      for b in bones],
            "morphs": morph_pack, "anim": anim,
            "identity": base64.b64encode(identity_png).decode(),
            "detail": {k: base64.b64encode(v).decode() for k, v in detail_pngs.items()},
            "palette": palette}
    return data


_EDITOR_HTML = r"""<!doctype html><html><head><meta charset=utf-8>
<title>Tripo Character v2 — GPU editor</title>
<style>body{margin:0;background:#0b0d10;color:#e8e6e1;font:13px system-ui;display:flex}
#view{flex:1;height:100vh}canvas{width:100%;height:100%;display:block;touch-action:none}
#panel{width:250px;padding:14px;background:#12151a;overflow:auto;height:100vh;box-sizing:border-box}
h1{font-size:15px;margin:0 0 2px}.sub{color:#9aa3ad;font-size:11px;margin-bottom:10px}
label{display:block;margin:8px 0 2px;color:#c9ced6}input[type=range]{width:100%}
button{background:#232830;color:#fff;border:1px solid #39414d;border-radius:6px;
padding:6px 9px;margin:4px 3px 0 0;cursor:pointer}#hud{font:11px monospace;color:#8fd3a7;
white-space:pre-wrap;margin-top:10px}</style></head><body>
<div id=view><canvas id=c></canvas></div>
<div id=panel><h1>Tripo Character v2</h1>
<div class=sub>WebGL2 · 61-bone skinning · 52 ARKit + 15 visemes · SSS skin ·
separate hair/clothing/eyes/teeth/tongue · drag orbit · wheel zoom</div>
<button id=play>Play animation</button><button id=full>Full body</button>
<div id=sliders></div><div id=hud></div></div>
<script>
const D=__DATA__;
const dec=s=>{const b=atob(s),a=new Uint8Array(b.length);
 for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return a.buffer};
const NV=D.verts, qpos=new Int16Array(dec(D.pos)), qnor=new Int8Array(dec(D.nor));
const quv=new Uint16Array(dec(D.uv)), qcol=new Uint8Array(dec(D.col));
const qmat=new Uint8Array(dec(D.mat)), qjoint=new Uint8Array(dec(D.joint));
const qwt=new Uint8Array(dec(D.wt)), idx=new Uint32Array(dec(D.idx));
const base=new Float32Array(NV*3), nor=new Float32Array(NV*3), uv=new Float32Array(NV*2);
for(let i=0;i<NV;i++){for(let k=0;k<3;k++){
 base[i*3+k]=D.lo[k]+(qpos[i*3+k]+32767)/65534*D.span[k];
 nor[i*3+k]=qnor[i*3+k]/127;}
 uv[i*2]=quv[i*2]/65535; uv[i*2+1]=1-quv[i*2+1]/65535;}
const pos=new Float32Array(base);
const canvas=document.getElementById('c');
const gl=canvas.getContext('webgl2',{antialias:true,preserveDrawingBuffer:true});
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);
 if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o}
function prog(v,f){const p=gl.createProgram();
 gl.attachShader(p,sh(gl.VERTEX_SHADER,v));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,f));
 gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);return p}
const VS=`#version 300 es
layout(location=0)in vec3 p;layout(location=1)in vec3 n;layout(location=2)in vec2 t;
layout(location=3)in vec3 col;layout(location=4)in float mat;
layout(location=5)in vec4 joints;layout(location=6)in vec4 weights;
uniform mat4 mvp;uniform mat4 bones[61];
out vec3 wp,nn,cc;out vec2 tt;out float mm;
void main(){mat4 skin=weights.x*bones[int(joints.x)]+weights.y*bones[int(joints.y)]
 +weights.z*bones[int(joints.z)]+weights.w*bones[int(joints.w)];
 vec4 sp=skin*vec4(p,1.);wp=sp.xyz;nn=normalize(mat3(skin)*n);cc=col;tt=t;mm=mat;
 gl_Position=mvp*sp;}`;
const FS=`#version 300 es
precision highp float;in vec3 wp,nn,cc;in vec2 tt;in float mm;out vec4 o;
uniform sampler2D identity,normTex,specTex,roughTex;
uniform vec3 cam;uniform float sss,rough;
vec3 aces(vec3 x){return clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.,1.);}
vec3 perturb(vec3 N,vec2 t){vec3 m=texture(normTex,t*3.).rgb*2.-1.;
 vec3 q0=dFdx(wp),q1=dFdy(wp);vec2 s0=dFdx(t),s1=dFdy(t);
 vec3 T=normalize(q0*s1.y-q1*s0.y+1e-6);vec3 B=normalize(cross(N,T));
 return normalize(mat3(T,B,N)*vec3(m.xy*.20,m.z));}
void main(){vec3 N=normalize(nn),V=normalize(cam-wp);
 vec3 alb=cc;float rgh=rough,specAmt=.35,wrap=sss;
 if(mm<.5){alb=mix(cc,texture(identity,tt).rgb,.72);N=perturb(N,tt);
  rgh=clamp(rough*.55+texture(roughTex,tt).r*.65,0.,1.);
  specAmt=.12+.30*texture(specTex,tt*3.).r;}
 else if(mm<1.5){rgh=.82;specAmt=.05;wrap=.06;}          /* hair */
 else if(mm<2.5){float weave=.92+.08*sin(tt.x*700.)*sin(tt.y*700.);
  alb=cc*(.9+.1*weave);rgh=.85;specAmt=.12;wrap=.03;}   /* cloth */
 else if(mm<3.5){rgh=.05;specAmt=1.6;wrap=0.;}          /* eye wet */
 else if(mm<4.5){rgh=.28;specAmt=.7;wrap=.10;}          /* teeth */
 else if(mm<5.5){rgh=.18;specAmt=.9;wrap=.35;}          /* tongue */
 else{rgh=.6;specAmt=.2;wrap=0.;}                       /* lashes */
 vec3 L=normalize(vec3(.55,.75,.65)),L2=normalize(vec3(-.6,.25,.5));
 vec3 R=normalize(vec3(-.25,.45,-.85));
 float w1=pow(clamp((dot(N,L)+wrap)/(1.+wrap),0.,1.),1.7);
 float w2=pow(clamp((dot(N,L)+wrap*2.2)/(1.+wrap*2.2),0.,1.),3.5);
 float fill=clamp((dot(N,L2)+.6)/1.6,0.,1.)*.30;
 float rim=pow(1.-max(dot(N,V),0.),3.)*clamp(dot(N,R)*.5+.5,0.,1.)*.55;
 vec3 H=normalize(L+V);
 float spec=pow(max(dot(N,H),0.),mix(18.,180.,1.-rgh))*specAmt;
 float aniso=0.;
 if(mm>=.5&&mm<1.5){vec3 T=normalize(cross(N,vec3(0.,1.,0.))+1e-5);
  float th=dot(T,H);aniso=pow(sqrt(max(0.,1.-th*th)),42.)*.30;}
 vec3 sssCol=vec3(1.,.42,.30)*w2*(mm<.5?.20:(mm>=4.5&&mm<5.5?.4:.05));
 float ao=clamp(.72+.28*nn.y,0.,1.);
 vec3 col=alb*(.16+w1*.95+fill+rim)*ao+sssCol+vec3(spec+aniso)*vec3(1.,.97,.92);
 o=vec4(aces(col*1.28),1.);}`;
const P=prog(VS,FS);gl.useProgram(P);
function buf(data,loc,size,type,norm){const b=gl.createBuffer();
 gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW);
 gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,size,type,norm,0,0);return b}
const posBuf=buf(pos,0,3,gl.FLOAT,false);
buf(nor,1,3,gl.FLOAT,false);buf(uv,2,2,gl.FLOAT,false);
buf(new Float32Array(Array.from(qcol,v=>v/255)),3,3,gl.FLOAT,false);
buf(new Float32Array(qmat),4,1,gl.FLOAT,false);
buf(new Float32Array(qjoint),5,4,gl.FLOAT,false);
buf(new Float32Array(Array.from(qwt,v=>v/255)),6,4,gl.FLOAT,false);
const ib=gl.createBuffer();gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW);
function tex(b64,unit,name){const img=new Image();const t=gl.createTexture();
 img.onload=()=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,t);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.generateMipmap(gl.TEXTURE_2D);draw();};
 img.src='data:image/png;base64,'+b64;
 gl.uniform1i(gl.getUniformLocation(P,name),unit);}
tex(D.identity,0,'identity');tex(D.detail.norm,1,'normTex');
tex(D.detail.spec,2,'specTex');tex(D.detail.rough,3,'roughTex');
/* matrices */
const I=()=>[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
function mul(a,b){const o=new Array(16).fill(0);
 for(let c=0;c<4;c++)for(let r=0;r<4;r++)
  for(let k=0;k<4;k++)o[c*4+r]+=a[k*4+r]*b[c*4+k];return o}
function rot(ax,deg){const t=deg*Math.PI/180,c=Math.cos(t),s=Math.sin(t);
 if(ax=='x')return[1,0,0,0,0,c,s,0,0,-s,c,0,0,0,0,1];
 if(ax=='y')return[c,0,-s,0,0,1,0,0,s,0,c,0,0,0,0,1];
 return[c,s,0,0,-s,c,0,0,0,0,1,0,0,0,0,1]}
function trans(p){const m=I();m[12]=p[0];m[13]=p[1];m[14]=p[2];return m}
const boneIdx={};D.bones.forEach((b,i)=>boneIdx[b.name]=i);
function boneMatrices(ch){
 const local=D.bones.map(()=>I());
 const set=(name,m)=>{local[boneIdx[name]]=mul(local[boneIdx[name]],m)};
 set('head',mul(rot('y',ch.headYaw||0),mul(rot('x',-(ch.headPitch||0)),rot('z',ch.headRoll||0))));
 set('neck',rot('y',(ch.headYaw||0)*.35));
 set('jaw',rot('x',(ch.jawOpen||0)*22));
 set('eyeL',mul(rot('y',(ch.gazeX||0)*22),rot('x',-(ch.gazeY||0)*14)));
 set('eyeR',mul(rot('y',(ch.gazeX||0)*22),rot('x',-(ch.gazeY||0)*14)));
 set('chest',rot('x',-1.6*(ch.breath||0)));
 set('upperArmL',rot('z',4*Math.sin((ch.t||0)*1.7)+10*(ch.wave||0)));
 set('upperArmR',rot('z',-4*Math.sin((ch.t||0)*1.7+.6)));
 set('forearmL',rot('x',-8-26*(ch.wave||0)));
 set('forearmR',rot('x',-8));
 for(const f of['thumb','index','middle','ring','pinky'])
  for(let s=1;s<=3;s++){set(f+s+'L',rot('x',14*(ch.fingerCurl||.25)));
   set(f+s+'R',rot('x',14*(ch.fingerCurl||.25)));}
 const global=new Array(61),skin=new Float32Array(61*16);
 for(let i=0;i<61;i++){const b=D.bones[i];
  const bind=trans(b.pos),inv=trans([-b.pos[0],-b.pos[1],-b.pos[2]]);
  const localM=mul(bind,mul(local[i],inv));
  global[i]=b.parent<0?localM:mul(global[b.parent],localM);
  skin.set(global[i],i*16);}
 return skin;}
/* morphs on CPU, skinning on GPU */
const morphNames=Object.keys(D.morphs);
function applyMorphs(weights){
 pos.set(base);
 for(const name in weights){const w=weights[name];if(!w||!D.morphs[name])continue;
  for(const e of D.morphs[name]){pos[e[0]*3]+=e[1]*w;pos[e[0]*3+1]+=e[2]*w;
   pos[e[0]*3+2]+=e[3]*w;}}
 gl.bindBuffer(gl.ARRAY_BUFFER,posBuf);
 gl.bufferSubData(gl.ARRAY_BUFFER,0,pos);}
let yaw=.24,pitch=.03,dist=1.62,full=false,playing=false,t0=0;
const sliders={};
for(const [name,lo,hi,val] of[['jawOpen',0,1,0],['mouthSmileLeft',0,1,0],
 ['eyeBlinkLeft',0,1,0],['browInnerUp',0,1,0],['sss',0,.8,.38],['rough',0,1,.52]]){
 const l=document.createElement('label');l.textContent=name;
 const inp=document.createElement('input');inp.type='range';inp.min=lo;inp.max=hi;
 inp.step=.01;inp.value=val;inp.oninput=draw;l.appendChild(inp);
 document.getElementById('sliders').appendChild(l);sliders[name]=inp;}
function frameChannels(t){
 const fr=D.anim.frames[Math.floor(t*D.anim.fps)%D.anim.frames.length];
 const ch={...fr.channels,t};
 ch.wave=Math.max(0,Math.sin(t*1.4))*.7;
 ch.fingerCurl=.25+.2*Math.sin(t*2.1);
 ch.mouthSmileLeft=ch.mouthSmileRight=.18+.22*Math.max(0,Math.sin(t*.9));
 ch.browInnerUp=.12+.15*Math.max(0,Math.sin(t*1.3+1));
 ch.cheekSquintLeft=ch.cheekSquintRight=.2*ch.mouthSmileLeft;
 return ch;}
let bench=null,lastTs=0,emaMs=16;
function draw(ts){
 const w=canvas.clientWidth*devicePixelRatio,h=canvas.clientHeight*devicePixelRatio;
 if(canvas.width!=w||canvas.height!=h){canvas.width=w;canvas.height=h;}
 gl.viewport(0,0,w,h);gl.enable(gl.DEPTH_TEST);
 gl.clearColor(.043,.051,.063,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 const params=new URLSearchParams(location.search);
 let ch={jawOpen:+sliders.jawOpen.value,mouthSmileLeft:+sliders.mouthSmileLeft.value,
  mouthSmileRight:+sliders.mouthSmileLeft.value,eyeBlinkLeft:+sliders.eyeBlinkLeft.value,
  eyeBlinkRight:+sliders.eyeBlinkLeft.value,browInnerUp:+sliders.browInnerUp.value,t:0};
 if(playing||params.has('shot')||params.has('bench')){
  const t=params.has('t')?+params.get('t'):((ts||0)-t0)/1000;
  ch=frameChannels(Math.max(0,t));}
 const weights={};
 for(const n of morphNames)if(ch[n])weights[n]=ch[n];
 for(const v of['sil','PP','FF','TH','DD','kk','CH','SS','nn','RR','aa','E','ih','oh','ou'])
  if(ch['viseme_'+v])weights['viseme_'+v]=ch['viseme_'+v];
 applyMorphs(weights);
 const target=full?[0,.05,.03]:[0,.55,.05];
 const cam=[target[0]+Math.sin(yaw)*Math.cos(pitch)*dist,
            target[1]+Math.sin(pitch)*dist,
            target[2]+Math.cos(yaw)*Math.cos(pitch)*dist];
 const f=1/Math.tan(.58/2),asp=w/h,n=.01,fa=10;
 const proj=[f/asp,0,0,0,0,f,0,0,0,0,(fa+n)/(n-fa),-1,0,0,2*fa*n/(n-fa),0];
 const fwd=norm3(sub(target,cam)),right=norm3(cross(fwd,[0,1,0])),
       up=cross(right,fwd);
 const view=[right[0],up[0],-fwd[0],0,right[1],up[1],-fwd[1],0,
             right[2],up[2],-fwd[2],0,-dot(right,cam),-dot(up,cam),dot(fwd,cam),1];
 gl.uniformMatrix4fv(gl.getUniformLocation(P,'mvp'),false,mul(proj,view));
 gl.uniformMatrix4fv(gl.getUniformLocation(P,'bones[0]'),false,boneMatrices(ch));
 gl.uniform3fv(gl.getUniformLocation(P,'cam'),cam);
 gl.uniform1f(gl.getUniformLocation(P,'sss'),+sliders.sss.value);
 gl.uniform1f(gl.getUniformLocation(P,'rough'),+sliders.rough.value);
 gl.drawElements(gl.TRIANGLES,idx.length,gl.UNSIGNED_INT,0);
 if(ts&&lastTs)emaMs=emaMs*.9+(ts-lastTs)*.1;lastTs=ts||lastTs;
 document.getElementById('hud').textContent=
  NV+' verts · '+D.tris+' tris · 1 draw call\n'+
  morphNames.length+' morphs · 61 bones\n'+
  (1000/Math.max(emaMs,.01)).toFixed(1)+' fps (this device; '+
  'headless=SwiftShader software, not GPU claim)\nquality gate: Gurvir eyes';
 if(bench){bench.frames++;bench.ms.push(emaMs);
  if(bench.frames>=240){const s=[...bench.ms].sort((a,b)=>a-b);
   window.__bench={fps:1000/(s.reduce((a,b)=>a+b,0)/s.length),
    p95Ms:s[Math.floor(s.length*.95)],drawCalls:1,tris:D.tris,
    downloadMB:document.documentElement.outerHTML.length/1e6};
   document.title='BENCH '+JSON.stringify(window.__bench);bench=null;}}
 if(playing||bench)requestAnimationFrame(draw);}
function sub(a,b){return[a[0]-b[0],a[1]-b[1],a[2]-b[2]]}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]}
function norm3(a){const l=Math.hypot(...a)||1;return a.map(v=>v/l)}
let drag=null;
canvas.onpointerdown=e=>drag=[e.clientX,e.clientY];
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;
 pitch=Math.max(-.7,Math.min(.7,pitch+(e.clientY-drag[1])*.006));
 drag=[e.clientX,e.clientY];draw();};
canvas.onpointerup=()=>drag=null;
canvas.onwheel=e=>{dist=Math.max(.35,Math.min(3.2,dist*(1+Math.sign(e.deltaY)*.08)));draw();};
document.getElementById('play').onclick=e=>{playing=!playing;
 e.target.textContent=playing?'Pause':'Play animation';
 if(playing){t0=performance.now();requestAnimationFrame(draw);}};
document.getElementById('full').onclick=()=>{full=!full;dist=full?2.6:1.62;draw();};
const params=new URLSearchParams(location.search);
if(params.has('yaw'))yaw=+params.get('yaw');
if(params.has('full')){full=true;dist=2.6;}
if(params.has('bench')){bench={frames:0,ms:[]};playing=true;t0=performance.now();
 requestAnimationFrame(draw);}
draw();
</script></body></html>"""


def _detail_pngs(src: Path):
    from .human_editor import _texture_b64
    return {"norm": base64.b64decode(_texture_b64(src, "skin_pore_normal.png")),
            "spec": base64.b64decode(_texture_b64(src, "skin_pore_spec.png")),
            "rough": base64.b64decode(_texture_b64(src, "skin_roughness_v2.png"))}


def _write_obj(path, mesh, comment):
    lines = [f"# {comment}"]
    lines += [f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" for p in mesh["pos"]]
    lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in mesh["tris"]]
    Path(path).write_text("\n".join(lines) + "\n")


def build_v2(tripo_path, base_obj, assets_dir, out_dir):
    t_start = time.time()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    audit = audit_glb(tripo_path)
    tripo = parse_glb_full(tripo_path)
    w, h, rgb = decode_image_ppm(tripo["image"], 512)
    cols = [sample_rgb(w, h, rgb, u, v) for u, v in tripo["uv"]]
    palette = tripo_palette(tripo["pos"], cols)
    base_pos, base_uvs, faces = parse_obj_full(base_obj)
    vert_cols, bake_info = bake_vertex_colours(tripo, base_pos, palette)
    detail = None
    albedo = Path(assets_dir) / "skin_albedo_v2.png"
    if albedo.exists():
        detail = decode_png_rgba(albedo.read_bytes())
    tex_rgba, coverage = rasterise_uv_texture(faces, base_uvs, vert_cols, 1024, detail)
    identity_png = encode_png_rgba(1024, 1024, tex_rgba)
    (out / "identity_albedo.png").write_bytes(identity_png)
    hair = build_hair(base_pos, faces, palette)
    cloth = build_clothing(base_pos, faces, palette)
    _write_obj(out / "hair.obj", hair, "separate hair shell+strands, Tripo palette")
    _write_obj(out / "clothing.obj", cloth, "separate clothing shell, Tripo palette")
    bones = build_skeleton()
    group_of_vert = {}
    for g, a, b, c in faces:
        for vi, _ in (a, b, c):
            group_of_vert.setdefault(vi, g)
    weights = skin_weights(base_pos, bones, lambda vi: group_of_vert.get(vi, "body"))
    morphs, anchors = generate_morphs(base_pos)
    anim = animation(duration=4.0, fps=30)
    # viseme weights per frame for editor (from lipsync channels jaw etc.)
    for fr in anim["frames"]:
        ch = fr["channels"]
        # dominant viseme approximation from jaw/funnel channels
        ch["viseme_aa"] = round(max(0.0, ch.get("jawOpen", 0) - .25), 3)
        ch["viseme_PP"] = round(ch.get("mouthClose", 0), 3)
        ch["viseme_oh"] = round(ch.get("mouthFunnel", 0) * .7, 3)
    (out / "rig.json").write_text(json.dumps(
        {"bones": bones, "bone_count": len(bones),
         "weights_top4": [[[i, wt] for i, wt in w] for w in weights]}, indent=1))
    (out / "morphs.json").write_text(json.dumps(
        {k: {str(i): d for i, d in v.items()} for k, v in morphs.items()}))
    (out / "animation.json").write_text(json.dumps(anim))
    data = _pack_editor(base_pos, base_uvs, faces, vert_cols, hair, cloth,
                        bones, weights, morphs, anim, identity_png,
                        _detail_pngs(Path(assets_dir).parent), palette)
    html = _EDITOR_HTML.replace("__DATA__", json.dumps(data))
    (out / "editor.html").write_text(html)
    pose_tests = [pose_displacement(base_pos, weights, bones, "head", "y", 30),
                  pose_displacement(base_pos, weights, bones, "jaw", "x", 18),
                  pose_displacement(base_pos, weights, bones, "forearmL", "x", -45),
                  pose_displacement(base_pos, weights, bones, "thighL", "x", -30)]
    receipt = {
        "cycle": "tripo-character-v2-all-in",
        "audit": {k: v for k, v in audit.items() if k != "profile"},
        "palette": palette, "bake": {**bake_info, "uv_coverage": round(coverage, 4),
                                     "identity_png_bytes": len(identity_png)},
        "hair": {"verts": len(hair["pos"]), "tris": len(hair["tris"]),
                 "shell_tris": hair["shell_tris"], "strands": hair["strands"]},
        "clothing": {"verts": len(cloth["pos"]), "tris": len(cloth["tris"])},
        "rig": {"bones": len(bones), "pose_tests": pose_tests,
                "weights_sum_ok": all(abs(sum(wt for _, wt in w) - 1) < .01
                                      for w in weights)},
        "morphs": {"arkit52": len(FACS_52_NAMES), "visemes": len(VISEMES),
                   "total": len(morphs),
                   "nonempty": sum(1 for v in morphs.values() if v)},
        "animation": {"frames": len(anim["frames"]), "fps": anim["fps"],
                      "layers": anim["layers"] + ["microexpression smile/brow",
                                                   "arm sway/wave", "finger curl"]},
        "editor": {"bytes": len(html), "download_mb": round(len(html) / 1e6, 3),
                   "verts": data["verts"], "tris": data["tris"], "draw_calls": 1,
                   "external_urls": 0,
                   "bench": "?bench=1; headless SwiftShader fps is software, not GPU"},
        "licences": {**LICENCES,
                     "tripo_future": "paid plan only for commercial rights; "
                                     "no generation/spend in this build"},
        "spend": 0, "tripo_generation": "none", "committed": False,
        "build_seconds": round(time.time() - t_start, 2),
        "quality_gate": "REJECT until Gurvir judges render; architecture proof, "
                        "not photoreal/ultrarealistic claim",
    }
    (out / "receipt-v2.json").write_text(json.dumps(receipt, indent=1))
    (out / "ARCHITECTURE-V2.md").write_text(
        "# Tripo character v2 (all-in cycles, Dec 21 2026)\n"
        "Identity bake (painted eye/mouth masked) -> fixed CC0 UV atlas + pore "
        "detail; separate hair shell/strands + clothing shell/collar; 61-bone "
        "rig top-4 skinning; GPU WebGL2 editor SSS/iris/teeth/tongue/lashes, "
        "52+15 morphs, lipsync+blink+gaze+breath+head+microexpression+arm/"
        "finger animation, 1 draw call, bench mode.\n"
        "Neon AI Studio planning: routed to parent (live browser); prompt "
        "packet in NEON-CARBON-PROMPT-PACKET.md. No API key/Antigravity/paid.\n"
        "Licence: paid Tripo only future generation; none here, spend 0, "
        "nothing committed/posted. Quality REJECT until Gurvir eyes.\n")
    return receipt


if __name__ == "__main__":
    import sys
    r = build_v2(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
    print(json.dumps({k: r[k] for k in ("palette", "bake", "hair", "clothing",
                                        "rig", "morphs", "editor",
                                        "build_seconds", "quality_gate")}, indent=1))
