"""Wave 1 Subdivision Surfaces & Unified Seamless Human Base Quad Cage.

Pure Python 3.11+ standard-library implementation of:
- ``PolyMesh`` quad/n-gon control cage representation with Pixar semi-sharp
  edge/vertex creases and face-varying UVs.
- ``loft_poly_mesh`` closed outward-oriented quad/tri loft builder.
- ``catmull_clark_step`` / ``catmull_clark_subdivide`` (DeRose-Kass-Truong
  semi-sharp creases + seam-preserving UV subdivision).
- ``loop_subdivide`` watertight triangle subdivision.
- ``poly_to_mesh`` / ``poly_to_tri_mesh`` shorter-diagonal quad triangulation
  with outward orientation and watertight vertex sharing by default.
- ``compute_smooth_normals`` (angle-weighted unit normals, zero NaN).
- ``compute_mikktspace_tangents`` (UV-gradient Gram-Schmidt orthonormal
  tangents with handedness sign, zero NaN).
- ``build_seamless_human_cage`` single connected, watertight, manifold,
  bilaterally symmetric Z-up / -Y-forward humanoid quad cage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .mesh import Mesh, Tri, Vec

UV = tuple[float, float]
EdgeKey = tuple[int, int]


# ---------------------------------------------------------------------------
# Lightweight vector & topology helpers (self-contained, zero external deps)
# ---------------------------------------------------------------------------


def _ek(u: int, v: int) -> EdgeKey:
    return (u, v) if u < v else (v, u)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _vadd(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vsub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vscale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vdot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vcross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vlen(a: Vec) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vdist2(a: Vec, b: Vec) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _vnorm(a: Vec, fallback: Vec = (0.0, 0.0, 1.0)) -> Vec:
    length = _vlen(a)
    if length < 1e-12 or not math.isfinite(length):
        return fallback
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def _vlerp(a: Vec, b: Vec, t: float) -> Vec:
    s = 1.0 - t
    return (a[0] * s + b[0] * t, a[1] * s + b[1] * t, a[2] * s + b[2] * t)


def _signed_volume(vertices: list[Vec], triangles: list[Tri]) -> float:
    vol = 0.0
    for a, b, c in triangles:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        vol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return vol / 6.0


def _bbox_dims(vertices: list[Vec]) -> tuple[float, float, float]:
    if not vertices:
        return (0.0, 0.0, 0.0)
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _orient_mesh_outward(mesh: Mesh) -> Mesh:
    if mesh.triangles and _signed_volume(mesh.vertices, mesh.triangles) < 0.0:
        mesh.triangles = [(a, c, b) for a, b, c in mesh.triangles]
    return mesh


def _triangulate_face_indices(vertices: list[Vec], face: tuple[int, ...]) -> list[Tri]:
    k = len(face)
    if k < 3:
        return []
    if k == 3:
        return [(face[0], face[1], face[2])]
    if k == 4:
        a, b, c, d = face
        if _vdist2(vertices[a], vertices[c]) <= _vdist2(vertices[b], vertices[d]):
            return [(a, b, c), (a, c, d)]
        return [(a, b, d), (b, c, d)]
    a = face[0]
    return [(a, face[i], face[i + 1]) for i in range(1, k - 1)]


# ---------------------------------------------------------------------------
# PolyMesh data model
# ---------------------------------------------------------------------------


@dataclass
class PolyMesh:
    vertices: list[Vec] = field(default_factory=list)
    faces: list[tuple[int, ...]] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    face_uvs: list[tuple[int, ...]] = field(default_factory=list)
    edge_creases: dict[tuple[int, int], float] = field(default_factory=dict)
    vertex_creases: dict[int, float] = field(default_factory=dict)
    seam_edges: set[tuple[int, int]] = field(default_factory=set)
    kind: str = "poly-mesh"
    dims: tuple[float, ...] = ()


def _orient_poly_outward(poly: PolyMesh) -> PolyMesh:
    if not poly.faces or not poly.vertices:
        return poly
    tris: list[Tri] = []
    for face in poly.faces:
        tris.extend(_triangulate_face_indices(poly.vertices, face))
    if _signed_volume(poly.vertices, tris) < 0.0:
        poly.faces = [tuple(reversed(f)) for f in poly.faces]
        if len(poly.face_uvs) == len(poly.faces):
            poly.face_uvs = [tuple(reversed(f)) for f in poly.face_uvs]
    return poly


def _compact_poly_vertices(poly: PolyMesh) -> PolyMesh:
    """Remove any unreferenced vertices while remapping faces, creases, seams, and UVs."""
    used: set[int] = set()
    for face in poly.faces:
        used.update(face)
    if len(used) == len(poly.vertices):
        return poly
    remap: dict[int, int] = {}
    new_verts: list[Vec] = []
    for i, v in enumerate(poly.vertices):
        if i in used:
            remap[i] = len(new_verts)
            new_verts.append(v)
    new_faces = [tuple(remap[v] for v in f) for f in poly.faces]
    new_ec = {
        _ek(remap[u], remap[v]): w
        for (u, v), w in poly.edge_creases.items()
        if u in remap and v in remap and w > 0.0
    }
    new_vc = {remap[v]: w for v, w in poly.vertex_creases.items() if v in remap and w > 0.0}
    new_seams = {_ek(remap[u], remap[v]) for u, v in poly.seam_edges if u in remap and v in remap}
    if poly.uvs and not poly.face_uvs and len(poly.uvs) == len(poly.vertices):
        new_uvs = [poly.uvs[i] for i in range(len(poly.vertices)) if i in remap]
        new_fuvs: list[tuple[int, ...]] = []
    else:
        new_uvs = list(poly.uvs)
        new_fuvs = list(poly.face_uvs)
    return PolyMesh(
        vertices=new_verts,
        faces=new_faces,
        uvs=new_uvs,
        face_uvs=new_fuvs,
        edge_creases=new_ec,
        vertex_creases=new_vc,
        seam_edges=new_seams,
        kind=poly.kind,
        dims=_bbox_dims(new_verts),
    )


# ---------------------------------------------------------------------------
# Lofting helper
# ---------------------------------------------------------------------------


def loft_poly_mesh(
    rings: list[list[Vec]],
    *,
    cap_bottom: bool = True,
    cap_top: bool = True,
    bottom_pole: Vec | None = None,
    top_pole: Vec | None = None,
    kind: str = "loft",
) -> PolyMesh:
    """Build a watertight outward-oriented quad/tri cage from closed cross-section rings."""
    if len(rings) < 2:
        raise ValueError("loft_poly_mesh requires at least 2 rings")
    n = len(rings[0])
    if n < 3:
        raise ValueError("each loft ring must have at least 3 vertices")
    for idx, ring in enumerate(rings):
        if len(ring) != n:
            raise ValueError(f"ring {idx} has {len(ring)} vertices, expected {n}")

    r_count = len(rings)
    vertices: list[Vec] = []
    for ring in rings:
        vertices.extend(ring)

    # Arc-length parameterized V coordinate along ring centroids.
    centroids = [
        (
            sum(p[0] for p in ring) / n,
            sum(p[1] for p in ring) / n,
            sum(p[2] for p in ring) / n,
        )
        for ring in rings
    ]
    cum_len = [0.0]
    for r in range(1, r_count):
        cum_len.append(cum_len[-1] + _vlen(_vsub(centroids[r], centroids[r - 1])))
    total_len = cum_len[-1]
    v_coords = [
        (cum_len[r] / total_len) if total_len > 1e-12 else (r / max(1, r_count - 1))
        for r in range(r_count)
    ]

    # N+1 UV columns per ring so the seam wraps cleanly from u=(N-1)/N to u=1.0.
    uvs: list[UV] = []
    for r in range(r_count):
        vc = v_coords[r]
        for i in range(n + 1):
            uvs.append((i / n, vc))

    faces: list[tuple[int, ...]] = []
    face_uvs: list[tuple[int, ...]] = []
    seam_edges: set[EdgeKey] = set()

    for r in range(r_count - 1):
        row0 = r * n
        row1 = (r + 1) * n
        uv_row0 = r * (n + 1)
        uv_row1 = (r + 1) * (n + 1)
        seam_edges.add(_ek(row0, row1))
        for i in range(n):
            j = (i + 1) % n
            faces.append((row0 + i, row0 + j, row1 + j, row1 + i))
            face_uvs.append((uv_row0 + i, uv_row0 + i + 1, uv_row1 + i + 1, uv_row1 + i))

    if cap_bottom:
        bp = bottom_pole if bottom_pole is not None else centroids[0]
        bp_idx = len(vertices)
        vertices.append(bp)
        bp_uv_idx = len(uvs)
        uvs.append((0.5, 0.0))
        for i in range(n):
            j = (i + 1) % n
            faces.append((bp_idx, j, i))
            face_uvs.append((bp_uv_idx, i + 1, i))

    if cap_top:
        tp = top_pole if top_pole is not None else centroids[-1]
        tp_idx = len(vertices)
        vertices.append(tp)
        tp_uv_idx = len(uvs)
        uvs.append((0.5, 1.0))
        top_row = (r_count - 1) * n
        top_uv_row = (r_count - 1) * (n + 1)
        for i in range(n):
            j = (i + 1) % n
            faces.append((tp_idx, top_row + i, top_row + j))
            face_uvs.append((tp_uv_idx, top_uv_row + i, top_uv_row + i + 1))

    poly = PolyMesh(
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        face_uvs=face_uvs,
        seam_edges=seam_edges,
        kind=kind,
        dims=_bbox_dims(vertices),
    )
    if cap_bottom and cap_top:
        _orient_poly_outward(poly)
    return poly


# ---------------------------------------------------------------------------
# Catmull-Clark Subdivision with Pixar Semi-Sharp Creases & UV Preservation
# ---------------------------------------------------------------------------


def catmull_clark_step(poly: PolyMesh) -> PolyMesh:
    """Perform one Catmull-Clark subdivision step with Pixar semi-sharp creases and UV preservation."""
    verts = poly.vertices
    faces = poly.faces
    n_v = len(verts)
    n_f = len(faces)
    if n_v == 0 or n_f == 0:
        return PolyMesh(
            vertices=list(verts),
            faces=list(faces),
            uvs=list(poly.uvs),
            face_uvs=list(poly.face_uvs),
            edge_creases=dict(poly.edge_creases),
            vertex_creases=dict(poly.vertex_creases),
            seam_edges=set(poly.seam_edges),
            kind=poly.kind,
            dims=poly.dims,
        )

    ec: dict[EdgeKey, float] = {}
    for (u, v), w in poly.edge_creases.items():
        if w > 0.0:
            ek = _ek(u, v)
            ec[ek] = max(ec.get(ek, 0.0), float(w))
    vc: dict[int, float] = {v: float(w) for v, w in poly.vertex_creases.items() if w > 0.0}

    # 1. Face points & incidence tables.
    face_points: list[Vec] = []
    edge_faces: dict[EdgeKey, list[int]] = {}
    vert_faces: list[list[int]] = [[] for _ in range(n_v)]
    vert_edges: list[set[EdgeKey]] = [set() for _ in range(n_v)]

    for fi, face in enumerate(faces):
        k = len(face)
        fx = fy = fz = 0.0
        for idx in face:
            vx, vy, vz = verts[idx]
            fx += vx
            fy += vy
            fz += vz
            vert_faces[idx].append(fi)
        inv_k = 1.0 / k
        face_points.append((fx * inv_k, fy * inv_k, fz * inv_k))

        for i in range(k):
            u = face[i]
            v = face[(i + 1) % k]
            ek = (u, v) if u < v else (v, u)
            ef = edge_faces.get(ek)
            if ef is None:
                edge_faces[ek] = [fi]
            else:
                ef.append(fi)
            vert_edges[u].add(ek)
            vert_edges[v].add(ek)

    # 2. Crease-aware edge points & child edge crease decay.
    edge_list: list[EdgeKey] = list(edge_faces.keys())
    edge_id: dict[EdgeKey, int] = {ek: idx for idx, ek in enumerate(edge_list)}
    edge_points: list[Vec] = []
    new_ec: dict[EdgeKey, float] = {}
    ep_base = n_v + n_f

    for idx, ek in enumerate(edge_list):
        u, v = ek
        ux, uy, uz = verts[u]
        vx, vy, vz = verts[v]
        mx = 0.5 * (ux + vx)
        my = 0.5 * (uy + vy)
        mz = 0.5 * (uz + vz)
        adj = edge_faces[ek]
        s = ec.get(ek, 0.0)
        if len(adj) != 2 or s >= 1.0:
            edge_points.append((mx, my, mz))
        else:
            f0x, f0y, f0z = face_points[adj[0]]
            f1x, f1y, f1z = face_points[adj[1]]
            sx = 0.25 * (ux + vx + f0x + f1x)
            sy = 0.25 * (uy + vy + f0y + f1y)
            sz = 0.25 * (uz + vz + f0z + f1z)
            if s > 0.0:
                t = 1.0 - s
                edge_points.append((t * sx + s * mx, t * sy + s * my, t * sz + s * mz))
            else:
                edge_points.append((sx, sy, sz))

        ns = s - 1.0
        if ns > 0.0:
            ep = ep_base + idx
            new_ec[_ek(u, ep)] = ns
            new_ec[_ek(v, ep)] = ns

    # 3. Crease-aware vertex update rules (DeRose-Kass-Truong Pixar rules).
    new_verts: list[Vec] = []
    new_vc: dict[int, float] = {}

    for vi in range(n_v):
        p = verts[vi]
        inc_faces = vert_faces[vi]
        inc_edges = vert_edges[vi]
        n = len(inc_faces)
        m = len(inc_edges)
        if n == 0 or m == 0:
            new_verts.append(p)
            continue

        vs = vc.get(vi, 0.0)
        if vs > 1.0:
            new_vc[vi] = vs - 1.0

        creased_inc: list[tuple[int, float]] = []
        hard_count = 0
        rx = ry = rz = 0.0
        for ek in inc_edges:
            u, v = ek
            nb = v if u == vi else u
            nx, ny, nz = verts[nb]
            rx += 0.5 * (p[0] + nx)
            ry += 0.5 * (p[1] + ny)
            rz += 0.5 * (p[2] + nz)
            is_boundary = len(edge_faces[ek]) < 2
            s_eff = 10.0 if is_boundary else ec.get(ek, 0.0)
            if s_eff > 0.0:
                creased_inc.append((nb, s_eff))
                if s_eff >= 1.0:
                    hard_count += 1

        if vs >= 1.0 or hard_count >= 3:
            new_verts.append(p)
            continue

        # Smooth Catmull-Clark target: (F + 2*R + (n - 3)*P) / n
        fx = fy = fz = 0.0
        for fi in inc_faces:
            fpx, fpy, fpz = face_points[fi]
            fx += fpx
            fy += fpy
            fz += fpz
        inv_n = 1.0 / n
        inv_m = 1.0 / m
        fx *= inv_n
        fy *= inv_n
        fz *= inv_n
        rx *= inv_m
        ry *= inv_m
        rz *= inv_m
        if n >= 3:
            p_smooth = (
                (fx + 2.0 * rx + (n - 3.0) * p[0]) * inv_n,
                (fy + 2.0 * ry + (n - 3.0) * p[1]) * inv_n,
                (fz + 2.0 * rz + (n - 3.0) * p[2]) * inv_n,
            )
        else:
            p_smooth = (
                (fx + rx + p[0]) / 3.0,
                (fy + ry + p[1]) / 3.0,
                (fz + rz + p[2]) / 3.0,
            )

        if len(creased_inc) >= 3:
            w = sum(min(1.0, s) for _, s in creased_inc) / len(creased_inc)
            p_target = _vlerp(p_smooth, p, w)
        elif len(creased_inc) == 2:
            (nb0, s0), (nb1, s1) = creased_inc
            v0 = verts[nb0]
            v1 = verts[nb1]
            p_crease = (
                (v0[0] + 6.0 * p[0] + v1[0]) * 0.125,
                (v0[1] + 6.0 * p[1] + v1[1]) * 0.125,
                (v0[2] + 6.0 * p[2] + v1[2]) * 0.125,
            )
            if s0 >= 1.0 and s1 >= 1.0:
                p_target = p_crease
            else:
                w = 0.5 * (min(1.0, s0) + min(1.0, s1))
                p_target = _vlerp(p_smooth, p_crease, w)
        else:
            # 0 or 1 incident creased edges (dart vertex -> smooth).
            p_target = p_smooth

        if 0.0 < vs < 1.0:
            new_verts.append(_vlerp(p_target, p, vs))
        else:
            new_verts.append(p_target)

    # Assemble full vertex array: [updated originals, face points, edge points].
    new_verts.extend(face_points)
    new_verts.extend(edge_points)

    # 4. Emit subdivided quad faces.
    new_faces: list[tuple[int, ...]] = []
    for fi, face in enumerate(faces):
        k = len(face)
        fp = n_v + fi
        for i in range(k):
            v = face[i]
            v_next = face[(i + 1) % k]
            v_prev = face[(i - 1) % k]
            e_next = ep_base + edge_id[_ek(v, v_next)]
            e_prev = ep_base + edge_id[_ek(v_prev, v)]
            new_faces.append((v, e_next, fp, e_prev))

    # 5. Subdivide seam edges.
    new_seams: set[EdgeKey] = set()
    for u, v in poly.seam_edges:
        ek = _ek(u, v)
        eid = edge_id.get(ek)
        if eid is not None:
            ep = ep_base + eid
            new_seams.add(_ek(u, ep))
            new_seams.add(_ek(v, ep))

    # 6. Preserve & subdivide UVs (face-varying or per-vertex).
    new_uvs: list[UV] = []
    new_fuvs: list[tuple[int, ...]] = []
    if poly.uvs and len(poly.face_uvs) == n_f:
        # Face-varying bilinear UV subdivision: preserves seam edges & UV corners exactly.
        new_uvs = list(poly.uvs)
        uv_edge_cache: dict[tuple[EdgeKey, EdgeKey], int] = {}

        def _get_uv_edge(geom_ek: EdgeKey, u0: int, u1: int) -> int:
            key = (geom_ek, _ek(u0, u1))
            idx_cached = uv_edge_cache.get(key)
            if idx_cached is not None:
                return idx_cached
            a = poly.uvs[u0]
            b = poly.uvs[u1]
            idx_new = len(new_uvs)
            new_uvs.append((0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])))
            uv_edge_cache[key] = idx_new
            return idx_new

        for fi, face in enumerate(faces):
            fuv = poly.face_uvs[fi]
            k = len(face)
            u_sum = v_sum = 0.0
            for ui in fuv:
                uu, vv = poly.uvs[ui]
                u_sum += uu
                v_sum += vv
            fuv_pt = len(new_uvs)
            new_uvs.append((u_sum / k, v_sum / k))
            for i in range(k):
                vi_c = face[i]
                v_next = face[(i + 1) % k]
                v_prev = face[(i - 1) % k]
                ui_c = fuv[i]
                u_next = fuv[(i + 1) % k]
                u_prev = fuv[(i - 1) % k]
                ue_next = _get_uv_edge(_ek(vi_c, v_next), ui_c, u_next)
                ue_prev = _get_uv_edge(_ek(v_prev, vi_c), u_prev, ui_c)
                new_fuvs.append((ui_c, ue_next, fuv_pt, ue_prev))
    elif poly.uvs and not poly.face_uvs and len(poly.uvs) == n_v:
        # Per-vertex UVs aligned directly with new_verts.
        new_uvs = list(poly.uvs)
        for face in faces:
            k = len(face)
            u_sum = sum(poly.uvs[vi][0] for vi in face)
            v_sum = sum(poly.uvs[vi][1] for vi in face)
            new_uvs.append((u_sum / k, v_sum / k))
        for u, v in edge_list:
            new_uvs.append((0.5 * (poly.uvs[u][0] + poly.uvs[v][0]), 0.5 * (poly.uvs[u][1] + poly.uvs[v][1])))

    return PolyMesh(
        vertices=new_verts,
        faces=new_faces,
        uvs=new_uvs,
        face_uvs=new_fuvs,
        edge_creases=new_ec,
        vertex_creases=new_vc,
        seam_edges=new_seams,
        kind=poly.kind,
        dims=_bbox_dims(new_verts),
    )


def catmull_clark_subdivide(
    poly: PolyMesh,
    levels: int = 2,
    *,
    return_poly: bool = False,
) -> PolyMesh | Mesh:
    """Apply ``levels`` Catmull-Clark steps; returns ``PolyMesh`` if ``return_poly=True`` else ``Mesh``."""
    if levels < 0:
        raise ValueError(f"subdivision levels must be >= 0, got {levels}")
    cur = poly
    for _ in range(levels):
        cur = catmull_clark_step(cur)
    if return_poly:
        return cur
    return poly_to_tri_mesh(cur)


# ---------------------------------------------------------------------------
# Loop Triangle Subdivision
# ---------------------------------------------------------------------------


def loop_subdivide(mesh: Mesh, levels: int = 1) -> Mesh:
    """Watertight outward-oriented Loop subdivision for triangle meshes."""
    if levels < 0:
        raise ValueError(f"subdivision levels must be >= 0, got {levels}")
    cur = Mesh(
        vertices=list(mesh.vertices),
        triangles=list(mesh.triangles),
        kind=mesh.kind,
        dims=mesh.dims,
    )
    for _ in range(levels):
        verts = cur.vertices
        tris = cur.triangles
        n_v = len(verts)
        if n_v == 0 or not tris:
            break

        edge_opps: dict[EdgeKey, list[int]] = {}
        vert_nbs: list[set[int]] = [set() for _ in range(n_v)]

        for a, b, c in tris:
            vert_nbs[a].add(b)
            vert_nbs[a].add(c)
            vert_nbs[b].add(a)
            vert_nbs[b].add(c)
            vert_nbs[c].add(a)
            vert_nbs[c].add(b)
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                ek = (u, v) if u < v else (v, u)
                opps = edge_opps.get(ek)
                if opps is None:
                    edge_opps[ek] = [opp]
                else:
                    opps.append(opp)

        # Boundary vertex neighbors.
        boundary_nbs: list[list[int]] = [[] for _ in range(n_v)]
        for (u, v), opps in edge_opps.items():
            if len(opps) < 2:
                boundary_nbs[u].append(v)
                boundary_nbs[v].append(u)

        # Even (updated original) vertices.
        new_verts: list[Vec] = []
        for vi in range(n_v):
            p = verts[vi]
            bnbs = boundary_nbs[vi]
            if len(bnbs) == 2:
                b0 = verts[bnbs[0]]
                b1 = verts[bnbs[1]]
                new_verts.append((
                    0.75 * p[0] + 0.125 * (b0[0] + b1[0]),
                    0.75 * p[1] + 0.125 * (b0[1] + b1[1]),
                    0.75 * p[2] + 0.125 * (b0[2] + b1[2]),
                ))
            elif bnbs:
                new_verts.append(p)
            else:
                nbs = vert_nbs[vi]
                k = len(nbs)
                if k == 0:
                    new_verts.append(p)
                    continue
                if k == 3:
                    beta = 3.0 / 16.0
                else:
                    c_term = 0.375 + 0.25 * math.cos(2.0 * math.pi / k)
                    beta = (0.625 - c_term * c_term) / k
                sx = sy = sz = 0.0
                for nb in nbs:
                    nx, ny, nz = verts[nb]
                    sx += nx
                    sy += ny
                    sz += nz
                self_w = 1.0 - k * beta
                new_verts.append((
                    self_w * p[0] + beta * sx,
                    self_w * p[1] + beta * sy,
                    self_w * p[2] + beta * sz,
                ))

        # Odd (edge) vertices.
        edge_vid: dict[EdgeKey, int] = {}
        for ek, opps in edge_opps.items():
            u, v = ek
            ux, uy, uz = verts[u]
            vx, vy, vz = verts[v]
            edge_vid[ek] = len(new_verts)
            if len(opps) == 2:
                o0x, o0y, o0z = verts[opps[0]]
                o1x, o1y, o1z = verts[opps[1]]
                new_verts.append((
                    0.375 * (ux + vx) + 0.125 * (o0x + o1x),
                    0.375 * (uy + vy) + 0.125 * (o0y + o1y),
                    0.375 * (uz + vz) + 0.125 * (o0z + o1z),
                ))
            else:
                new_verts.append((0.5 * (ux + vx), 0.5 * (uy + vy), 0.5 * (uz + vz)))

        new_tris: list[Tri] = []
        for a, b, c in tris:
            ab = edge_vid[_ek(a, b)]
            bc = edge_vid[_ek(b, c)]
            ca = edge_vid[_ek(c, a)]
            new_tris.append((a, ab, ca))
            new_tris.append((ab, b, bc))
            new_tris.append((ca, bc, c))
            new_tris.append((ab, bc, ca))

        cur = Mesh(
            vertices=new_verts,
            triangles=new_tris,
            kind=mesh.kind,
            dims=_bbox_dims(new_verts),
        )

    return _orient_mesh_outward(cur)


# ---------------------------------------------------------------------------
# PolyMesh -> Triangle Mesh & UV emission
# ---------------------------------------------------------------------------


def _fallback_cylindrical_uvs(vertices: list[Vec]) -> list[UV]:
    if not vertices:
        return []
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    zs = [v[2] for v in vertices]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    z_min = min(zs)
    z_span = max(1e-9, max(zs) - z_min)
    out: list[UV] = []
    for x, y, z in vertices:
        ang = math.atan2(x - cx, -(y - cy))  # 0 at front (-Y), +/-pi at back (+Y)
        u = 0.5 + ang / (2.0 * math.pi)
        v = (z - z_min) / z_span
        out.append((_clamp(u, 0.0, 1.0), _clamp(v, 0.0, 1.0)))
    return out


def poly_to_mesh(
    poly: PolyMesh,
    *,
    split_uv_seams: bool = False,
) -> tuple[Mesh, list[tuple[float, float]]]:
    """Triangulate ``poly`` along shorter quad diagonals, orient outward, and emit per-vertex UVs.

    By default (``split_uv_seams=False``), exact vertex sharing is preserved so
    watertightness and 0-non-manifold-edge invariants are strictly maintained.
    """
    has_face_uvs = bool(poly.uvs) and len(poly.face_uvs) == len(poly.faces) and len(poly.faces) > 0
    has_vert_uvs = bool(poly.uvs) and not poly.face_uvs and len(poly.uvs) == len(poly.vertices)

    if split_uv_seams and has_face_uvs:
        out_verts: list[Vec] = []
        out_uvs: list[UV] = []
        out_tris: list[Tri] = []
        pair_map: dict[tuple[int, int], int] = {}

        def _get_split_vid(vi: int, uvi: int) -> int:
            key = (vi, uvi)
            mapped = pair_map.get(key)
            if mapped is None:
                mapped = len(out_verts)
                pair_map[key] = mapped
                out_verts.append(poly.vertices[vi])
                out_uvs.append(poly.uvs[uvi])
            return mapped

        for face, fuv in zip(poly.faces, poly.face_uvs):
            k = len(face)
            if k < 3:
                continue
            mapped_face = [_get_split_vid(face[i], fuv[i]) for i in range(k)]
            if k == 3:
                out_tris.append((mapped_face[0], mapped_face[1], mapped_face[2]))
            elif k == 4:
                a, b, c, d = mapped_face
                if _vdist2(out_verts[a], out_verts[c]) <= _vdist2(out_verts[b], out_verts[d]):
                    out_tris.append((a, b, c))
                    out_tris.append((a, c, d))
                else:
                    out_tris.append((a, b, d))
                    out_tris.append((b, c, d))
            else:
                a = mapped_face[0]
                for i in range(1, k - 1):
                    out_tris.append((a, mapped_face[i], mapped_face[i + 1]))

        mesh = Mesh(
            vertices=out_verts,
            triangles=out_tris,
            kind=poly.kind,
            dims=_bbox_dims(out_verts),
        )
        _orient_mesh_outward(mesh)
        return mesh, out_uvs

    # Default watertight path: preserve exact shared vertex indices.
    out_verts = list(poly.vertices)
    out_tris = []
    for face in poly.faces:
        out_tris.extend(_triangulate_face_indices(out_verts, face))

    if has_vert_uvs:
        out_uvs = list(poly.uvs)
    elif has_face_uvs:
        # Assign a deterministic canonical UV per shared vertex without splitting vertices.
        assigned: list[UV | None] = [None] * len(out_verts)
        for face, fuv in zip(poly.faces, poly.face_uvs):
            for vi, uvi in zip(face, fuv):
                cand = poly.uvs[uvi]
                prev = assigned[vi]
                if prev is None or cand[0] < prev[0]:
                    assigned[vi] = cand
        fallback = _fallback_cylindrical_uvs(out_verts)
        out_uvs = [uv if uv is not None else fallback[i] for i, uv in enumerate(assigned)]
    else:
        out_uvs = _fallback_cylindrical_uvs(out_verts)

    mesh = Mesh(
        vertices=out_verts,
        triangles=out_tris,
        kind=poly.kind,
        dims=_bbox_dims(out_verts),
    )
    _orient_mesh_outward(mesh)
    return mesh, out_uvs


def poly_to_tri_mesh(poly: PolyMesh) -> Mesh:
    """Triangulate ``poly`` along shorter diagonals and return an outward-oriented ``Mesh``."""
    mesh, _ = poly_to_mesh(poly, split_uv_seams=False)
    return mesh


# ---------------------------------------------------------------------------
# Smooth Normals & MikkTSpace-style Orthonormal Tangents
# ---------------------------------------------------------------------------


def compute_smooth_normals(mesh: Mesh, *, crease_angle_deg: float = 60.0) -> list[Vec]:
    """Compute angle-weighted smooth unit vertex normals (guaranteed unit length, zero NaN)."""
    verts = mesh.vertices
    n_v = len(verts)
    if n_v == 0:
        return []

    sqrt = math.sqrt
    acos = math.acos
    isfinite = math.isfinite
    pi = math.pi
    use_crease_filter = crease_angle_deg < 179.9

    # First pass: collect incident unit face normals and corner angle weights.
    incident: list[list[tuple[Vec, float]]] | None = [[] for _ in range(n_v)] if use_crease_filter else None
    accum_x = [0.0] * n_v
    accum_y = [0.0] * n_v
    accum_z = [0.0] * n_v

    for a, b, c in mesh.triangles:
        vax, vay, vaz = verts[a]
        vbx, vby, vbz = verts[b]
        vcx, vcy, vcz = verts[c]
        abx = vbx - vax
        aby = vby - vay
        abz = vbz - vaz
        acx = vcx - vax
        acy = vcy - vay
        acz = vcz - vaz
        fnx = aby * acz - abz * acy
        fny = abz * acx - abx * acz
        fnz = abx * acy - aby * acx
        fn_len = sqrt(fnx * fnx + fny * fny + fnz * fnz)
        if fn_len < 1e-15 or not isfinite(fn_len):
            continue
        inv_fn = 1.0 / fn_len
        nux = fnx * inv_fn
        nuy = fny * inv_fn
        nuz = fnz * inv_fn

        bcx = vcx - vbx
        bcy = vcy - vby
        bcz = vcz - vbz
        la = sqrt(abx * abx + aby * aby + abz * abz)
        lb = sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
        lc = sqrt(acx * acx + acy * acy + acz * acz)
        if la < 1e-15 or lb < 1e-15 or lc < 1e-15:
            continue

        ca = (abx * acx + aby * acy + abz * acz) / (la * lc)
        if ca < -1.0:
            ca = -1.0
        elif ca > 1.0:
            ca = 1.0
        ang_a = acos(ca)

        cb = -(abx * bcx + aby * bcy + abz * bcz) / (la * lb)
        if cb < -1.0:
            cb = -1.0
        elif cb > 1.0:
            cb = 1.0
        ang_b = acos(cb)
        ang_c = pi - ang_a - ang_b
        if ang_c < 0.0:
            ang_c = 0.0

        if incident is not None:
            n_unit = (nux, nuy, nuz)
            if ang_a > 0.0:
                accum_x[a] += nux * ang_a
                accum_y[a] += nuy * ang_a
                accum_z[a] += nuz * ang_a
                incident[a].append((n_unit, ang_a))
            if ang_b > 0.0:
                accum_x[b] += nux * ang_b
                accum_y[b] += nuy * ang_b
                accum_z[b] += nuz * ang_b
                incident[b].append((n_unit, ang_b))
            if ang_c > 0.0:
                accum_x[c] += nux * ang_c
                accum_y[c] += nuy * ang_c
                accum_z[c] += nuz * ang_c
                incident[c].append((n_unit, ang_c))
        else:
            if ang_a > 0.0:
                accum_x[a] += nux * ang_a
                accum_y[a] += nuy * ang_a
                accum_z[a] += nuz * ang_a
            if ang_b > 0.0:
                accum_x[b] += nux * ang_b
                accum_y[b] += nuy * ang_b
                accum_z[b] += nuz * ang_b
            if ang_c > 0.0:
                accum_x[c] += nux * ang_c
                accum_y[c] += nuy * ang_c
                accum_z[c] += nuz * ang_c

    cos_thresh = math.cos(math.radians(_clamp(crease_angle_deg, 0.0, 180.0)))

    normals: list[Vec] = []
    for vi in range(n_v):
        ax = accum_x[vi]
        ay = accum_y[vi]
        az = accum_z[vi]
        alen = sqrt(ax * ax + ay * ay + az * az)
        if alen < 1e-12 or not isfinite(alen):
            bx_n, by_n, bz_n = 0.0, 0.0, 1.0
        else:
            inv_a = 1.0 / alen
            bx_n, by_n, bz_n = ax * inv_a, ay * inv_a, az * inv_a
        if incident is not None:
            inc = incident[vi]
            if len(inc) > 1:
                fx = fy = fz = 0.0
                for (fnx, fny, fnz), ang in inc:
                    if fnx * bx_n + fny * by_n + fnz * bz_n >= cos_thresh:
                        fx += fnx * ang
                        fy += fny * ang
                        fz += fnz * ang
                f2 = fx * fx + fy * fy + fz * fz
                if f2 > 1e-20:
                    flen = sqrt(f2)
                    if isfinite(flen):
                        inv_f = 1.0 / flen
                        normals.append((fx * inv_f, fy * inv_f, fz * inv_f))
                        continue
        normals.append((bx_n, by_n, bz_n))
    return normals


def compute_mikktspace_tangents(
    mesh: Mesh,
    normals: list[Vec],
    uvs: list[tuple[float, float]],
) -> list[tuple[float, float, float, float]]:
    """Compute per-vertex orthonormal tangents ``(tx, ty, tz, w)`` with handedness sign ``w in (-1, 1)``."""
    verts = mesh.vertices
    n_v = len(verts)
    if len(normals) != n_v:
        raise ValueError(f"normals length ({len(normals)}) must match vertex count ({n_v})")
    if len(uvs) != n_v:
        raise ValueError(f"uvs length ({len(uvs)}) must match vertex count ({n_v})")
    if n_v == 0:
        return []

    sqrt = math.sqrt
    acos = math.acos
    isfinite = math.isfinite
    pi = math.pi

    tan_x = [0.0] * n_v
    tan_y = [0.0] * n_v
    tan_z = [0.0] * n_v
    bit_x = [0.0] * n_v
    bit_y = [0.0] * n_v
    bit_z = [0.0] * n_v

    for a, b, c in mesh.triangles:
        p0x, p0y, p0z = verts[a]
        p1x, p1y, p1z = verts[b]
        p2x, p2y, p2z = verts[c]
        u0, v0 = uvs[a]
        u1, v1 = uvs[b]
        u2, v2 = uvs[c]

        e1x = p1x - p0x
        e1y = p1y - p0y
        e1z = p1z - p0z
        e2x = p2x - p0x
        e2y = p2y - p0y
        e2z = p2z - p0z
        du1 = u1 - u0
        dv1 = v1 - v0
        du2 = u2 - u0
        dv2 = v2 - v0
        det = du1 * dv2 - du2 * dv1
        if -1e-12 < det < 1e-12 or not isfinite(det):
            continue

        inv_det = 1.0 / det
        tx = (dv2 * e1x - dv1 * e2x) * inv_det
        ty = (dv2 * e1y - dv1 * e2y) * inv_det
        tz = (dv2 * e1z - dv1 * e2z) * inv_det
        bx = (-du2 * e1x + du1 * e2x) * inv_det
        by = (-du2 * e1y + du1 * e2y) * inv_det
        bz = (-du2 * e1z + du1 * e2z) * inv_det

        t_len = sqrt(tx * tx + ty * ty + tz * tz)
        b_len = sqrt(bx * bx + by * by + bz * bz)
        if t_len < 1e-12 or b_len < 1e-12 or not isfinite(t_len) or not isfinite(b_len):
            continue
        inv_tl = 1.0 / t_len
        inv_bl = 1.0 / b_len
        tx *= inv_tl
        ty *= inv_tl
        tz *= inv_tl
        bx *= inv_bl
        by *= inv_bl
        bz *= inv_bl

        # Corner angle weights for smooth MikkTSpace-style averaging.
        e3x = p2x - p1x
        e3y = p2y - p1y
        e3z = p2z - p1z
        l1 = sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        l2 = sqrt(e2x * e2x + e2y * e2y + e2z * e2z)
        l3 = sqrt(e3x * e3x + e3y * e3y + e3z * e3z)
        if l1 < 1e-15 or l2 < 1e-15 or l3 < 1e-15:
            continue
        ca = (e1x * e2x + e1y * e2y + e1z * e2z) / (l1 * l2)
        if ca < -1.0:
            ca = -1.0
        elif ca > 1.0:
            ca = 1.0
        ang_a = acos(ca)

        cb = -(e1x * e3x + e1y * e3y + e1z * e3z) / (l1 * l3)
        if cb < -1.0:
            cb = -1.0
        elif cb > 1.0:
            cb = 1.0
        ang_b = acos(cb)
        ang_c = pi - ang_a - ang_b
        if ang_c < 0.0:
            ang_c = 0.0

        tan_x[a] += tx * ang_a
        tan_y[a] += ty * ang_a
        tan_z[a] += tz * ang_a
        bit_x[a] += bx * ang_a
        bit_y[a] += by * ang_a
        bit_z[a] += bz * ang_a

        tan_x[b] += tx * ang_b
        tan_y[b] += ty * ang_b
        tan_z[b] += tz * ang_b
        bit_x[b] += bx * ang_b
        bit_y[b] += by * ang_b
        bit_z[b] += bz * ang_b

        tan_x[c] += tx * ang_c
        tan_y[c] += ty * ang_c
        tan_z[c] += tz * ang_c
        bit_x[c] += bx * ang_c
        bit_y[c] += by * ang_c
        bit_z[c] += bz * ang_c

    tangents: list[tuple[float, float, float, float]] = []
    for vi in range(n_v):
        nx, ny, nz = normals[vi]
        nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-12 or not isfinite(nl):
            nx, ny, nz = 0.0, 0.0, 1.0
        else:
            inv_n = 1.0 / nl
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n

        trx = tan_x[vi]
        try_ = tan_y[vi]
        trz = tan_z[vi]
        brx = bit_x[vi]
        bry = bit_y[vi]
        brz = bit_z[vi]

        # Gram-Schmidt orthogonalization against normal.
        ndott = nx * trx + ny * try_ + nz * trz
        tox = trx - nx * ndott
        toy = try_ - ny * ndott
        toz = trz - nz * ndott
        t_len = sqrt(tox * tox + toy * toy + toz * toz)
        if t_len < 1e-9 or not isfinite(t_len):
            if abs(nx) < 0.9:
                # cross((1, 0, 0), n) = (0, -nz, ny)
                cx_t, cy_t, cz_t = 0.0, -nz, ny
            else:
                # cross((0, 1, 0), n) = (nz, 0, -nx)
                cx_t, cy_t, cz_t = nz, 0.0, -nx
            cl = sqrt(cx_t * cx_t + cy_t * cy_t + cz_t * cz_t)
            if cl < 1e-12 or not isfinite(cl):
                tangents.append((0.0, 0.0, 1.0, 1.0))
            else:
                inv_c = 1.0 / cl
                tangents.append((cx_t * inv_c, cy_t * inv_c, cz_t * inv_c, 1.0))
        else:
            inv = 1.0 / t_len
            tux = tox * inv
            tuy = toy * inv
            tuz = toz * inv
            b_len2 = brx * brx + bry * bry + brz * brz
            if b_len2 < 1e-24:
                w_sign = 1.0
            else:
                # dot(cross(n, t_unit), b_raw)
                c_x = ny * tuz - nz * tuy
                c_y = nz * tux - nx * tuz
                c_z = nx * tuy - ny * tux
                w_sign = -1.0 if (c_x * brx + c_y * bry + c_z * brz) < 0.0 else 1.0
            tangents.append((tux, tuy, tuz, w_sign))
    return tangents


# ---------------------------------------------------------------------------
# Unified Seamless Human Base Quad Cage
# ---------------------------------------------------------------------------


def _compute_bilateral_symmetry_error(vertices: list[Vec]) -> float:
    """Measure max distance from each vertex to its nearest X-mirrored partner."""
    if not vertices:
        return 0.0
    # Bucket by quantized (y, z) for fast exact mirror lookup without trusting topology indices.
    cell = 0.02
    buckets: dict[tuple[int, int], list[Vec]] = {}
    for v in vertices:
        ky = int(round(v[1] / cell))
        kz = int(round(v[2] / cell))
        buckets.setdefault((ky, kz), []).append(v)

    max_err = 0.0
    for x, y, z in vertices:
        target = (-x, y, z)
        ky = int(round(y / cell))
        kz = int(round(z / cell))
        best_d2 = float("inf")
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cand_list = buckets.get((ky + dy, kz + dz))
                if not cand_list:
                    continue
                for c in cand_list:
                    d2 = _vdist2(target, c)
                    if d2 < best_d2:
                        best_d2 = d2
        if best_d2 == float("inf"):
            for c in vertices:
                d2 = _vdist2(target, c)
                if d2 < best_d2:
                    best_d2 = d2
        err = math.sqrt(best_d2)
        if err > max_err:
            max_err = err
    return max_err


def _make_symmetric_ring16(
    z: float,
    y_center: float,
    rx: float,
    ry_front: float,
    ry_back: float,
    *,
    y_offsets: dict[int, float] | None = None,
    x_offsets: dict[int, float] | None = None,
    z_offsets: dict[int, float] | None = None,
) -> list[Vec]:
    """Generate a 16-vertex bilaterally symmetric horizontal ring.

    Index 0 is front center (-Y), 4 is left (+X), 8 is back center (+Y), 12 is right (-X).
    Offsets may be specified for k in 0..8 and are automatically mirrored to k in 9..15.
    """
    pts: list[Vec] = [(0.0, 0.0, 0.0)] * 16
    for k in range(9):
        theta = -0.5 * math.pi + (2.0 * math.pi * k) / 16.0
        cx = math.cos(theta)
        sy = math.sin(theta)
        x = 0.0 if k in (0, 8) else rx * cx
        ry = ry_front if sy < 0.0 else ry_back
        y = y_center + ry * sy
        zk = z
        if x_offsets and k in x_offsets:
            x += x_offsets[k]
        if y_offsets and k in y_offsets:
            y += y_offsets[k]
        if z_offsets and k in z_offsets:
            zk += z_offsets[k]
        if k in (0, 8):
            x = 0.0
        pts[k] = (x, y, zk)
        if 1 <= k <= 7:
            pts[16 - k] = (-x, y, zk)
    return pts


def _limb_ring8_from_frame(
    center: Vec,
    u_axis: Vec,
    v_axis: Vec,
    ru: float,
    rv: float,
    angles: tuple[float, ...],
    *,
    rad_scale: tuple[float, ...] = (1.0,) * 8,
    offset_along: tuple[float, ...] = (0.0,) * 8,
    w_axis: Vec = (0.0, 0.0, 0.0),
) -> list[Vec]:
    ring: list[Vec] = []
    for j in range(8):
        ang = angles[j]
        ca = math.cos(ang) * ru * rad_scale[j]
        sa = math.sin(ang) * rv * rad_scale[j]
        ow = offset_along[j]
        ring.append((
            center[0] + u_axis[0] * ca + v_axis[0] * sa + w_axis[0] * ow,
            center[1] + u_axis[1] * ca + v_axis[1] * sa + w_axis[1] * ow,
            center[2] + u_axis[2] * ca + v_axis[2] * sa + w_axis[2] * ow,
        ))
    return ring


def build_seamless_human_cage(
    *,
    height: float = 1.74,
    build: float = 0.45,
    head_size: float = 1.0,
    shoulder_width: float = 1.0,
    face_params: dict[str, float] | None = None,
    age: float = 30.0,
) -> tuple[PolyMesh, dict[str, Any]]:
    """Build a single connected, watertight, manifold, outward-oriented quad cage for a full human.

    Coordinate convention:
    - +Z up (exact ground z = 0.0, crown z = height)
    - -Y forward (character faces -Y, toes point toward -Y)
    - +X character's left, -X character's right (exact bilateral X-symmetry)
    """
    h = max(0.5, float(height))
    bld = _clamp(float(build), 0.0, 1.0)
    hs = _clamp(float(head_size), 0.72, 1.32)
    sw = _clamp(float(shoulder_width), 0.72, 1.38)
    age_c = _clamp(float(age), 12.0, 90.0)
    fp = face_params or {}

    def _fscale(key: str, gain: float = 0.30) -> float:
        raw = float(fp.get(key, 1.0))
        return _clamp(1.0 + gain * (raw - 1.0), 0.62, 1.48)

    # Anatomical proportions (7.5-head canon at head_size=1.0).
    head_h = (h / 7.5) * hs
    crown_z = h
    chin_z = crown_z - head_h
    # Scale body vertical coordinates smoothly beneath neck so head_size variations never invert rings.
    ref_chin = h * (1.0 - 1.0 / 7.5)
    body_z_scale = (chin_z - 0.032 * h) / max(1e-6, ref_chin - 0.032 * h)

    def _bz(frac: float) -> float:
        return 0.032 * h + (frac * h - 0.032 * h) * body_z_scale

    # Build/age modulation.
    bulk = 0.80 + 0.44 * bld
    limb_bulk = 0.84 + 0.36 * bld
    age_norm = (age_c - 30.0) / 60.0  # -0.3 .. +1.0
    waist_age = 1.0 + 0.05 * max(0.0, age_norm)

    # Facial proportion controls.
    jaw_w = _fscale("jaw_width", 0.38)
    cheek_w = _fscale("cheekbone_width", 0.38)
    nose_len = _fscale("nose_length", 0.42)
    nose_w = _fscale("nose_width", 0.38)
    chin_p = _fscale("chin_protrusion", 0.40)
    mouth_w = _fscale("mouth_width", 0.35)
    lip_full = _fscale("lip_fullness", 0.42)
    brow_p = _fscale("brow_ridge", 0.40)
    eye_depth = _fscale("eye_depth", 0.38)
    ear_sz = _fscale("ear_size", 0.40)
    head_w_s = _fscale("head_width", 0.32)
    head_d_s = _fscale("head_depth", 0.32)

    # Key vertical landmarks.
    z_ankle = _bz(0.050)
    z_knee = _bz(0.285)
    z_crotch = _bz(0.470)
    z_pelvis = _bz(0.495)
    z_hip = _bz(0.530)
    z_waist_low = _bz(0.585)
    z_waist = _bz(0.625)
    z_ribs = _bz(0.680)
    z_chest = _bz(0.732)
    z_sh_bot = _bz(0.768)
    z_sh_mid = _bz(0.804)
    z_sh_top = _bz(0.834)
    z_trap = _bz(0.848)
    z_neck_base = _bz(0.858)
    z_neck_mid = 0.5 * (z_neck_base + chin_z)

    z_mouth = chin_z + 0.235 * head_h
    z_nose = chin_z + 0.395 * head_h
    z_eye = chin_z + 0.525 * head_h
    z_brow = chin_z + 0.615 * head_h

    # Head reference dimensions.
    head_rx = 0.335 * head_h * head_w_s * (0.96 + 0.08 * bld)
    head_ry = 0.415 * head_h * head_d_s
    head_yc = -0.006 * h  # subtle forward head carriage

    # ------------------------------------------------------------------
    # 1. Central Column Rings (N = 16): Pelvis -> Torso -> Neck -> Head
    # ------------------------------------------------------------------
    hip_rx = 0.098 * h * bulk
    waist_rx = 0.082 * h * bulk * waist_age
    chest_rx = 0.104 * h * bulk * (0.65 + 0.35 * sw)
    sh_rx = 0.118 * h * (0.88 + 0.26 * bld) * sw
    neck_rx = 0.034 * h * (0.88 + 0.24 * bld) * (0.85 + 0.15 * hs)

    col_rings: list[list[Vec]] = []
    col_names: list[str] = []

    def _add_col_ring(name: str, ring: list[Vec]) -> int:
        idx = len(col_rings)
        col_names.append(name)
        col_rings.append(ring)
        return idx

    # Torso rings (0..9)
    _add_col_ring(
        "pelvis",
        _make_symmetric_ring16(
            z_pelvis,
            0.002 * h,
            hip_rx * 0.96,
            0.056 * h * bulk,
            0.068 * h * bulk,  # gluteal fullness
            y_offsets={0: 0.004 * h, 7: 0.006 * h, 8: -0.004 * h},
        ),
    )
    _add_col_ring(
        "hip",
        _make_symmetric_ring16(
            z_hip,
            0.000,
            hip_rx,
            0.060 * h * bulk,
            0.070 * h * bulk,
            y_offsets={7: 0.005 * h, 8: -0.004 * h},
        ),
    )
    _add_col_ring(
        "waist_low",
        _make_symmetric_ring16(
            z_waist_low,
            -0.003 * h,
            waist_rx * 1.05,
            0.058 * h * bulk * waist_age,
            0.056 * h * bulk,
            y_offsets={8: -0.006 * h},  # lumbar lordosis
        ),
    )
    _add_col_ring(
        "waist",
        _make_symmetric_ring16(
            z_waist,
            -0.004 * h,
            waist_rx,
            0.056 * h * bulk * waist_age,
            0.052 * h * bulk,
            y_offsets={8: -0.006 * h},
        ),
    )
    _add_col_ring(
        "ribs",
        _make_symmetric_ring16(
            z_ribs,
            -0.002 * h,
            chest_rx * 0.92,
            0.062 * h * bulk,
            0.058 * h * bulk,
            y_offsets={0: 0.002 * h, 8: -0.004 * h},
        ),
    )
    _add_col_ring(
        "chest",
        _make_symmetric_ring16(
            z_chest,
            0.000,
            chest_rx,
            0.069 * h * bulk,
            0.062 * h * bulk,
            y_offsets={0: 0.004 * h, 1: -0.007 * h, 2: -0.004 * h, 7: 0.005 * h, 8: -0.004 * h},
        ),
    )
    r_sh_bot = _add_col_ring(
        "sh_bot",
        _make_symmetric_ring16(
            z_sh_bot,
            0.001 * h,
            sh_rx * 0.96,
            0.064 * h * bulk,
            0.060 * h * bulk,
            y_offsets={0: 0.003 * h, 1: -0.005 * h, 6: 0.004 * h, 8: -0.003 * h},
        ),
    )
    r_sh_mid = _add_col_ring(
        "sh_mid",
        _make_symmetric_ring16(
            z_sh_mid,
            0.002 * h,
            sh_rx,
            0.056 * h * bulk,
            0.056 * h * bulk,
            y_offsets={0: 0.002 * h, 8: -0.002 * h},
        ),
    )
    r_sh_top = _add_col_ring(
        "sh_top",
        _make_symmetric_ring16(
            z_sh_top,
            0.002 * h,
            sh_rx * 0.90,
            0.044 * h * bulk,
            0.046 * h * bulk,
            z_offsets={3: -0.004 * h, 4: -0.007 * h, 5: -0.004 * h},
        ),
    )
    _add_col_ring(
        "trap",
        _make_symmetric_ring16(
            z_trap,
            0.000,
            neck_rx * 1.48,
            0.038 * h * bulk,
            0.040 * h * bulk,
            z_offsets={0: -0.005 * h, 4: -0.004 * h},
        ),
    )
    # Neck rings
    r_neck_base = _add_col_ring(
        "neck_base",
        _make_symmetric_ring16(
            z_neck_base,
            -0.002 * h,
            neck_rx * 1.04,
            neck_rx * 1.02,
            neck_rx * 1.06,
        ),
    )
    _add_col_ring(
        "neck_mid",
        _make_symmetric_ring16(
            z_neck_mid,
            -0.003 * h,
            neck_rx * 0.96,
            neck_rx * 0.95,
            neck_rx * 1.02,
        ),
    )

    # Head rings (sculpted chin, jaw, lips, nose, cheeks, eye sockets, brow, ears, cranium)
    r_chin_under = _add_col_ring(
        "chin_under",
        _make_symmetric_ring16(
            chin_z,
            head_yc + 0.04 * head_h,
            head_rx * 0.62 * jaw_w,
            head_ry * 0.72 * chin_p,
            head_ry * 0.56,
            z_offsets={0: 0.0, 1: 0.015 * head_h, 2: 0.045 * head_h, 3: 0.075 * head_h, 4: 0.095 * head_h, 5: 0.105 * head_h, 6: 0.105 * head_h, 7: 0.100 * head_h, 8: 0.095 * head_h},
            y_offsets={0: -0.025 * head_h * chin_p},
        ),
    )
    _add_col_ring(
        "chin_jaw",
        _make_symmetric_ring16(
            chin_z + 0.115 * head_h,
            head_yc,
            head_rx * 0.84 * jaw_w,
            head_ry * 0.92,
            head_ry * 0.76,
            y_offsets={
                0: -0.048 * head_h * chin_p,  # chin prominence
                1: -0.020 * head_h,
            },
            x_offsets={3: 0.022 * head_h * (jaw_w - 0.85)},  # mandibular angle
            z_offsets={5: 0.04 * head_h, 6: 0.05 * head_h, 7: 0.05 * head_h, 8: 0.05 * head_h},
        ),
    )
    r_mouth_low = _add_col_ring(
        "mouth_low",
        _make_symmetric_ring16(
            chin_z + 0.200 * head_h,
            head_yc,
            head_rx * 0.90 * (0.55 + 0.45 * jaw_w),
            head_ry * 0.96,
            head_ry * 0.86,
            y_offsets={
                0: -0.042 * head_h * lip_full,  # lower lip fullness
                1: -0.026 * head_h * lip_full,
                2: 0.012 * head_h,
            },
            x_offsets={1: 0.014 * head_h * (mouth_w - 1.0)},
        ),
    )
    r_mouth_part = _add_col_ring(
        "mouth_part",
        _make_symmetric_ring16(
            z_mouth,
            head_yc,
            head_rx * 0.93 * (0.60 + 0.40 * cheek_w),
            head_ry * 0.95,
            head_ry * 0.90,
            y_offsets={
                0: -0.008 * head_h,  # recessed lip parting line
                1: -0.004 * head_h,
                2: 0.010 * head_h,
            },
            x_offsets={1: 0.018 * head_h * (mouth_w - 1.0)},
        ),
    )
    _add_col_ring(
        "mouth_up",
        _make_symmetric_ring16(
            chin_z + 0.275 * head_h,
            head_yc,
            head_rx * 0.95 * (0.55 + 0.45 * cheek_w),
            head_ry * 0.97,
            head_ry * 0.93,
            y_offsets={
                0: -0.046 * head_h * lip_full,  # upper lip / Cupid's bow
                1: -0.026 * head_h * lip_full,
                2: -0.006 * head_h,
            },
            x_offsets={
                1: 0.014 * head_h * (mouth_w - 1.0),
                4: 0.020 * head_h * ear_sz,  # ear lobe start
            },
        ),
    )
    r_nose_base = _add_col_ring(
        "nose_base",
        _make_symmetric_ring16(
            chin_z + 0.345 * head_h,
            head_yc,
            head_rx * 0.98 * (0.50 + 0.50 * cheek_w),
            head_ry * 0.97,
            head_ry * 0.97,
            y_offsets={
                0: -0.048 * head_h * nose_len,  # nasal columella / base
                1: -0.036 * head_h * nose_w,    # nostril wings (alae)
                2: -0.016 * head_h * cheek_w,   # lower cheek prominence
                4: 0.016 * head_h,
            },
            x_offsets={
                1: 0.016 * head_h * (nose_w - 1.0),
                2: 0.024 * head_h * (cheek_w - 0.95),
                4: 0.045 * head_h * ear_sz,  # ear lower concha
            },
        ),
    )
    r_nose_tip = _add_col_ring(
        "nose_tip",
        _make_symmetric_ring16(
            z_nose,
            head_yc,
            head_rx * 1.00 * (0.45 + 0.55 * cheek_w),
            head_ry * 0.98,
            head_ry * 1.00,
            y_offsets={
                0: -0.105 * head_h * nose_len,  # sculpted nasal tip
                1: -0.024 * head_h * nose_w,
                2: -0.022 * head_h * cheek_w,   # zygomatic arch
                4: 0.020 * head_h,
            },
            x_offsets={
                2: 0.034 * head_h * (cheek_w - 0.92),
                3: 0.022 * head_h * (cheek_w - 0.95),
                4: 0.056 * head_h * ear_sz,  # ear helix peak
            },
        ),
    )
    r_eye_low = _add_col_ring(
        "eye_low",
        _make_symmetric_ring16(
            chin_z + 0.475 * head_h,
            head_yc,
            head_rx * 1.00 * (0.60 + 0.40 * cheek_w),
            head_ry * 0.97,
            head_ry * 1.02,
            y_offsets={
                0: -0.068 * head_h * nose_len,  # nasal bridge
                1: 0.028 * head_h * eye_depth,  # concave lower eye socket
                2: 0.008 * head_h * eye_depth,
                4: 0.018 * head_h,
            },
            x_offsets={
                2: 0.020 * head_h * (cheek_w - 0.95),
                4: 0.044 * head_h * ear_sz,  # upper ear helix
            },
        ),
    )
    r_eye_mid = _add_col_ring(
        "eye_mid",
        _make_symmetric_ring16(
            z_eye,
            head_yc,
            head_rx * 1.00,
            head_ry * 0.96,
            head_ry * 1.03,
            y_offsets={
                0: -0.040 * head_h * nose_len,  # nasion / upper nose bridge
                1: 0.046 * head_h * eye_depth,  # deepest orbital eye socket recess
                2: 0.016 * head_h * eye_depth,
                4: 0.010 * head_h,
            },
            x_offsets={4: 0.018 * head_h * ear_sz},
        ),
    )
    r_brow = _add_col_ring(
        "brow",
        _make_symmetric_ring16(
            z_brow,
            head_yc,
            head_rx * 1.01,
            head_ry * 0.98,
            head_ry * 1.04,
            y_offsets={
                0: -0.042 * head_h * brow_p,  # glabella / brow overhang
                1: -0.036 * head_h * brow_p,  # supraorbital brow ridge
                2: -0.020 * head_h * brow_p,
            },
        ),
    )
    _add_col_ring(
        "forehead",
        _make_symmetric_ring16(
            chin_z + 0.765 * head_h,
            head_yc + 0.02 * head_h,
            head_rx * 0.97,
            head_ry * 0.93,
            head_ry * 1.01,
        ),
    )
    _add_col_ring(
        "cranium_high",
        _make_symmetric_ring16(
            chin_z + 0.910 * head_h,
            head_yc + 0.04 * head_h,
            head_rx * 0.72,
            head_ry * 0.72,
            head_ry * 0.78,
        ),
    )
    r_crown_inner = _add_col_ring(
        "crown_inner",
        _make_symmetric_ring16(
            chin_z + 0.982 * head_h,
            head_yc + 0.05 * head_h,
            head_rx * 0.30,
            head_ry * 0.30,
            head_ry * 0.32,
        ),
    )

    # ------------------------------------------------------------------
    # 2. Allocate Central Column Vertices, Faces, and Perineum Bridge
    # ------------------------------------------------------------------
    vertices: list[Vec] = []
    faces: list[tuple[int, ...]] = []
    edge_creases: dict[EdgeKey, float] = {}
    seam_edges: set[EdgeKey] = set()

    n_col = len(col_rings)
    col_vid: list[list[int]] = []
    for ring in col_rings:
        row: list[int] = []
        for p in ring:
            row.append(len(vertices))
            vertices.append(p)
        col_vid.append(row)

    # Crown pole vertex at exact height.
    crown_pole_vid = len(vertices)
    vertices.append((0.0, head_yc + 0.05 * head_h, crown_z))

    # Central column side quads, omitting left (k=3,4) and right (k=11,12) 2x2 shoulder ports.
    skip_quads = {
        (r_sh_bot, 3), (r_sh_bot, 4), (r_sh_mid, 3), (r_sh_mid, 4),
        (r_sh_bot, 11), (r_sh_bot, 12), (r_sh_mid, 11), (r_sh_mid, 12),
    }
    for r in range(n_col - 1):
        for k in range(16):
            if (r, k) in skip_quads:
                continue
            kn = (k + 1) % 16
            faces.append((col_vid[r][k], col_vid[r][kn], col_vid[r + 1][kn], col_vid[r + 1][k]))
        # Back centerline seam edge (k = 8).
        seam_edges.add(_ek(col_vid[r][8], col_vid[r + 1][8]))

    # Crown triangle fan (outward +Z).
    top_row = col_vid[r_crown_inner]
    for k in range(16):
        kn = (k + 1) % 16
        faces.append((top_row[k], top_row[kn], crown_pole_vid))

    # Facial semi-sharp creases (mouth parting, nose bridge/tip, eye rim, brow).
    # Mouth parting crease along front lip line.
    for u, v in (
        (col_vid[r_mouth_part][15], col_vid[r_mouth_part][0]),
        (col_vid[r_mouth_part][0], col_vid[r_mouth_part][1]),
    ):
        edge_creases[_ek(u, v)] = 1.5
    # Subtle lower lip & nose ridge creases.
    edge_creases[_ek(col_vid[r_nose_base][0], col_vid[r_nose_tip][0])] = 1.2
    edge_creases[_ek(col_vid[r_nose_tip][0], col_vid[r_eye_low][0])] = 1.1
    # Orbital lower/upper rim subtle creases.
    for k_side in (1, 15):
        edge_creases[_ek(col_vid[r_eye_low][k_side], col_vid[r_eye_mid][k_side])] = 0.8
        edge_creases[_ek(col_vid[r_eye_mid][k_side], col_vid[r_brow][k_side])] = 0.9

    # Perineum 4-quad bridge closing crotch between left & right thigh openings.
    w_crotch = 0.015 * h * (0.90 + 0.18 * bld)
    y_crotch = 0.008 * h
    c_mid_vid = len(vertices)
    vertices.append((0.0, y_crotch, z_crotch))
    c_l_vid = len(vertices)
    vertices.append((w_crotch, y_crotch, z_crotch))
    c_r_vid = len(vertices)
    vertices.append((-w_crotch, y_crotch, z_crotch))

    p0 = col_vid[0]
    # Exact outward (-Z) saddle quads cancelling torso ring-0 edges (0->1, 7->8, 15->0, 8->9).
    faces.append((p0[1], p0[0], c_mid_vid, c_l_vid))
    faces.append((c_l_vid, c_mid_vid, p0[8], p0[7]))
    faces.append((p0[0], p0[15], c_r_vid, c_mid_vid))
    faces.append((c_mid_vid, c_r_vid, p0[9], p0[8]))

    # ------------------------------------------------------------------
    # 3. Left & Right Arm Extrusions (Manifold 8-Vertex Shoulder Loops)
    # ------------------------------------------------------------------
    l_arm_0 = [
        col_vid[r_sh_bot][3],  # 0: front-bottom
        col_vid[r_sh_bot][4],  # 1: bottom (armpit)
        col_vid[r_sh_bot][5],  # 2: back-bottom
        col_vid[r_sh_mid][5],  # 3: back (rear deltoid)
        col_vid[r_sh_top][5],  # 4: back-top
        col_vid[r_sh_top][4],  # 5: top (acromion)
        col_vid[r_sh_top][3],  # 6: front-top
        col_vid[r_sh_mid][3],  # 7: front (front deltoid)
    ]
    r_arm_0 = [
        col_vid[r_sh_bot][11],  # mirror of L[2]
        col_vid[r_sh_bot][12],  # mirror of L[1]
        col_vid[r_sh_bot][13],  # mirror of L[0]
        col_vid[r_sh_mid][13],  # mirror of L[7]
        col_vid[r_sh_top][13],  # mirror of L[6]
        col_vid[r_sh_top][12],  # mirror of L[5]
        col_vid[r_sh_top][11],  # mirror of L[4]
        col_vid[r_sh_mid][11],  # mirror of L[3]
    ]

    # Shoulder port center & anatomical arm trajectory (relaxed A-pose, zero thigh intersection).
    sh_center_l = (
        sum(vertices[vi][0] for vi in l_arm_0) / 8.0,
        sum(vertices[vi][1] for vi in l_arm_0) / 8.0,
        sum(vertices[vi][2] for vi in l_arm_0) / 8.0,
    )
    arm_len_upper = 0.175 * h
    arm_len_fore = 0.155 * h
    hand_len = 0.095 * h
    # A-pose angles (clear of hips even at build=1.0).
    a_pose_out = 0.64 + 0.08 * bld  # outward x component
    a_pose_down = math.sqrt(max(0.1, 1.0 - a_pose_out * a_pose_out))

    p_sh_l = (sh_center_l[0] + 0.020 * h, sh_center_l[1] + 0.002 * h, sh_center_l[2] - 0.004 * h)
    p_elb_l = (
        p_sh_l[0] + arm_len_upper * a_pose_out,
        p_sh_l[1] + 0.012 * h,
        p_sh_l[2] - arm_len_upper * a_pose_down,
    )
    p_wri_l = (
        p_elb_l[0] + arm_len_fore * (a_pose_out * 0.78),
        p_elb_l[1] - 0.024 * h,  # natural slight forward elbow bend
        p_elb_l[2] - arm_len_fore * math.sqrt(max(0.1, 1.0 - (a_pose_out * 0.78) ** 2)),
    )
    p_palm_l = (
        p_wri_l[0] + hand_len * 0.42 * a_pose_out,
        p_wri_l[1] - 0.016 * h,
        p_wri_l[2] - hand_len * 0.45,
    )
    p_tip_l = (
        p_wri_l[0] + hand_len * 0.68 * a_pose_out,
        p_wri_l[1] - 0.026 * h,
        p_wri_l[2] - hand_len * 0.92,
    )

    arm_stations: list[tuple[Vec, float, float, tuple[float, ...]]] = [
        # (center, radius_fb (Y), radius_ud (Z-perp), per-index scale for sculpting)
        (
            _vlerp(p_sh_l, p_elb_l, 0.22),
            0.035 * h * limb_bulk,
            0.038 * h * limb_bulk,
            (1.0, 0.92, 1.0, 1.04, 1.08, 1.12, 1.06, 1.02),  # deltoid cap
        ),
        (
            _vlerp(p_sh_l, p_elb_l, 0.58),
            0.031 * h * limb_bulk,
            0.033 * h * limb_bulk,
            (1.0, 0.96, 1.0, 1.03, 1.0, 1.04, 1.0, 1.03),  # biceps/triceps
        ),
        (
            p_elb_l,
            0.027 * h * limb_bulk,
            0.028 * h * limb_bulk,
            (0.98, 0.96, 1.02, 1.06, 1.0, 0.98, 0.98, 0.96),  # elbow
        ),
        (
            _vlerp(p_elb_l, p_wri_l, 0.36),
            0.026 * h * limb_bulk,
            0.027 * h * limb_bulk,
            (1.0,) * 8,  # upper forearm
        ),
        (
            _vlerp(p_elb_l, p_wri_l, 0.72),
            0.021 * h * limb_bulk,
            0.022 * h * limb_bulk,
            (1.0,) * 8,  # lower forearm
        ),
        (
            p_wri_l,
            0.017 * h * limb_bulk,
            0.015 * h * limb_bulk,
            (1.0,) * 8,  # wrist
        ),
        (
            p_palm_l,
            0.025 * h * limb_bulk,
            0.013 * h * limb_bulk,
            # Palm flattens radially, slight thumb prominence on front (j=6,7,0)
            (1.05, 0.92, 0.95, 0.98, 0.98, 1.05, 1.18, 1.24),
        ),
        (
            _vlerp(p_palm_l, p_tip_l, 0.55),
            0.023 * h * limb_bulk,
            0.010 * h * limb_bulk,
            (1.0, 0.92, 0.96, 0.98, 0.98, 1.0, 1.02, 1.02),  # fingers mid
        ),
        (
            p_tip_l,
            0.015 * h * limb_bulk,
            0.007 * h * limb_bulk,
            (0.95, 0.88, 0.95, 1.0, 0.95, 0.88, 0.95, 1.0),  # fingertip rim
        ),
    ]

    # Angles matching L_arm_0 order:
    # 0: front-bot, 1: bot, 2: back-bot, 3: back, 4: back-top, 5: top, 6: front-top, 7: front
    # With u_axis ~ +Y (back) and v_axis ~ +Z (top):
    arm_angles = (
        -0.75 * math.pi,  # 0: (-u, -v) front-bottom
        -0.50 * math.pi,  # 1: (0, -v) bottom
        -0.25 * math.pi,  # 2: (+u, -v) back-bottom
        0.00 * math.pi,   # 3: (+u, 0) back
        0.25 * math.pi,   # 4: (+u, +v) back-top
        0.50 * math.pi,   # 5: (0, +v) top
        0.75 * math.pi,   # 6: (-u, +v) front-top
        1.00 * math.pi,   # 7: (-u, 0) front
    )

    l_arm_rings: list[list[int]] = [l_arm_0]
    r_arm_rings: list[list[int]] = [r_arm_0]
    arm_centers = [sh_center_l] + [st[0] for st in arm_stations]

    for si, (ctr, r_fb, r_ud, r_sc) in enumerate(arm_stations):
        prev_c = arm_centers[si]
        next_c = arm_centers[si + 2] if (si + 2) < len(arm_centers) else ctr
        tangent = _vnorm(_vsub(next_c, prev_c), fallback=(1.0, 0.0, -1.0))
        # Local u_axis points toward +Y (back), orthogonalized against arm axis.
        u_raw = _vsub((0.0, 1.0, 0.0), _vscale(tangent, _vdot((0.0, 1.0, 0.0), tangent)))
        u_ax = _vnorm(u_raw, fallback=(0.0, 1.0, 0.0))
        # v_axis = tangent x u_ax -> check: (+X) x (+Y) = +Z (top!).
        v_ax = _vnorm(_vcross(tangent, u_ax), fallback=(0.0, 0.0, 1.0))

        pts_l = _limb_ring8_from_frame(ctr, u_ax, v_ax, r_fb, r_ud, arm_angles, rad_scale=r_sc)
        l_ids: list[int] = []
        r_ids: list[int] = [0] * 8
        for j in range(8):
            pl = pts_l[j]
            lid = len(vertices)
            vertices.append(pl)
            l_ids.append(lid)
            rid = len(vertices)
            vertices.append((-pl[0], pl[1], pl[2]))
            r_ids[(2 - j) % 8] = rid
        l_arm_rings.append(l_ids)
        r_arm_rings.append(r_ids)

    # Connect arm rings and apply exact 3-quad all-quad fingertip caps.
    for arm_rings in (l_arm_rings, r_arm_rings):
        for s in range(len(arm_rings) - 1):
            ra = arm_rings[s]
            rb = arm_rings[s + 1]
            for j in range(8):
                jn = (j + 1) % 8
                faces.append((ra[j], ra[jn], rb[jn], rb[j]))

    le = l_arm_rings[-1]
    faces.append((le[0], le[1], le[2], le[7]))
    faces.append((le[7], le[2], le[3], le[6]))
    faces.append((le[6], le[3], le[4], le[5]))

    re = r_arm_rings[-1]
    faces.append((re[3], re[0], re[1], re[2]))
    faces.append((re[4], re[7], re[0], re[3]))
    faces.append((re[5], re[6], re[7], re[4]))

    # ------------------------------------------------------------------
    # 4. Left & Right Leg + Sculpted Flat-Sole Foot Extrusions (8-Vertex Loops)
    # ------------------------------------------------------------------
    l_leg_0 = [
        p0[7],    # 0: back-inner
        p0[6],    # 1: back-outer
        p0[5],    # 2: outer-back
        p0[4],    # 3: outer hip (+X)
        p0[3],    # 4: outer-front
        p0[2],    # 5: front-outer
        p0[1],    # 6: front-inner
        c_l_vid,  # 7: inner thigh (perineum left)
    ]
    r_leg_0 = [
        p0[9],    # 0: mirror of L[0]
        c_r_vid,  # 1: mirror of L[7]
        p0[15],   # 2: mirror of L[6]
        p0[14],   # 3: mirror of L[5]
        p0[13],   # 4: mirror of L[4]
        p0[12],   # 5: mirror of L[3]
        p0[11],   # 6: mirror of L[2]
        p0[10],   # 7: mirror of L[1]
    ]

    # Angles in XY plane (u = +X, v = +Y) matching L_leg_0 order:
    # 0: back-inner (+Y,-X), 1: back-outer (+Y,+X), 2: outer-back, 3: outer (+X),
    # 4: outer-front, 5: front-outer (-Y,+X), 6: front-inner (-Y,-X), 7: inner (-X)
    leg_angles = (
        0.62 * math.pi,   # 0: back-inner
        0.38 * math.pi,   # 1: back-outer
        0.16 * math.pi,   # 2: outer-back
        0.00 * math.pi,   # 3: outer (+X)
        -0.18 * math.pi,  # 4: outer-front
        -0.38 * math.pi,  # 5: front-outer
        -0.62 * math.pi,  # 6: front-inner
        1.00 * math.pi,   # 7: inner (-X)
    )

    hip_x = 0.056 * h * (0.90 + 0.18 * bld)
    knee_x = 0.052 * h * (0.92 + 0.14 * bld)
    ankle_x = 0.054 * h * (0.94 + 0.10 * bld)

    leg_stations: list[tuple[Vec, float, float, tuple[float, ...]]] = [
        # (center, rx, ry, per-index scale)
        ((hip_x, 0.004 * h, _bz(0.430)), 0.044 * h * limb_bulk, 0.048 * h * limb_bulk, (1.04, 1.06, 1.02, 1.02, 1.0, 1.04, 1.0, 0.94)),
        ((0.5 * (hip_x + knee_x), 0.001 * h, _bz(0.360)), 0.039 * h * limb_bulk, 0.042 * h * limb_bulk, (1.0, 1.02, 1.0, 1.0, 1.02, 1.05, 1.02, 0.96)),
        ((knee_x, -0.004 * h, z_knee), 0.032 * h * limb_bulk, 0.034 * h * limb_bulk, (0.96, 0.96, 0.98, 1.0, 1.02, 1.05, 1.02, 0.98)),
        ((knee_x, 0.004 * h, _bz(0.215)), 0.033 * h * limb_bulk, 0.036 * h * limb_bulk, (1.08, 1.12, 1.05, 1.0, 0.96, 0.96, 0.96, 0.98)),  # calf peak
        ((ankle_x, 0.004 * h, _bz(0.130)), 0.025 * h * limb_bulk, 0.028 * h * limb_bulk, (1.04, 1.04, 1.0, 0.98, 0.98, 1.0, 1.0, 0.98)),
        ((ankle_x, 0.002 * h, z_ankle), 0.021 * h * limb_bulk, 0.024 * h * limb_bulk, (1.02, 1.02, 1.0, 1.02, 1.0, 1.0, 1.0, 1.02)),
    ]

    l_leg_rings: list[list[int]] = [l_leg_0]
    r_leg_rings: list[list[int]] = [r_leg_0]

    for ctr, rx, ry, r_sc in leg_stations:
        pts_l = _limb_ring8_from_frame(ctr, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), rx, ry, leg_angles, rad_scale=r_sc)
        l_ids = []
        r_ids = [0] * 8
        for j in range(8):
            pl = pts_l[j]
            lid = len(vertices)
            vertices.append(pl)
            l_ids.append(lid)
            rid = len(vertices)
            vertices.append((-pl[0], pl[1], pl[2]))
            r_ids[(-j) % 8] = rid
        l_leg_rings.append(l_ids)
        r_leg_rings.append(r_ids)

    # Sculpted Foot (3 rings: upper heel/instep -> midfoot/toe-top -> flat sole perimeter at z = 0.0).
    # Toes extend forward toward -Y; heel sits at +Y; medial arch on inner side (j=7).
    foot_w = 0.027 * h * (0.90 + 0.18 * bld)
    foot_cx = ankle_x + 0.003 * h
    foot_rings_l: list[list[Vec]] = [
        # Ring A: upper heel / sloping instep
        [
            (foot_cx - 0.52 * foot_w, 0.036 * h, 0.028 * h),   # 0: heel inner
            (foot_cx + 0.56 * foot_w, 0.036 * h, 0.028 * h),   # 1: heel outer
            (foot_cx + 0.84 * foot_w, 0.010 * h, 0.026 * h),   # 2: outer back
            (foot_cx + 0.94 * foot_w, -0.024 * h, 0.024 * h),  # 3: outer mid
            (foot_cx + 0.88 * foot_w, -0.062 * h, 0.020 * h),  # 4: outer forefoot
            (foot_cx + 0.48 * foot_w, -0.088 * h, 0.018 * h),  # 5: front outer
            (foot_cx - 0.50 * foot_w, -0.090 * h, 0.019 * h),  # 6: front inner
            (foot_cx - 0.72 * foot_w, -0.022 * h, 0.028 * h),  # 7: medial arch high
        ],
        # Ring B: forefoot / toe box crown
        [
            (foot_cx - 0.54 * foot_w, 0.042 * h, 0.013 * h),   # 0: heel inner
            (foot_cx + 0.58 * foot_w, 0.042 * h, 0.013 * h),   # 1: heel outer
            (foot_cx + 0.88 * foot_w, 0.010 * h, 0.013 * h),   # 2: outer back
            (foot_cx + 1.00 * foot_w, -0.032 * h, 0.013 * h),  # 3: outer mid
            (foot_cx + 0.96 * foot_w, -0.084 * h, 0.012 * h),  # 4: outer toe box
            (foot_cx + 0.52 * foot_w, -0.118 * h, 0.011 * h),  # 5: toes outer
            (foot_cx - 0.54 * foot_w, -0.124 * h, 0.012 * h),  # 6: big toe inner
            (foot_cx - 0.74 * foot_w, -0.030 * h, 0.015 * h),  # 7: medial arch
        ],
        # Ring C: exact flat sole perimeter sitting strictly at z = 0.0
        [
            (foot_cx - 0.48 * foot_w, 0.038 * h, 0.0),   # 0: heel sole inner
            (foot_cx + 0.52 * foot_w, 0.038 * h, 0.0),   # 1: heel sole outer
            (foot_cx + 0.82 * foot_w, 0.008 * h, 0.0),   # 2: outer sole back
            (foot_cx + 0.96 * foot_w, -0.034 * h, 0.0),  # 3: outer sole mid
            (foot_cx + 0.92 * foot_w, -0.086 * h, 0.0),  # 4: outer ball
            (foot_cx + 0.48 * foot_w, -0.118 * h, 0.0),  # 5: toes outer sole
            (foot_cx - 0.52 * foot_w, -0.124 * h, 0.0),  # 6: big toe sole
            (foot_cx - 0.66 * foot_w, -0.032 * h, 0.0),  # 7: medial sole arch
        ],
    ]

    for ring_pts in foot_rings_l:
        l_ids = []
        r_ids = [0] * 8
        for j in range(8):
            pl = ring_pts[j]
            lid = len(vertices)
            vertices.append(pl)
            l_ids.append(lid)
            rid = len(vertices)
            vertices.append((-pl[0], pl[1], pl[2]))
            r_ids[(-j) % 8] = rid
        l_leg_rings.append(l_ids)
        r_leg_rings.append(r_ids)

    # Connect leg & foot rings.
    for leg_rings in (l_leg_rings, r_leg_rings):
        for s in range(len(leg_rings) - 1):
            ra = leg_rings[s]
            rb = leg_rings[s + 1]
            for j in range(8):
                jn = (j + 1) % 8
                faces.append((ra[j], ra[jn], rb[jn], rb[j]))

    # Exact 3-quad flat sole caps at z = 0.0 (heel, midfoot, forefoot) + plantar crease = 2.5
    # so soles remain flat and grounded at z = 0.0 through subdivision levels 0, 1, 2.
    ls = l_leg_rings[-1]
    faces.append((ls[0], ls[1], ls[2], ls[7]))
    faces.append((ls[7], ls[2], ls[3], ls[6]))
    faces.append((ls[6], ls[3], ls[4], ls[5]))
    for j in range(8):
        edge_creases[_ek(ls[j], ls[(j + 1) % 8])] = 2.5

    rs = r_leg_rings[-1]
    faces.append((rs[1], rs[6], rs[7], rs[0]))
    faces.append((rs[2], rs[5], rs[6], rs[1]))
    faces.append((rs[3], rs[4], rs[5], rs[2]))
    for j in range(8):
        edge_creases[_ek(rs[j], rs[(j + 1) % 8])] = 2.5

    # ------------------------------------------------------------------
    # 5. Deterministic High-Face-Density UV Mapping (all in [0, 1]^2)
    # ------------------------------------------------------------------
    # Region layout:
    # - Head/face (z >= neck_base): v in [0.56, 0.98], u in [0.10, 0.90] (42% of V for face detail)
    # - Torso/neck: v in [0.22, 0.56], u in [0.25, 0.75]
    # - Left/Right arms: u in [0.76, 0.98] / [0.02, 0.24], v in [0.24, 0.54]
    # - Left/Right legs/feet: v in [0.02, 0.22], u in [0.52, 0.96] / [0.04, 0.48]
    uvs: list[UV] = [(0.5, 0.5)] * len(vertices)

    # Central column base UVs (front k=0 centered at u=0.5, back seam at k=8).
    col_u_head = [0.50 + 0.40 * (k / 8.0) if k <= 8 else 0.50 - 0.40 * ((16 - k) / 8.0) for k in range(16)]
    col_u_torso = [0.50 + 0.24 * (k / 8.0) if k <= 8 else 0.50 - 0.24 * ((16 - k) / 8.0) for k in range(16)]

    # Duplicate UV indices for the back seam (k=8 on right-back side uses u_lo instead of u_hi).
    back_seam_uv_alt: dict[int, int] = {}
    for r in range(n_col):
        is_head = r >= r_neck_base
        if is_head:
            t_v = (r - r_neck_base) / max(1, (n_col - 1) - r_neck_base)
            v_c = 0.56 + 0.40 * t_v
            u_table = col_u_head
            u_alt = 0.10
        else:
            t_v = r / max(1, r_neck_base)
            v_c = 0.22 + 0.34 * t_v
            u_table = col_u_torso
            u_alt = 0.26
        for k in range(16):
            uvs[col_vid[r][k]] = (_clamp(u_table[k], 0.0, 1.0), _clamp(v_c, 0.0, 1.0))
        alt_idx = len(uvs)
        uvs.append((u_alt, _clamp(v_c, 0.0, 1.0)))
        back_seam_uv_alt[col_vid[r][8]] = alt_idx

    uvs[crown_pole_vid] = (0.50, 0.98)
    uvs[c_mid_vid] = (0.50, 0.21)
    uvs[c_l_vid] = (0.53, 0.21)
    uvs[c_r_vid] = (0.47, 0.21)

    # Arm UVs.
    n_arm = len(l_arm_rings)
    for s in range(1, n_arm):
        t = s / max(1, n_arm - 1)
        v_c = 0.52 - 0.26 * t
        for j in range(8):
            u_l = 0.77 + 0.20 * (j / 7.0)
            u_r = 0.23 - 0.20 * (j / 7.0)
            uvs[l_arm_rings[s][j]] = (u_l, v_c)
            uvs[r_arm_rings[s][(2 - j) % 8]] = (u_r, v_c)

    # Leg & Foot UVs.
    n_leg = len(l_leg_rings)
    for s in range(1, n_leg):
        t = s / max(1, n_leg - 1)
        v_c = 0.21 - 0.19 * t
        for j in range(8):
            u_l = 0.53 + 0.42 * (j / 7.0)
            u_r = 0.47 - 0.42 * (j / 7.0)
            uvs[l_leg_rings[s][j]] = (u_l, v_c)
            uvs[r_leg_rings[s][(-j) % 8]] = (u_r, v_c)

    # Face-varying UV indices (cleanly splitting the back seam k=8->9 on the torso/head).
    right_side_vids = {col_vid[r][k] for r in range(n_col) for k in range(9, 16)}
    face_uvs: list[tuple[int, ...]] = []
    for face in faces:
        uses_right = any(vi in right_side_vids for vi in face)
        if uses_right:
            face_uvs.append(tuple(back_seam_uv_alt.get(vi, vi) for vi in face))
        else:
            face_uvs.append(face)

    # ------------------------------------------------------------------
    # 6. Build PolyMesh, Compact Unused Port Centers, Orient, Ground & Scale
    # ------------------------------------------------------------------
    poly = PolyMesh(
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        face_uvs=face_uvs,
        edge_creases=edge_creases,
        seam_edges=seam_edges,
        kind="human-cage",
    )
    poly = _compact_poly_vertices(poly)
    _orient_poly_outward(poly)

    # Exact grounding (min z == 0.0) and exact height scaling (max z == height).
    z_min = min(v[2] for v in poly.vertices)
    z_max = max(v[2] for v in poly.vertices)
    z_span = max(1e-9, z_max - z_min)
    z_scale = h / z_span

    def _xform(p: Vec) -> Vec:
        return (p[0] * z_scale, p[1] * z_scale, (p[2] - z_min) * z_scale)

    poly.vertices = [_xform(v) for v in poly.vertices]
    # Enforce exact 0.0 floor for sole vertices (eliminates floating-point 1e-16 noise).
    poly.vertices = [
        (vx, vy, 0.0 if abs(vz) < 1e-9 else vz)
        for vx, vy, vz in poly.vertices
    ]
    poly.dims = _bbox_dims(poly.vertices)

    # ------------------------------------------------------------------
    # 7. Compute Anatomical Landmarks, Anchors & Quality Metadata
    # ------------------------------------------------------------------
    def _xz(z_val: float) -> float:
        return (z_val - z_min) * z_scale

    eye_r = 0.052 * head_h * z_scale
    eye_x = 0.145 * head_h * z_scale
    eye_y = (head_yc - head_ry * 0.86 + 0.020 * head_h * eye_depth) * z_scale
    eye_z_final = _xz(z_eye)

    nose_tip_pos = _xform(col_rings[r_nose_tip][0])
    mouth_center_pos = _xform(col_rings[r_mouth_part][0])
    ear_l_pos = _xform(col_rings[r_nose_tip][4])
    ear_r_pos = (-ear_l_pos[0], ear_l_pos[1], ear_l_pos[2])

    sh_l_pos = _xform(p_sh_l)
    elb_l_pos = _xform(p_elb_l)
    wri_l_pos = _xform(p_wri_l)
    hip_l_pos = _xform((hip_x, 0.0, z_hip))
    knee_l_pos = _xform((knee_x, -0.004 * h, z_knee))
    ankle_l_pos = _xform((ankle_x, 0.002 * h, z_ankle))

    chin_z_final = _xz(chin_z)
    crown_z_final = max(v[2] for v in poly.vertices)
    head_height_final = max(1e-6, crown_z_final - chin_z_final)
    head_center = (0.0, head_yc * z_scale, chin_z_final + 0.50 * head_height_final)
    head_radius = 0.50 * head_height_final

    sym_err = _compute_bilateral_symmetry_error(poly.vertices)

    landmarks_z: dict[str, float] = {
        "ground": 0.0,
        "ankle": round(_xz(z_ankle), 5),
        "knee": round(_xz(z_knee), 5),
        "crotch": round(_xz(z_crotch), 5),
        "hip": round(_xz(z_hip), 5),
        "waist": round(_xz(z_waist), 5),
        "chest": round(_xz(z_chest), 5),
        "shoulder": round(_xz(z_sh_mid), 5),
        "neck": round(_xz(z_neck_base), 5),
        "chin": round(chin_z_final, 5),
        "mouth": round(_xz(z_mouth), 5),
        "nose": round(_xz(z_nose), 5),
        "eye": round(eye_z_final, 5),
        "brow": round(_xz(z_brow), 5),
        "crown": round(crown_z_final, 5),
    }

    anchors: dict[str, Any] = {
        "head_center": head_center,
        "head_radius": head_radius,
        "eye_l": (eye_x, eye_y, eye_z_final),
        "eye_r": (-eye_x, eye_y, eye_z_final),
        "eye_radius": eye_r,
        "mouth_center": mouth_center_pos,
        "nose_tip": nose_tip_pos,
        "shoulder_l": sh_l_pos,
        "shoulder_r": (-sh_l_pos[0], sh_l_pos[1], sh_l_pos[2]),
        "elbow_l": elb_l_pos,
        "elbow_r": (-elb_l_pos[0], elb_l_pos[1], elb_l_pos[2]),
        "wrist_l": wri_l_pos,
        "wrist_r": (-wri_l_pos[0], wri_l_pos[1], wri_l_pos[2]),
        "hip_l": hip_l_pos,
        "hip_r": (-hip_l_pos[0], hip_l_pos[1], hip_l_pos[2]),
        "knee_l": knee_l_pos,
        "knee_r": (-knee_l_pos[0], knee_l_pos[1], knee_l_pos[2]),
        "ankle_l": ankle_l_pos,
        "ankle_r": (-ankle_l_pos[0], ankle_l_pos[1], ankle_l_pos[2]),
        "ear_l": ear_l_pos,
        "ear_r": ear_r_pos,
    }

    metadata: dict[str, Any] = {
        "landmarks_z": landmarks_z,
        "anchors": anchors,
        "head_to_body_ratio": crown_z_final / head_height_final,
        "bilateral_symmetry_error_m": sym_err,
    }
    return poly, metadata
