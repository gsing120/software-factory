"""Rattle Forge3D: 3D-without-Blender lane, clean-room MIT, stdlib only.

Inspiration only (researched 2026-12-20 via ``gh api``; no code copied):
  - wrong-nebula/sculta   33,616 stars, GPL-3.0  -> pipe DSL, semantic
    selectors, transactional snapshots, CSG. GPL: external engine only,
    never bundled or copied (same rule as mesh.py).
  - wrong-nebula/jolteon     285 stars, MIT      -> fast headless preview
    + strict render-proof invariants.
  - wrong-nebula/hullyeah    122 stars, dual MIT/Apache-2.0 (LICENSE file;
    GitHub API reports NOASSERTION) -> mesh conditioning: weld, degenerate
    removal, hole fill, decimation, normals.
  - wrong-nebula/bonedry     186 stars, MIT      -> auto-rig weights, pose,
    animation clips/keyframes, two-bone IK, contact-sheet stats.

This module is new glue + new algorithms on top of the existing lanes:
mesh.py (primitives, pipe DSL, STL/OBJ/GLB export, contract stats),
rigging.py (65-bone skeleton, geodesic weights, DQS posing) and,
optionally, render.py (full PBR rasterizer). CSG here is a real
voxel/SDF-grid boolean implemented from scratch in stdlib Python: it is
resolution-bound and blocky at the grid pitch, honestly not B-rep CSG.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .mesh import (
    Mesh,
    MeshPart,
    Tri,
    Vec,
    beveled_box_mesh,
    check_mesh_contract,
    compute_vertex_normals,
    eval_pipe,
    export_glb,
    export_obj,
    export_stl,
    mesh_stats,
    mirror_mesh,
    orient_outward,
    rotate_mesh,
    scale_mesh,
    shell_box_mesh,
    signed_volume,
    translate_mesh,
)
from .rigging import (
    Bone,
    PoseSpec,
    Skeleton,
    apply_pose_dqs,
    build_humanoid_skeleton,
    compute_geodesic_skin_weights,
    validate_skin_weights,
)

INSPIRATIONS: tuple[dict[str, Any], ...] = (
    {"repo": "wrong-nebula/sculta", "stars": 33616, "licence": "GPL-3.0",
     "role": "pipe DSL, semantic selectors, snapshots, CSG",
     "use": "inspiration only; external engine, never copied or bundled"},
    {"repo": "wrong-nebula/jolteon", "stars": 285, "licence": "MIT",
     "role": "headless renderer, strict render oracle",
     "use": "inspiration only; independent preview/proof implementation"},
    {"repo": "wrong-nebula/hullyeah", "stars": 122,
     "licence": "MIT OR Apache-2.0 (dual, per LICENSE; API: NOASSERTION)",
     "role": "mesh conditioning, decimation, LOD",
     "use": "inspiration only; independent cleanup implementation"},
    {"repo": "wrong-nebula/bonedry", "stars": 186, "licence": "MIT",
     "role": "rigging, kinematics, procedural animation",
     "use": "inspiration only; reuses this repo's rigging.py lane"},
)


def _clone(mesh: Mesh) -> Mesh:
    return Mesh(vertices=list(mesh.vertices), triangles=list(mesh.triangles),
                kind=mesh.kind, dims=mesh.dims)


def mesh_hash(mesh: Mesh) -> str:
    """Canonical SHA-256 of rounded vertex/triangle data (snapshot identity)."""
    h = hashlib.sha256()
    for x, y, z in mesh.vertices:
        h.update(f"{x:.9f},{y:.9f},{z:.9f};".encode())
    h.update(b"|")
    for a, b, c in mesh.triangles:
        h.update(f"{a},{b},{c};".encode())
    return h.hexdigest()


def _bounds(mesh: Mesh) -> tuple[Vec, Vec]:
    if not mesh.vertices:
        raise ValueError("mesh has no vertices")
    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


# ---------------------------------------------------------------------------
# Mesh cleanup / repair (Hullyeah-inspired conditioning)
# ---------------------------------------------------------------------------

def _weld_key(v: Vec, tol: float) -> tuple[int, int, int]:
    if tol <= 0.0:
        return (round(v[0] * 1e9), round(v[1] * 1e9), round(v[2] * 1e9))
    return (round(v[0] / tol), round(v[1] / tol), round(v[2] / tol))


def weld_vertices(mesh: Mesh, tol: float = 1e-6) -> Mesh:
    """Grid-quantized weld: vertices in the same tol cell merge to the first
    occurrence's exact position. O(V) hash; bench_forge3d proves identical
    output vs the naive O(V^2) scan with the same key semantics."""
    index: dict[tuple[int, int, int], int] = {}
    verts: list[Vec] = []
    remap: list[int] = []
    for v in mesh.vertices:
        key = _weld_key(v, tol)
        hit = index.get(key)
        if hit is None:
            hit = len(verts)
            index[key] = hit
            verts.append(v)
        remap.append(hit)
    tris = [(remap[a], remap[b], remap[c]) for a, b, c in mesh.triangles]
    return Mesh(vertices=verts, triangles=tris, kind=mesh.kind, dims=mesh.dims)


def _weld_vertices_naive(mesh: Mesh, tol: float = 1e-6) -> Mesh:
    keys: list[tuple[int, int, int]] = []
    verts: list[Vec] = []
    remap: list[int] = []
    for v in mesh.vertices:
        key = _weld_key(v, tol)
        hit = None
        for i, seen in enumerate(keys):
            if seen == key:
                hit = i
                break
        if hit is None:
            hit = len(verts)
            keys.append(key)
            verts.append(v)
        remap.append(hit)
    tris = [(remap[a], remap[b], remap[c]) for a, b, c in mesh.triangles]
    return Mesh(vertices=verts, triangles=tris, kind=mesh.kind, dims=mesh.dims)


def _tri_area2(mesh: Mesh, tri: Tri) -> float:
    a, b, c = (mesh.vertices[i] for i in tri)
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    return math.sqrt(cx * cx + cy * cy + cz * cz)


def remove_degenerate(mesh: Mesh, *, area_eps: float = 1e-12) -> tuple[Mesh, int]:
    kept: list[Tri] = []
    dropped = 0
    for tri in mesh.triangles:
        if len(set(tri)) < 3 or _tri_area2(mesh, tri) <= area_eps:
            dropped += 1
        else:
            kept.append(tri)
    return Mesh(list(mesh.vertices), kept, mesh.kind, mesh.dims), dropped


def remove_duplicate_faces(mesh: Mesh) -> tuple[Mesh, int]:
    seen: set[tuple[int, int, int]] = set()
    kept: list[Tri] = []
    dropped = 0
    for tri in mesh.triangles:
        key = tuple(sorted(tri))
        if key in seen:
            dropped += 1
        else:
            seen.add(key)
            kept.append(tri)
    return Mesh(list(mesh.vertices), kept, mesh.kind, mesh.dims), dropped


def compact_mesh(mesh: Mesh) -> tuple[Mesh, int]:
    used = sorted({i for tri in mesh.triangles for i in tri})
    remap = {old: new for new, old in enumerate(used)}
    verts = [mesh.vertices[i] for i in used]
    tris = [(remap[a], remap[b], remap[c]) for a, b, c in mesh.triangles]
    return Mesh(verts, tris, mesh.kind, mesh.dims), len(mesh.vertices) - len(verts)


def boundary_loops(mesh: Mesh) -> list[list[int]]:
    """Chain directed boundary edges (no reverse partner) into loops."""
    directed: set[tuple[int, int]] = set()
    for a, b, c in mesh.triangles:
        directed.update(((a, b), (b, c), (c, a)))
    nxt: dict[int, list[int]] = {}
    for u, v in directed:
        if (v, u) not in directed:
            nxt.setdefault(u, []).append(v)
    for ends in nxt.values():
        ends.sort()
    loops: list[list[int]] = []
    while nxt:
        start = min(nxt)
        loop = [start]
        cur = start
        while True:
            ends = nxt.get(cur)
            if not ends:
                break
            nxt_v = ends.pop(0)
            if not ends:
                del nxt[cur]
            if nxt_v == start:
                break
            loop.append(nxt_v)
            cur = nxt_v
            if len(loop) > len(mesh.vertices) + 2:
                break
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def fill_holes(mesh: Mesh) -> tuple[Mesh, dict[str, Any]]:
    """Fan-fill each boundary loop from its centroid. The hole faces traverse
    boundary edges in reverse, preserving outward orientation."""
    loops = boundary_loops(mesh)
    out = _clone(mesh)
    added = 0
    for loop in loops:
        cx = sum(out.vertices[i][0] for i in loop) / len(loop)
        cy = sum(out.vertices[i][1] for i in loop) / len(loop)
        cz = sum(out.vertices[i][2] for i in loop) / len(loop)
        centre = len(out.vertices)
        out.vertices.append((cx, cy, cz))
        for i, u in enumerate(loop):
            v = loop[(i + 1) % len(loop)]
            out.triangles.append((centre, v, u))
            added += 1
    stats = {"holes_found": len(loops),
             "hole_sizes": [len(loop) for loop in loops],
             "fill_triangles": added,
             "boundary_loops_after": len(boundary_loops(out))}
    return out, stats


def face_normals(mesh: Mesh) -> list[Vec]:
    out: list[Vec] = []
    for tri in mesh.triangles:
        a, b, c = (mesh.vertices[i] for i in tri)
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        out.append((nx / length, ny / length, nz / length) if length > 0 else (0.0, 0.0, 0.0))
    return out


def normals_report(mesh: Mesh) -> dict[str, Any]:
    vertex = compute_vertex_normals(mesh)
    face = face_normals(mesh)
    def unit_err(normals: list[Vec]) -> float:
        return max((abs(math.sqrt(x * x + y * y + z * z) - 1.0)
                    for x, y, z in normals if (x, y, z) != (0.0, 0.0, 0.0)),
                   default=0.0)
    return {"vertex_normals": len(vertex), "face_normals": len(face),
            "vertex_unit_error_max": unit_err(vertex),
            "face_unit_error_max": unit_err(face),
            "zero_face_normals": sum(1 for n in face if n == (0.0, 0.0, 0.0))}


def repair_mesh(mesh: Mesh, *, tol: float = 1e-6, fill: bool = True) -> tuple[Mesh, dict[str, Any]]:
    """Full conditioning pass with before/after stats (never mutates input)."""
    before = mesh_stats(mesh)
    work = weld_vertices(mesh, tol)
    welded_away = len(mesh.vertices) - len(work.vertices)
    work, degenerate = remove_degenerate(work)
    work, duplicates = remove_duplicate_faces(work)
    hole_stats: dict[str, Any] = {"holes_found": 0, "fill_triangles": 0}
    if fill:
        work, hole_stats = fill_holes(work)
    work, unused = compact_mesh(work)
    flipped = signed_volume(work) < 0.0
    if flipped:
        work = orient_outward(work)
    after = mesh_stats(work)
    report = {
        "before": before, "after": after,
        "vertices_welded_away": welded_away,
        "degenerate_removed": degenerate,
        "duplicate_faces_removed": duplicates,
        "unused_vertices_removed": unused,
        "holes": hole_stats,
        "winding_flipped_to_outward": flipped,
        "normals": normals_report(work),
        "watertight": after["watertight"],
        "contract": check_mesh_contract(work),
    }
    return work, report


def decimate(mesh: Mesh, *, target_triangles: int | None = None,
             ratio: float = 0.5) -> tuple[Mesh, dict[str, Any]]:
    """Vertex-clustering decimation (honestly not QEM): binary-search the
    grid pitch so the result lands at/under the triangle target, cluster
    vertices to cell centroids, drop degenerate/duplicate faces."""
    if not mesh.triangles:
        raise ValueError("cannot decimate an empty mesh")
    target = target_triangles if target_triangles is not None else max(
        4, int(len(mesh.triangles) * ratio))
    if target >= len(mesh.triangles):
        return _clone(mesh), {"target_triangles": target,
                               "triangles_before": len(mesh.triangles),
                               "triangles_after": len(mesh.triangles),
                               "method": "vertex-clustering", "pitch": 0.0}
    lo_b, hi_b = _bounds(mesh)
    diag = math.sqrt(sum((hi_b[i] - lo_b[i]) ** 2 for i in range(3))) or 1.0

    def clustered(pitch: float) -> Mesh:
        cells: dict[tuple[int, int, int], list[Vec]] = {}
        keys: list[tuple[int, int, int]] = []
        for v in mesh.vertices:
            key = tuple(int(math.floor((v[i] - lo_b[i]) / pitch)) for i in range(3))
            keys.append(key)  # type: ignore[arg-type]
            cells.setdefault(key, []).append(v)  # type: ignore[arg-type]
        ordered = sorted(cells)
        index = {key: i for i, key in enumerate(ordered)}
        verts = [tuple(sum(v[i] for v in cells[key]) / len(cells[key])
                       for i in range(3)) for key in ordered]
        tris = [(index[keys[a]], index[keys[b]], index[keys[c]])
                for a, b, c in mesh.triangles]
        out = Mesh(list(verts), tris, mesh.kind, mesh.dims)  # type: ignore[arg-type]
        out, _ = remove_degenerate(out)
        out, _ = remove_duplicate_faces(out)
        out, _ = compact_mesh(out)
        return out

    lo, hi = diag * 1e-5, diag
    best: Mesh | None = None
    best_pitch = hi
    for _ in range(28):
        mid = (lo + hi) / 2.0
        cand = clustered(mid)
        if len(cand.triangles) <= target:
            best, best_pitch = cand, mid
            hi = mid
        else:
            lo = mid
    if best is None:
        best, best_pitch = clustered(hi), hi
    if signed_volume(best) < 0.0:
        best = orient_outward(best)
    return best, {"target_triangles": target,
                  "triangles_before": len(mesh.triangles),
                  "triangles_after": len(best.triangles),
                  "vertices_after": len(best.vertices),
                  "method": "vertex-clustering (not QEM)",
                  "pitch": best_pitch,
                  "volume_before": round(abs(signed_volume(mesh)), 6),
                  "volume_after": round(abs(signed_volume(best)), 6)}


# ---------------------------------------------------------------------------
# Semantic selectors (Sculta-inspired; no fragile integer indices)
# ---------------------------------------------------------------------------

FACE_SELECTORS = ("top", "bottom", "sides", "front", "back", "left",
                  "right", "vertical", "horizontal", "all")
EDGE_SELECTORS = ("vertical", "horizontal", "top_rim", "bottom_rim",
                  "outer_rim", "boundary", "all")


def select_faces(mesh: Mesh, selector: str) -> dict[str, Any]:
    name = selector.strip().lower()
    if name not in FACE_SELECTORS:
        raise ValueError(f"unknown face selector {selector!r}; choose from {FACE_SELECTORS}")
    normals = face_normals(mesh)
    picked: list[int] = []
    for i, (nx, ny, nz) in enumerate(normals):
        keep = {
            "all": True,
            "top": nz >= 0.7,
            "bottom": nz <= -0.7,
            "sides": abs(nz) < 0.7,
            "vertical": abs(nz) < 0.7,
            "horizontal": abs(nz) >= 0.7,
            "front": ny <= -0.7,
            "back": ny >= 0.7,
            "left": nx >= 0.7,
            "right": nx <= -0.7,
        }[name]
        if keep:
            picked.append(i)
    area = sum(_tri_area2(mesh, mesh.triangles[i]) / 2.0 for i in picked)
    return {"selector": name, "kind": "faces", "indices": picked,
            "count": len(picked), "area": round(area, 6),
            "fraction": round(len(picked) / len(mesh.triangles), 6) if mesh.triangles else 0.0}


def select_edges(mesh: Mesh, selector: str) -> dict[str, Any]:
    name = selector.strip().lower()
    if name not in EDGE_SELECTORS:
        raise ValueError(f"unknown edge selector {selector!r}; choose from {EDGE_SELECTORS}")
    normals = face_normals(mesh)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(mesh.triangles):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(fi)

    def rim(want_top: bool) -> list[tuple[int, int]]:
        out = []
        for edge, faces in edge_faces.items():
            zs = [normals[f][2] for f in faces]
            has_cap = any(z >= 0.7 for z in zs) if want_top else any(z <= -0.7 for z in zs)
            has_side = any(abs(z) < 0.7 for z in zs)
            if has_cap and has_side:
                out.append(edge)
        return sorted(out)

    if name == "top_rim":
        picked = rim(True)
    elif name == "bottom_rim":
        picked = rim(False)
    elif name == "outer_rim":
        picked = sorted(set(rim(True)) | set(rim(False)))
    elif name == "boundary":
        picked = sorted(e for e, f in edge_faces.items() if len(f) == 1)
    elif name == "all":
        picked = sorted(edge_faces)
    else:
        picked = []
        for u, v in sorted(edge_faces):
            a, b = mesh.vertices[u], mesh.vertices[v]
            length = math.dist(a, b)
            verticality = abs(b[2] - a[2]) / length if length > 0 else 0.0
            if (name == "vertical" and verticality >= 0.7) or (
                    name == "horizontal" and verticality < 0.7):
                picked.append((u, v))
    total_len = sum(math.dist(mesh.vertices[u], mesh.vertices[v]) for u, v in picked)
    return {"selector": name, "kind": "edges", "edges": picked,
            "count": len(picked), "total_length": round(total_len, 6)}


def select(mesh: Mesh, selector: str) -> dict[str, Any]:
    """Dispatch: rim/boundary names are edges, the rest are faces."""
    name = selector.strip().lower()
    if name in ("top_rim", "bottom_rim", "outer_rim", "boundary"):
        return select_edges(mesh, name)
    return select_faces(mesh, name)


# ---------------------------------------------------------------------------
# Voxel / SDF-grid CSG (real boolean, resolution-bound, stdlib)
# ---------------------------------------------------------------------------

@dataclass
class VoxelGrid:
    origin: Vec            # min corner of cell (0,0,0)
    pitch: float
    dims: tuple[int, int, int]
    occupied: bytearray = field(default_factory=bytearray)

    def index(self, i: int, j: int, k: int) -> int:
        nx, ny, _ = self.dims
        return (k * ny + j) * nx + i

    def inside(self, i: int, j: int, k: int) -> bool:
        nx, ny, nz = self.dims
        if not (0 <= i < nx and 0 <= j < ny and 0 <= k < nz):
            return False
        return bool(self.occupied[self.index(i, j, k)])

    def count(self) -> int:
        return sum(self.occupied)

    def volume(self) -> float:
        return self.count() * self.pitch ** 3


def _grid_frame(meshes: Iterable[Mesh], resolution: int) -> tuple[Vec, float, tuple[int, int, int]]:
    if resolution < 4 or resolution > 96:
        raise ValueError(f"resolution must be in [4, 96], got {resolution}")
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for mesh in meshes:
        mlo, mhi = _bounds(mesh)
        for i in range(3):
            lo[i] = min(lo[i], mlo[i])
            hi[i] = max(hi[i], mhi[i])
    span = max(hi[i] - lo[i] for i in range(3))
    if span <= 0:
        raise ValueError("degenerate bounds for voxel grid")
    pitch = span / resolution
    origin = tuple(lo[i] - pitch for i in range(3))
    dims = tuple(int(math.ceil((hi[i] - lo[i]) / pitch)) + 2 for i in range(3))
    return origin, pitch, dims  # type: ignore[return-value]


def voxelize(mesh: Mesh, *, resolution: int = 24,
             frame: tuple[Vec, float, tuple[int, int, int]] | None = None) -> VoxelGrid:
    """Scanline occupancy: one +X ray per (y,z) row, fill between sorted
    ray/triangle crossings (even-odd). Cell centres decide occupancy."""
    origin, pitch, dims = frame or _grid_frame([mesh], resolution)
    nx, ny, nz = dims
    grid = VoxelGrid(origin=origin, pitch=pitch, dims=dims,
                     occupied=bytearray(nx * ny * nz))
    tris = [(mesh.vertices[a], mesh.vertices[b], mesh.vertices[c])
            for a, b, c in mesh.triangles]
    for k in range(nz):
        z = origin[2] + (k + 0.5) * pitch
        for j in range(ny):
            y = origin[1] + (j + 0.5) * pitch
            crossings: list[float] = []
            for a, b, c in tris:
                # Moeller-Trumbore with direction +X, origin far left.
                e1 = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                e2 = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
                # p = d x e2, d=(1,0,0) -> (0, -e2z, e2y)
                det = e1[1] * e2[2] - e1[2] * e2[1]
                if abs(det) < 1e-14:
                    continue
                inv = 1.0 / det
                ty, tz = y - a[1], z - a[2]
                u = (ty * e2[2] - tz * e2[1]) * inv
                if u < -1e-9 or u > 1.0 + 1e-9:
                    continue
                v = (e1[1] * tz - e1[2] * ty) * inv
                if v < -1e-9 or u + v > 1.0 + 1e-9:
                    continue
                crossings.append(a[0] + u * e1[0] + v * e2[0])
            crossings.sort()
            # Pair crossings into inside spans; drop near-duplicate hits
            # from shared edges so parity survives watertight input.
            spans: list[tuple[float, float]] = []
            deduped: list[float] = []
            for x in crossings:
                if not deduped or x - deduped[-1] > 1e-9:
                    deduped.append(x)
            for s in range(0, len(deduped) - 1, 2):
                spans.append((deduped[s], deduped[s + 1]))
            if not spans:
                continue
            for i in range(nx):
                x = origin[0] + (i + 0.5) * pitch
                if any(x0 <= x <= x1 for x0, x1 in spans):
                    grid.occupied[grid.index(i, j, k)] = 1
    return grid


def sdf_grid(grid: VoxelGrid) -> list[float]:
    """Signed distance (in pitch units, negative inside) via two-pass
    chamfer distance transform over the occupancy grid."""
    nx, ny, nz = grid.dims
    inf = float(nx + ny + nz)
    dist = [inf] * (nx * ny * nz)
    for idx, occ in enumerate(grid.occupied):
        # Seed: cells adjacent to the opposite phase start near the surface.
        i = idx % nx
        j = (idx // nx) % ny
        k = idx // (nx * ny)
        for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            if grid.inside(i + di, j + dj, k + dk) != bool(occ):
                dist[idx] = 0.5
                break
    neighbours = [(-1, 0, 0, 1.0), (0, -1, 0, 1.0), (0, 0, -1, 1.0),
                  (-1, -1, 0, 1.4142), (-1, 0, -1, 1.4142), (0, -1, -1, 1.4142),
                  (-1, 1, 0, 1.4142), (1, -1, 0, 1.4142)]
    for forward in (True, False):
        ks = range(nz) if forward else range(nz - 1, -1, -1)
        for k in ks:
            js = range(ny) if forward else range(ny - 1, -1, -1)
            for j in js:
                is_ = range(nx) if forward else range(nx - 1, -1, -1)
                for i in is_:
                    idx = grid.index(i, j, k)
                    best = dist[idx]
                    for di, dj, dk, w in neighbours:
                        si, sj, sk = (i + di, j + dj, k + dk) if forward else (i - di, j - dj, k - dk)
                        if 0 <= si < nx and 0 <= sj < ny and 0 <= sk < nz:
                            cand = dist[grid.index(si, sj, sk)] + w
                            if cand < best:
                                best = cand
                    dist[idx] = best
    return [(-d if occ else d) * grid.pitch
            for d, occ in zip(dist, grid.occupied)]


def grid_to_mesh(grid: VoxelGrid) -> Mesh:
    """Exposed-face surface extraction with shared corners: watertight for
    solid blobs, outward winding per face direction."""
    verts: list[Vec] = []
    corner_index: dict[tuple[int, int, int], int] = {}

    def corner(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        hit = corner_index.get(key)
        if hit is None:
            hit = len(verts)
            corner_index[key] = hit
            verts.append((grid.origin[0] + i * grid.pitch,
                          grid.origin[1] + j * grid.pitch,
                          grid.origin[2] + k * grid.pitch))
        return hit

    tris: list[Tri] = []
    nx, ny, nz = grid.dims
    # (di,dj,dk, quad corners relative to cell, outward winding)
    faces = [
        ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
        ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
    ]
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                if not grid.inside(i, j, k):
                    continue
                for (di, dj, dk), quad in faces:
                    if grid.inside(i + di, j + dj, k + dk):
                        continue
                    idx = [corner(i + q[0], j + q[1], k + q[2]) for q in quad]
                    tris.append((idx[0], idx[1], idx[2]))
                    tris.append((idx[0], idx[2], idx[3]))
    mesh = Mesh(vertices=verts, triangles=tris, kind="forge3d-csg")
    if mesh.triangles and signed_volume(mesh) < 0.0:
        mesh = orient_outward(mesh)
    return mesh


_CSG_OPS = ("union", "intersect", "cut", "difference", "xor")


def csg_boolean(a: Mesh, b: Mesh, op: str = "cut", *,
                resolution: int = 24) -> tuple[Mesh, dict[str, Any]]:
    """Boolean via shared voxel frame + SDF sign algebra
    (union=min, intersect=max, cut=max(a,-b), xor=sign mismatch)."""
    name = op.strip().lower()
    if name not in _CSG_OPS:
        raise ValueError(f"unknown CSG op {op!r}; choose from {_CSG_OPS}")
    frame = _grid_frame([a, b], resolution)
    grid_a = voxelize(a, frame=frame)
    grid_b = voxelize(b, frame=frame)
    sdf_a, sdf_b = sdf_grid(grid_a), sdf_grid(grid_b)
    out = VoxelGrid(origin=frame[0], pitch=frame[1], dims=frame[2],
                    occupied=bytearray(len(grid_a.occupied)))
    for idx in range(len(out.occupied)):
        sa, sb = sdf_a[idx], sdf_b[idx]
        if name == "union":
            value = min(sa, sb)
        elif name == "intersect":
            value = max(sa, sb)
        elif name in ("cut", "difference"):
            value = max(sa, -sb)
        else:
            value = -abs(sa) if (sa < 0) != (sb < 0) else abs(sa)
        out.occupied[idx] = 1 if value < 0 else 0
    mesh = grid_to_mesh(out)
    report = {
        "op": name, "resolution": resolution, "pitch": round(frame[1], 6),
        "grid_dims": list(frame[2]),
        "voxels_a": grid_a.count(), "voxels_b": grid_b.count(),
        "voxels_result": out.count(),
        "volume_a_voxel": round(grid_a.volume(), 6),
        "volume_b_voxel": round(grid_b.volume(), 6),
        "volume_result_voxel": round(out.volume(), 6),
        "volume_a_exact": round(abs(signed_volume(a)), 6),
        "volume_b_exact": round(abs(signed_volume(b)), 6),
        "result": mesh_stats(mesh) if mesh.triangles else None,
        "method": "voxel/SDF-grid boolean (resolution-bound, not B-rep)",
    }
    if not mesh.triangles:
        raise ValueError(f"CSG {name} produced an empty solid at resolution {resolution}")
    return mesh, report


# ---------------------------------------------------------------------------
# Transactional snapshots / undo (Sculta + BoneDry CoW-snapshot inspired)
# ---------------------------------------------------------------------------

@dataclass
class Snapshot:
    label: str
    mesh: Mesh
    digest: str
    stats: dict[str, Any]


class ForgeDocument:
    """Transactional mesh document: apply() rolls back on exception or on
    contract rejection; snapshots are content-hashed and diffable."""

    def __init__(self, mesh: Mesh, *, require_watertight: bool = False):
        self._current = _clone(mesh)
        self.require_watertight = require_watertight
        self._undo: list[Snapshot] = []
        self._redo: list[Snapshot] = []
        self._named: dict[str, Snapshot] = {}

    @property
    def mesh(self) -> Mesh:
        return _clone(self._current)

    def _snap(self, label: str) -> Snapshot:
        return Snapshot(label=label, mesh=_clone(self._current),
                        digest=mesh_hash(self._current),
                        stats=mesh_stats(self._current))

    def snapshot(self, label: str) -> dict[str, Any]:
        snap = self._snap(label)
        self._named[label] = snap
        return {"label": label, "sha256": snap.digest, "stats": snap.stats}

    def restore(self, label: str) -> dict[str, Any]:
        if label not in self._named:
            raise KeyError(f"no snapshot named {label!r}")
        self._undo.append(self._snap(f"before-restore:{label}"))
        self._redo.clear()
        self._current = _clone(self._named[label].mesh)
        return {"restored": label, "sha256": mesh_hash(self._current)}

    def apply(self, label: str, fn: Callable[[Mesh], Mesh]) -> dict[str, Any]:
        before = self._snap(label)
        try:
            candidate = fn(_clone(self._current))
            if not isinstance(candidate, Mesh) or not candidate.triangles:
                raise ValueError("operation returned an empty/non-mesh result")
            if self.require_watertight:
                verdict = check_mesh_contract(candidate)
                if verdict["verdict"] != "win":
                    raise ValueError(f"contract rejected: {verdict['reasons']}")
        except Exception:
            self._current = _clone(before.mesh)  # rollback, state untouched
            raise
        self._undo.append(before)
        self._redo.clear()
        self._current = _clone(candidate)
        return {"label": label, "sha256_before": before.digest,
                "sha256_after": mesh_hash(self._current),
                "stats": mesh_stats(self._current)}

    def undo(self) -> dict[str, Any]:
        if not self._undo:
            raise ValueError("nothing to undo")
        self._redo.append(self._snap("redo-point"))
        snap = self._undo.pop()
        self._current = _clone(snap.mesh)
        return {"undone_to": snap.label, "sha256": snap.digest}

    def redo(self) -> dict[str, Any]:
        if not self._redo:
            raise ValueError("nothing to redo")
        self._undo.append(self._snap("undo-point"))
        snap = self._redo.pop()
        self._current = _clone(snap.mesh)
        return {"redone_sha256": snap.digest}

    def history(self) -> dict[str, Any]:
        return {"undo_depth": len(self._undo), "redo_depth": len(self._redo),
                "snapshots": sorted(self._named),
                "current_sha256": mesh_hash(self._current)}

    def diff(self, label: str) -> dict[str, Any]:
        if label not in self._named:
            raise KeyError(f"no snapshot named {label!r}")
        old, new = self._named[label].stats, mesh_stats(self._current)
        return {"against": label,
                "vertices_delta": new["vertices"] - old["vertices"],
                "triangles_delta": new["triangles"] - old["triangles"],
                "volume_delta": round(new["volume"] - old["volume"], 6),
                "identical": mesh_hash(self._current) == self._named[label].digest}


# ---------------------------------------------------------------------------
# Pipe DSL extensions (on top of mesh.eval_pipe primitives/transforms)
# ---------------------------------------------------------------------------

def _split_top_level(pipe: str) -> list[str]:
    steps, depth, buf = [], 0, []
    for ch in pipe:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced parentheses in pipe {pipe!r}")
        if ch == "|" and depth == 0:
            steps.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        raise ValueError(f"unbalanced parentheses in pipe {pipe!r}")
    tail = "".join(buf).strip()
    if tail:
        steps.append(tail)
    return [s for s in steps if s]


_CALL = re.compile(r"^(\w+)\((.*)\)$", re.DOTALL)


def _float_args(text: str) -> list[float]:
    return [float(p.split("=", 1)[-1]) for p in text.split(",") if p.strip()]


def _deform(mesh: Mesh, fn: Callable[[Vec], Vec]) -> Mesh:
    return Mesh(vertices=[fn(v) for v in mesh.vertices],
                triangles=list(mesh.triangles), kind=mesh.kind, dims=mesh.dims)


def eval_forge_pipe(pipe: str) -> tuple[Mesh, dict[str, Any]]:
    """Extended pipe: base primitives/transforms delegate to eval_pipe;
    new steps: cut/union/intersect/xor(inner_pipe[, resolution]),
    weld(tol), cleanup, fill_holes, decimate(ratio), ground, center,
    normalize, twist(deg), taper(factor), bend(deg), snapshot-free.
    Example: box(2,2,2) | cut(cyl(0.5,3), 28) | cleanup | ground"""
    steps = _split_top_level(pipe)
    if not steps:
        raise ValueError("empty pipe")
    mesh: Mesh | None = None
    log: list[dict[str, Any]] = []
    for step in steps:
        match = _CALL.match(step)
        if match:
            name, arg_text = match.group(1).lower(), match.group(2).strip()
        elif re.fullmatch(r"\w+", step):
            name, arg_text = step.lower(), ""
        else:
            raise ValueError(f"cannot parse pipe step {step!r}; expected name(args)")
        if mesh is None:
            mesh = eval_pipe(step)  # primitive (or clear error) from mesh.py
            log.append({"step": step, "op": name, "triangles": len(mesh.triangles)})
            continue
        if name in _CSG_OPS:
            inner_steps = _split_top_level(arg_text)
            resolution = 24
            # Optional trailing bare integer = grid resolution.
            tail = inner_steps[-1].rsplit(",", 1)
            inner_pipe = arg_text
            if len(tail) == 2 and tail[1].strip().isdigit() and "(" not in tail[1]:
                inner_pipe = arg_text.rsplit(",", 1)[0]
                resolution = int(tail[1].strip())
            other, _ = eval_forge_pipe(inner_pipe)
            mesh, report = csg_boolean(mesh, other, name, resolution=resolution)
            log.append({"step": step, "op": name, "csg": report})
        elif name == "bevel" and mesh.kind == "box":
            args = _float_args(arg_text)
            mesh = beveled_box_mesh(*mesh.dims, args[0] if args else 0.1)
            log.append({"step": step, "op": name})
        elif name == "shell" and mesh.kind == "box":
            args = _float_args(arg_text)
            mesh = shell_box_mesh(*mesh.dims, args[0] if args else 0.05)
            log.append({"step": step, "op": name})
        elif name in ("translate", "move"):
            args = (_float_args(arg_text) + [0.0, 0.0, 0.0])[:3]
            mesh = translate_mesh(mesh, *args)
            log.append({"step": step, "op": name})
        elif name == "scale":
            args = _float_args(arg_text)
            xyz = (args * 3)[:3] if len(args) == 1 else (args + [1.0, 1.0, 1.0])[:3]
            mesh = scale_mesh(mesh, *xyz)
            log.append({"step": step, "op": name})
        elif name in ("rotate", "rot"):
            args = (_float_args(arg_text) + [0.0, 0.0, 0.0])[:3]
            mesh = rotate_mesh(mesh, *args)
            log.append({"step": step, "op": name})
        elif name == "mirror":
            mesh = mirror_mesh(mesh, arg_text.strip("'\" ").lower() or "x")
            log.append({"step": step, "op": name})
        elif name == "weld":
            args = _float_args(arg_text)
            mesh = weld_vertices(mesh, args[0] if args else 1e-6)
            log.append({"step": step, "op": name})
        elif name == "cleanup":
            mesh, report = repair_mesh(mesh)
            log.append({"step": step, "op": name, "repair": {
                k: report[k] for k in ("vertices_welded_away", "degenerate_removed",
                                       "duplicate_faces_removed", "watertight")}})
        elif name == "fill_holes":
            mesh, hole_stats = fill_holes(mesh)
            log.append({"step": step, "op": name, "holes": hole_stats})
        elif name == "decimate":
            args = _float_args(arg_text)
            mesh, report = decimate(mesh, ratio=args[0] if args else 0.5)
            log.append({"step": step, "op": name, "decimate": report})
        elif name == "ground":
            lo, _ = _bounds(mesh)
            mesh = translate_mesh(mesh, 0.0, 0.0, -lo[2])
            log.append({"step": step, "op": name})
        elif name == "center":
            lo, hi = _bounds(mesh)
            mesh = translate_mesh(mesh, *[-(lo[i] + hi[i]) / 2.0 for i in range(3)])
            log.append({"step": step, "op": name})
        elif name == "normalize":
            lo, hi = _bounds(mesh)
            span = max(hi[i] - lo[i] for i in range(3)) or 1.0
            mesh = scale_mesh(mesh, 1.0 / span, 1.0 / span, 1.0 / span)
            log.append({"step": step, "op": name})
        elif name in ("twist", "taper", "bend"):
            args = _float_args(arg_text)
            amount = args[0] if args else 0.0
            lo, hi = _bounds(mesh)
            height = (hi[2] - lo[2]) or 1.0
            if name == "twist":
                def twist(v: Vec, amount: float = amount, lo: Vec = lo, height: float = height) -> Vec:
                    ang = math.radians(amount) * (v[2] - lo[2]) / height
                    ca, sa = math.cos(ang), math.sin(ang)
                    return (v[0] * ca - v[1] * sa, v[0] * sa + v[1] * ca, v[2])
                mesh = _deform(mesh, twist)
            elif name == "taper":
                def taper(v: Vec, amount: float = amount, lo: Vec = lo, height: float = height) -> Vec:
                    s = 1.0 + (amount - 1.0) * (v[2] - lo[2]) / height
                    return (v[0] * s, v[1] * s, v[2])
                mesh = _deform(mesh, taper)
            else:
                radius = height / math.radians(amount) if amount else 0.0
                def bend(v: Vec, radius: float = radius, lo: Vec = lo) -> Vec:
                    if radius == 0.0:
                        return v
                    ang = (v[2] - lo[2]) / radius
                    return (v[0], v[1] + radius * (1.0 - math.cos(ang)),
                            lo[2] + radius * math.sin(ang))
                mesh = _deform(mesh, bend)
            log.append({"step": step, "op": name})
        else:
            raise ValueError(
                f"unknown forge pipe step {name!r}; base primitives/transforms "
                "come from mesh.eval_pipe, forge adds cut/union/intersect/xor, "
                "weld, cleanup, fill_holes, decimate, ground, center, "
                "normalize, twist, taper, bend")
    assert mesh is not None
    return mesh, {"pipe": pipe, "steps": log, "stats": mesh_stats(mesh),
                  "sha256": mesh_hash(mesh)}


# ---------------------------------------------------------------------------
# Rig / animate (BoneDry-inspired; reuses rigging.py skeleton + DQS)
# ---------------------------------------------------------------------------

@dataclass
class ForgeRig:
    skeleton: Skeleton
    joints: list[tuple[int, int, int, int]]
    weights: list[tuple[float, float, float, float]]
    kind: str

    def stats(self) -> dict[str, Any]:
        ok, errors = validate_skin_weights(self.joints, self.weights,
                                           len(self.skeleton.bones))
        influenced = {joint for row, wrow in zip(self.joints, self.weights)
                      for joint, w in zip(row, wrow) if w > 1e-6}
        return {"kind": self.kind, "bones": len(self.skeleton.bones),
                "bone_names": [b.name for b in self.skeleton.bones],
                "vertices": len(self.weights),
                "bones_with_influence": len(influenced),
                "weights_valid": ok, "weight_errors": errors[:5]}


def _segment_distance(p: Vec, a: Vec, b: Vec) -> float:
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    denom = sum(v * v for v in ab)
    t = 0.0 if denom == 0 else max(0.0, min(1.0, sum(
        (p[i] - a[i]) * ab[i] for i in range(3)) / denom))
    closest = tuple(a[i] + t * ab[i] for i in range(3))
    return math.dist(p, closest)  # type: ignore[arg-type]


def auto_rig(mesh: Mesh, *, kind: str = "humanoid",
             chain_bones: int = 6) -> ForgeRig:
    """Auto-rig weights. humanoid: rigging.py 65-bone skeleton scaled to the
    mesh height + geodesic weights. chain: N bones along the longest bbox
    axis with inverse-distance-to-segment weights (props, tails, snakes)."""
    lo, hi = _bounds(mesh)
    if kind == "humanoid":
        height = max(hi[2] - lo[2], 0.1)
        skeleton = build_humanoid_skeleton(height=height)
        joints, weights = compute_geodesic_skin_weights(mesh.vertices, skeleton)
        return ForgeRig(skeleton=skeleton, joints=joints, weights=weights, kind=kind)
    if kind != "chain":
        raise ValueError(f"unknown rig kind {kind!r}; choose 'humanoid' or 'chain'")
    if chain_bones < 2 or chain_bones > 64:
        raise ValueError(f"chain_bones must be in [2, 64], got {chain_bones}")
    axis = max(range(3), key=lambda i: hi[i] - lo[i])
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))
    bones: list[Bone] = []
    for i in range(chain_bones):
        t0, t1 = i / chain_bones, (i + 1) / chain_bones
        head = list(centre)
        tail = list(centre)
        head[axis] = lo[axis] + t0 * (hi[axis] - lo[axis])
        tail[axis] = lo[axis] + t1 * (hi[axis] - lo[axis])
        bones.append(Bone(name=f"chain_{i}",
                          parent=f"chain_{i - 1}" if i else None,
                          head=tuple(head), tail=tuple(tail)))  # type: ignore[arg-type]
    identity = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    skeleton = Skeleton(bones=bones,
                        inverse_bind_matrices=[identity] * len(bones))
    span = max(hi[axis] - lo[axis], 1e-9)
    joints, weights = [], []
    for v in mesh.vertices:
        scored = sorted(
            ((1.0 / (_segment_distance(v, b.head, b.tail) + 0.02 * span) ** 2, i)
             for i, b in enumerate(bones)), reverse=True)[:4]
        total = sum(s for s, _ in scored) or 1.0
        row_j = [i for _, i in scored] + [scored[0][1]] * (4 - len(scored))
        row_w = [s / total for s, _ in scored] + [0.0] * (4 - len(scored))
        joints.append(tuple(row_j))  # type: ignore[arg-type]
        weights.append(tuple(row_w))  # type: ignore[arg-type]
    return ForgeRig(skeleton=skeleton, joints=joints, weights=weights, kind=kind)


def pose_mesh(mesh: Mesh, rig: ForgeRig,
              rotations_deg: dict[str, Vec] | None = None,
              *, root_translation: Vec = (0.0, 0.0, 0.0)) -> Mesh:
    """Pose via rigging.py dual-quaternion skinning (no ground snap)."""
    part = MeshPart(name="forge3d", category="forge3d", material="default",
                    mesh=_clone(mesh), normals=compute_vertex_normals(mesh),
                    joints=list(rig.joints), weights=list(rig.weights))
    pose = PoseSpec(name="forge3d-pose", root_translation=root_translation,
                    bone_rotations_deg=dict(rotations_deg or {}))
    posed = apply_pose_dqs([part], rig.skeleton, pose, ground_z=None)
    return posed[0].mesh


@dataclass
class Keyframe:
    time: float
    rotations_deg: dict[str, Vec] = field(default_factory=dict)
    root_translation: Vec = (0.0, 0.0, 0.0)


@dataclass
class AnimationClip:
    name: str
    keyframes: list[Keyframe]
    loop: str = "clamp"  # clamp | loop | pingpong

    def __post_init__(self) -> None:
        if not self.keyframes:
            raise ValueError("animation clip needs at least one keyframe")
        if self.loop not in ("clamp", "loop", "pingpong"):
            raise ValueError(f"unknown loop mode {self.loop!r}")
        self.keyframes.sort(key=lambda k: k.time)

    @property
    def duration(self) -> float:
        return self.keyframes[-1].time - self.keyframes[0].time

    def _map_time(self, t: float) -> float:
        start, dur = self.keyframes[0].time, self.duration
        if dur <= 0:
            return start
        local = t - start
        if self.loop == "loop":
            local %= dur
        elif self.loop == "pingpong":
            cycle = local % (2.0 * dur)
            local = cycle if cycle <= dur else 2.0 * dur - cycle
        else:
            local = max(0.0, min(dur, local))
        return start + local

    def sample(self, t: float) -> Keyframe:
        """Interpolated pose at t: wrap-aware euler lerp + root lerp."""
        mt = self._map_time(t)
        frames = self.keyframes
        if mt <= frames[0].time:
            return Keyframe(mt, dict(frames[0].rotations_deg), frames[0].root_translation)
        if mt >= frames[-1].time:
            return Keyframe(mt, dict(frames[-1].rotations_deg), frames[-1].root_translation)
        for prev, nxt in zip(frames, frames[1:]):
            if prev.time <= mt <= nxt.time:
                span = nxt.time - prev.time or 1.0
                f = (mt - prev.time) / span
                bones = set(prev.rotations_deg) | set(nxt.rotations_deg)
                rotations: dict[str, Vec] = {}
                for bone in bones:
                    a = prev.rotations_deg.get(bone, (0.0, 0.0, 0.0))
                    b = nxt.rotations_deg.get(bone, (0.0, 0.0, 0.0))
                    rotations[bone] = tuple(  # type: ignore[assignment]
                        a[i] + (((b[i] - a[i] + 180.0) % 360.0) - 180.0) * f
                        for i in range(3))
                root = tuple(prev.root_translation[i] + (
                    nxt.root_translation[i] - prev.root_translation[i]) * f
                    for i in range(3))
                return Keyframe(mt, rotations, root)  # type: ignore[arg-type]
        return Keyframe(mt, dict(frames[-1].rotations_deg), frames[-1].root_translation)

    def bake(self, mesh: Mesh, rig: ForgeRig, *, fps: float = 12.0) -> dict[str, Any]:
        """Bake posed frames; report centroid trajectory + per-frame stats."""
        if fps <= 0 or fps > 120:
            raise ValueError(f"fps must be in (0, 120], got {fps}")
        count = max(2, int(round(self.duration * fps)) + 1)
        frames: list[dict[str, Any]] = []
        centroids: list[Vec] = []
        for i in range(count):
            t = self.keyframes[0].time + self.duration * i / (count - 1)
            key = self.sample(t)
            posed = pose_mesh(mesh, rig, key.rotations_deg,
                              root_translation=key.root_translation)
            lo, hi = _bounds(posed)
            centroid = tuple((lo[d] + hi[d]) / 2.0 for d in range(3))
            centroids.append(centroid)  # type: ignore[arg-type]
            frames.append({"time": round(t, 6), "centroid": [round(c, 6) for c in centroid],
                           "bbox": [round(hi[d] - lo[d], 6) for d in range(3)],
                           "sha256": mesh_hash(posed)})
        travel = sum(math.dist(centroids[i], centroids[i + 1])
                     for i in range(len(centroids) - 1))
        return {"clip": self.name, "fps": fps, "frames_baked": count,
                "duration": self.duration, "centroid_travel": round(travel, 6),
                "distinct_frames": len({f["sha256"] for f in frames}),
                "frames": frames}


def procedural_clip(kind: str, *, bone: str = "chain_2",
                    amplitude_deg: float = 35.0, duration: float = 1.0) -> AnimationClip:
    if kind == "wave":
        frames = [Keyframe(0.0, {bone: (0.0, 0.0, -amplitude_deg)}),
                  Keyframe(duration / 2.0, {bone: (0.0, 0.0, amplitude_deg)}),
                  Keyframe(duration, {bone: (0.0, 0.0, -amplitude_deg)})]
    elif kind == "bounce":
        frames = [Keyframe(0.0, {}, (0.0, 0.0, 0.0)),
                  Keyframe(duration / 2.0, {}, (0.0, 0.0, 0.25)),
                  Keyframe(duration, {}, (0.0, 0.0, 0.0))]
    elif kind == "nod":
        frames = [Keyframe(0.0, {bone: (-amplitude_deg / 2.0, 0.0, 0.0)}),
                  Keyframe(duration / 2.0, {bone: (amplitude_deg / 2.0, 0.0, 0.0)}),
                  Keyframe(duration, {bone: (-amplitude_deg / 2.0, 0.0, 0.0)})]
    else:
        raise ValueError(f"unknown procedural clip {kind!r}; choose wave|bounce|nod")
    return AnimationClip(name=f"procedural-{kind}", keyframes=frames, loop="loop")


def solve_two_bone_ik(root: Vec, target: Vec, len_a: float, len_b: float,
                      pole: Vec = (0.0, 1.0, 0.0)) -> dict[str, Any]:
    """Analytic two-bone IK: elbow position for root->target with segment
    lengths len_a/len_b, bent toward the pole direction."""
    if len_a <= 0 or len_b <= 0:
        raise ValueError("bone lengths must be positive")
    to_target = tuple(target[i] - root[i] for i in range(3))
    dist = math.sqrt(sum(v * v for v in to_target))
    if dist < 1e-12:
        raise ValueError("target coincides with root")
    reach = max(abs(len_a - len_b) + 1e-9, min(len_a + len_b - 1e-9, dist))
    direction = tuple(v / dist for v in to_target)
    along = (len_a ** 2 - len_b ** 2 + reach ** 2) / (2.0 * reach)
    height = math.sqrt(max(0.0, len_a ** 2 - along ** 2))
    # Pole component orthogonal to direction.
    dot = sum(pole[i] * direction[i] for i in range(3))
    ortho = tuple(pole[i] - dot * direction[i] for i in range(3))
    olen = math.sqrt(sum(v * v for v in ortho))
    if olen < 1e-12:
        ortho, olen = (0.0, 0.0, 1.0), 1.0
    elbow = tuple(root[i] + direction[i] * along + ortho[i] / olen * height
                  for i in range(3))
    end = tuple(root[i] + direction[i] * reach for i in range(3))
    return {"elbow": elbow, "end": end, "reachable": dist <= len_a + len_b,
            "distance": dist,
            "segment_a_error": abs(math.dist(root, elbow) - len_a),  # type: ignore[arg-type]
            "segment_b_error": abs(math.dist(elbow, end) - len_b)}  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Fast preview + render proof (Jolteon-inspired strict oracle)
# ---------------------------------------------------------------------------

_VIEWS: dict[str, tuple[Vec, Vec, Vec]] = {
    # view -> (right, up, toward-camera) orthonormal basis, Z-up world
    "front": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
    "back": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "left": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    "right": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
    "top": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "iso": ((0.7071, -0.7071, 0.0), (-0.4082, -0.4082, 0.8165),
            (0.5774, 0.5774, 0.5774)),
}


def fast_preview(mesh: Mesh, *, width: int = 96, height: int = 96,
                 view: str = "iso") -> tuple[bytes, dict[str, Any]]:
    """Deterministic orthographic z-buffer preview, flat Lambert shading.
    Returns (RGBA bytes, stats). This is a proof/preview lane, not a path
    tracer; render.py remains the full PBR lane."""
    if view not in _VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {sorted(_VIEWS)}")
    if not (8 <= width <= 1024 and 8 <= height <= 1024):
        raise ValueError(f"preview size must be in [8, 1024], got {width}x{height}")
    right, up, toward = _VIEWS[view]
    lo, hi = _bounds(mesh)
    centre = tuple((lo[i] + hi[i]) / 2.0 for i in range(3))

    def project(v: Vec) -> tuple[float, float, float]:
        rel = tuple(v[i] - centre[i] for i in range(3))
        return (sum(rel[i] * right[i] for i in range(3)),
                sum(rel[i] * up[i] for i in range(3)),
                sum(rel[i] * toward[i] for i in range(3)))

    projected = [project(v) for v in mesh.vertices]
    extent = max(max(abs(p[0]) for p in projected),
                 max(abs(p[1]) for p in projected), 1e-9) * 1.08
    normals = face_normals(mesh)
    light = (0.45, -0.55, 0.7)
    llen = math.sqrt(sum(v * v for v in light))
    light = tuple(v / llen for v in light)  # type: ignore[assignment]
    bg = (24, 26, 32, 255)
    rgba = bytearray(bytes(bg) * (width * height))
    zbuf = [-math.inf] * (width * height)
    drawn = 0
    for tri, normal in zip(mesh.triangles, normals):
        pts = [projected[i] for i in tri]
        # Screen coords; y flipped so +up is image-up.
        sx = [(p[0] / extent * 0.5 + 0.5) * (width - 1) for p in pts]
        sy = [(0.5 - p[1] / extent * 0.5) * (height - 1) for p in pts]
        min_x = max(0, int(math.floor(min(sx))))
        max_x = min(width - 1, int(math.ceil(max(sx))))
        min_y = max(0, int(math.floor(min(sy))))
        max_y = min(height - 1, int(math.ceil(max(sy))))
        denom = (sy[1] - sy[2]) * (sx[0] - sx[2]) + (sx[2] - sx[1]) * (sy[0] - sy[2])
        if abs(denom) < 1e-12:
            continue
        facing = sum(normal[i] * toward[i] for i in range(3))
        if facing <= 0.0:
            continue  # back-face cull for closed outward meshes
        shade = 0.25 + 0.75 * max(0.0, sum(normal[i] * light[i] for i in range(3)))
        colour = (int(90 + 140 * shade), int(130 + 110 * shade),
                  int(180 + 60 * shade), 255)
        drew = False
        for py in range(min_y, max_y + 1):
            for px in range(min_x, max_x + 1):
                w0 = ((sy[1] - sy[2]) * (px - sx[2]) + (sx[2] - sx[1]) * (py - sy[2])) / denom
                w1 = ((sy[2] - sy[0]) * (px - sx[2]) + (sx[0] - sx[2]) * (py - sy[2])) / denom
                w2 = 1.0 - w0 - w1
                if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                    continue
                depth = w0 * pts[0][2] + w1 * pts[1][2] + w2 * pts[2][2]
                idx = py * width + px
                if depth > zbuf[idx]:
                    zbuf[idx] = depth
                    rgba[idx * 4:idx * 4 + 4] = bytes(colour)
                    drew = True
        drawn += 1 if drew else 0
    fg = [i for i, d in enumerate(zbuf) if d != -math.inf]
    luminance = [(rgba[i * 4] * 0.2126 + rgba[i * 4 + 1] * 0.7152
                  + rgba[i * 4 + 2] * 0.0722) / 255.0 for i in fg]
    mean_lum = sum(luminance) / len(luminance) if luminance else 0.0
    var_lum = (sum((v - mean_lum) ** 2 for v in luminance) / len(luminance)
               if luminance else 0.0)
    stats = {
        "view": view, "width": width, "height": height,
        "foreground_pixels": len(fg),
        "coverage_pct": round(100.0 * len(fg) / (width * height), 4),
        "triangles_drawn": drawn,
        "triangles_total": len(mesh.triangles),
        "depth_min": round(min((zbuf[i] for i in fg), default=0.0), 6),
        "depth_max": round(max((zbuf[i] for i in fg), default=0.0), 6),
        "mean_luminance": round(mean_lum, 6),
        "luminance_std": round(math.sqrt(var_lum), 6),
        "silhouette_bbox": ([min(i % width for i in fg), min(i // width for i in fg),
                             max(i % width for i in fg), max(i // width for i in fg)]
                            if fg else None),
        "rgba_sha256": hashlib.sha256(bytes(rgba)).hexdigest(),
    }
    return bytes(rgba), stats


def render_proof(mesh: Mesh, *, size: int = 96,
                 views: tuple[str, ...] = ("front", "iso", "top")) -> dict[str, Any]:
    """Strict invariant oracle over fast previews (Jolteon --strict spirit):
    every invariant is named, measured, and must hold for a win."""
    started = time.perf_counter()
    per_view: dict[str, dict[str, Any]] = {}
    for view in views:
        _, stats = fast_preview(mesh, width=size, height=size, view=view)
        per_view[view] = stats
    _, repeat = fast_preview(mesh, width=size, height=size, view=views[0])
    contract = check_mesh_contract(mesh)
    invariants = {
        "nonempty_foreground": all(s["foreground_pixels"] > 0 for s in per_view.values()),
        "coverage_in_range": all(0.5 <= s["coverage_pct"] <= 98.0 for s in per_view.values()),
        "finite_depth": all(math.isfinite(s["depth_min"]) and math.isfinite(s["depth_max"])
                            and s["depth_max"] >= s["depth_min"] for s in per_view.values()),
        "triangles_drawn": all(s["triangles_drawn"] > 0 for s in per_view.values()),
        "shading_variance": any(s["luminance_std"] > 0.005 for s in per_view.values()),
        "silhouette_inside_frame": all(
            s["silhouette_bbox"] is not None
            and 0 <= s["silhouette_bbox"][0] and s["silhouette_bbox"][2] < size
            and 0 <= s["silhouette_bbox"][1] and s["silhouette_bbox"][3] < size
            for s in per_view.values()),
        "deterministic_hash": repeat["rgba_sha256"] == per_view[views[0]]["rgba_sha256"],
        "watertight_input": bool(contract["stats"]["watertight"]),
        "outward_input": bool(contract["stats"]["outward_oriented"]),
    }
    return {"verdict": "win" if all(invariants.values()) else "rejected",
            "invariants": invariants,
            "invariants_passed": sum(invariants.values()),
            "invariants_total": len(invariants),
            "views": per_view,
            "contact_sheet_sha256": hashlib.sha256(
                "".join(per_view[v]["rgba_sha256"] for v in views).encode()).hexdigest(),
            "seconds": round(time.perf_counter() - started, 6),
            "backend": "forge3d-fast-preview (orthographic z-buffer; "
                       "render.py is the full PBR lane)"}


def preview_png(mesh: Mesh, path: Path | str, *, size: int = 256,
                view: str = "iso") -> dict[str, Any]:
    from .materials import encode_png_rgba
    rgba, stats = fast_preview(mesh, width=size, height=size, view=view)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_png_rgba(size, size, rgba))
    return {"path": str(out), "bytes": out.stat().st_size, **stats}


# ---------------------------------------------------------------------------
# Export (reuse mesh.py STL / OBJ / GLB)
# ---------------------------------------------------------------------------

def export_forge(mesh: Mesh, path: Path | str, *,
                 rig: ForgeRig | None = None) -> dict[str, Any]:
    out = Path(path)
    suffix = out.suffix.lower()
    if suffix == ".stl":
        export_stl(mesh, out)
    elif suffix == ".obj":
        export_obj(mesh, out)
    elif suffix == ".glb":
        part = MeshPart(name="forge3d", category="forge3d", material="default",
                        mesh=_clone(mesh),
                        normals=compute_vertex_normals(mesh),
                        joints=list(rig.joints) if rig else [],
                        weights=list(rig.weights) if rig else [])
        export_glb([part], {}, out,
                   skeleton=rig.skeleton if rig else None)
    else:
        raise ValueError(f"unsupported export suffix {suffix!r}; use .glb/.obj/.stl")
    data = out.read_bytes()
    return {"path": str(out), "format": suffix.lstrip("."),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "stats": mesh_stats(mesh)}


# ---------------------------------------------------------------------------
# Completeness inventory vs inspirations (honest gaps)
# ---------------------------------------------------------------------------

def completeness_inventory() -> dict[str, Any]:
    rows = [
        ("sculta", "declarative pipe DSL", "implemented",
         "mesh.eval_pipe + eval_forge_pipe extensions"),
        ("sculta", "semantic selectors (top/sides/rims/vertical)", "implemented",
         "select_faces/select_edges/select"),
        ("sculta", "transactional snapshots / undo", "implemented",
         "ForgeDocument apply/undo/redo/snapshot/diff"),
        ("sculta", "CSG booleans", "partial",
         "csg_boolean voxel/SDF grid; resolution-bound, not exact B-rep"),
        ("sculta", "B-rep kernel, bevel/shell on arbitrary solids", "partial",
         "box bevel/shell via mesh.py; arbitrary B-rep not claimed"),
        ("sculta", "MCP server / WASM binary", "not_claimed",
         "factory mcp_server.py is a separate lane; no WASM here"),
        ("jolteon", "fast headless preview", "implemented",
         "fast_preview orthographic z-buffer + preview_png"),
        ("jolteon", "strict render-proof invariants", "implemented",
         "render_proof 9 named invariants + contact-sheet hash"),
        ("jolteon", "path tracing / OpenPBR / GPU backends", "not_claimed",
         "render.py PBR rasterizer is the deeper lane; no GPU here"),
        ("hullyeah", "weld / degenerate / duplicate removal", "implemented",
         "weld_vertices, remove_degenerate, remove_duplicate_faces"),
        ("hullyeah", "hole filling with stats", "implemented",
         "fill_holes centroid-fan + boundary loop report"),
        ("hullyeah", "decimation / LOD", "partial",
         "decimate vertex-clustering; not QEM, no UV preservation"),
        ("hullyeah", "normals recompute + validation", "implemented",
         "face_normals, normals_report, mesh.compute_vertex_normals"),
        ("hullyeah", "UV atlas, CoACD hulls, physics export", "not_claimed",
         "no UV unwrap / convex decomposition in this lane"),
        ("bonedry", "auto-rig skin weights", "implemented",
         "auto_rig humanoid (geodesic) + chain (inverse-distance)"),
        ("bonedry", "pose via dual-quaternion skinning", "implemented",
         "pose_mesh over rigging.apply_pose_dqs"),
        ("bonedry", "animation clips / keyframes / baking", "implemented",
         "AnimationClip sample/bake, procedural_clip"),
        ("bonedry", "two-bone IK", "implemented", "solve_two_bone_ik analytic"),
        ("bonedry", "cloth/XPBD, swept CCD, constraint graph", "not_claimed",
         "no cloth or collision simulation in this lane"),
        ("all", "GLB/OBJ/STL export", "implemented",
         "export_forge reusing mesh.py exporters (+rig in GLB)"),
    ]
    items = [{"inspiration": src, "feature": feat, "status": status,
              "where": where} for src, feat, status, where in rows]
    summary: dict[str, int] = {}
    for item in items:
        summary[item["status"]] = summary.get(item["status"], 0) + 1
    return {"inspirations": [dict(i) for i in INSPIRATIONS],
            "items": items, "summary": summary,
            "note": "Inspiration only; Sculta GPL-3.0 external, never copied. "
                    "Partial/not_claimed rows are deliberate honest gaps."}


def forge3d_is_win(*, cleanup_watertight: bool, csg_watertight: bool,
                   selectors_nonempty: bool, snapshot_undo_ok: bool,
                   rig_weights_valid: bool, clip_baked: bool,
                   render_proof_win: bool, exports_ok: bool,
                   bench_identical: bool) -> bool:
    """Runtime mirror of rattle-forge3d/src/lib.rt::forge3d_is_win."""
    return all((cleanup_watertight, csg_watertight, selectors_nonempty,
                snapshot_undo_ok, rig_weights_valid, clip_baked,
                render_proof_win, exports_ok, bench_identical))


# ---------------------------------------------------------------------------
# Benchmark vs naive (identical output or no win) + end-to-end demo
# ---------------------------------------------------------------------------

def _explode_to_soup(mesh: Mesh) -> Mesh:
    verts: list[Vec] = []
    tris: list[Tri] = []
    for a, b, c in mesh.triangles:
        base = len(verts)
        verts.extend((mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]))
        tris.append((base, base + 1, base + 2))
    return Mesh(vertices=verts, triangles=tris, kind="soup")


def bench_forge3d(*, naive_repeats: int = 3, fast_repeats: int = 30) -> dict[str, Any]:
    """Hash weld vs naive O(V^2) weld on an exploded sphere soup.
    Identical-output check is exact (vertices + triangles)."""
    soup = _explode_to_soup(eval_pipe("sphere(1, 24)"))
    fast_out = weld_vertices(soup, 1e-6)
    naive_out = _weld_vertices_naive(soup, 1e-6)
    identical = (fast_out.vertices == naive_out.vertices
                 and fast_out.triangles == naive_out.triangles)

    def timed(fn: Callable[[], Mesh], repeats: int) -> float:
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - start)
        samples.sort()
        return samples[len(samples) // 2]

    naive_s = timed(lambda: _weld_vertices_naive(soup, 1e-6), naive_repeats)
    fast_s = timed(lambda: weld_vertices(soup, 1e-6), fast_repeats)
    speedup = naive_s / fast_s if fast_s > 0 else 0.0

    start = time.perf_counter()
    csg_mesh, csg_report = csg_boolean(eval_pipe("box(2,2,2)"),
                                       eval_pipe("cyl(0.5,3,24)"), "cut",
                                       resolution=24)
    csg_s = time.perf_counter() - start
    start = time.perf_counter()
    proof = render_proof(csg_mesh, size=96)
    proof_s = time.perf_counter() - start
    return {
        "workload": "weld exploded sphere(1,24) soup",
        "soup_vertices": len(soup.vertices),
        "soup_triangles": len(soup.triangles),
        "welded_vertices": len(fast_out.vertices),
        "identical_output": identical,
        "naive_median_seconds": round(naive_s, 6),
        "fast_median_seconds": round(fast_s, 6),
        "speedup": round(speedup, 3),
        "csg_cut_seconds": round(csg_s, 6),
        "csg_cut": {k: csg_report[k] for k in
                    ("op", "resolution", "voxels_result", "volume_result_voxel")},
        "csg_watertight": bool(csg_report["result"] and csg_report["result"]["watertight"]),
        "render_proof_seconds": round(proof_s, 6),
        "render_proof_verdict": proof["verdict"],
        "verdict": "win" if identical and speedup > 1.0 else "rejected",
    }


def demo_forge3d() -> dict[str, Any]:
    """End-to-end: pipe+CSG, cleanup, selectors, snapshot/undo, rig+clip,
    render proof, inventory summary. No file writes."""
    import tempfile
    mesh, pipe_report = eval_forge_pipe("box(2,2,2) | cut(cyl(0.5,3,24), 24) | cleanup | ground")
    doc = ForgeDocument(mesh, require_watertight=True)
    doc.snapshot("base")
    doc.apply("twist-free-scale", lambda m: scale_mesh(m, 1.1, 1.1, 1.0))
    scaled_hash = doc.history()["current_sha256"]
    doc.undo()
    undo_ok = doc.history()["current_sha256"] == doc.snapshot("base")["sha256"] \
        and scaled_hash != doc.history()["current_sha256"]
    selectors = {name: select(mesh, name)["count"]
                 for name in ("top", "sides", "top_rim", "vertical")}
    rig = auto_rig(mesh, kind="chain", chain_bones=5)
    clip = procedural_clip("wave", bone="chain_2")
    baked = clip.bake(mesh, rig, fps=6.0)
    proof = render_proof(mesh, size=80)
    with tempfile.TemporaryDirectory() as tmp:
        exports = [export_forge(mesh, Path(tmp) / f"demo.{ext}", rig=rig)
                   for ext in ("glb", "obj", "stl")]
    bench = bench_forge3d(naive_repeats=1, fast_repeats=5)
    win = forge3d_is_win(
        cleanup_watertight=bool(pipe_report["stats"]["watertight"]),
        csg_watertight=bool(pipe_report["stats"]["watertight"]),
        selectors_nonempty=all(v > 0 for v in selectors.values()),
        snapshot_undo_ok=undo_ok,
        rig_weights_valid=bool(rig.stats()["weights_valid"]),
        clip_baked=baked["distinct_frames"] > 1,
        render_proof_win=proof["verdict"] == "win",
        exports_ok=all(e["bytes"] > 0 for e in exports),
        bench_identical=bool(bench["identical_output"]))
    return {"verdict": "win" if win else "rejected",
            "pipe_stats": pipe_report["stats"], "selectors": selectors,
            "rig": rig.stats(), "clip": {k: baked[k] for k in
                                         ("frames_baked", "distinct_frames",
                                          "centroid_travel")},
            "render_proof": {k: proof[k] for k in
                             ("verdict", "invariants_passed", "invariants_total",
                              "contact_sheet_sha256")},
            "exports": [{k: e[k] for k in ("format", "bytes", "sha256")}
                        for e in exports],
            "bench": bench,
            "inventory_summary": completeness_inventory()["summary"]}


__all__ = [
    "INSPIRATIONS", "AnimationClip", "ForgeDocument", "ForgeRig", "Keyframe",
    "Snapshot", "VoxelGrid", "auto_rig", "bench_forge3d", "boundary_loops",
    "compact_mesh", "completeness_inventory", "csg_boolean", "decimate",
    "demo_forge3d", "eval_forge_pipe", "export_forge", "face_normals",
    "fast_preview", "fill_holes", "forge3d_is_win", "grid_to_mesh",
    "mesh_hash", "normals_report", "pose_mesh", "preview_png",
    "procedural_clip", "remove_degenerate", "remove_duplicate_faces",
    "render_proof", "repair_mesh", "sdf_grid", "select", "select_edges",
    "select_faces", "solve_two_bone_ik", "voxelize", "weld_vertices",
]
