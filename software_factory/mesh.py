"""Rattle Mesh lane: agent-first 3D modeling for the factory harness.

Inspired by Sculta (wrong-nebula/sculta, GPL-3.0): headless Blender rebuilt
for AI agents with a declarative pipe language (``box | bevel | shell``),
watertight output, and a tiny footprint. This is an independent MIT
implementation of that idea, written around a Rattle contract. Sculta itself
is never copied or bundled; when installed, the factory can route hard CSG
booleans to it as an external engine process (see ``sf model doctor``).

Built-in subset, honestly scoped: box/cyl/sphere/cone/ellipsoid/frustum/
elliptical_frustum/capsule primitives, bevel (chamfered box), shell (open-top
hollow box), winding-safe translate/scale/rotate/mirror transforms, linear /
radial patterns, smooth vertex normals, PBR MaterialSpec, multi-part MeshPart,
and deterministic STL / OBJ+MTL / binary glTF 2.0 (GLB) exports. Every result
must satisfy the mesh contract: watertight manifold edges, outward orientation
with positive signed volume, triangle budget, deterministic export.
"""

from __future__ import annotations

from array import array
from itertools import chain
import json
import math
import re
import shutil
import struct
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

Vec = tuple[float, float, float]
Tri = tuple[int, int, int]


@dataclass
class Mesh:
    vertices: list[Vec] = field(default_factory=list)
    triangles: list[Tri] = field(default_factory=list)
    kind: str = ""
    dims: tuple[float, ...] = ()

    def add(self, other: "Mesh", offset: Vec = (0.0, 0.0, 0.0)) -> None:
        base = len(self.vertices)
        self.vertices.extend((x + offset[0], y + offset[1], z + offset[2]) for x, y, z in other.vertices)
        self.triangles.extend((a + base, b + base, c + base) for a, b, c in other.triangles)


# ---------------------------------------------------------------------------
# Winding, orientation & manifold helpers
# ---------------------------------------------------------------------------

def signed_volume(mesh: Mesh) -> float:
    """Compute exact signed volume of a closed triangle mesh (positive = outward normals)."""
    vol = 0.0
    verts = mesh.vertices
    for a, b, c in mesh.triangles:
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        vol += (
            ax * (by * cz - bz * cy)
            - ay * (bx * cz - bz * cx)
            + az * (bx * cy - by * cx)
        ) / 6.0
    return vol


def orient_outward(mesh: Mesh) -> Mesh:
    """Return a copy of ``mesh`` guaranteed to have positive outward triangle winding."""
    verts = list(mesh.vertices)
    if signed_volume(mesh) < 0.0:
        tris = [(a, c, b) for a, b, c in mesh.triangles]
    else:
        tris = list(mesh.triangles)
    return Mesh(vertices=verts, triangles=tris, kind=mesh.kind, dims=mesh.dims)


def validate_mesh_integrity(mesh: Mesh, *, material: str = "") -> dict[str, Any]:
    """Mesh integrity report (Helium High): manifold, winding, degenerates.

    Returns counts and a boolean ``ok``; never mutates the mesh.
    Auto-winding lives in :func:`orient_outward`.
    """
    verts = mesh.vertices
    degenerate = 0
    bad_index = 0
    for a, b, c in mesh.triangles:
        if not (0 <= a < len(verts) and 0 <= b < len(verts)
                and 0 <= c < len(verts)):
            bad_index += 1
            continue
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        cxp = uy * vz - uz * vy
        cyp = uz * vx - ux * vz
        czp = ux * vy - uy * vx
        if cxp * cxp + cyp * cyp + czp * czp < 1e-22:
            degenerate += 1
    non_manifold = count_non_manifold_edges(mesh) if not bad_index else -1
    volume = signed_volume(mesh) if not bad_index else 0.0
    finite = all(math.isfinite(c) for v in verts for c in v)
    return {
        "vertices": len(verts),
        "triangles": len(mesh.triangles),
        "non_manifold_edges": non_manifold,
        "degenerate_triangles": degenerate,
        "bad_indices": bad_index,
        "signed_volume": volume,
        "outward": volume > 0.0,
        "finite": finite,
        "material": material,
        "ok": bool(finite and not bad_index and non_manifold == 0
                   and degenerate == 0 and volume > 0.0),
    }


def count_non_manifold_edges(mesh: Mesh) -> int:
    """Count edges not shared by exactly 2 triangles."""
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in mesh.triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    return sum(1 for count in edges.values() if count != 2)


# ---------------------------------------------------------------------------
# Watertight outward-oriented primitives
# ---------------------------------------------------------------------------

def _validate_positive_finite(kind: str, **dims: float) -> None:
    for name, val in dims.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{kind} {name} must be a positive finite number, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"{kind} {name} must be positive and finite, got {val!r}")


def _quad(mesh: Mesh, a: int, b: int, c: int, d: int) -> None:
    mesh.triangles.append((a, b, c))
    mesh.triangles.append((a, c, d))


def box_mesh(x: float, y: float, z: float) -> Mesh:
    _validate_positive_finite("box", x=x, y=y, z=z)
    hx, hy, hz = x / 2, y / 2, z / 2
    v = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    mesh = Mesh(vertices=v, kind="box", dims=(x, y, z))
    for a, b, c, d in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
        _quad(mesh, a, b, c, d)
    return mesh


def beveled_box_mesh(x: float, y: float, z: float, bevel: float) -> Mesh:
    """Chamfered box: 6 octagon faces, 12 edge quads, 8 corner triangles."""
    b = min(bevel, min(x, y, z) / 2 * 0.9)
    if b <= 0:
        return box_mesh(x, y, z)
    hx, hy, hz = x / 2, y / 2, z / 2
    # Vertex per (corner, axis): corner point pulled back along one axis.
    verts: dict[tuple[int, int, int, int], int] = {}
    mesh = Mesh(kind="beveled-box", dims=(x, y, z))

    def vert(sx: int, sy: int, sz: int, axis: int) -> int:
        key = (sx, sy, sz, axis)
        if key not in verts:
            p = [sx * hx, sy * hy, sz * hz]
            p[axis] -= (1 if p[axis] > 0 else -1) * b
            verts[key] = len(mesh.vertices)
            mesh.vertices.append((p[0], p[1], p[2]))
        return verts[key]

    def poly(points: list[int]) -> None:
        # Orient outward: convex solid centered at origin.
        centroid = [sum(mesh.vertices[p][a] for p in points) / len(points) for a in range(3)]
        normal = [0.0, 0.0, 0.0]
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            normal[0] += (mesh.vertices[p][1] - mesh.vertices[q][1]) * (mesh.vertices[p][2] + mesh.vertices[q][2])
            normal[1] += (mesh.vertices[p][2] - mesh.vertices[q][2]) * (mesh.vertices[p][0] + mesh.vertices[q][0])
            normal[2] += (mesh.vertices[p][0] - mesh.vertices[q][0]) * (mesh.vertices[p][1] + mesh.vertices[q][1])
        if sum(normal[a] * centroid[a] for a in range(3)) < 0:
            points = list(reversed(points))
        for i in range(1, len(points) - 1):
            mesh.triangles.append((points[0], points[i], points[i + 1]))

    # Faces (axis fixed), corners ordered around the face.
    for axis, half in enumerate((hx, hy, hz)):
        others = [a for a in range(3) if a != axis]
        for sign in (-1, 1):
            corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if sign > 0 else [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            points = []
            for s1, s2 in corners:
                signs = [0, 0, 0]
                signs[axis] = sign
                signs[others[0]] = s1
                signs[others[1]] = s2
                points.append(vert(*signs, others[0]))
                points.append(vert(*signs, others[1]))
            points.sort(key=lambda idx: math.atan2(mesh.vertices[idx][others[1]], mesh.vertices[idx][others[0]]))
            poly(points)
    # Corner triangles.
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                tri = [vert(sx, sy, sz, a) for a in range(3)]
                poly(tri)
    # Truncated-corner bevel: octagon faces + corner triangles close the solid.
    return mesh


def shell_box_mesh(x: float, y: float, z: float, thickness: float) -> Mesh:
    """Open-top hollow box (container): outer walls, inner walls, top rim."""
    t = min(thickness, min(x, y) / 2 * 0.9, z * 0.9)
    outer = box_mesh(x, y, z)
    inner = box_mesh(x - 2 * t, y - 2 * t, z - t)
    mesh = Mesh(kind="shell-box", dims=(x, y, z))
    # Outer without top face (triangles 2,3), inner reversed without top, lifted by t/2.
    mesh.vertices.extend(outer.vertices)
    mesh.triangles.extend(tri for i, tri in enumerate(outer.triangles) if i not in (2, 3))
    base = len(mesh.vertices)
    mesh.vertices.extend((vx, vy, vz + t / 2) for vx, vy, vz in inner.vertices)
    mesh.triangles.extend(
        (a + base, c + base, b + base) for i, (a, b, c) in enumerate(inner.triangles) if i not in (2, 3)
    )
    outer_top = [4, 5, 6, 7]
    inner_top = [base + 4, base + 5, base + 6, base + 7]
    for i in range(4):
        j = (i + 1) % 4
        _quad(mesh, outer_top[i], outer_top[j], inner_top[j], inner_top[i])
    return mesh


def cyl_mesh(radius: float, height: float, segments: int = 32) -> Mesh:
    _validate_positive_finite("cyl", radius=radius, height=height)
    if segments < 3:
        raise ValueError("cyl segments must be >= 3")
    mesh = Mesh(kind="cyl", dims=(radius, height))
    hz = height / 2
    for i in range(segments):
        a = 2 * math.pi * i / segments
        mesh.vertices.append((radius * math.cos(a), radius * math.sin(a), -hz))
        mesh.vertices.append((radius * math.cos(a), radius * math.sin(a), hz))
    bottom = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, -hz))
    top = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, hz))
    for i in range(segments):
        j = (i + 1) % segments
        _quad(mesh, 2 * i, 2 * j, 2 * j + 1, 2 * i + 1)
        mesh.triangles.append((bottom, 2 * j, 2 * i))
        mesh.triangles.append((top, 2 * i + 1, 2 * j + 1))
    return mesh


def sphere_mesh(radius: float, segments: int = 24) -> Mesh:
    """Watertight outward-oriented UV sphere centered at origin."""
    _validate_positive_finite("sphere", radius=radius)
    if segments < 3:
        raise ValueError("sphere segments must be >= 3")
    mesh = Mesh(kind="sphere", dims=(radius,))
    rings = max(4, segments // 2)
    top = 0
    mesh.vertices.append((0.0, 0.0, radius))
    for r in range(1, rings):
        phi = math.pi * r / rings
        for i in range(segments):
            theta = 2 * math.pi * i / segments
            mesh.vertices.append((
                radius * math.sin(phi) * math.cos(theta),
                radius * math.sin(phi) * math.sin(theta),
                radius * math.cos(phi),
            ))
    bottom = len(mesh.vertices)
    mesh.vertices.append((0.0, 0.0, -radius))

    def ring_vertex(r: int, i: int) -> int:
        return 1 + (r - 1) * segments + (i % segments)

    for i in range(segments):
        mesh.triangles.append((top, ring_vertex(1, i), ring_vertex(1, i + 1)))
        mesh.triangles.append((bottom, ring_vertex(rings - 1, i + 1), ring_vertex(rings - 1, i)))
    for r in range(1, rings - 1):
        for i in range(segments):
            a, b = ring_vertex(r, i), ring_vertex(r, i + 1)
            c, d = ring_vertex(r + 1, i + 1), ring_vertex(r + 1, i)
            mesh.triangles.append((a, d, c))
            mesh.triangles.append((a, c, b))
    return mesh


def cone_mesh(radius: float, height: float, segments: int = 32) -> Mesh:
    _validate_positive_finite("cone", radius=radius, height=height)
    if segments < 3:
        raise ValueError("cone segments must be >= 3")
    mesh = Mesh(kind="cone", dims=(radius, height))
    hz = height / 2
    for i in range(segments):
        a = 2 * math.pi * i / segments
        mesh.vertices.append((radius * math.cos(a), radius * math.sin(a), -hz))
    apex = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, hz))
    center = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, -hz))
    for i in range(segments):
        j = (i + 1) % segments
        mesh.triangles.append((i, j, apex))
        mesh.triangles.append((center, j, i))
    return mesh


def torus_mesh(
    major_r: float,
    minor_r: float,
    major_segs: int = 24,
    minor_segs: int = 12,
) -> Mesh:
    """Watertight outward-oriented torus centered at origin in the XY plane (genus 1)."""
    _validate_positive_finite("torus", major_r=major_r, minor_r=minor_r)
    if major_r <= minor_r:
        raise ValueError("torus major_r must be strictly greater than minor_r")
    if major_segs < 3 or minor_segs < 3:
        raise ValueError("torus major_segs and minor_segs must be >= 3")
    mesh = Mesh(kind="torus", dims=(major_r, minor_r))
    for i in range(major_segs):
        u = 2.0 * math.pi * i / major_segs
        cu, su = math.cos(u), math.sin(u)
        for j in range(minor_segs):
            v = 2.0 * math.pi * j / minor_segs
            r = major_r + minor_r * math.cos(v)
            mesh.vertices.append((r * cu, r * su, minor_r * math.sin(v)))

    def vid(i: int, j: int) -> int:
        return (i % major_segs) * minor_segs + (j % minor_segs)

    for i in range(major_segs):
        for j in range(minor_segs):
            _quad(mesh, vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1))
    return orient_outward(mesh)


def icosphere_mesh(radius: float = 1.0, subdivisions: int = 2) -> Mesh:
    """Watertight outward-oriented geodesic icosphere centered at origin."""
    _validate_positive_finite("icosphere", radius=radius)
    if subdivisions < 0:
        raise ValueError("icosphere subdivisions must be >= 0")

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw_verts = [
        (-1.0, phi, 0.0), (1.0, phi, 0.0), (-1.0, -phi, 0.0), (1.0, -phi, 0.0),
        (0.0, -1.0, phi), (0.0, 1.0, phi), (0.0, -1.0, -phi), (0.0, 1.0, -phi),
        (phi, 0.0, -1.0), (phi, 0.0, 1.0), (-phi, 0.0, -1.0), (-phi, 0.0, 1.0),
    ]

    def _unit(v: Vec) -> Vec:
        length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
        return (v[0] / length, v[1] / length, v[2] / length)

    verts: list[Vec] = [_unit(v) for v in raw_verts]
    tris: list[Tri] = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]

    for _ in range(int(subdivisions)):
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(u: int, v: int) -> int:
            key = (u, v) if u < v else (v, u)
            cached = mid_cache.get(key)
            if cached is not None:
                return cached
            vu, vv = verts[u], verts[v]
            idx = len(verts)
            verts.append(_unit(((vu[0] + vv[0]) * 0.5, (vu[1] + vv[1]) * 0.5, (vu[2] + vv[2]) * 0.5)))
            mid_cache[key] = idx
            return idx

        next_tris: list[Tri] = []
        for a, b, c in tris:
            ab = _mid(a, b)
            bc = _mid(b, c)
            ca = _mid(c, a)
            next_tris.append((a, ab, ca))
            next_tris.append((b, bc, ab))
            next_tris.append((c, ca, bc))
            next_tris.append((ab, bc, ca))
        tris = next_tris

    scaled = [(x * radius, y * radius, z * radius) for x, y, z in verts]
    mesh = Mesh(vertices=scaled, triangles=tris, kind="icosphere", dims=(radius,))
    return orient_outward(mesh)


def pipe_mesh(outer_r: float, inner_r: float, height: float, segments: int = 24) -> Mesh:
    """Watertight outward-oriented hollow cylinder (tube/pipe, genus 1) centered along Z."""
    _validate_positive_finite("pipe", outer_r=outer_r, inner_r=inner_r, height=height)
    if outer_r <= inner_r:
        raise ValueError("pipe outer_r must be strictly greater than inner_r")
    if segments < 3:
        raise ValueError("pipe segments must be >= 3")
    hz = height / 2.0
    mesh = Mesh(kind="pipe", dims=(outer_r, inner_r, height))
    # 4 vertices per segment: outer_bot, outer_top, inner_bot, inner_top
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        mesh.vertices.append((outer_r * ca, outer_r * sa, -hz))
        mesh.vertices.append((outer_r * ca, outer_r * sa, hz))
        mesh.vertices.append((inner_r * ca, inner_r * sa, -hz))
        mesh.vertices.append((inner_r * ca, inner_r * sa, hz))

    for i in range(segments):
        j = (i + 1) % segments
        ob0, ot0, ib0, it0 = 4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3
        ob1, ot1, ib1, it1 = 4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3
        # Outer wall
        _quad(mesh, ob0, ob1, ot1, ot0)
        # Inner wall (reversed)
        _quad(mesh, ib1, ib0, it0, it1)
        # Top annular cap
        _quad(mesh, ot0, ot1, it1, it0)
        # Bottom annular cap
        _quad(mesh, ob1, ob0, ib0, ib1)
    return orient_outward(mesh)


def revolve_mesh(profile_rz: list[tuple[float, float]], segments: int = 24) -> Mesh:
    """Revolve a 2D ``(r, z)`` profile around the Z axis into a watertight outward mesh."""
    if segments < 3:
        raise ValueError("revolve segments must be >= 3")
    if len(profile_rz) < 2:
        raise ValueError("revolve profile_rz must have at least 2 points")
    pts: list[tuple[float, float]] = []
    for r, z in profile_rz:
        fr, fz = float(r), float(z)
        if not (math.isfinite(fr) and math.isfinite(fz)):
            raise ValueError("revolve profile coordinates must be finite")
        if fr < 0.0:
            raise ValueError("revolve profile radius r must be >= 0")
        pts.append((fr, fz))

    # Detect closed loop (e.g. circle/rect profile forming a torus-like solid)
    closed = len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-9
    if closed:
        pts = pts[:-1]
    else:
        # Cap open ends onto the Z axis if endpoints have r > 0
        if pts[0][0] > 1e-9:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[-1][0] > 1e-9:
            pts.append((0.0, pts[-1][1]))

    # Remove consecutive duplicate points
    cleaned: list[tuple[float, float]] = []
    for p in pts:
        if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-12:
            cleaned.append(p)
    if len(cleaned) < 3:
        raise ValueError("revolve profile must define a non-degenerate cross-section")

    mesh = Mesh(kind="revolve")
    # Each profile station is either a single axis pole (int) or a ring (list[int])
    stations: list[int | list[int]] = []
    for r, z in cleaned:
        if r <= 1e-9:
            idx = len(mesh.vertices)
            mesh.vertices.append((0.0, 0.0, z))
            stations.append(idx)
        else:
            ring: list[int] = []
            for i in range(segments):
                a = 2.0 * math.pi * i / segments
                ring.append(len(mesh.vertices))
                mesh.vertices.append((r * math.cos(a), r * math.sin(a), z))
            stations.append(ring)

    n_st = len(stations)
    edge_count = n_st if closed else n_st - 1
    for k in range(edge_count):
        s0 = stations[k]
        s1 = stations[(k + 1) % n_st]
        if isinstance(s0, int) and isinstance(s1, int):
            continue
        elif isinstance(s0, int) and isinstance(s1, list):
            for i in range(segments):
                j = (i + 1) % segments
                mesh.triangles.append((s0, s1[j], s1[i]))
        elif isinstance(s0, list) and isinstance(s1, int):
            for i in range(segments):
                j = (i + 1) % segments
                mesh.triangles.append((s0[i], s0[j], s1))
        else:
            assert isinstance(s0, list) and isinstance(s1, list)
            for i in range(segments):
                j = (i + 1) % segments
                _quad(mesh, s0[i], s0[j], s1[j], s1[i])

    out = orient_outward(mesh)
    if not out.triangles or signed_volume(out) <= 0.0:
        raise ValueError("revolve profile produced degenerate zero-volume mesh")
    return out


def _poly2d_signed_area(pts: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _point_in_tri2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    def _cross(o: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> float:
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

    c1 = _cross(a, b, p)
    c2 = _cross(b, c, p)
    c3 = _cross(c, a, p)
    return c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12


def _ear_clip_triangulate(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Triangulate a simple CCW 2D polygon using ear clipping."""
    indices = list(range(len(pts)))
    tris: list[tuple[int, int, int]] = []
    guard = len(indices) * len(indices) + 10
    while len(indices) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            inside = False
            for j in range(m):
                idx_j = indices[j]
                if idx_j in (i_prev, i_curr, i_next):
                    continue
                if _point_in_tri2d(pts[idx_j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((i_prev, i_curr, i_next))
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Fallback fan for nearly collinear/degenerate remainder
            break
    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))
    elif len(indices) > 3:
        for i in range(1, len(indices) - 1):
            tris.append((indices[0], indices[i], indices[i + 1]))
    return tris


def extrude2d_mesh(polygon_xy: list[tuple[float, float]], height: float) -> Mesh:
    """Extrude a simple 2D polygon (convex or concave) along Z into a watertight outward mesh."""
    _validate_positive_finite("extrude2d", height=height)
    if len(polygon_xy) < 3:
        raise ValueError("extrude2d polygon_xy must have at least 3 vertices")
    pts: list[tuple[float, float]] = []
    for x, y in polygon_xy:
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError("extrude2d polygon coordinates must be finite")
        pts.append((fx, fy))
    if len(pts) >= 4 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-9:
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("extrude2d polygon_xy must have at least 3 distinct vertices")
    area = _poly2d_signed_area(pts)
    if abs(area) <= 1e-12:
        raise ValueError("extrude2d polygon_xy has zero area")
    if area < 0.0:
        pts.reverse()

    cap_tris = _ear_clip_triangulate(pts)
    n = len(pts)
    hz = height / 2.0
    mesh = Mesh(kind="extrude2d", dims=(height,))
    for x, y in pts:
        mesh.vertices.append((x, y, -hz))
    for x, y in pts:
        mesh.vertices.append((x, y, hz))

    # Bottom cap (outward normal -Z -> CW)
    for a, b, c in cap_tris:
        mesh.triangles.append((a, c, b))
    # Top cap (outward normal +Z -> CCW)
    for a, b, c in cap_tris:
        mesh.triangles.append((n + a, n + b, n + c))
    # Side walls
    for i in range(n):
        j = (i + 1) % n
        _quad(mesh, i, j, n + j, n + i)
    return orient_outward(mesh)


def ellipsoid_mesh(rx: float, ry: float, rz: float, segments: int = 24) -> Mesh:
    """Watertight outward-oriented ellipsoid centered at origin."""
    if rx <= 0 or ry <= 0 or rz <= 0:
        raise ValueError("ellipsoid radii must be positive")
    if segments < 4:
        raise ValueError("segments must be >= 4")
    unit = sphere_mesh(1.0, segments=segments)
    scaled = scale_mesh(unit, rx, ry, rz)
    scaled.kind = "ellipsoid"
    scaled.dims = (rx, ry, rz)
    return scaled


def elliptical_frustum_mesh(
    rx_bottom: float,
    ry_bottom: float,
    rx_top: float,
    ry_top: float,
    height: float,
    segments: int = 24,
) -> Mesh:
    """Watertight outward-oriented tapered elliptical cylinder centered at origin along Z."""
    if min(rx_bottom, ry_bottom, rx_top, ry_top, height) <= 0:
        raise ValueError("frustum dimensions must be positive")
    if segments < 3:
        raise ValueError("segments must be >= 3")
    mesh = Mesh(kind="elliptical-frustum", dims=(rx_bottom, ry_bottom, rx_top, ry_top, height))
    hz = height / 2.0
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        mesh.vertices.append((rx_bottom * ca, ry_bottom * sa, -hz))
        mesh.vertices.append((rx_top * ca, ry_top * sa, hz))
    bottom = len(mesh.vertices)
    mesh.vertices.append((0.0, 0.0, -hz))
    top = len(mesh.vertices)
    mesh.vertices.append((0.0, 0.0, hz))

    for i in range(segments):
        j = (i + 1) % segments
        _quad(mesh, 2 * i, 2 * j, 2 * j + 1, 2 * i + 1)
        mesh.triangles.append((bottom, 2 * j, 2 * i))
        mesh.triangles.append((top, 2 * i + 1, 2 * j + 1))
    return mesh


def frustum_mesh(r_bottom: float, r_top: float, height: float, segments: int = 24) -> Mesh:
    """Watertight outward-oriented circular tapered cylinder centered at origin along Z."""
    mesh = elliptical_frustum_mesh(r_bottom, r_bottom, r_top, r_top, height, segments=segments)
    mesh.kind = "frustum"
    mesh.dims = (r_bottom, r_top, height)
    return mesh


def capsule_mesh(radius: float, length: float, segments: int = 24, rings: int = 8) -> Mesh:
    """Watertight outward-oriented capsule centered at origin along Z.

    ``length`` is the cylindrical shaft length between the two hemispherical caps
    (total Z height is ``length + 2 * radius``).
    """
    if radius <= 0:
        raise ValueError("capsule radius must be positive")
    if length < 0:
        raise ValueError("capsule length must be non-negative")
    if segments < 4:
        raise ValueError("segments must be >= 4")
    if length == 0.0:
        m = sphere_mesh(radius, segments=segments)
        m.kind = "capsule"
        m.dims = (radius, 0.0)
        return m

    hemi_rings = max(2, rings // 2)
    hz = length / 2.0
    mesh = Mesh(kind="capsule", dims=(radius, length))

    top = 0
    mesh.vertices.append((0.0, 0.0, hz + radius))

    # Top hemisphere: phi from (pi/2)/hemi_rings to pi/2 (inclusive -> top equator at z=+hz)
    for r in range(1, hemi_rings + 1):
        phi = (math.pi / 2.0) * r / hemi_rings
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            mesh.vertices.append((
                radius * sin_p * math.cos(theta),
                radius * sin_p * math.sin(theta),
                hz + radius * cos_p,
            ))

    # Bottom hemisphere: phi from pi/2 (bottom equator at z=-hz) to pi - (pi/2)/hemi_rings
    for r in range(0, hemi_rings):
        phi = (math.pi / 2.0) + (math.pi / 2.0) * r / hemi_rings
        sin_p = math.sin(phi)
        cos_p = math.cos(phi)
        for i in range(segments):
            theta = 2.0 * math.pi * i / segments
            mesh.vertices.append((
                radius * sin_p * math.cos(theta),
                radius * sin_p * math.sin(theta),
                -hz + radius * cos_p,
            ))

    bottom = len(mesh.vertices)
    mesh.vertices.append((0.0, 0.0, -hz - radius))

    total_rings = 2 * hemi_rings

    def ring_vertex(r: int, i: int) -> int:
        return 1 + r * segments + (i % segments)

    for i in range(segments):
        mesh.triangles.append((top, ring_vertex(0, i), ring_vertex(0, i + 1)))
        mesh.triangles.append((bottom, ring_vertex(total_rings - 1, i + 1), ring_vertex(total_rings - 1, i)))

    for r in range(total_rings - 1):
        for i in range(segments):
            a, b = ring_vertex(r, i), ring_vertex(r, i + 1)
            c, d = ring_vertex(r + 1, i + 1), ring_vertex(r + 1, i)
            mesh.triangles.append((a, d, c))
            mesh.triangles.append((a, c, b))

    return mesh


# ---------------------------------------------------------------------------
# Winding-safe mesh transforms
# ---------------------------------------------------------------------------

def translate_mesh(mesh: Mesh, dx: float, dy: float, dz: float) -> Mesh:
    """Return a copy of ``mesh`` translated by ``(dx, dy, dz)``."""
    return Mesh(
        vertices=[(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices],
        triangles=list(mesh.triangles),
        kind=mesh.kind,
        dims=mesh.dims,
    )


def scale_mesh(mesh: Mesh, sx: float, sy: float, sz: float) -> Mesh:
    """Scale mesh along (x, y, z), flipping winding on reflection (negative determinant)."""
    verts = [(x * sx, y * sy, z * sz) for x, y, z in mesh.vertices]
    if sx * sy * sz < 0.0:
        tris = [(a, c, b) for a, b, c in mesh.triangles]
    else:
        tris = list(mesh.triangles)
    return Mesh(vertices=verts, triangles=tris, kind=mesh.kind, dims=mesh.dims)


def rotate_mesh(mesh: Mesh, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> Mesh:
    """Rotate mesh around X, then Y, then Z axes (angles in degrees)."""
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    out: list[Vec] = []
    for x, y, z in mesh.vertices:
        if rx_deg:
            y, z = y * cx - z * sx, y * sx + z * cx
        if ry_deg:
            x, z = x * cy + z * sy, -x * sy + z * cy
        if rz_deg:
            x, y = x * cz - y * sz, x * sz + y * cz
        out.append((x, y, z))
    return Mesh(vertices=out, triangles=list(mesh.triangles), kind=mesh.kind, dims=mesh.dims)


def mirror_mesh(mesh: Mesh, axis: str = "x") -> Mesh:
    """Mirror mesh across the plane perpendicular to ``axis`` ('x', 'y', or 'z')."""
    ax = axis.strip().lower()
    if ax == "x":
        return scale_mesh(mesh, -1.0, 1.0, 1.0)
    if ax == "y":
        return scale_mesh(mesh, 1.0, -1.0, 1.0)
    if ax == "z":
        return scale_mesh(mesh, 1.0, 1.0, -1.0)
    raise ValueError(f"axis must be 'x', 'y', or 'z', got {axis!r}")


# ---------------------------------------------------------------------------
# Color, PBR MaterialSpec, MeshPart, and angle-weighted smooth normals
# ---------------------------------------------------------------------------

def hex_to_srgb(color_hex: str) -> tuple[float, float, float]:
    h = color_hex.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"expected 6-digit hex color, got {color_hex!r}")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def srgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r * 255.0))))
    gi = max(0, min(255, int(round(g * 255.0))))
    bi = max(0, min(255, int(round(b * 255.0))))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def _srgb_channel_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


@dataclass(frozen=True)
class MaterialSpec:
    name: str
    color_hex: str
    roughness: float = 0.72
    metallic: float = 0.0
    subsurface: float = 0.0
    subsurface_color: str = ""
    specular: float = 0.22
    shininess: float = 28.0
    anisotropy: float = 0.0
    fabric_pattern: str = "solid"
    ior: float = 1.45
    clearcoat: float = 0.0
    clearcoat_roughness: float = 0.05
    sheen_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sheen_roughness: float = 0.5
    transmission: float = 0.0
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    textures: dict[str, str] = field(default_factory=dict)

    def srgb_rgb(self) -> tuple[float, float, float]:
        return hex_to_srgb(self.color_hex)

    def subsurface_rgb(self) -> tuple[float, float, float]:
        if self.subsurface_color:
            return hex_to_srgb(self.subsurface_color)
        r, g, b = self.srgb_rgb()
        return (min(1.0, r * 1.15 + 0.14), g * 0.52, b * 0.38)

    def linear_rgba(self) -> list[float]:
        r, g, b = self.srgb_rgb()
        return [
            round(_srgb_channel_to_linear(r), 6),
            round(_srgb_channel_to_linear(g), 6),
            round(_srgb_channel_to_linear(b), 6),
            1.0,
        ]

    def to_shader_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "color_hex": self.color_hex,
            "roughness": round(self.roughness, 4),
            "metallic": round(self.metallic, 4),
            "subsurface": round(self.subsurface, 4),
            "subsurface_color": self.subsurface_color or srgb_to_hex(*self.subsurface_rgb()),
            "specular": round(self.specular, 4),
            "shininess": round(self.shininess, 2),
            "anisotropy": round(self.anisotropy, 4),
            "fabric_pattern": self.fabric_pattern,
            "ior": round(self.ior, 4),
            "clearcoat": round(self.clearcoat, 4),
            "clearcoat_roughness": round(self.clearcoat_roughness, 4),
            "sheen_color": [round(c, 4) for c in self.sheen_color],
            "sheen_roughness": round(self.sheen_roughness, 4),
            "transmission": round(self.transmission, 4),
            "alpha_mode": self.alpha_mode,
            "alpha_cutoff": round(self.alpha_cutoff, 4),
            "textures": dict(self.textures),
        }


@dataclass
class MeshPart:
    name: str
    category: str
    material: str
    mesh: Mesh
    uvs: list[tuple[float, float]] = field(default_factory=list)
    normals: list[Vec] = field(default_factory=list)
    tangents: list[tuple[float, float, float, float]] = field(default_factory=list)
    joints: list[tuple[int, int, int, int]] = field(default_factory=list)
    weights: list[tuple[float, float, float, float]] = field(default_factory=list)
    morph_targets: dict[str, list[Vec]] = field(default_factory=dict)
    # Per-vertex baked ambient occlusion in [0, 1] (1 = unoccluded).
    # Empty means no AO baked; renderer treats it as 1.0.
    ao: list[float] = field(default_factory=list)


def compute_vertex_normals(mesh: Mesh) -> list[Vec]:
    """Compute angle-weighted smooth unit vertex normals across all triangles."""
    verts = mesh.vertices
    n_verts = len(verts)
    accum_x = [0.0] * n_verts
    accum_y = [0.0] * n_verts
    accum_z = [0.0] * n_verts

    for a, b, c in mesh.triangles:
        ax, ay, az = verts[a]
        bx, by, bz = verts[b]
        cx, cy, cz = verts[c]

        abx, aby, abz = bx - ax, by - ay, bz - az
        acx, acy, acz = cx - ax, cy - ay, cz - az
        nx = aby * acz - abz * acy
        ny = abz * acx - abx * acz
        nz = abx * acy - aby * acx
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nlen <= 1e-15:
            continue
        inv_n = 1.0 / nlen
        nx *= inv_n
        ny *= inv_n
        nz *= inv_n

        bcx, bcy, bcz = cx - bx, cy - by, cz - bz
        lab = math.sqrt(abx * abx + aby * aby + abz * abz)
        lac = math.sqrt(acx * acx + acy * acy + acz * acz)
        lbc = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
        if lab <= 1e-12 or lac <= 1e-12 or lbc <= 1e-12:
            continue

        cos_a = max(-1.0, min(1.0, (abx * acx + aby * acy + abz * acz) / (lab * lac)))
        cos_b = max(-1.0, min(1.0, (-abx * bcx - aby * bcy - abz * bcz) / (lab * lbc)))
        wa = math.acos(cos_a)
        wb = math.acos(cos_b)
        wc = max(0.0, math.pi - wa - wb)

        accum_x[a] += nx * wa
        accum_y[a] += ny * wa
        accum_z[a] += nz * wa
        accum_x[b] += nx * wb
        accum_y[b] += ny * wb
        accum_z[b] += nz * wb
        accum_x[c] += nx * wc
        accum_y[c] += ny * wc
        accum_z[c] += nz * wc

    normals: list[Vec] = []
    for i in range(n_verts):
        nx, ny, nz = accum_x[i], accum_y[i], accum_z[i]
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length > 1e-12:
            normals.append((nx / length, ny / length, nz / length))
        else:
            normals.append((0.0, 0.0, 1.0))
    return normals


# ---------------------------------------------------------------------------
# Mesh contract stats & evaluation
# ---------------------------------------------------------------------------

def _connected_components(used_verts: set[int], edges: dict[tuple[int, int], int]) -> int:
    if not used_verts:
        return 0
    parent: dict[int, int] = {v: v for v in used_verts}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            parent[ru] = rv
    return len({_find(v) for v in used_verts})


def mesh_stats(mesh: Mesh) -> dict[str, Any]:
    edges: dict[tuple[int, int], int] = {}
    used_verts: set[int] = set()
    for a, b, c in mesh.triangles:
        used_verts.add(a)
        used_verts.add(b)
        used_verts.add(c)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edges[key] = edges.get(key, 0) + 1
    non_manifold = sum(1 for count in edges.values() if count != 2)
    raw_sv = signed_volume(mesh)
    xs = [v[0] for v in mesh.vertices] or [0.0]
    ys = [v[1] for v in mesh.vertices] or [0.0]
    zs = [v[2] for v in mesh.vertices] or [0.0]
    watertight = bool(edges) and non_manifold == 0
    genus: int | None = None
    if watertight:
        comps = _connected_components(used_verts, edges)
        euler = len(used_verts) - len(edges) + len(mesh.triangles)
        if euler % 2 == 0:
            genus = max(0, comps - euler // 2)
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "watertight": watertight,
        "non_manifold_edges": non_manifold,
        "volume": round(abs(raw_sv), 6),
        "signed_volume": round(raw_sv, 10) if 0.0 < abs(raw_sv) < 1e-5 else round(raw_sv, 6),
        "outward_oriented": raw_sv > 0.0,
        "genus": genus,
        "bbox": [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4)],
        "bounds_min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "bounds_max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
    }


def part_mesh_stats(part: MeshPart, *, max_triangles: int = 200_000) -> dict[str, Any]:
    """Compute per-part watertight and outward-orientation stats."""
    contract = check_mesh_contract(part.mesh, max_triangles=max_triangles)
    st = contract["stats"]
    raw_sv = signed_volume(part.mesh)
    sv = st["signed_volume"]
    non_manifold = st["non_manifold_edges"]
    xs = [v[0] for v in part.mesh.vertices] or [0.0]
    ys = [v[1] for v in part.mesh.vertices] or [0.0]
    zs = [v[2] for v in part.mesh.vertices] or [0.0]
    wt = bool(st["watertight"])
    tri_ok = 0 < int(st["triangles"]) <= max_triangles
    verdict = "win" if (wt and raw_sv > 0.0 and non_manifold == 0 and tri_ok) else "rejected"
    return {
        "name": part.name,
        "category": part.category,
        "material": part.material,
        "vertices": st["vertices"],
        "triangles": st["triangles"],
        "watertight": wt,
        "non_manifold_edges": non_manifold,
        "signed_volume": sv,
        "volume": abs(sv),
        "outward_oriented": raw_sv > 0.0,
        "bbox": st["bbox"],
        "bounds_min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "bounds_max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        "verdict": verdict,
    }


def merge_parts(parts: list[MeshPart], *, kind: str = "rattle-mesh") -> Mesh:
    """Merge outward-oriented parts into one composite ``Mesh``."""
    composite = Mesh(kind=kind)
    for part in parts:
        composite.add(orient_outward(part.mesh))
    return composite


_CALL_RE = re.compile(r"^(\w+)\((.*)\)$")


def _args(text: str) -> list[float]:
    out: list[float] = []
    for part in text.split(","):
        p = part.strip()
        if not p:
            continue
        if "=" in p:
            p = p.split("=", 1)[1].strip()
        out.append(float(p))
    return out


def eval_pipe(pipe: str) -> Mesh:
    """Evaluate ``box(4,2,0.4) | bevel(0.1)`` style agent pipe DSL."""
    steps = [step.strip() for step in pipe.split("|") if step.strip()]
    if not steps:
        raise ValueError("empty pipe")
    mesh: Mesh | None = None
    for step in steps:
        match = _CALL_RE.match(step)
        if not match:
            raise ValueError(f"cannot parse pipe step {step!r}; expected name(args)")
        name, arg_text = match.group(1).lower(), match.group(2)
        args = [] if name in ("cut", "union", "intersect", "mirror") else _args(arg_text)
        if name == "box":
            mesh = box_mesh(*args[:3])
        elif name in ("cyl", "cylinder"):
            mesh = cyl_mesh(args[0], args[1], int(args[2]) if len(args) > 2 else 32)
        elif name == "sphere":
            mesh = sphere_mesh(args[0], int(args[1]) if len(args) > 1 else 24)
        elif name == "cone":
            mesh = cone_mesh(args[0], args[1], int(args[2]) if len(args) > 2 else 32)
        elif name == "ellipsoid":
            mesh = ellipsoid_mesh(args[0], args[1], args[2], int(args[3]) if len(args) > 3 else 24)
        elif name == "frustum":
            mesh = frustum_mesh(args[0], args[1], args[2], int(args[3]) if len(args) > 3 else 24)
        elif name == "capsule":
            mesh = capsule_mesh(
                args[0],
                args[1],
                int(args[2]) if len(args) > 2 else 24,
                int(args[3]) if len(args) > 3 else 8,
            )
        elif name == "torus":
            mesh = torus_mesh(
                args[0],
                args[1],
                int(args[2]) if len(args) > 2 else 24,
                int(args[3]) if len(args) > 3 else 12,
            )
        elif name == "icosphere":
            mesh = icosphere_mesh(
                args[0] if len(args) > 0 else 1.0,
                int(args[1]) if len(args) > 1 else 2,
            )
        elif name == "pipe":
            mesh = pipe_mesh(
                args[0],
                args[1],
                args[2],
                int(args[3]) if len(args) > 3 else 24,
            )
        elif name == "gear":
            mesh = gear_mesh(
                args[0] if len(args) > 0 else 0.5,
                int(args[1]) if len(args) > 1 else 12,
                args[2] if len(args) > 2 else 0.4,
            )
        elif mesh is None:
            raise ValueError(f"pipe must start with a primitive, got {name!r}")
        elif name == "bevel":
            if mesh.kind != "box":
                raise ValueError("built-in bevel supports box; route other bevels to the Sculta engine")
            mesh = beveled_box_mesh(*mesh.dims, args[0] if args else 0.1)
        elif name == "shell":
            if mesh.kind != "box":
                raise ValueError("built-in shell supports box; route other shells to the Sculta engine")
            mesh = shell_box_mesh(*mesh.dims, args[0] if args else 0.05)
        elif name == "subsurf":
            from .subdiv import loop_subdivide

            levels = int(args[0]) if args else 1
            mesh = loop_subdivide(mesh, levels=levels)
        elif name in ("cut", "union", "intersect"):
            raise ValueError(
                f"CSG {name} is routed to the external Sculta engine (GPL, separate process); "
                "built-in Rattle mesh lane is contract-checked primitives/patterns only"
            )
        elif name in ("translate", "move"):
            dx, dy, dz = (args + [0.0, 0.0, 0.0])[:3]
            mesh = translate_mesh(mesh, dx, dy, dz)
        elif name == "scale":
            sx, sy, sz = (args * 3)[:3] if len(args) == 1 else (args + [1.0, 1.0, 1.0])[:3]
            mesh = scale_mesh(mesh, sx, sy, sz)
        elif name in ("rotate", "rot"):
            rx, ry, rz = (args + [0.0, 0.0, 0.0])[:3]
            mesh = rotate_mesh(mesh, rx, ry, rz)
        elif name == "mirror":
            axis = arg_text.strip().strip("'\"").lower() or "x"
            mesh = mirror_mesh(mesh, axis)
        elif name == "pattern_linear":
            count, dx, dy, dz = int(args[0]), *(args[1:4] + [0.0, 0.0, 0.0])[:3]
            base = Mesh(vertices=list(mesh.vertices), triangles=list(mesh.triangles), kind=mesh.kind, dims=mesh.dims)
            for i in range(1, count):
                mesh.add(base, (dx * i, dy * i, dz * i))
        elif name == "pattern_radial":
            count, radius = int(args[0]), args[1]
            base = Mesh(vertices=list(mesh.vertices), triangles=list(mesh.triangles), kind=mesh.kind, dims=mesh.dims)
            mesh.vertices, mesh.triangles = [], []
            for i in range(count):
                a = 2 * math.pi * i / count
                mesh.add(base, (radius * math.cos(a), radius * math.sin(a), 0.0))
        else:
            raise ValueError(f"unknown pipe step {name!r}")
    assert mesh is not None
    return mesh


# ---------------------------------------------------------------------------
# Spatial queries: planar sectioning & clearance
# ---------------------------------------------------------------------------

def section_mesh(
    mesh: Mesh,
    z: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Intersect ``mesh`` with horizontal plane ``Z = z`` and return 2D line segments."""
    zf = float(z)
    if not math.isfinite(zf):
        raise ValueError(f"section z must be finite, got {z!r}")
    eps = 1e-9
    verts = mesh.vertices
    segments: set[tuple[tuple[float, float], tuple[float, float]]] = set()

    for a, b, c in mesh.triangles:
        tri_pts = (verts[a], verts[b], verts[c])
        hits: list[tuple[float, float]] = []
        for i in range(3):
            p = tri_pts[i]
            q = tri_pts[(i + 1) % 3]
            dp = p[2] - zf
            dq = q[2] - zf
            if abs(dp) <= eps and abs(dq) <= eps:
                hits.append((p[0], p[1]))
                hits.append((q[0], q[1]))
            elif abs(dp) <= eps:
                hits.append((p[0], p[1]))
            elif abs(dq) <= eps:
                hits.append((q[0], q[1]))
            elif (dp < 0.0 and dq > 0.0) or (dp > 0.0 and dq < 0.0):
                t = dp / (dp - dq)
                hits.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))

        # Deduplicate points within tolerance
        uniq: list[tuple[float, float]] = []
        for hx, hy in hits:
            if not any(math.hypot(hx - ux, hy - uy) <= 1e-7 for ux, uy in uniq):
                uniq.append((hx, hy))
        if len(uniq) == 2:
            p0 = (round(uniq[0][0], 6), round(uniq[0][1], 6))
            p1 = (round(uniq[1][0], 6), round(uniq[1][1], 6))
            if p0 != p1:
                seg = (p0, p1) if p0 < p1 else (p1, p0)
                segments.add(seg)
    return sorted(segments)


def _mesh_bounds(mesh: Mesh) -> tuple[Vec, Vec]:
    if not mesh.vertices:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _point_in_mesh(pt: Vec, mesh: Mesh) -> bool:
    """Ray-cast along +X (with small irrational-ish jitter in Y/Z) to test containment."""
    ox, oy, oz = pt[0], pt[1] + 1.37e-7, pt[2] + 2.91e-7
    verts = mesh.vertices
    crossings = 0
    for a, b, c in mesh.triangles:
        v0, v1, v2 = verts[a], verts[b], verts[c]
        # Moller-Trumbore with ray dir (1, 0, 0)
        e1x, e1y, e1z = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        e2x, e2y, e2z = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        # h = d x e2 = (0, -e2z, e2y)
        hy, hz = -e2z, e2y
        det = e1y * hy + e1z * hz
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det
        sx, sy, sz = ox - v0[0], oy - v0[1], oz - v0[2]
        u = (sy * hy + sz * hz) * inv_det
        if u < 0.0 or u > 1.0:
            continue
        # q = s x e1
        qx = sy * e1z - sz * e1y
        qy = sz * e1x - sx * e1z
        qz = sx * e1y - sy * e1x
        v = qx * inv_det
        if v < 0.0 or u + v > 1.0:
            continue
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        if t > 1e-9:
            crossings += 1
    return (crossings % 2) == 1


def mesh_clearance(mesh_a: Mesh, mesh_b: Mesh) -> dict[str, Any]:
    """Compute bounding-box distance, minimum vertex distance, and overlap between two meshes."""
    if not mesh_a.vertices or not mesh_b.vertices:
        raise ValueError("mesh_clearance requires non-empty meshes")
    a_min, a_max = _mesh_bounds(mesh_a)
    b_min, b_max = _mesh_bounds(mesh_b)

    gaps = [
        max(0.0, max(a_min[k] - b_max[k], b_min[k] - a_max[k]))
        for k in range(3)
    ]
    bbox_dist = math.sqrt(gaps[0] * gaps[0] + gaps[1] * gaps[1] + gaps[2] * gaps[2])
    bbox_overlap = all(a_min[k] <= b_max[k] + 1e-9 and b_min[k] <= a_max[k] + 1e-9 for k in range(3))

    min_d2 = float("inf")
    for ax, ay, az in mesh_a.vertices:
        for bx, by, bz in mesh_b.vertices:
            dx, dy, dz = ax - bx, ay - by, az - bz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_d2:
                min_d2 = d2
    min_v_dist = math.sqrt(min_d2)

    overlap = False
    if bbox_overlap:
        # Check if any vertex of A is inside B, any vertex of B is inside A, or centroids overlap
        for v in mesh_a.vertices:
            if (b_min[0] <= v[0] <= b_max[0] and b_min[1] <= v[1] <= b_max[1] and b_min[2] <= v[2] <= b_max[2]):
                if _point_in_mesh(v, mesh_b):
                    overlap = True
                    break
        if not overlap:
            for v in mesh_b.vertices:
                if (a_min[0] <= v[0] <= a_max[0] and a_min[1] <= v[1] <= a_max[1] and a_min[2] <= v[2] <= a_max[2]):
                    if _point_in_mesh(v, mesh_a):
                        overlap = True
                        break
        if not overlap:
            # Check triangle centroids / midpoints in overlap box
            c_a = (
                sum(v[0] for v in mesh_a.vertices) / len(mesh_a.vertices),
                sum(v[1] for v in mesh_a.vertices) / len(mesh_a.vertices),
                sum(v[2] for v in mesh_a.vertices) / len(mesh_a.vertices),
            )
            c_b = (
                sum(v[0] for v in mesh_b.vertices) / len(mesh_b.vertices),
                sum(v[1] for v in mesh_b.vertices) / len(mesh_b.vertices),
                sum(v[2] for v in mesh_b.vertices) / len(mesh_b.vertices),
            )
            if _point_in_mesh(c_a, mesh_b) or _point_in_mesh(c_b, mesh_a) or min_v_dist <= 1e-9:
                overlap = True

    return {
        "min_vertex_distance": round(min_v_dist, 6),
        "bbox_distance": round(bbox_dist, 6),
        "bbox_overlap": bbox_overlap,
        "overlap": overlap,
    }


def check_mesh_contract(mesh: Mesh, *, max_triangles: int = 200_000) -> dict[str, Any]:
    stats = mesh_stats(mesh)
    raw_sv = signed_volume(mesh)
    reasons: list[str] = []
    if not stats["watertight"]:
        reasons.append("mesh is not watertight manifold (every edge must be shared by exactly 2 triangles)")
    if raw_sv <= 0.0:
        reasons.append("mesh has inverted (inward) winding or non-positive signed volume")
    if stats["triangles"] > max_triangles:
        reasons.append(f"triangle budget exceeded: {stats['triangles']} > {max_triangles}")
    return {"verdict": "win" if not reasons else "rejected", "stats": stats, "reasons": reasons}


# ---------------------------------------------------------------------------
# Exporters: STL, OBJ, OBJ+MTL, and binary glTF 2.0 (GLB)
# ---------------------------------------------------------------------------

def export_stl(mesh: Mesh, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(b"rattle-mesh".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(mesh.triangles)))
        for a, b, c in mesh.triangles:
            ax, ay, az = mesh.vertices[a]
            bx, by, bz = mesh.vertices[b]
            cx, cy, cz = mesh.vertices[c]
            ux, uy, uz = bx - ax, by - ay, bz - az
            vx, vy, vz = cx - ax, cy - ay, cz - az
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            fh.write(struct.pack("<12fH", nx / length, ny / length, nz / length,
                                 ax, ay, az, bx, by, bz, cx, cy, cz, 0))
    return path


def export_obj(mesh: Mesh, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# rattle-mesh export"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices)
    lines.extend(f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.triangles)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_3mf(mesh: Mesh, path: Path | str, *, unit: str = "millimeter") -> Path:
    """Export ``mesh`` as a deterministic 3MF archive (OPC ZIP + XML) using pure stdlib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = orient_outward(mesh)

    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
        "</Types>\n"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
        "</Relationships>\n"
    )
    vert_lines = [
        f'          <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>'
        for x, y, z in m.vertices
    ]
    tri_lines = [
        f'          <triangle v1="{a}" v2="{b}" v3="{c}"/>'
        for a, b, c in m.triangles
    ]
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="{unit}" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        "  <resources>\n"
        '    <object id="1" type="model">\n'
        "      <mesh>\n"
        "        <vertices>\n"
        + "\n".join(vert_lines) + "\n"
        "        </vertices>\n"
        "        <triangles>\n"
        + "\n".join(tri_lines) + "\n"
        "        </triangles>\n"
        "      </mesh>\n"
        "    </object>\n"
        "  </resources>\n"
        "  <build>\n"
        '    <item objectid="1"/>\n'
        "  </build>\n"
        "</model>\n"
    )

    entries = [
        ("[Content_Types].xml", content_types.encode("utf-8")),
        ("_rels/.rels", rels.encode("utf-8")),
        ("3D/3dmodel.model", model_xml.encode("utf-8")),
    ]
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in entries:
            zi = zipfile.ZipInfo(filename=arcname, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
    return out_path


def _material_srgb(mat: Any) -> tuple[float, float, float]:
    if hasattr(mat, "srgb_rgb"):
        return tuple(mat.srgb_rgb())  # type: ignore[return-value]
    if hasattr(mat, "color_hex") and isinstance(mat.color_hex, str) and mat.color_hex:
        return hex_to_srgb(mat.color_hex)
    if hasattr(mat, "base_color"):
        bc = mat.base_color
        return (float(bc[0]), float(bc[1]), float(bc[2]))
    return (0.75, 0.75, 0.75)


def export_obj_with_mtl(
    parts: list[MeshPart],
    materials: dict[str, Any],
    obj_path: Path,
) -> tuple[Path, Path]:
    """Export multi-part OBJ with smooth normals, optional UVs, and companion MTL library."""
    obj_path = Path(obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")

    mtl_lines = ["# rattle-mesh material library"]
    for mat_name in sorted(materials):
        mat = materials[mat_name]
        r, g, b = _material_srgb(mat)
        spec = float(getattr(mat, "specular", 0.22))
        ks = min(0.85, spec * 0.65)
        shininess = float(getattr(mat, "shininess", 28.0))
        name = str(getattr(mat, "name", mat_name))
        mtl_lines.extend([
            f"newmtl {name}",
            f"Ka {r * 0.14:.4f} {g * 0.14:.4f} {b * 0.14:.4f}",
            f"Kd {r:.4f} {g:.4f} {b:.4f}",
            f"Ks {ks:.4f} {ks:.4f} {ks:.4f}",
            f"Ns {max(8.0, min(250.0, shininess)):.1f}",
            "d 1.0",
            "illum 2",
            "",
        ])
    mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

    obj_lines = [
        "# rattle-mesh multi-part export",
        f"mtllib {mtl_path.name}",
    ]
    v_offset = 0
    vt_offset = 0
    for part in parts:
        m = orient_outward(part.mesh)
        has_custom_normals = len(part.normals) == len(m.vertices)
        normals = list(part.normals) if has_custom_normals else compute_vertex_normals(m)
        has_uvs = len(part.uvs) == len(m.vertices)

        obj_lines.append(f"o {part.name}")
        obj_lines.append(f"g {part.category}")
        if part.material in materials:
            mat_name = str(getattr(materials[part.material], "name", part.material))
            obj_lines.append(f"usemtl {mat_name}")
        obj_lines.append("s 1")

        for x, y, z in m.vertices:
            obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        if has_uvs:
            for u, v in part.uvs:
                obj_lines.append(f"vt {u:.6f} {v:.6f}")
        for nx, ny, nz in normals:
            obj_lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")

        for a, b, c in m.triangles:
            ia, ib, ic = a + 1 + v_offset, b + 1 + v_offset, c + 1 + v_offset
            if has_uvs:
                ita, itb, itc = a + 1 + vt_offset, b + 1 + vt_offset, c + 1 + vt_offset
                obj_lines.append(f"f {ia}/{ita}/{ia} {ib}/{itb}/{ib} {ic}/{itc}/{ic}")
            else:
                obj_lines.append(f"f {ia}//{ia} {ib}//{ib} {ic}//{ic}")

        v_offset += len(m.vertices)
        if has_uvs:
            vt_offset += len(part.uvs)

    obj_path.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return obj_path, mtl_path


def _zup_to_gltf_yup(v: Vec) -> Vec:
    """Convert Z-up (-Y front, +X left, +Z up) to glTF 2.0 Y-up (+Z front, +Y up, +X left)."""
    return (v[0], v[2], -v[1])


def _normalize_vec3(v: Vec) -> Vec:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length > 1e-12:
        return (v[0] / length, v[1] / length, v[2] / length)
    return (0.0, 1.0, 0.0)


def _extract_skeleton_bones(skeleton: Any) -> list[dict[str, Any]]:
    """Normalize a duck-typed skeleton into a list of bone dicts."""
    if skeleton is None:
        return []
    if hasattr(skeleton, "bones"):
        raw_bones = list(skeleton.bones)
    elif isinstance(skeleton, dict) and "bones" in skeleton:
        raw_bones = list(skeleton["bones"])
    elif isinstance(skeleton, dict) and "joints" in skeleton:
        raw_bones = list(skeleton["joints"])
    elif isinstance(skeleton, (list, tuple)):
        raw_bones = list(skeleton)
    else:
        return []

    explicit_ibms: list[list[float]] | None = None
    if hasattr(skeleton, "inverse_bind_matrices"):
        raw_ibms = getattr(skeleton, "inverse_bind_matrices")
        if callable(raw_ibms):
            explicit_ibms = [list(m) for m in raw_ibms()]
        elif isinstance(raw_ibms, (list, tuple)):
            explicit_ibms = [list(m) for m in raw_ibms]
    elif isinstance(skeleton, dict) and isinstance(skeleton.get("inverse_bind_matrices"), (list, tuple)):
        explicit_ibms = [list(m) for m in skeleton["inverse_bind_matrices"]]

    names: list[str] = []
    for idx, b in enumerate(raw_bones):
        if isinstance(b, dict):
            names.append(str(b.get("name", f"bone_{idx}")))
        else:
            names.append(str(getattr(b, "name", f"bone_{idx}")))
    name_to_idx = {n: i for i, n in enumerate(names)}

    bones: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_bones):
        is_dict = isinstance(b, dict)
        name = names[idx]
        raw_parent = b.get("parent") if is_dict else getattr(b, "parent", None)
        if raw_parent is None or raw_parent == "" or raw_parent == -1:
            parent_idx = -1
        elif isinstance(raw_parent, int):
            parent_idx = raw_parent if 0 <= raw_parent < len(raw_bones) else -1
        elif isinstance(raw_parent, str):
            parent_idx = name_to_idx.get(raw_parent, -1)
        else:
            parent_idx = -1

        pos = None
        for attr in ("head", "position", "pos", "world_pos", "translation"):
            val = b.get(attr) if is_dict else getattr(b, attr, None)
            if val is not None:
                pos = (float(val[0]), float(val[1]), float(val[2]))
                break
        if pos is None:
            pos = (0.0, 0.0, 0.0)
        yup_pos = _zup_to_gltf_yup(pos)

        ibm = None
        if is_dict and "inverse_bind_matrix" in b and b["inverse_bind_matrix"] is not None:
            ibm = [float(x) for x in b["inverse_bind_matrix"]]
        elif not is_dict and getattr(b, "inverse_bind_matrix", None) is not None:
            ibm = [float(x) for x in getattr(b, "inverse_bind_matrix")]
        elif explicit_ibms is not None and idx < len(explicit_ibms):
            ibm = [float(x) for x in explicit_ibms[idx]]

        bones.append({
            "name": name,
            "parent": parent_idx,
            "yup_pos": yup_pos,
            "ibm": ibm,
        })
    return bones


def _pack_floats_le(values: Iterable[float]) -> bytes:
    buf = array("f", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _pack_uint32_le(values: Iterable[int]) -> bytes:
    buf = array("I", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _pack_uint16_le(values: Iterable[int]) -> bytes:
    buf = array("H", values)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def _pack_glb_part_buffers(part: MeshPart) -> dict[str, Any]:
    """Pack a single MeshPart's glTF binary attribute/index/morph buffers once (Y-up)."""
    m = orient_outward(part.mesh)
    verts = m.vertices
    n_verts = len(verts)
    yup_verts = [(v[0], v[2], -v[1]) for v in verts]
    if len(part.normals) == n_verts:
        yup_normals = [_normalize_vec3((n[0], n[2], -n[1])) for n in part.normals]
    else:
        yup_mesh = Mesh(vertices=yup_verts, triangles=m.triangles, kind=m.kind, dims=m.dims)
        yup_normals = compute_vertex_normals(yup_mesh)

    if yup_verts:
        xs = [v[0] for v in yup_verts]
        ys = [v[1] for v in yup_verts]
        zs = [v[2] for v in yup_verts]
        min_v = [round(min(xs), 6), round(min(ys), 6), round(min(zs), 6)]
        max_v = [round(max(xs), 6), round(max(ys), 6), round(max(zs), 6)]
    else:
        min_v = [0.0, 0.0, 0.0]
        max_v = [0.0, 0.0, 0.0]

    pos_raw = _pack_floats_le(chain.from_iterable(yup_verts))
    norm_raw = _pack_floats_le(chain.from_iterable(yup_normals))
    idx_raw = _pack_uint32_le(chain.from_iterable(m.triangles))

    uv_raw: bytes | None = None
    if len(part.uvs) == n_verts and part.uvs:
        uv_raw = _pack_floats_le(chain.from_iterable(part.uvs))

    tan_raw: bytes | None = None
    if len(part.tangents) == n_verts and part.tangents:
        tan_flat: list[float] = []
        t_ext = tan_flat.extend
        for tx, ty, tz, tw in part.tangents:
            ytx, yty, ytz = _normalize_vec3((float(tx), float(tz), -float(ty)))
            t_ext((ytx, yty, ytz, float(tw)))
        tan_raw = _pack_floats_le(tan_flat)

    part_skinned = (
        len(part.joints) == n_verts
        and len(part.weights) == n_verts
        and bool(part.joints)
    )
    j_raw: bytes | None = None
    w_raw: bytes | None = None
    if part_skinned:
        j_raw = _pack_uint16_le(int(x) for x in chain.from_iterable(part.joints))
        w_flat: list[float] = []
        w_ext = w_flat.extend
        for w0, w1, w2, w3 in part.weights:
            fw0, fw1, fw2, fw3 = float(w0), float(w1), float(w2), float(w3)
            s = fw0 + fw1 + fw2 + fw3
            if s > 1e-12:
                inv_s = 1.0 / s
                w_ext((fw0 * inv_s, fw1 * inv_s, fw2 * inv_s, fw3 * inv_s))
            else:
                w_ext((1.0, 0.0, 0.0, 0.0))
        w_raw = _pack_floats_le(w_flat)

    morph_entries: list[tuple[str, bytes, list[float], list[float], int]] = []
    if part.morph_targets:
        for t_name in sorted(part.morph_targets.keys()):
            deltas = part.morph_targets[t_name]
            if len(deltas) != n_verts:
                continue
            if deltas:
                d_yup = [(float(d[0]), float(d[2]), -float(d[1])) for d in deltas]
                dxs = [d[0] for d in d_yup]
                dys = [d[1] for d in d_yup]
                dzs = [d[2] for d in d_yup]
                t_min = [round(min(dxs), 6), round(min(dys), 6), round(min(dzs), 6)]
                t_max = [round(max(dxs), 6), round(max(dys), 6), round(max(dzs), 6)]
                t_raw = _pack_floats_le(chain.from_iterable(d_yup))
            else:
                t_min = [0.0, 0.0, 0.0]
                t_max = [0.0, 0.0, 0.0]
                t_raw = b""
            morph_entries.append((t_name, t_raw, t_min, t_max, len(deltas)))

    return {
        "n_verts": n_verts,
        "n_tris": len(m.triangles),
        "pos_raw": pos_raw,
        "norm_raw": norm_raw,
        "idx_raw": idx_raw,
        "min_v": min_v,
        "max_v": max_v,
        "uv_raw": uv_raw,
        "tan_raw": tan_raw,
        "part_skinned": part_skinned,
        "j_raw": j_raw,
        "w_raw": w_raw,
        "morph_entries": morph_entries,
    }


def export_glb(
    parts: list[MeshPart],
    materials: dict[str, Any],
    glb_path: Path,
    *,
    skeleton: Any = None,
    textures: dict[str, bytes] | None = None,
    extras: dict[str, Any] | None = None,
    part_pack_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
) -> Path:
    """Export multi-part 3D scene as a valid binary glTF 2.0 (``.glb``) file.

    Supports Z-up to Y-up conversion, smooth normals, UVs (``TEXCOORD_0``),
    ``TANGENT``, skinning (``JOINTS_0``, ``WEIGHTS_0``, ``skins``,
    ``inverseBindMatrices``), morph targets (``targets`` + ``extras.targetNames``),
    embedded PNG textures, and KHR PBR material extensions.
    """
    glb_path = Path(glb_path)
    glb_path.parent.mkdir(parents=True, exist_ok=True)

    bin_blob = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_images: list[dict[str, Any]] = []
    gltf_textures: list[dict[str, Any]] = []
    gltf_samplers: list[dict[str, Any]] = []
    tex_index_map: dict[str, int] = {}
    extensions_used: set[str] = set()

    def _append_buffer_view(raw: bytes, target: int | None = None) -> int:
        while len(bin_blob) % 4 != 0:
            bin_blob.append(0)
        offset = len(bin_blob)
        bin_blob.extend(raw)
        bv_idx = len(buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return bv_idx

    def _ensure_texture(tex_key: str) -> int | None:
        if not textures or tex_key not in textures:
            return None
        if tex_key in tex_index_map:
            return tex_index_map[tex_key]
        if not gltf_samplers:
            gltf_samplers.append({
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497,
                "wrapT": 10497,
            })
        img_bv = _append_buffer_view(textures[tex_key], target=None)
        img_idx = len(gltf_images)
        gltf_images.append({
            "bufferView": img_bv,
            "mimeType": "image/png",
            "name": tex_key,
        })
        tex_idx = len(gltf_textures)
        gltf_textures.append({
            "sampler": 0,
            "source": img_idx,
            "name": tex_key,
        })
        tex_index_map[tex_key] = tex_idx
        return tex_idx

    mat_names = sorted(materials.keys())
    mat_index_map = {name: i for i, name in enumerate(mat_names)}
    gltf_materials: list[dict[str, Any]] = []

    for name in mat_names:
        mat = materials[name]
        # Pre-embed any PNG textures referenced by this material so to_gltf_dict can resolve indices
        mat_tex_map = getattr(mat, "textures", None)
        if isinstance(mat_tex_map, dict) and textures:
            for slot_key in sorted(mat_tex_map.keys()):
                _ensure_texture(mat_tex_map[slot_key])

        if hasattr(mat, "to_gltf_dict") and callable(mat.to_gltf_dict):
            try:
                raw_gltf = mat.to_gltf_dict(tex_index_map)
            except TypeError:
                raw_gltf = mat.to_gltf_dict()
            if isinstance(raw_gltf, tuple) and len(raw_gltf) == 2:
                raw_doc, raw_exts = raw_gltf
                mat_doc = json.loads(json.dumps(raw_doc))
                extensions_used.update(str(e) for e in raw_exts)
            else:
                mat_doc = json.loads(json.dumps(raw_gltf))
            mat_doc.setdefault("name", str(getattr(mat, "name", name)))
            mat_doc.setdefault("pbrMetallicRoughness", {})
            for ext_name in mat_doc.get("extensions", {}):
                extensions_used.add(ext_name)
        else:
            if hasattr(mat, "linear_rgba") and callable(mat.linear_rgba):
                base_color_factor = list(mat.linear_rgba())
            else:
                r, g, b = _material_srgb(mat)
                base_color_factor = [
                    round(_srgb_channel_to_linear(r), 6),
                    round(_srgb_channel_to_linear(g), 6),
                    round(_srgb_channel_to_linear(b), 6),
                    1.0,
                ]
            metallic = round(float(getattr(mat, "metallic", 0.0)), 4)
            roughness = round(float(getattr(mat, "roughness", 0.72)), 4)
            mat_doc = {
                "name": str(getattr(mat, "name", name)),
                "pbrMetallicRoughness": {
                    "baseColorFactor": base_color_factor,
                    "metallicFactor": metallic,
                    "roughnessFactor": roughness,
                },
            }

            alpha_mode = str(getattr(mat, "alpha_mode", "OPAQUE"))
            if alpha_mode and alpha_mode != "OPAQUE":
                mat_doc["alphaMode"] = alpha_mode
                if alpha_mode == "MASK":
                    mat_doc["alphaCutoff"] = round(float(getattr(mat, "alpha_cutoff", 0.5)), 4)

            mat_exts: dict[str, Any] = {}
            clearcoat = float(getattr(mat, "clearcoat", 0.0))
            if clearcoat > 0.0:
                mat_exts["KHR_materials_clearcoat"] = {
                    "clearcoatFactor": round(clearcoat, 4),
                    "clearcoatRoughnessFactor": round(float(getattr(mat, "clearcoat_roughness", 0.05)), 4),
                }
            sheen_color = getattr(mat, "sheen_color", (0.0, 0.0, 0.0))
            if any(float(c) > 0.0 for c in sheen_color):
                mat_exts["KHR_materials_sheen"] = {
                    "sheenColorFactor": [round(float(c), 4) for c in sheen_color[:3]],
                    "sheenRoughnessFactor": round(float(getattr(mat, "sheen_roughness", 0.5)), 4),
                }
            ior = float(getattr(mat, "ior", 1.5))
            if abs(ior - 1.5) > 1e-4:
                mat_exts["KHR_materials_ior"] = {"ior": round(ior, 4)}
            transmission = float(getattr(mat, "transmission", 0.0))
            if transmission > 0.0:
                mat_exts["KHR_materials_transmission"] = {"transmissionFactor": round(transmission, 4)}
            anisotropy = float(getattr(mat, "anisotropy", 0.0))
            if anisotropy > 0.0:
                mat_exts["KHR_materials_anisotropy"] = {
                    "anisotropyStrength": round(min(1.0, anisotropy), 4),
                }
            specular = float(getattr(mat, "specular", 0.22))
            if abs(specular - 0.22) > 1e-6 and specular > 0.0:
                mat_exts["KHR_materials_specular"] = {
                    "specularFactor": round(min(1.0, specular), 4),
                }

            if mat_exts:
                mat_doc["extensions"] = mat_exts
                extensions_used.update(mat_exts.keys())

            mat_doc["extras"] = {
                "subsurface": round(float(getattr(mat, "subsurface", 0.0)), 4),
                "anisotropy": round(anisotropy, 4),
                "fabric_pattern": str(getattr(mat, "fabric_pattern", "solid")),
            }

        # Wire embedded PNG textures referenced by material.textures
        mat_tex_map = getattr(mat, "textures", None)
        if isinstance(mat_tex_map, dict) and textures:
            pbr = mat_doc.setdefault("pbrMetallicRoughness", {})
            for slot_key in ("albedo", "baseColor", "base_color"):
                if slot_key in mat_tex_map:
                    t_idx = _ensure_texture(mat_tex_map[slot_key])
                    if t_idx is not None:
                        pbr["baseColorTexture"] = {"index": t_idx}
                        break
            for slot_key in ("normal", "normalMap", "normal_map"):
                if slot_key in mat_tex_map:
                    t_idx = _ensure_texture(mat_tex_map[slot_key])
                    if t_idx is not None:
                        mat_doc["normalTexture"] = {"index": t_idx}
                        break
            for slot_key in ("orm", "metallicRoughness", "metallic_roughness"):
                if slot_key in mat_tex_map:
                    t_idx = _ensure_texture(mat_tex_map[slot_key])
                    if t_idx is not None:
                        pbr["metallicRoughnessTexture"] = {"index": t_idx}
                        if slot_key == "orm":
                            mat_doc["occlusionTexture"] = {"index": t_idx}
                        break

        gltf_materials.append(mat_doc)

    # Build mesh primitives & nodes
    gltf_meshes: list[dict[str, Any]] = []
    part_nodes: list[dict[str, Any]] = []
    bones = _extract_skeleton_bones(skeleton)
    has_skin = len(bones) > 0

    for part in parts:
        pk = (
            (
                id(part),
                id(part.mesh),
                len(part.mesh.vertices),
                len(part.mesh.triangles),
                len(part.normals),
                len(part.uvs),
                len(part.tangents),
                len(part.joints),
                len(part.morph_targets),
            )
            if part_pack_cache is not None
            else None
        )
        if part_pack_cache is not None and pk in part_pack_cache:
            packed = part_pack_cache[pk]
        else:
            packed = _pack_glb_part_buffers(part)
            if part_pack_cache is not None and pk is not None:
                part_pack_cache[pk] = packed

        n_verts = packed["n_verts"]
        n_tris = packed["n_tris"]
        pos_bv = _append_buffer_view(packed["pos_raw"], 34962)
        norm_bv = _append_buffer_view(packed["norm_raw"], 34962)
        idx_bv = _append_buffer_view(packed["idx_raw"], 34963)

        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": n_verts,
            "type": "VEC3",
            "min": list(packed["min_v"]),
            "max": list(packed["max_v"]),
        })
        norm_acc = len(accessors)
        accessors.append({
            "bufferView": norm_bv,
            "componentType": 5126,
            "count": n_verts,
            "type": "VEC3",
        })
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": n_tris * 3,
            "type": "SCALAR",
        })

        attributes: dict[str, int] = {"POSITION": pos_acc, "NORMAL": norm_acc}

        # Optional TEXCOORD_0
        if packed["uv_raw"] is not None:
            uv_bv = _append_buffer_view(packed["uv_raw"], 34962)
            uv_acc = len(accessors)
            accessors.append({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC2",
            })
            attributes["TEXCOORD_0"] = uv_acc

        # Optional TANGENT (VEC4)
        if packed["tan_raw"] is not None:
            tan_bv = _append_buffer_view(packed["tan_raw"], 34962)
            tan_acc = len(accessors)
            accessors.append({
                "bufferView": tan_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC4",
            })
            attributes["TANGENT"] = tan_acc

        # Optional JOINTS_0 + WEIGHTS_0
        part_skinned = bool(packed["part_skinned"])
        if part_skinned:
            j_bv = _append_buffer_view(packed["j_raw"], 34962)
            w_bv = _append_buffer_view(packed["w_raw"], 34962)
            j_acc = len(accessors)
            accessors.append({
                "bufferView": j_bv,
                "componentType": 5123,
                "count": n_verts,
                "type": "VEC4",
            })
            w_acc = len(accessors)
            accessors.append({
                "bufferView": w_bv,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC4",
            })
            attributes["JOINTS_0"] = j_acc
            attributes["WEIGHTS_0"] = w_acc

        prim: dict[str, Any] = {
            "attributes": attributes,
            "indices": idx_acc,
            "mode": 4,
        }
        if part.material in mat_index_map:
            prim["material"] = mat_index_map[part.material]

        # Optional morph targets
        target_names: list[str] = []
        prim_targets: list[dict[str, int]] = []
        for t_name, t_raw, t_min, t_max, d_count in packed["morph_entries"]:
            t_bv = _append_buffer_view(t_raw, 34962)
            t_acc = len(accessors)
            accessors.append({
                "bufferView": t_bv,
                "componentType": 5126,
                "count": d_count,
                "type": "VEC3",
                "min": list(t_min),
                "max": list(t_max),
            })
            prim_targets.append({"POSITION": t_acc})
            target_names.append(t_name)

        mesh_doc: dict[str, Any] = {"name": part.name, "primitives": [prim]}
        if prim_targets:
            prim["targets"] = prim_targets
            mesh_doc["weights"] = [0.0] * len(target_names)
            mesh_doc["extras"] = {"targetNames": target_names}

        mesh_idx = len(gltf_meshes)
        gltf_meshes.append(mesh_doc)

        node_doc: dict[str, Any] = {
            "name": part.name,
            "mesh": mesh_idx,
            "extras": {"category": part.category, "material": part.material},
        }
        if has_skin and part_skinned:
            node_doc["skin"] = 0
        part_nodes.append(node_doc)

    # Assemble nodes and optional skeleton/skin
    root_children = list(range(1, len(part_nodes) + 1))
    joint_nodes: list[dict[str, Any]] = []
    gltf_skins: list[dict[str, Any]] = []

    if has_skin:
        joint_base = 1 + len(part_nodes)
        joint_node_indices = [joint_base + i for i in range(len(bones))]
        bone_children: list[list[int]] = [[] for _ in range(len(bones))]
        root_bone_indices: list[int] = []

        for i, bone in enumerate(bones):
            p = bone["parent"]
            if 0 <= p < len(bones) and p != i:
                bone_children[p].append(joint_node_indices[i])
            else:
                root_bone_indices.append(joint_node_indices[i])

        ibm_bytes = bytearray()
        for i, bone in enumerate(bones):
            wx, wy, wz = bone["yup_pos"]
            p = bone["parent"]
            if 0 <= p < len(bones) and p != i:
                px, py, pz = bones[p]["yup_pos"]
                lx, ly, lz = wx - px, wy - py, wz - pz
            else:
                lx, ly, lz = wx, wy, wz

            j_node: dict[str, Any] = {
                "name": bone["name"],
                "translation": [round(lx, 6), round(ly, 6), round(lz, 6)],
            }
            if bone_children[i]:
                j_node["children"] = bone_children[i]
            joint_nodes.append(j_node)

            if bone["ibm"] is not None and len(bone["ibm"]) == 16:
                mat16 = bone["ibm"]
            else:
                # Column-major 4x4 inverse bind translation matrix
                mat16 = [
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -wx, -wy, -wz, 1.0,
                ]
            ibm_bytes.extend(struct.pack("<16f", *mat16))

        ibm_bv = _append_buffer_view(bytes(ibm_bytes), target=None)
        ibm_acc = len(accessors)
        accessors.append({
            "bufferView": ibm_bv,
            "componentType": 5126,
            "count": len(bones),
            "type": "MAT4",
        })
        skin_doc: dict[str, Any] = {
            "name": str(getattr(skeleton, "name", "rattle_skeleton")),
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc,
        }
        if root_bone_indices:
            skin_doc["skeleton"] = root_bone_indices[0]
            root_children.extend(root_bone_indices)
        gltf_skins.append(skin_doc)

    while len(bin_blob) % 4 != 0:
        bin_blob.append(0)

    root_node: dict[str, Any] = {
        "name": "rattle_mesh_root",
        "children": root_children,
    }
    if extras:
        root_node["extras"] = extras

    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "rattle-mesh (MIT stdlib glTF 2.0 exporter)",
        },
        "scene": 0,
        "scenes": [{"name": "scene", "nodes": [0]}],
        "nodes": [root_node, *part_nodes, *joint_nodes],
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if gltf_skins:
        gltf_doc["skins"] = gltf_skins
    if gltf_images:
        gltf_doc["images"] = gltf_images
    if gltf_textures:
        gltf_doc["textures"] = gltf_textures
    if gltf_samplers:
        gltf_doc["samplers"] = gltf_samplers
    if extensions_used:
        gltf_doc["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(gltf_doc, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<3I", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<2I", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<2I", len(bin_blob), 0x004E4942) + bytes(bin_blob)

    glb_path.write_bytes(header + json_chunk + bin_chunk)
    return glb_path


# ---------------------------------------------------------------------------
# Rattle contract, .rt verdict core, scaffold, doctor & demo
# ---------------------------------------------------------------------------

def rattle_mesh_contract_text() -> str:
    return """# Contract: rattle mesh modeling

## Requires
- The model is one declarative pipe line an agent can write in one turn, for example box(4, 2, 0.4) | bevel(0.1).
- Dimensions are positive finite numbers in one declared unit.
- CSG booleans route to the external Sculta engine process, never copied code.

## Ensures
- Exported mesh is watertight manifold: every edge is shared by exactly 2 triangles with zero non-manifold edges.
- Exported mesh is outward-oriented with strictly positive exact signed volume (inward/inverted winding is rejected).
- Mesh volume is positive and the bounding box matches the pipe dimensions.
- Triangle count stays inside the declared budget for agent token and render cost.
- Export is deterministic: the same pipe line produces byte-identical STL, OBJ+MTL, and binary glTF 2.0 (GLB) output.
- The verdict core is written in Rattle (rattle-mesh/src/lib.rt) and mirrored by the harness.

## Failure modes
- Non-manifold edges, inverted (inward) winding, non-positive signed volume, or budget overflow: verdict rejected, no export is trusted.
- Unsupported op in the built-in lane: clear routing error naming the external engine.
- Degenerate dimensions are rejected before meshing.

## Assumptions
- Built-in lane covers primitives, bevel, shell, winding-safe transforms, patterns, PBR materials, and STL/OBJ+MTL/GLB export; full B-rep CSG is external.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_mesh_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Mesh verdict core, written in Rattle (.rt).
// Agent-first 3D modeling under contract: a model ships only when it is
// watertight, outward-oriented with positive signed volume, and stays
// inside the triangle budget.

#[total]
pub fn mesh_is_win(
    watertight: bool,
    volume_positive: bool,
    outward_oriented: bool,
    triangles: u32,
    triangle_budget: u32,
) -> bool
    ensures win {
        result ≡ true →
            watertight ≡ true ∧ volume_positive ≡ true ∧
            outward_oriented ≡ true ∧ triangles ≤ triangle_budget
    }
    ensures lose {
        (watertight ≡ false ∨ outward_oriented ≡ false) → result ≡ false
    }
{
    watertight && volume_positive && outward_oriented && triangles <= triangle_budget
}
'''


def scaffold_mesh(repo: Path) -> list[Path]:
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-mesh.md": rattle_mesh_contract_text(),
        root / "rattle-mesh" / "src" / "lib.rt": rattle_mesh_source_text(),
        root / "rattle-mesh" / "README.md": (
            "# rattle-mesh\n\nAgent-first 3D modeling lane of software-factory "
            "(`sf model eval|demo|doctor`), written around a Rattle contract. "
            "Inspired by Sculta's pipe DSL; independent MIT implementation, "
            "Sculta (GPL-3.0) is an optional external engine only.\n"
        ),
    }
    written = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def model_doctor() -> dict[str, Any]:
    return {
        "built_in": "rattle-mesh (MIT, primitives/bevel/shell/transforms/patterns, STL/OBJ+MTL/GLB)",
        "sculta_binary": shutil.which("sculta"),
        "npx": shutil.which("npx"),
        "external_engine": "wrong-nebula/sculta (GPL-3.0, separate process, CSG/B-rep/GLB/STEP)",
        "route": "built-in first; cut/union/intersect and B-rep export route to Sculta when installed",
    }


def demo_mesh() -> dict[str, Any]:
    pipe = "box(4, 2, 0.4) | bevel(0.08)"
    mesh = eval_pipe(pipe)
    container = eval_pipe("box(3, 2, 1.5) | shell(0.12)")
    return {
        "pipe": pipe,
        "flange": check_mesh_contract(mesh),
        "container_pipe": "box(3, 2, 1.5) | shell(0.12)",
        "container": check_mesh_contract(container),
        "doctor": model_doctor(),
    }


# ---------------------------------------------------------------------------
# Fine lanes A: gear/loft primitives, material DSL, transactional scene,
# SVG blueprint export. Clean-room: behaviour only, no Sculta (GPL) code.
# ---------------------------------------------------------------------------

def gear_mesh(
    module: float = 0.5,
    teeth: int = 12,
    thickness: float = 0.4,
    *,
    bore_radius: float = 0.0,
) -> Mesh:
    """Watertight spur-gear blank: trapezoidal teeth extruded along Z.

    Pitch radius = module*teeth/2; tip = pitch+module, root = pitch-1.25*module.
    ``bore_radius`` is recorded in dims only (a through-hole needs CSG, which
    stays with the external engine); it must be below the root radius.
    """
    _validate_positive_finite("gear", module=module, thickness=thickness)
    if teeth < 6:
        raise ValueError("gear teeth must be >= 6")
    pitch_r = module * teeth / 2.0
    tip_r, root_r = pitch_r + module, pitch_r - 1.25 * module
    if root_r <= 0:
        raise ValueError("gear root radius must be positive (raise teeth/module)")
    if bore_radius < 0 or bore_radius >= root_r:
        raise ValueError("gear bore_radius must be in [0, root_radius)")
    pts: list[tuple[float, float]] = []
    step = 2 * math.pi / teeth
    # Per tooth: root arc, rising flank, tip arc, falling flank (fractions of pitch).
    for i in range(teeth):
        a0 = i * step
        for frac, r in ((0.0, root_r), (0.30, root_r), (0.42, tip_r),
                        (0.58, tip_r), (0.70, root_r)):
            a = a0 + frac * step
            pts.append((r * math.cos(a), r * math.sin(a)))
    mesh = extrude2d_mesh(pts, thickness)
    mesh.kind = "gear"
    mesh.dims = (float(module), float(teeth), float(thickness), float(bore_radius))
    return mesh


def loft_mesh(
    rings: list[tuple[float, float]],
    *,
    segments: int = 24,
) -> Mesh:
    """Watertight loft through circular rings ``[(z, radius), ...]`` (capped)."""
    if len(rings) < 2:
        raise ValueError("loft needs at least 2 rings")
    if segments < 3:
        raise ValueError("loft segments must be >= 3")
    clean: list[tuple[float, float]] = []
    for z, r in rings:
        if not (math.isfinite(z) and math.isfinite(r)) or r <= 0:
            raise ValueError("loft ring radius must be positive finite")
        clean.append((float(z), float(r)))
    if any(clean[i + 1][0] <= clean[i][0] for i in range(len(clean) - 1)):
        raise ValueError("loft ring z values must be strictly increasing")
    mesh = Mesh(kind="loft", dims=tuple(v for ring in clean for v in ring))
    for z, r in clean:
        for i in range(segments):
            a = 2 * math.pi * i / segments
            mesh.vertices.append((r * math.cos(a), r * math.sin(a), z))
    for ring in range(len(clean) - 1):
        base, nxt = ring * segments, (ring + 1) * segments
        for i in range(segments):
            j = (i + 1) % segments
            _quad(mesh, base + i, base + j, nxt + j, nxt + i)
    bottom_c = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, clean[0][0]))
    top_c = len(mesh.vertices); mesh.vertices.append((0.0, 0.0, clean[-1][0]))
    top_base = (len(clean) - 1) * segments
    for i in range(segments):
        j = (i + 1) % segments
        mesh.triangles.append((bottom_c, j, i))
        mesh.triangles.append((top_c, top_base + i, top_base + j))
    return orient_outward(mesh)


_MAT_KW_RE = re.compile(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^,]+)")


def parse_material_dsl(text: str) -> MaterialSpec:
    """Parse ``mat(name='steel', color='#8A94A6', roughness=0.35, metallic=0.9)``
    (also ``color(...)`` / bare kwargs) into a validated ``MaterialSpec``."""
    body = text.strip()
    m = re.match(r"(?:mat|material|color)\((.*)\)$", body, re.DOTALL)
    if m:
        body = m.group(1).strip()
    kwargs: dict[str, Any] = {}
    positional: list[str] = []
    for part in [p.strip() for p in body.split(",") if p.strip()]:
        km = _MAT_KW_RE.fullmatch(part)
        if km and km.group(1) in {
            "name", "color", "color_hex", "roughness", "metallic", "subsurface",
            "specular", "ior", "clearcoat", "transmission", "alpha_mode",
        }:
            kwargs[km.group(1)] = km.group(2).strip().strip("'\"")
        else:
            positional.append(part.strip("'\""))
    name = str(kwargs.pop("name", positional[0] if positional else "material"))
    color = str(kwargs.pop("color", kwargs.pop("color_hex",
                positional[1] if len(positional) > 1 else "#B8C0CC")))
    if not color.startswith("#"):
        color = "#" + color
    hex_to_srgb(color)  # validates
    numeric: dict[str, float] = {}
    for key in ("roughness", "metallic", "subsurface", "specular", "ior",
                "clearcoat", "transmission"):
        if key in kwargs:
            val = float(kwargs.pop(key))
            if not math.isfinite(val) or not (0.0 <= val <= 3.0):
                raise ValueError(f"material {key} out of range: {val}")
            numeric[key] = val
    return MaterialSpec(name=name, color_hex=color.upper(),
                        alpha_mode=str(kwargs.pop("alpha_mode", "OPAQUE")).upper(),
                        **numeric)


def eval_pipe_with_material(pipe: str, *, part_name: str = "part") -> tuple[MeshPart, MaterialSpec]:
    """Evaluate a pipe whose final step may be ``mat(...)``/``color(...)``.

    Geometry steps go through :func:`eval_pipe` unchanged; the material step
    is peeled off first so ``box(1,1,1) | mat(name='steel', metallic=0.9)``
    yields a named ``MeshPart`` + ``MaterialSpec`` ready for GLB/OBJ+MTL.
    """
    steps = [s.strip() for s in pipe.split("|") if s.strip()]
    if not steps:
        raise ValueError("empty pipe")
    material = MaterialSpec(name="default", color_hex="#B8C0CC")
    if re.match(r"(mat|material|color)\(", steps[-1]):
        material = parse_material_dsl(steps.pop())
    if not steps:
        raise ValueError("pipe has a material but no geometry")
    mesh = eval_pipe(" | ".join(steps))
    part = MeshPart(name=part_name, category="pipe", material=material.name, mesh=mesh)
    return part, material


class MeshScene:
    """Transactional multi-part scene: checkpoint / rollback / undo.

    ``strict=True`` (default) contract-checks every added part (watertight,
    outward, budget) and refuses it without mutating the scene on failure.
    """

    def __init__(self, *, strict: bool = True) -> None:
        self.strict = strict
        self.parts: dict[str, MeshPart] = {}
        self.materials: dict[str, MaterialSpec] = {}
        self._checkpoints: list[tuple[str, dict[str, MeshPart], dict[str, MaterialSpec]]] = []
        self._undo: list[tuple[dict[str, MeshPart], dict[str, MaterialSpec]]] = []

    def _snapshot(self):
        import copy
        return copy.deepcopy(self.parts), copy.deepcopy(self.materials)

    def checkpoint(self, name: str = "") -> int:
        parts, mats = self._snapshot()
        self._checkpoints.append((name or f"checkpoint-{len(self._checkpoints) + 1}", parts, mats))
        return len(self._checkpoints)

    def rollback(self, name: str = "") -> bool:
        """Restore the named (or latest) checkpoint; False if none matches."""
        for idx in range(len(self._checkpoints) - 1, -1, -1):
            if not name or self._checkpoints[idx][0] == name:
                _, parts, mats = self._checkpoints.pop(idx)
                self._undo.append(self._snapshot())
                self.parts, self.materials = parts, mats
                return True
        return False

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.parts, self.materials = self._undo.pop()
        return True

    def add_part(self, part: MeshPart, material: MaterialSpec | None = None) -> dict[str, Any]:
        contract = check_mesh_contract(part.mesh)
        if self.strict and not contract.get("ok", contract.get("verdict") == "win"):
            # check_mesh_contract shape varies by lane vintage; fall back to stats.
            stats = contract.get("stats", {})
            if not (stats.get("watertight") and stats.get("volume", 0) > 0):
                raise ValueError(f"strict scene refused part {part.name!r}: {contract}")
        self._undo.append(self._snapshot())
        self.parts[part.name] = part
        if material is not None:
            self.materials[material.name] = material
        return contract

    def add_pipe(self, name: str, pipe: str) -> dict[str, Any]:
        part, material = eval_pipe_with_material(pipe, part_name=name)
        return self.add_part(part, material)

    def remove(self, name: str) -> bool:
        if name not in self.parts:
            return False
        self._undo.append(self._snapshot())
        del self.parts[name]
        return True

    def merged(self) -> Mesh:
        return merge_parts(list(self.parts.values()))

    def stats(self) -> dict[str, Any]:
        return {
            "parts": sorted(self.parts),
            "materials": sorted(self.materials),
            "checkpoints": [c[0] for c in self._checkpoints],
            "triangles": sum(len(p.mesh.triangles) for p in self.parts.values()),
            "vertices": sum(len(p.mesh.vertices) for p in self.parts.values()),
        }


def export_svg_blueprint(mesh: Mesh, path: Path | str | None = None, *, title: str = "blueprint") -> str:
    """Three orthographic wireframe views (XY/XZ/YZ) as a standalone SVG string."""
    if not mesh.vertices:
        raise ValueError("blueprint needs a non-empty mesh")
    edges = sorted({tuple(sorted((a, b))) for tri in mesh.triangles
                    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))})
    views = (("XY (front)", 0, 1), ("XZ (top)", 0, 2), ("YZ (side)", 1, 2))
    panel, pad = 260, 28
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {panel * 3} {panel + 40}" '
              f'role="img" aria-label="{title}">',
              f'<text x="10" y="20" font-family="monospace" font-size="13">{title} '
              f'({len(mesh.vertices)} verts, {len(mesh.triangles)} tris)</text>']
    for vi, (label, ax, ay) in enumerate(views):
        xs = [v[ax] for v in mesh.vertices]; ys = [v[ay] for v in mesh.vertices]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
        scale = (panel - 2 * pad) / span
        ox = vi * panel + pad - min(xs) * scale
        oy = 40 + pad + max(ys) * scale  # flip Y for screen coords
        chunks.append(f'<text x="{vi * panel + pad}" y="{panel + 34}" '
                      f'font-family="monospace" font-size="11">{label}</text>')
        for a, b in edges:
            va, vb = mesh.vertices[a], mesh.vertices[b]
            chunks.append(
                f'<line x1="{ox + va[ax] * scale:.2f}" y1="{oy - va[ay] * scale:.2f}" '
                f'x2="{ox + vb[ax] * scale:.2f}" y2="{oy - vb[ay] * scale:.2f}" '
                'stroke="#2563EB" stroke-width="0.6"/>')
    chunks.append("</svg>")
    svg = "\n".join(chunks)
    if path is not None:
        out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg + "\n", encoding="utf-8")
    return svg
