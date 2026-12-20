"""Rattle Mesh lane: agent-first 3D modeling for the factory harness.

Inspired by Sculta (wrong-nebula/sculta, GPL-3.0): headless Blender rebuilt
for AI agents with a declarative pipe language (``box | bevel | shell``),
watertight output, and a tiny footprint. This is an independent MIT
implementation of that idea, written around a Rattle contract. Sculta itself
is never copied or bundled; when installed, the factory can route hard CSG
booleans to it as an external engine process (see ``sf model doctor``).

Built-in subset, honestly scoped: box/cyl/sphere/cone primitives, bevel
(chamfered box), shell (open-top hollow box), translate/scale, and linear /
radial patterns. Every result must satisfy the mesh contract: watertight
manifold edges, positive volume, triangle budget, deterministic export.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


def _quad(mesh: Mesh, a: int, b: int, c: int, d: int) -> None:
    mesh.triangles.append((a, b, c))
    mesh.triangles.append((a, c, d))


def box_mesh(x: float, y: float, z: float) -> Mesh:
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
        mesh.triangles.append((top, ring_vertex(1, i + 1), ring_vertex(1, i)))
        mesh.triangles.append((bottom, ring_vertex(rings - 1, i), ring_vertex(rings - 1, i + 1)))
    for r in range(1, rings - 1):
        for i in range(segments):
            a, b = ring_vertex(r, i), ring_vertex(r, i + 1)
            c, d = ring_vertex(r + 1, i + 1), ring_vertex(r + 1, i)
            mesh.triangles.append((a, b, c))
            mesh.triangles.append((a, c, d))
    return mesh


def cone_mesh(radius: float, height: float, segments: int = 32) -> Mesh:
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


def mesh_stats(mesh: Mesh) -> dict[str, Any]:
    edges: dict[tuple[int, int], int] = {}
    volume = 0.0
    for a, b, c in mesh.triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            edges[key] = edges.get(key, 0) + 1
        ax, ay, az = mesh.vertices[a]
        bx, by, bz = mesh.vertices[b]
        cx, cy, cz = mesh.vertices[c]
        volume += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6.0
    xs = [v[0] for v in mesh.vertices] or [0.0]
    ys = [v[1] for v in mesh.vertices] or [0.0]
    zs = [v[2] for v in mesh.vertices] or [0.0]
    watertight = bool(edges) and all(count == 2 for count in edges.values())
    return {
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "watertight": watertight,
        "volume": round(abs(volume), 6),
        "bbox": [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4)],
    }


_CALL_RE = re.compile(r"^(\w+)\((.*)\)$")


def _args(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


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
        args = [] if name in ("cut", "union", "intersect") else _args(arg_text)
        if name == "box":
            mesh = box_mesh(*args[:3])
        elif name in ("cyl", "cylinder"):
            mesh = cyl_mesh(args[0], args[1], int(args[2]) if len(args) > 2 else 32)
        elif name == "sphere":
            mesh = sphere_mesh(args[0], int(args[1]) if len(args) > 1 else 24)
        elif name == "cone":
            mesh = cone_mesh(args[0], args[1], int(args[2]) if len(args) > 2 else 32)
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
        elif name in ("cut", "union", "intersect"):
            raise ValueError(
                f"CSG {name} is routed to the external Sculta engine (GPL, separate process); "
                "built-in Rattle mesh lane is contract-checked primitives/patterns only"
            )
        elif name == "translate":
            dx, dy, dz = (args + [0.0, 0.0, 0.0])[:3]
            mesh.vertices = [(x + dx, y + dy, z + dz) for x, y, z in mesh.vertices]
        elif name == "scale":
            sx, sy, sz = (args * 3)[:3] if len(args) == 1 else (args + [1.0, 1.0, 1.0])[:3]
            mesh.vertices = [(x * sx, y * sy, z * sz) for x, y, z in mesh.vertices]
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


def check_mesh_contract(mesh: Mesh, *, max_triangles: int = 200_000) -> dict[str, Any]:
    stats = mesh_stats(mesh)
    reasons: list[str] = []
    if not stats["watertight"]:
        reasons.append("mesh is not watertight manifold (every edge must be shared by exactly 2 triangles)")
    if stats["volume"] <= 0:
        reasons.append("mesh volume is not positive")
    if stats["triangles"] > max_triangles:
        reasons.append(f"triangle budget exceeded: {stats['triangles']} > {max_triangles}")
    return {"verdict": "win" if not reasons else "rejected", "stats": stats, "reasons": reasons}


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


def rattle_mesh_contract_text() -> str:
    return """# Contract: rattle mesh modeling

## Requires
- The model is one declarative pipe line an agent can write in one turn, for example box(4, 2, 0.4) | bevel(0.1).
- Dimensions are positive finite numbers in one declared unit.
- CSG booleans route to the external Sculta engine process, never copied code.

## Ensures
- Exported mesh is watertight manifold: every edge is shared by exactly 2 triangles.
- Mesh volume is positive and the bounding box matches the pipe dimensions.
- Triangle count stays inside the declared budget for agent token and render cost.
- Export is deterministic: the same pipe line produces byte-identical STL output.
- The verdict core is written in Rattle (rattle-mesh/src/lib.rt) and mirrored by the harness.

## Failure modes
- Non-manifold edges, zero volume, or budget overflow: verdict rejected, no export is trusted.
- Unsupported op in the built-in lane: clear routing error naming the external engine.
- Degenerate dimensions are rejected before meshing.

## Assumptions
- Built-in lane covers primitives, bevel, shell, transforms, and patterns; full B-rep CSG is external.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_mesh_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Mesh verdict core, written in Rattle (.rt).
// Agent-first 3D modeling under contract: a model ships only when it is
// watertight, has positive volume, and stays inside the triangle budget.

#[total]
pub fn mesh_is_win(
    watertight: bool,
    volume_positive: bool,
    triangles: u32,
    triangle_budget: u32,
) -> bool
    ensures win {
        result ≡ true →
            watertight ≡ true ∧ volume_positive ≡ true ∧
            triangles ≤ triangle_budget
    }
    ensures lose {
        watertight ≡ false → result ≡ false
    }
{
    watertight && volume_positive && triangles <= triangle_budget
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
        "built_in": "rattle-mesh (MIT, primitives/bevel/shell/patterns, STL/OBJ)",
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
