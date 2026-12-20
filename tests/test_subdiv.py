"""Unit tests for software_factory.subdiv (Wave 1 Subdivision & Seamless Human Cage)."""

from __future__ import annotations

import math
import time
import unittest
from collections import deque

from software_factory.mesh import Mesh, box_mesh, mesh_stats
from software_factory.subdiv import (
    PolyMesh,
    build_seamless_human_cage,
    catmull_clark_step,
    catmull_clark_subdivide,
    compute_mikktspace_tangents,
    compute_smooth_normals,
    loft_poly_mesh,
    loop_subdivide,
    poly_to_mesh,
    poly_to_tri_mesh,
)


def _signed_volume(mesh: Mesh) -> float:
    vol = 0.0
    for a, b, c in mesh.triangles:
        ax, ay, az = mesh.vertices[a]
        bx, by, bz = mesh.vertices[b]
        cx, cy, cz = mesh.vertices[c]
        vol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    return vol / 6.0


def _mesh_topology(mesh: Mesh) -> dict[str, int | bool]:
    edge_counts: dict[tuple[int, int], int] = {}
    directed_counts: dict[tuple[int, int], int] = {}
    adj: dict[int, set[int]] = {}
    for a, b, c in mesh.triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            directed_counts[(u, v)] = directed_counts.get((u, v), 0) + 1
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)

    non_manifold = sum(1 for cnt in edge_counts.values() if cnt != 2)
    orientation_mismatches = 0
    for u, v in edge_counts:
        if directed_counts.get((u, v), 0) != 1 or directed_counts.get((v, u), 0) != 1:
            orientation_mismatches += 1

    # Connected components over used vertices.
    visited: set[int] = set()
    components = 0
    for start in adj:
        if start in visited:
            continue
        components += 1
        q = deque([start])
        visited.add(start)
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)

    return {
        "watertight": bool(edge_counts) and non_manifold == 0,
        "non_manifold_edges": non_manifold,
        "orientation_mismatches": orientation_mismatches,
        "components": components,
        "used_vertices": len(adj),
    }


def _unit_cube_poly() -> PolyMesh:
    verts = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    faces = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (1, 2, 6, 5),  # +X
        (2, 3, 7, 6),  # +Y
        (3, 0, 4, 7),  # -X
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    face_uvs = [(0, 1, 2, 3) for _ in faces]
    return PolyMesh(vertices=verts, faces=faces, uvs=uvs, face_uvs=face_uvs, kind="cube")


class TestLoftAndSubdiv(unittest.TestCase):
    def test_loft_poly_mesh_watertight_outward_uvs(self) -> None:
        rings = []
        for r in range(5):
            z = r * 0.25
            rad = 0.5 + 0.1 * math.sin(r)
            ring = [
                (rad * math.cos(2 * math.pi * i / 12), rad * math.sin(2 * math.pi * i / 12), z)
                for i in range(12)
            ]
            rings.append(ring)
        poly = loft_poly_mesh(rings, cap_bottom=True, cap_top=True, kind="vase")
        self.assertEqual(len(poly.face_uvs), len(poly.faces))
        self.assertTrue(all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in poly.uvs))

        mesh, uvs = poly_to_mesh(poly)
        self.assertEqual(len(uvs), len(mesh.vertices))
        stats = mesh_stats(mesh)
        topo = _mesh_topology(mesh)
        self.assertTrue(stats["watertight"])
        self.assertEqual(topo["non_manifold_edges"], 0)
        self.assertEqual(topo["orientation_mismatches"], 0)
        self.assertEqual(topo["components"], 1)
        self.assertGreater(_signed_volume(mesh), 0.0)

    def test_catmull_clark_watertight_and_volume_across_levels(self) -> None:
        cube = _unit_cube_poly()
        for level in (0, 1, 2):
            sub_mesh = catmull_clark_subdivide(cube, levels=level)
            assert isinstance(sub_mesh, Mesh)
            stats = mesh_stats(sub_mesh)
            topo = _mesh_topology(sub_mesh)
            self.assertTrue(stats["watertight"], f"level {level} not watertight")
            self.assertEqual(topo["non_manifold_edges"], 0)
            self.assertEqual(topo["orientation_mismatches"], 0)
            self.assertEqual(topo["components"], 1)
            self.assertGreater(_signed_volume(sub_mesh), 0.0)

    def test_catmull_clark_creases_keep_edges_sharper_and_decay(self) -> None:
        smooth_cube = _unit_cube_poly()
        creased_cube = _unit_cube_poly()
        # Crease the entire top face perimeter strongly (s = 3.0) and pin vertex 4.
        top_edges = [(4, 5), (5, 6), (6, 7), (4, 7)]
        for ek in top_edges:
            creased_cube.edge_creases[ek] = 3.0
        creased_cube.vertex_creases[4] = 2.0

        # Check one step decay and corner pinning.
        step1 = catmull_clark_step(creased_cube)
        self.assertEqual(step1.vertices[4], creased_cube.vertices[4])
        self.assertAlmostEqual(step1.vertex_creases[4], 1.0, places=6)
        self.assertTrue(all(abs(w - 2.0) < 1e-6 for w in step1.edge_creases.values()))

        # Compare max Z & top-rim radius at level 2: creased top stays crisp at z=1.0,
        # whereas uncreased cube shrinks inward toward a sphere.
        smooth_l2 = catmull_clark_subdivide(smooth_cube, levels=2, return_poly=True)
        creased_l2 = catmull_clark_subdivide(creased_cube, levels=2, return_poly=True)
        assert isinstance(smooth_l2, PolyMesh) and isinstance(creased_l2, PolyMesh)

        smooth_max_z = max(v[2] for v in smooth_l2.vertices)
        creased_max_z = max(v[2] for v in creased_l2.vertices)
        self.assertAlmostEqual(creased_max_z, 1.0, places=5)
        self.assertLess(smooth_max_z, 0.90)

        # Creased cube also retains noticeably higher volume than smooth cube.
        smooth_m = poly_to_tri_mesh(smooth_l2)
        creased_m = poly_to_tri_mesh(creased_l2)
        self.assertGreater(_signed_volume(creased_m), _signed_volume(smooth_m) + 0.5)

        # Both remain strictly watertight and outward-oriented across levels 0, 1, 2.
        for lvl in (0, 1, 2):
            m = catmull_clark_subdivide(creased_cube, levels=lvl)
            assert isinstance(m, Mesh)
            topo = _mesh_topology(m)
            self.assertTrue(topo["watertight"])
            self.assertEqual(topo["non_manifold_edges"], 0)
            self.assertEqual(topo["orientation_mismatches"], 0)
            self.assertGreater(_signed_volume(m), 0.0)

        # Semi-sharp crease (0 < s < 1) falls strictly between smooth and sharp.
        semi_cube = _unit_cube_poly()
        for ek in top_edges:
            semi_cube.edge_creases[ek] = 0.5
        semi_m = catmull_clark_subdivide(semi_cube, levels=2)
        assert isinstance(semi_m, Mesh)
        self.assertGreater(_signed_volume(semi_m), _signed_volume(smooth_m))
        self.assertLess(_signed_volume(semi_m), _signed_volume(creased_m))

    def test_catmull_clark_uv_subdivision_preserves_bounds(self) -> None:
        cube = _unit_cube_poly()
        sub_poly = catmull_clark_subdivide(cube, levels=2, return_poly=True)
        assert isinstance(sub_poly, PolyMesh)
        self.assertEqual(len(sub_poly.face_uvs), len(sub_poly.faces))
        self.assertTrue(all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in sub_poly.uvs))
        mesh_watertight, uvs_wt = poly_to_mesh(sub_poly, split_uv_seams=False)
        self.assertEqual(len(uvs_wt), len(mesh_watertight.vertices))
        self.assertTrue(mesh_stats(mesh_watertight)["watertight"])
        mesh_split, uvs_sp = poly_to_mesh(sub_poly, split_uv_seams=True)
        self.assertEqual(len(uvs_sp), len(mesh_split.vertices))
        self.assertGreater(_signed_volume(mesh_split), 0.0)

    def test_loop_subdivide_watertight_and_outward(self) -> None:
        base = box_mesh(2.0, 1.5, 1.0)
        for lvl in (0, 1, 2):
            sub = loop_subdivide(base, levels=lvl)
            stats = mesh_stats(sub)
            topo = _mesh_topology(sub)
            self.assertTrue(stats["watertight"])
            self.assertEqual(topo["non_manifold_edges"], 0)
            self.assertEqual(topo["orientation_mismatches"], 0)
            self.assertEqual(topo["components"], 1)
            self.assertGreater(_signed_volume(sub), 0.0)
            self.assertEqual(len(sub.triangles), len(base.triangles) * (4 ** lvl))

    def test_normals_and_mikktspace_tangents_orthonormal_and_degenerate_safe(self) -> None:
        cube = _unit_cube_poly()
        sub_poly = catmull_clark_subdivide(cube, levels=2, return_poly=True)
        assert isinstance(sub_poly, PolyMesh)
        mesh, uvs = poly_to_mesh(sub_poly)
        normals = compute_smooth_normals(mesh)
        tangents = compute_mikktspace_tangents(mesh, normals, uvs)

        self.assertEqual(len(normals), len(mesh.vertices))
        self.assertEqual(len(tangents), len(mesh.vertices))
        for n, t in zip(normals, tangents):
            self.assertTrue(all(math.isfinite(c) for c in n))
            self.assertTrue(all(math.isfinite(c) for c in t))
            n_len = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
            t_len = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
            self.assertAlmostEqual(n_len, 1.0, places=5)
            self.assertAlmostEqual(t_len, 1.0, places=5)
            dot = n[0] * t[0] + n[1] * t[1] + n[2] * t[2]
            self.assertAlmostEqual(dot, 0.0, places=5)
            self.assertIn(t[3], (-1.0, 1.0))

        # Degenerate UV test (all UVs collapsed to a single point -> zero NaN, valid basis).
        degen_uvs = [(0.5, 0.5)] * len(mesh.vertices)
        degen_tangents = compute_mikktspace_tangents(mesh, normals, degen_uvs)
        for n, t in zip(normals, degen_tangents):
            self.assertTrue(all(math.isfinite(c) for c in t))
            t_len = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
            self.assertAlmostEqual(t_len, 1.0, places=5)
            dot = n[0] * t[0] + n[1] * t[1] + n[2] * t[2]
            self.assertAlmostEqual(dot, 0.0, places=5)
            self.assertIn(t[3], (-1.0, 1.0))


class TestSeamlessHumanCage(unittest.TestCase):
    def test_human_cage_topology_symmetry_and_subdivision_levels(self) -> None:
        cage, meta = build_seamless_human_cage(height=1.74)

        # Control cage grounding, height, proportions, and bilateral symmetry.
        z_min = min(v[2] for v in cage.vertices)
        z_max = max(v[2] for v in cage.vertices)
        self.assertEqual(z_min, 0.0)
        self.assertAlmostEqual(z_max, 1.74, places=3)
        self.assertGreaterEqual(meta["head_to_body_ratio"], 6.5)
        self.assertLessEqual(meta["head_to_body_ratio"], 8.5)
        self.assertLess(meta["bilateral_symmetry_error_m"], 0.0005)

        # Verify coordinate convention: -Y forward, +X left, -X right.
        anchors = meta["anchors"]
        self.assertLess(anchors["nose_tip"][1], anchors["head_center"][1])
        self.assertLess(anchors["eye_l"][1], anchors["head_center"][1])
        self.assertGreater(anchors["eye_l"][0], 0.0)
        self.assertLess(anchors["eye_r"][0], 0.0)
        self.assertAlmostEqual(anchors["eye_l"][0], -anchors["eye_r"][0], places=6)
        self.assertGreater(anchors["shoulder_l"][0], 0.0)
        self.assertLess(anchors["shoulder_r"][0], 0.0)
        self.assertGreater(anchors["hip_l"][0], 0.0)
        self.assertLess(anchors["hip_r"][0], 0.0)

        # Toes point toward -Y: lowest foot vertices extend further in -Y than +Y.
        sole_ys = [v[1] for v in cage.vertices if v[2] < 0.02]
        self.assertLess(abs(max(sole_ys)), abs(min(sole_ys)))

        # Required landmark keys exist and are monotonically increasing bottom-to-top.
        lm = meta["landmarks_z"]
        order = [
            "ground", "ankle", "knee", "crotch", "hip", "waist",
            "chest", "shoulder", "neck", "chin", "mouth", "nose", "eye", "brow", "crown",
        ]
        for key in order:
            self.assertIn(key, lm)
        for a, b in zip(order, order[1:]):
            self.assertLess(lm[a], lm[b], f"landmark {a} ({lm[a]}) not below {b} ({lm[b]})")

        # Required anchor keys exist.
        expected_anchors = [
            "head_center", "head_radius", "eye_l", "eye_r", "eye_radius",
            "mouth_center", "nose_tip", "shoulder_l", "shoulder_r",
            "elbow_l", "elbow_r", "wrist_l", "wrist_r",
            "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r", "ear_l", "ear_r",
        ]
        for key in expected_anchors:
            self.assertIn(key, anchors)

        # Verify watertight, 1 connected component, 0 non-manifold edges, outward volume,
        # grounded z_min == 0.0, and valid normals/tangents across levels 0, 1, 2.
        for level in (0, 1, 2):
            t0 = time.perf_counter()
            sub_poly = catmull_clark_subdivide(cage, levels=level, return_poly=True)
            assert isinstance(sub_poly, PolyMesh)
            mesh, uvs = poly_to_mesh(sub_poly)
            elapsed = time.perf_counter() - t0

            stats = mesh_stats(mesh)
            topo = _mesh_topology(mesh)
            self.assertTrue(stats["watertight"], f"level {level} not watertight")
            self.assertEqual(topo["non_manifold_edges"], 0, f"level {level} has non-manifold edges")
            self.assertEqual(topo["orientation_mismatches"], 0, f"level {level} has flipped faces")
            self.assertEqual(topo["components"], 1, f"level {level} has {topo['components']} components")
            # Genus-0 closed orientable surface invariant: V - E + F == 2 (for triangles: 3F = 2E => V - F/2 == 2).
            self.assertEqual(len(mesh.vertices) - len(mesh.triangles) // 2, 2, f"level {level} not genus 0")
            self.assertGreater(_signed_volume(mesh), 0.03)
            self.assertAlmostEqual(min(v[2] for v in mesh.vertices), 0.0, places=6)
            self.assertEqual(len(uvs), len(mesh.vertices))
            self.assertTrue(all(0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 for u, v in uvs))

            normals = compute_smooth_normals(mesh)
            tangents = compute_mikktspace_tangents(mesh, normals, uvs)
            self.assertEqual(len(normals), len(mesh.vertices))
            self.assertEqual(len(tangents), len(mesh.vertices))
            for n, tg in zip(normals, tangents):
                self.assertTrue(all(math.isfinite(c) for c in n))
                self.assertTrue(all(math.isfinite(c) for c in tg))
                self.assertAlmostEqual(math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2), 1.0, places=5)
                self.assertAlmostEqual(math.sqrt(tg[0] ** 2 + tg[1] ** 2 + tg[2] ** 2), 1.0, places=5)
                self.assertAlmostEqual(n[0] * tg[0] + n[1] * tg[1] + n[2] * tg[2], 0.0, places=5)

            if level == 1:
                self.assertLess(elapsed, 0.5)
            elif level == 2:
                self.assertLess(elapsed, 2.0)

    def test_human_cage_responds_measurably_to_all_parameters(self) -> None:
        base_cage, base_meta = build_seamless_human_cage()
        base_vol = _signed_volume(poly_to_tri_mesh(base_cage))

        # height
        tall_cage, tall_meta = build_seamless_human_cage(height=1.92)
        self.assertAlmostEqual(max(v[2] for v in tall_cage.vertices), 1.92, places=3)
        self.assertGreater(tall_meta["landmarks_z"]["crown"], base_meta["landmarks_z"]["crown"] + 0.15)

        # build
        slim_cage, _ = build_seamless_human_cage(build=0.10)
        heavy_cage, _ = build_seamless_human_cage(build=0.90)
        slim_vol = _signed_volume(poly_to_tri_mesh(slim_cage))
        heavy_vol = _signed_volume(poly_to_tri_mesh(heavy_cage))
        self.assertLess(slim_vol, base_vol * 0.85)
        self.assertGreater(heavy_vol, base_vol * 1.15)

        # head_size
        small_head_cage, small_head_meta = build_seamless_human_cage(head_size=0.85)
        big_head_cage, big_head_meta = build_seamless_human_cage(head_size=1.20)
        self.assertGreater(small_head_meta["head_to_body_ratio"], big_head_meta["head_to_body_ratio"])
        self.assertGreater(
            big_head_meta["anchors"]["head_radius"],
            small_head_meta["anchors"]["head_radius"] + 0.02,
        )
        self.assertTrue(_mesh_topology(poly_to_tri_mesh(big_head_cage))["watertight"])

        # shoulder_width
        narrow_sh_cage, narrow_sh_meta = build_seamless_human_cage(shoulder_width=0.82)
        wide_sh_cage, wide_sh_meta = build_seamless_human_cage(shoulder_width=1.25)
        self.assertGreater(
            wide_sh_meta["anchors"]["shoulder_l"][0],
            narrow_sh_meta["anchors"]["shoulder_l"][0] + 0.04,
        )
        self.assertTrue(_mesh_topology(poly_to_tri_mesh(wide_sh_cage))["watertight"])

        # face_params (jaw_width, cheekbone_width, nose_length)
        narrow_face, _ = build_seamless_human_cage(
            face_params={"jaw_width": 0.7, "cheekbone_width": 0.7, "nose_length": 0.7}
        )
        wide_face, wide_meta = build_seamless_human_cage(
            face_params={"jaw_width": 1.4, "cheekbone_width": 1.4, "nose_length": 1.4}
        )
        chin_z = base_meta["landmarks_z"]["chin"]
        eye_z = base_meta["landmarks_z"]["eye"]
        narrow_face_x = max(v[0] for v in narrow_face.vertices if chin_z <= v[2] <= eye_z)
        wide_face_x = max(v[0] for v in wide_face.vertices if chin_z <= v[2] <= eye_z)
        self.assertGreater(wide_face_x, narrow_face_x + 0.008)
        self.assertLess(
            wide_meta["anchors"]["nose_tip"][1],
            base_meta["anchors"]["nose_tip"][1] - 0.002,
        )
        self.assertLess(wide_meta["bilateral_symmetry_error_m"], 0.0005)


if __name__ == "__main__":
    unittest.main()
