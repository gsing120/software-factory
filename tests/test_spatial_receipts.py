"""Spatial receipts: known answers first, then broken scenes that must be rejected."""

from __future__ import annotations

import copy
import math
import random
import unittest

from software_factory.mesh import (
    Mesh, MeshPart, box_mesh, cyl_mesh, icosphere_mesh, pipe_mesh, rotate_mesh, translate_mesh,
)
from software_factory.scene import build_signed_receipt
from software_factory.spatial_receipts import (
    TOOL, Camera, Mask, SpatialError, Tolerances, build_spatial_receipt, clearance, framing, gate,
    landmark_error, mask_iou, mass_properties, measure, occlusion, render_ids, support_report,
    verify_spatial_receipt,
)


def part(name: str, mesh: Mesh, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> MeshPart:
    return MeshPart(name=name, category="test", material="steel", mesh=translate_mesh(mesh, x, y, z))


def rect(w: int, h: int, x0: int, y0: int, x1: int, y1: int) -> Mask:
    return Mask(w, h, bytes(1 if x0 <= x < x1 and y0 <= y < y1 else 0 for y in range(h) for x in range(w)))


FRONT = Camera.look_at((0.0, -100.0, 0.0), (0.0, 0.0, 0.0), width=100, height=100, ortho_height=50.0)


class CameraAndMaskTest(unittest.TestCase):
    def test_axes_point_right_and_down(self):
        x, y, depth = FRONT.project((10.0, 0.0, 5.0))
        self.assertAlmostEqual(x, 70.0)
        self.assertAlmostEqual(y, 40.0)
        self.assertAlmostEqual(depth, 100.0)

    def test_opencv_camera_agrees_with_look_at(self):
        a = Camera.look_at((60.0, -80.0, 40.0), (0.0, 0.0, 5.0), width=320, height=240, fov_y_deg=40)
        rows = (a.right, a.down, a.forward)
        t = [-sum(r[k] * a.eye[k] for k in range(3)) for r in rows]
        b = Camera.from_opencv([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1]], rows, t, width=320, height=240)
        for p in ((1.0, 2.0, 3.0), (-9.0, 4.0, 12.0)):
            for u, v in zip(a.project(p), b.project(p)):
                self.assertAlmostEqual(u, v, places=6)

    def test_silhouette_area_matches_the_projected_box(self):
        ids = render_ids([part("box", box_mesh(20, 10, 10))], FRONT)
        self.assertEqual(ids.mask().area, 40 * 20)
        self.assertAlmostEqual(min(ids.depth), 95.0)

    def test_perspective_silhouette_matches_the_projected_sphere(self):
        cam = Camera.look_at((0.0, -100.0, 0.0), (0.0, 0.0, 0.0), width=200, height=200, fov_y_deg=30)
        area = render_ids([part("ball", icosphere_mesh(12.0, 4))], cam).mask().area
        radius = cam.fy * 12.0 / math.sqrt(100.0**2 - 12.0**2)
        self.assertAlmostEqual(area / (math.pi * radius**2), 1.0, delta=0.01)

    def test_geometry_behind_the_camera_is_clipped(self):
        cam = Camera.look_at((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), width=40, height=40)
        self.assertEqual(render_ids([part("behind", box_mesh(4, 4, 4), y=-20)], cam).mask().area, 0)
        self.assertEqual(render_ids([part("room", box_mesh(50, 50, 50))], cam).mask().area, 1600)
        with self.assertRaises(SpatialError):
            cam.project((0.0, -5.0, 0.0))

    def test_iou_known_value_and_refusals(self):
        a, b = rect(10, 10, 0, 0, 4, 10), rect(10, 10, 2, 0, 6, 10)
        self.assertAlmostEqual(mask_iou(a, b), 20 / 60)
        self.assertEqual(mask_iou(a, a), 1.0)
        with self.assertRaises(SpatialError):
            mask_iou(rect(4, 4, 0, 0, 0, 0), rect(4, 4, 0, 0, 0, 0))
        with self.assertRaises(SpatialError):
            mask_iou(a, rect(5, 20, 0, 0, 1, 1))

    def test_any_nonzero_byte_counts_as_covered(self):
        self.assertEqual(Mask(2, 1, bytes([255, 0])).area, 1)
        rgba = bytes([9, 9, 9, 255, 9, 9, 9, 10])
        self.assertEqual(Mask.from_channel(2, 1, rgba).data, bytes([1, 0]))

    def test_framing_reports_headroom_and_clipping(self):
        f = framing(rect(100, 50, 20, 10, 60, 50))
        self.assertEqual(f["bbox_px"], [20, 10, 60, 50])
        self.assertAlmostEqual(f["headroom"], 0.2)
        self.assertAlmostEqual(f["bbox_height"], 0.8)
        self.assertAlmostEqual(f["center_offset_x"], -0.1)
        self.assertEqual(f["clipped"], ["bottom"])

    def test_occlusion_of_a_half_covered_box(self):
        parts = [part("back", box_mesh(20, 4, 20)), part("front", box_mesh(10, 4, 20), x=5, y=-10)]
        o = occlusion(parts, FRONT)
        self.assertAlmostEqual(o["back"]["occluded"], 0.5)
        self.assertEqual(o["front"]["occluded"], 0.0)


class LandmarkTest(unittest.TestCase):
    def test_px_and_mm(self):
        out = landmark_error({"eye": (3.0, 0.0, 4.0)}, {"eye": (0.0, 0.0, 0.0)}, camera=FRONT)
        self.assertAlmostEqual(out["mm"]["max"], 5.0)
        self.assertAlmostEqual(out["px"]["max"], 10.0)

    def test_2d_points_have_no_millimetres_without_a_scale(self):
        a, b = {"e": (0.0, 0.0), "n": (3.0, 4.0)}, {"e": (0.0, 0.0), "n": (0.0, 0.0)}
        self.assertIsNone(landmark_error(a, b)["mm"])
        self.assertAlmostEqual(landmark_error(a, b, mm_per_px=0.5)["mm"]["max"], 2.5)

    def test_missing_landmark_is_reported(self):
        out = landmark_error({"a": (0.0, 0.0), "b": (1.0, 1.0)}, {"a": (0.0, 0.0)})
        self.assertEqual(out["missing"], ["b"])


class ClearanceTest(unittest.TestCase):
    def test_known_gaps(self):
        a = box_mesh(10, 10, 10)
        self.assertAlmostEqual(clearance(a, translate_mesh(a, 12.5, 0, 0))["gap_mm"], 2.5)
        diagonal = clearance(a, translate_mesh(a, 13, 14, 0))["gap_mm"]
        self.assertAlmostEqual(diagonal, 5.0)

    def test_gap_between_face_interiors_not_just_vertices(self):
        plate, pin = box_mesh(100, 100, 2), box_mesh(1, 1, 4)
        c = clearance(plate, translate_mesh(pin, 7, -11, 3.3))
        self.assertAlmostEqual(c["gap_mm"], 0.3)
        self.assertEqual(c["penetration_mm"], 0.0)

    def test_crossed_edges_have_an_edge_to_edge_gap(self):
        bar = rotate_mesh(box_mesh(40, 2, 2), 45.0, 0.0, 0.0)
        other = translate_mesh(rotate_mesh(bar, 0.0, 0.0, 90.0), 0, 0, 2 * math.sqrt(2) + 0.7)
        self.assertAlmostEqual(clearance(bar, other)["gap_mm"], 0.7, places=6)

    def test_contact_is_not_penetration(self):
        a = box_mesh(10, 10, 10)
        c = clearance(a, translate_mesh(a, 0, 0, 10))
        self.assertAlmostEqual(c["gap_mm"], 0.0)
        self.assertEqual(c["penetration_mm"], 0.0)

    def test_penetration_depth_of_a_corner_overlap(self):
        a = box_mesh(10, 10, 10)
        self.assertAlmostEqual(clearance(a, translate_mesh(a, 9.6, 8, 7))["penetration_mm"], 0.4)

    def test_crossed_bars_overlap_without_any_vertex_inside(self):
        c = clearance(box_mesh(40, 4, 4), box_mesh(4, 40, 2))
        self.assertGreater(c["penetration_mm"], 0.9)

    def test_identical_solids_overlap(self):
        self.assertAlmostEqual(clearance(box_mesh(8, 8, 8), box_mesh(8, 8, 8))["penetration_mm"], 4.0)

    def test_swallowed_solid_is_penetration(self):
        c = clearance(box_mesh(20, 20, 20), icosphere_mesh(2.0, 1))
        self.assertGreater(c["penetration_mm"], 7.9)
        self.assertEqual(c["gap_mm"], 0.0)

    def test_pin_in_a_bore_is_clear(self):
        c = clearance(pipe_mesh(10, 5, 8, 48), cyl_mesh(4.8, 20, 48))
        self.assertAlmostEqual(c["gap_mm"], 0.2 * math.cos(math.pi / 48), delta=0.002)
        self.assertEqual(c["penetration_mm"], 0.0)

    def test_gap_matches_brute_force_and_is_symmetric(self):
        rng = random.Random(7)
        for _ in range(3):
            a = rotate_mesh(box_mesh(6, 3, 2), *(rng.uniform(0, 360) for _ in range(3)))
            b = translate_mesh(rotate_mesh(icosphere_mesh(2.0, 1), rng.uniform(0, 360)), 7, rng.uniform(-3, 3), 2)
            ab, ba = clearance(a, b), clearance(b, a)
            self.assertAlmostEqual(ab["gap_mm"], ba["gap_mm"], places=9)
            self.assertAlmostEqual(math.dist(*ab["witness"]), ab["gap_mm"], places=9)
            dense = min(math.dist(p, q) for p in _surface(a, 6) for q in _surface(b, 3))
            self.assertLessEqual(ab["gap_mm"], dense + 1e-9)
            self.assertGreater(ab["gap_mm"], dense - 0.4)


def _surface(mesh: Mesh, n: int):
    for a, b, c in mesh.triangles:
        p, q, r = (mesh.vertices[i] for i in (a, b, c))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u, v = i / n, j / n
                yield tuple(p[k] + u * (q[k] - p[k]) + v * (r[k] - p[k]) for k in range(3))


class MassAndSupportTest(unittest.TestCase):
    def test_mass_properties_far_from_the_origin(self):
        m = mass_properties(translate_mesh(box_mesh(10, 20, 30), 1000, -500, 40), 7.85)
        self.assertAlmostEqual(m["volume_mm3"], 6000.0)
        self.assertAlmostEqual(m["mass_g"], 47.1)
        for got, want in zip(m["centroid_mm"], (1000, -500, 40)):
            self.assertAlmostEqual(got, want)

    def test_stack_is_held_and_balanced(self):
        s = support_report([part("base", box_mesh(20, 20, 4), z=2), part("top", box_mesh(4, 4, 4), z=6)])
        self.assertEqual(s["floating"], [])
        self.assertEqual(s["contacts"], [["base", "top"]])
        self.assertAlmostEqual(s["margin_mm"], 10.0)

    def test_overhang_has_a_negative_margin(self):
        s = support_report([part("foot", box_mesh(4, 4, 4), z=2), part("arm", box_mesh(40, 4, 4), x=18, z=6)])
        self.assertLess(s["margin_mm"], 0.0)


GOOD = [part("base", box_mesh(30, 30, 4), z=2), part("block", box_mesh(10, 10, 10), z=9)]
CAMERA = Camera.look_at((0.0, -100.0, 7.0), (0.0, 0.0, 7.0), width=80, height=60, ortho_height=30.0)


class ReceiptRejectsBrokenScenesTest(unittest.TestCase):
    """Every test here breaks one thing in a scene that otherwise passes."""

    TOL = Tolerances(max_penetration_mm=0.001, require_supported=True, min_support_margin_mm=2.0,
                     min_silhouette_iou=0.98, headroom=(0.1, 0.3), max_landmark_mm=0.5,
                     max_occlusion={"block": 0.05}, allow_clipping=False)

    def build(self, parts, **over):
        args = dict(camera=CAMERA, ground_z=0.0, reference_silhouette=render_ids(GOOD, CAMERA).mask(),
                    landmarks={"top": (0.0, 0.0, 14.0)}, reference_landmarks={"top": (0.0, 0.0, 14.0)})
        args.update(over)
        return build_spatial_receipt(parts, over.pop("tol", self.TOL), **{k: v for k, v in args.items() if k != "tol"})

    def failed(self, receipt):
        self.assertEqual(receipt["verdict"], "reject")
        return {c["check"].split(":")[0] for c in receipt["checks"] if not c["passed"]}

    def test_the_good_scene_passes_and_reverifies(self):
        r = self.build(GOOD)
        self.assertEqual([c for c in r["checks"] if not c["passed"]], [])
        self.assertEqual(verify_spatial_receipt(r), (True, []))
        self.assertEqual(r["payload_sha256"], self.build(GOOD)["payload_sha256"])

    def test_rejects_a_sunk_part(self):
        self.assertIn("penetration_mm", self.failed(self.build([GOOD[0], part("block", box_mesh(10, 10, 10), z=8.9)])))

    def test_rejects_a_floating_part(self):
        self.assertIn("floating_parts", self.failed(self.build([GOOD[0], part("block", box_mesh(10, 10, 10), z=9.2)])))

    def test_rejects_an_assembly_that_tips(self):
        tipping = [part("base", box_mesh(4, 4, 4), z=2), part("block", box_mesh(30, 10, 10), x=12, z=9)]
        self.assertIn("support_margin_mm", self.failed(self.build(tipping)))

    def test_rejects_the_wrong_shape(self):
        self.assertIn("silhouette_iou", self.failed(self.build([GOOD[0], part("block", cyl_mesh(3, 10), z=9)])))

    def test_rejects_an_open_mesh(self):
        torn = copy.deepcopy(GOOD)
        torn[1].mesh.triangles.pop()
        self.assertIn("watertight", self.failed(self.build(torn)))

    def test_rejects_an_inside_out_mesh(self):
        flipped = copy.deepcopy(GOOD)
        flipped[1].mesh.triangles = [(a, c, b) for a, b, c in flipped[1].mesh.triangles]
        self.assertIn("watertight", self.failed(self.build(flipped)))

    def test_rejects_a_hidden_part(self):
        wall = part("wall", box_mesh(30, 2, 14), y=-20, z=7)
        self.assertIn("occluded", self.failed(self.build([*GOOD, wall])))

    def test_rejects_a_moved_or_missing_landmark(self):
        self.assertIn("landmark_max_mm", self.failed(self.build(GOOD, landmarks={"top": (0.0, 0.6, 14.0)})))
        self.assertIn("landmarks_missing_mm", self.failed(self.build(
            GOOD, reference_landmarks={"top": (0.0, 0.0, 14.0), "side": (5.0, 0.0, 9.0)})))

    def test_rejects_bad_framing(self):
        close = Camera.look_at((0.0, -100.0, 7.0), (0.0, 0.0, 7.0), width=80, height=60, ortho_height=13.0)
        self.assertLessEqual({"headroom", "clipped_borders"},
                             self.failed(self.build(GOOD, camera=close, reference_silhouette=None)))

    def test_a_limit_without_a_measurement_fails(self):
        r = build_spatial_receipt(GOOD, Tolerances(min_silhouette_iou=0.5, require_supported=True, max_landmark_px=1.0))
        self.assertLessEqual({"silhouette_iou", "floating_parts", "landmark_max_px"}, self.failed(r))
        self.assertTrue(all(not c["passed"] for c in gate({"parts": {}}, Tolerances(headroom=(0, 1)))))

    def test_an_edited_receipt_fails_its_hash(self):
        r = self.build(GOOD)
        r["measurements"]["silhouette_iou"] = 0.5
        self.assertFalse(verify_spatial_receipt(r)[0])

    def test_a_rehashed_forgery_still_fails(self):
        r = self.build([GOOD[0], part("block", box_mesh(10, 10, 10), z=8.0)])
        r["verdict"] = "pass"
        forged = build_signed_receipt(TOOL, r)
        ok, errors = verify_spatial_receipt(forged)
        self.assertFalse(ok)
        self.assertIn("verdict should be 'reject'", errors[-1])

    def test_forged_measurements_fail_against_the_geometry(self):
        bad = [GOOD[0], part("block", box_mesh(10, 10, 10), z=8.0)]
        tol = Tolerances(max_penetration_mm=0.001)
        r = build_spatial_receipt(bad, tol)
        for p in r["measurements"]["pairs"]:
            p["penetration_mm"] = 0.0
        for c in r["checks"]:
            c.update(passed=True, value=0.0 if c["check"].startswith("pen") else c["value"])
        r["verdict"] = "pass"
        forged = build_signed_receipt(TOOL, r)
        self.assertTrue(verify_spatial_receipt(forged)[0], "self-consistent forgery needs the geometry")
        self.assertFalse(verify_spatial_receipt(forged, parts=bad)[0])
        self.assertFalse(verify_spatial_receipt(forged, parts=GOOD)[0])

    def test_far_pairs_may_keep_a_lower_bound_and_say_so(self):
        far = [*GOOD, part("far", box_mesh(2, 2, 2), x=40, z=1)]
        pairs = {(p["a"], p["b"]): p for p in measure(far, exact_within_mm=5.0)["pairs"]}
        self.assertTrue(pairs[("base", "block")]["exact"])
        self.assertFalse(pairs[("base", "far")]["exact"])
        self.assertLessEqual(pairs[("block", "far")]["gap_mm"], clearance(far[1].mesh, far[2].mesh)["gap_mm"])

    def test_skipped_pairs_are_recorded_and_unknown_names_refused(self):
        m = measure(GOOD, skip_pairs=[("block", "base")])
        self.assertEqual(m["skipped_pairs"], [["base", "block"]])
        with self.assertRaises(SpatialError):
            measure(GOOD, skip_pairs=[("block", "typo")])


if __name__ == "__main__":
    unittest.main()
