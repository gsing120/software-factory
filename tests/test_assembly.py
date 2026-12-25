"""Assembly kernel: gear geometry, mates, and bad builds that must be rejected."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from software_factory.assembly import (
    MATERIALS, Angle, Assembly, AssemblyError, Coaxial, Distance, GearMesh, GearSpec, Part, PlanetarySpec, Planar,
    TrainLimits, _judge, build_planetary, circle, drive_sun, exact_poses, free_play, loft, pair_facts, section,
    train_receipt, verify_train, verify_train_receipt, with_ring,
)
from software_factory.mesh import box_mesh, export_glb, validate_mesh_integrity
from software_factory.scene import build_signed_receipt
from software_factory.spatial_receipts import Tolerances, clearance, gate, mass_properties, verify_spatial_receipt


def gear_part(name: str, spec: GearSpec) -> Part:
    return Part(name, loft([(spec.outline(), 0.0), (spec.outline(), 6.0)]), gear=spec)


def meshed_pair(phase_error: float = 0.0, distance: float = 45.0, thinning: float = 0.08):
    """Slices of a sun and planet, the planet turned by ``phase_error`` radians."""
    a, b = GearSpec(2.0, 18, thinning=thinning), GearSpec(2.0, 27, thinning=thinning)
    out = []
    for spec, x, turn in ((a, 0.0, 0.0), (b, distance, math.pi + math.pi / 27 + phase_error)):
        c, s = math.cos(turn), math.sin(turn)
        out.append(loft([([(x + c * p - s * q, s * p + c * q) for p, q in spec.outline()], z) for z in (0.0, 6.0)]))
    return out


class InvoluteTest(unittest.TestCase):
    def test_flanks_are_true_involutes(self):
        """Unwinding a taut string from the base circle must reach every flank point."""
        for spec in (GearSpec(2.0, 27), GearSpec(2.0, 72, internal=True)):
            rb, checked = spec.base_radius, 0
            offsets = []
            for x, y in spec.outline()[:40]:
                r = math.hypot(x, y)
                if r <= rb or abs(math.atan2(y, x)) > math.pi / spec.teeth or y >= 0:
                    continue
                roll = math.sqrt((r / rb) ** 2 - 1.0)
                offsets.append(math.atan2(y, x) - (roll - math.atan(roll)))
                checked += 1
            self.assertGreaterEqual(checked, 5)
            self.assertLess(max(offsets) - min(offsets), 1e-9)

    def test_tooth_thickness_at_the_pitch_circle(self):
        spec = GearSpec(2.0, 24, thinning=0.1)
        width = 2.0 * spec.half_angle(spec.pitch_radius) * spec.pitch_radius
        self.assertAlmostEqual(width, math.pi - 0.1)

    def test_contact_ratio_against_the_textbook_formula(self):
        a, b = GearSpec(1.0, 20), GearSpec(1.0, 40)
        self.assertAlmostEqual(pair_facts(a, b)["contact_ratio"], 1.635, places=3)

    def test_refuses_gears_that_cannot_be_cut(self):
        with self.assertRaisesRegex(AssemblyError, "undercut"):
            GearSpec(1.0, 12)
        with self.assertRaises(AssemblyError):
            GearSpec(1.0, 20, internal=True)
        with self.assertRaises(AssemblyError):
            pair_facts(GearSpec(1.0, 20), GearSpec(2.0, 20))


class FreePlayTest(unittest.TestCase):
    def play(self, a, b):
        ccw, cw = free_play(section(b, 3.0), section(a, 3.0), (45.0, 0.0), 6.0)
        return ccw * 27.0, cw * 27.0

    def test_designed_backlash_is_what_the_mesh_has(self):
        ccw, cw = self.play(*meshed_pair())
        self.assertAlmostEqual(ccw + cw, 0.16, delta=0.02)
        self.assertAlmostEqual(ccw, cw, delta=1e-6)

    def test_turning_to_the_limit_touches_and_further_overlaps(self):
        a, b = meshed_pair()
        ccw = self.play(a, b)[0] / 27.0
        touching = clearance(*meshed_pair(phase_error=ccw))
        self.assertLess(touching["gap_mm"], 1e-6)
        self.assertLess(touching["penetration_mm"], 1e-6)
        self.assertGreater(clearance(*meshed_pair(phase_error=ccw + 0.004))["penetration_mm"], 0.05)

    def test_gears_pushed_together_overlap(self):
        self.assertGreater(clearance(*meshed_pair(distance=44.2))["penetration_mm"], 0.05)


class SolverTest(unittest.TestCase):
    def test_places_a_tilted_stack(self):
        asm = Assembly()
        tilt = math.radians(30)
        from software_factory.assembly import Connector
        asm.add(Part("ramp", box_mesh(20, 20, 4), connectors={
            "face": Connector((1.0, 2.0, 3.0), (0.0, math.sin(tilt), math.cos(tilt)))}))
        asm.add(Part("block", box_mesh(4, 4, 4)))
        asm.mate(Coaxial("ramp.face", "block.origin"), Planar("ramp.face", "block.origin", 5.0),
                 Angle("ramp.face", "block.origin", 40.0))
        self.assertLess(asm.solve()["max_residual_mm"], 1e-5)
        for got, want in zip(asm.poses["block"].t, (1.0, 2.0 + 5 * math.sin(tilt), 3.0 + 5 * math.cos(tilt))):
            self.assertAlmostEqual(got, want, places=5)
        self.assertEqual(asm.mobility(), 0)

    def test_distance_mate_and_freedom_count(self):
        asm = Assembly()
        asm.add(Part("a", box_mesh(1, 1, 1)))
        asm.add(Part("b", box_mesh(1, 1, 1)))
        asm.poses["b"] = asm.poses["b"].nudged([3.0, 1.0, 0.5, 0, 0, 0])
        asm.mate(Distance("a.origin", "b.origin", 25.0))
        asm.solve()
        self.assertAlmostEqual(math.hypot(*asm.poses["b"].t[:2]), 25.0, places=5)
        self.assertEqual(asm.mobility(), 3)

    def test_contradicting_mates_are_refused_by_name(self):
        asm = Assembly()
        asm.add(Part("a", box_mesh(1, 1, 1)))
        asm.add(Part("b", box_mesh(1, 1, 1)))
        asm.mate(Planar("a.origin", "b.origin", 1.0), Planar("a.origin", "b.origin", 2.0))
        with self.assertRaisesRegex(AssemblyError, "Planar a.origin / b.origin"):
            asm.solve()

    def test_unknown_connector_is_refused(self):
        asm = Assembly()
        asm.add(Part("a", box_mesh(1, 1, 1)))
        with self.assertRaises(AssemblyError):
            asm.mate(Coaxial("a.origin", "a.nose"))

    def test_gear_mesh_centres_a_tooth_in_a_space(self):
        asm = Assembly()
        asm.add(gear_part("wheel", GearSpec(2.0, 27, thinning=0.08)))
        asm.add(gear_part("pinion", GearSpec(2.0, 18, thinning=0.08)))
        asm.poses["pinion"] = asm.poses["pinion"].nudged([30.0, 20.0, 0.0, 0, 0, 0.1])
        asm.mate(GearMesh("wheel.origin", "pinion.origin"), Planar("wheel.origin", "pinion.origin"))
        asm.solve()
        hit = clearance(*(p.mesh for p in asm.placed()))
        self.assertEqual(hit["penetration_mm"], 0.0)
        self.assertGreater(hit["gap_mm"], 0.05)


class PlanetaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asm = build_planetary()
        drive_sun(cls.asm, 0.0)

    def test_every_solid_is_watertight(self):
        for name, part in self.asm.parts.items():
            self.assertTrue(validate_mesh_integrity(part.mesh)["ok"], name)
            flats = [t for t in part.mesh.triangles if len({part.mesh.vertices[i][2] for i in t}) == 1]
            self.assertTrue(flats, name)
        base = mass_properties(self.asm.parts["dial"].mesh)["volume_mm3"]
        self.assertAlmostEqual(base / (math.pi * (130.5**2 - 94.5**2) * 5.0), 1.0, delta=0.02)

    def test_one_degree_of_freedom(self):
        self.assertEqual(self.asm.mobility(), 1)

    def test_solver_agrees_with_the_closed_form_used_by_the_page(self):
        asm, spec = copy.deepcopy(self.asm), PlanetarySpec()
        self.assertEqual(spec.ratio, 5.0)
        rest = {n: asm.poses[n].z_angle() for n in ("carrier", "planet1")}
        for degrees in (7.0, 14.0, 21.0):
            drive_sun(asm, degrees)
            want = exact_poses(spec, degrees / 360.0)
            self.assertAlmostEqual(asm.poses["carrier"].z_angle() - rest["carrier"], want["carrier"], places=7)
            self.assertAlmostEqual(asm.poses["planet1"].z_angle() - rest["planet1"], want["planet_spin"], places=7)

    def test_exploded_view_separates_every_part_that_shares_a_footprint(self):
        lift = self.asm.exploded(gap_mm=10.0)
        self.assertEqual(lift["base"], (0.0, 0.0, 0.0))
        order = [lift[n][2] for n in ("base", "sun", "ring", "pin1", "planet1", "carrier", "dial")]
        self.assertEqual(order, sorted(order))
        boxes = {}
        for p in self.asm.placed(lift):
            xs, ys, zs = zip(*p.mesh.vertices)
            boxes[p.name] = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        names = list(boxes)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                p, q = boxes[a], boxes[b]
                apart = any(p[k] >= q[k + 1] or q[k] >= p[k + 1] for k in (0, 2, 4))
                self.assertTrue(apart, f"{a} and {b} still overlap when exploded")

    def test_glb_holds_every_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = export_glb(self.asm.placed(), MATERIALS, Path(tmp) / "train.glb").read_bytes()
        self.assertEqual(data[:4], b"glTF")
        size = int.from_bytes(data[12:16], "little")
        self.assertEqual({n["name"] for n in json.loads(data[20:20 + size])["nodes"] if "mesh" in n}, set(self.asm.parts))

    def test_uneven_planet_spacing_cannot_be_assembled(self):
        asm = build_planetary(PlanetarySpec(sun=18, planet=28))
        with self.assertRaisesRegex(AssemblyError, "mates cannot all hold"):
            drive_sun(asm, 0.0)

    def test_a_jump_of_whole_teeth_still_turns_the_carrier(self):
        for degrees in (20.0, 200.0, -40.0):
            asm = build_planetary(PlanetarySpec())
            drive_sun(asm, 0.0)
            start = asm.poses["carrier"].z_angle()
            drive_sun(asm, degrees)
            self.assertAlmostEqual(math.degrees(asm.poses["carrier"].z_angle() - start), degrees / 5.0, places=5)

    def test_wrong_ring_tooth_count_cannot_be_assembled(self):
        with self.assertRaises(AssemblyError):
            drive_sun(build_planetary(with_ring(PlanetarySpec(), 75)), 0.0)


class SweepTest(unittest.TestCase):
    """Two sweeps and one receipt are shared, because each one measures real solids."""

    @classmethod
    def setUpClass(cls):
        def slip(asm):
            asm.poses["planet2"] = asm.poses["planet2"].nudged([0, 0, 0, 0, 0, math.radians(1.2)])
        cls.slipped = verify_train(steps=1, tamper=slip)
        cls.signed = train_receipt(steps=1, signing_key="k")
        cls.receipt = {k: v for k, v in cls.signed.items() if k != "signature_hmac_sha256"}
        cls.good = cls.receipt["sweep"]

    def failed(self, report):
        return {c["check"] for c in report["checks"] if not c["passed"]}

    def test_good_train_passes(self):
        self.assertEqual(self.failed(self.good), set())
        self.assertEqual(self.good["verdict"], "pass")

    def test_a_receipt_still_verifies_after_it_is_saved_with_sorted_keys(self):
        saved = json.loads(json.dumps(self.receipt, sort_keys=True))
        self.assertEqual(verify_train_receipt(saved), (True, []))
        saved["sweep"]["checks"].pop()
        self.assertFalse(verify_train_receipt(saved)[0])

    def test_a_planet_out_of_phase_is_rejected(self):
        self.assertEqual(self.slipped["verdict"], "reject")
        self.assertLessEqual({"penetration_mm:sun/planet2", "penetration_mm:ring/planet2"}, self.failed(self.slipped))
        self.assertNotIn("penetration_mm:sun/planet1", self.failed(self.slipped))

    def test_a_train_receipt_cannot_be_talked_into_passing(self):
        bad = {**self.slipped, "verdict": "pass"}
        forged = build_signed_receipt("gear-train", {"sweep": bad, "at_rest": {}, "verdict": "pass"})
        forged["at_rest"]["verdict"] = "pass"
        forged = build_signed_receipt("gear-train", forged)
        ok, errors = verify_train_receipt(forged)
        self.assertFalse(ok)
        self.assertIn("sweep verdict does not follow from its measurements", errors)

    def test_a_train_receipt_cannot_bring_its_own_limits(self):
        loose = TrainLimits(max_penetration_mm=99.0, backlash_error_mm=99.0, max_residual_mm=99.0)
        sweep = {**self.slipped, "limits": asdict(loose), **_judge(self.slipped, loose)}
        self.assertEqual(sweep["verdict"], "pass")
        forged = build_signed_receipt("gear-train", {**self.receipt, "sweep": sweep, "verdict": "pass"})
        ok, errors = verify_train_receipt(forged)
        self.assertFalse(ok)
        self.assertIn("sweep limits are not the factory's limits", errors)

    def test_a_train_receipt_cannot_bring_its_own_tolerances_at_rest(self):
        real = self.receipt["at_rest"]
        rest = {**real, "tolerances": {**real["tolerances"], "max_penetration_mm": 50.0}}
        rest["checks"] = gate(rest["measurements"], Tolerances(
            max_penetration_mm=50.0, require_supported=True, min_support_margin_mm=50.0))
        rest = build_signed_receipt("spatial-receipts", rest)
        self.assertEqual(verify_spatial_receipt(rest), (True, []))
        forged = build_signed_receipt("gear-train", {**self.receipt, "at_rest": rest})
        ok, errors = verify_train_receipt(forged)
        self.assertFalse(ok)
        self.assertIn("at-rest tolerances are not the factory's tolerances", errors)

    def test_a_train_receipt_is_signed_when_there_is_a_key(self):
        self.assertEqual(verify_train_receipt(self.signed, signing_key="k"), (True, []))
        self.assertFalse(verify_train_receipt(self.signed, signing_key="other")[0])
        self.assertFalse(verify_train_receipt(self.receipt, signing_key="k")[0])

    def test_a_train_receipt_with_parts_missing_fails_instead_of_raising(self):
        for payload in ({}, {"sweep": {"limits": {}}, "at_rest": {}, "verdict": "pass"}, {"sweep": 3}):
            with self.subTest(payload):
                self.assertFalse(verify_train_receipt(build_signed_receipt("gear-train", payload))[0])

    def test_backlash_outside_the_band_is_rejected(self):
        report = {**self.good, "design_backlash_mm": 0.3}
        self.assertEqual(_judge(report, TrainLimits())["verdict"], "reject")


if __name__ == "__main__":
    unittest.main()
