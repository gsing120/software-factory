"""Big-particle head: tens of SDF particles, not 183k triangles."""

import math
import os
import tempfile
import unittest

from software_factory.human_particles import (
    HeadVariation,
    build_particles,
    landmarks,
    particle_stats,
    region_at,
    render_portrait,
    sdf,
    sdf_normal,
)


class TestBigParticles(unittest.TestCase):
    def setUp(self):
        self.particles = build_particles()
        self.marks = landmarks()

    def test_particle_budget_is_tens_not_thousands(self):
        stats = particle_stats(self.particles)
        self.assertLessEqual(stats["particles"], 60)
        self.assertGreaterEqual(stats["particles"], 25)
        self.assertEqual(stats["triangles"], 0)
        # median particle is genuinely big: centimetre scale
        self.assertGreaterEqual(stats["radius_mm_median"], 15.0)

    def test_determinism(self):
        again = build_particles()
        self.assertEqual(self.particles, again)
        for point in self.marks.values():
            self.assertEqual(sdf(*point, self.particles),
                             sdf(*point, again))

    def test_landmarks_inside_outside(self):
        p, m = self.particles, self.marks
        # nose tip sits on/just outside the surface, proud of the skull:
        # a point behind it on the face plane is deep inside, the tip
        # point itself is at the surface, beyond it is air
        self.assertLess(abs(sdf(*m["nose_tip"], p)), 0.004)
        self.assertGreater(sdf(0.0, m["nose_tip"][1], 0.135, p), 0.005)
        self.assertLess(sdf(0.0, m["nose_tip"][1], 0.060, p), -0.005)
        # eyeball centre inside, socket recess behind eyeball is carved
        self.assertLess(sdf(*m["eye_center"], p), -0.005)
        self.assertGreater(sdf(*m["eye_recess"], p),
                           sdf(*m["eye_center"], p))
        # lip seal at surface, mouth interior behind it is inside head
        self.assertLess(abs(sdf(*m["lip_seal"], p)), 0.004)
        # ear present at side of head, crown inside hair, far point outside
        self.assertLess(sdf(*m["ear"], p), 0.002)
        self.assertLess(sdf(*m["crown"], p), 0.0)
        self.assertGreater(sdf(*m["outside"], p), 0.1)
        self.assertLess(sdf(*m["chin"], p), 0.0)

    def test_regions(self):
        p, m = self.particles, self.marks
        self.assertEqual(region_at(*m["eye_center"], p)[0], "eye")
        self.assertEqual(region_at(*m["lip_seal"], p)[0], "lips")
        self.assertEqual(region_at(*m["ear"], p)[0], "ear")
        self.assertEqual(region_at(*m["crown"], p)[0], "hair")
        # forehead skin is not painted hair despite hair cap overlap
        self.assertEqual(region_at(0.0, 0.070, 0.062, p)[0], "skin")

    def test_smooth_normals(self):
        # normals on the cheek are unit length and vary smoothly
        points = [(0.045, -0.02, 0.072), (0.048, -0.02, 0.070),
                  (0.045, -0.017, 0.072)]
        normals = [sdf_normal(*pt, self.particles) for pt in points]
        for n in normals:
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in n)), 1.0,
                                   places=5)
        dot = sum(a * b for a, b in zip(normals[0], normals[1]))
        self.assertGreater(dot, 0.95)

    def test_variation_moves_shape(self):
        wide = build_particles(HeadVariation(jaw_width=1.2, nose_width=1.3,
                                             ear_protrusion=1.0))
        narrow = build_particles(HeadVariation(jaw_width=0.85,
                                               nose_width=0.8,
                                               ear_protrusion=0.0))
        # wider jaw: point at jaw edge is more inside
        self.assertLess(sdf(0.058, -0.088, 0.010, wide),
                        sdf(0.058, -0.088, 0.010, narrow))
        # wider nose: ala point more inside
        self.assertLess(sdf(0.024, -0.047, 0.088, wide),
                        sdf(0.024, -0.047, 0.088, narrow))
        # ear protrusion moves ear centre outward
        ear_w = [p for p in wide if p.name == "ear_1"][0]
        ear_n = [p for p in narrow if p.name == "ear_1"][0]
        self.assertGreater(ear_w.center[0], ear_n.center[0])

    def test_from_dna_clamps(self):
        class DNA:
            eye_size = 5.0
            melanin = -2.0
        v = HeadVariation.from_dna(DNA())
        self.assertLessEqual(v.eye_size, 1.16)
        self.assertGreaterEqual(v.melanin, 0.0)

    def test_tiny_render_writes_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tiny.png")
            stats = render_portrait(path, width=72, height=90,
                                    workers=1, internal_scale=0.6)
            self.assertTrue(os.path.getsize(path) > 500)
            with open(path, "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertEqual(stats["particles"], len(self.particles))
            self.assertGreater(stats["render_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
