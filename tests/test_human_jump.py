import unittest

from software_factory.human_converged import GuideHair
from software_factory.human_jump import (
    LICENCE_RECEIPT, aces, env_irradiance, jump_hair_part, lash_strands,
    neural_corrector_gate, pcf_visibility, skin_microdetail_texture,
    supersample_downsample, terminator_post, thickness_translucency,
    wrap_sss)
from software_factory.materials import decode_png_rgba


class TestBundle1Physics(unittest.TestCase):
    def test_aces_monotonic_bounded(self):
        vals = [aces(x) for x in (0.0, 0.18, 0.5, 1.0, 4.0, 100.0)]
        self.assertEqual(vals, sorted(vals))
        self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))
        self.assertAlmostEqual(aces(0.0), 0.0)

    def test_env_irradiance_sky_brighter_than_ground(self):
        up = env_irradiance((0, 0, 1))
        down = env_irradiance((0, 0, -1))
        self.assertGreater(sum(up), sum(down))
        self.assertTrue(all(v > 0 for v in up))

    def test_pcf_soft_penumbra(self):
        self.assertEqual(pcf_visibility([2.0] * 9, 1.0), 1.0)
        self.assertEqual(pcf_visibility([0.5] * 9, 1.0), 0.0)
        mixed = pcf_visibility([0.5] * 4 + [2.0] * 5, 1.0)
        self.assertTrue(0.0 < mixed < 1.0)

    def test_wrap_sss_past_terminator(self):
        self.assertGreater(wrap_sss(-0.2), 0.0)   # bleeds past terminator
        self.assertEqual(wrap_sss(-0.9), 0.0)
        self.assertGreater(wrap_sss(1.0), wrap_sss(0.0))

    def test_ear_translucency_thin_backlit(self):
        thin = thickness_translucency(1.5, -0.8)
        thick = thickness_translucency(12.0, -0.8)
        front = thickness_translucency(1.5, 0.9)
        self.assertGreater(thin, thick)
        self.assertGreater(thin, front)
        self.assertTrue(0.0 <= thin <= 1.0)

    def test_supersample_linear_downsample(self):
        rgba = bytes([255, 0, 0, 255] * 4)
        out = supersample_downsample(rgba, 2, 2, 2)
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0], 255)

    def test_terminator_post_background_untouched(self):
        rgba = bytes([90, 70, 60, 255, 10, 10, 10, 255])
        out = terminator_post(rgba, 2, 1, bytearray([1, 0]))
        self.assertGreater(out[0], 90)            # terminator red gain
        self.assertEqual(out[4:8], bytes([10, 10, 10, 255]))


class TestBundle2Hair(unittest.TestCase):
    def test_guide_clump_flyaways_root_ao(self):
        hair = GuideHair(guides=40, children_per_guide=25, knots=8).build()
        part = jump_hair_part(hair)
        self.assertEqual(part.name, "hair_strands_jump")
        self.assertEqual(len(part.ao), len(part.mesh.vertices))
        # roots darker than tips on first strand
        self.assertLess(part.ao[0], part.ao[2 * (hair.knots - 1)])
        self.assertTrue(part.mesh.triangles)


class TestBundle3Skin(unittest.TestCase):
    def test_microdetail_texture_valid_and_varied(self):
        png = skin_microdetail_texture(None, size=128)
        w, h, rgba = decode_png_rgba(png)
        self.assertEqual((w, h), (128, 128))
        reds = {rgba[i] for i in range(0, len(rgba), 4)}
        self.assertGreater(len(reds), 8)          # not flat plastic


class TestBundle4Eyes(unittest.TestCase):
    def test_lash_strands_both_eyes(self):
        parts = lash_strands(per_eye=60)
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(p.mesh.triangles for p in parts))


class TestLicenceAndNeural(unittest.TestCase):
    def test_rejected_sources(self):
        actions = {e["source"]: e["action"]
                   for e in LICENCE_RECEIPT["verified_primary"]}
        self.assertEqual(actions["SMPL"], "rejected")
        self.assertEqual(actions["TexturingXYZ"], "rejected_unverified")

    def test_neural_corrector_gate(self):
        self.assertFalse(neural_corrector_gate(1.0, 1.0, 1.0)["promote"])
        self.assertTrue(neural_corrector_gate(0.8, 1.0, 1.0)["promote"])
        self.assertEqual(
            neural_corrector_gate(0.95, 1.0, 1.0)["action"],
            "identity_rollback")


if __name__ == "__main__":
    unittest.main()
