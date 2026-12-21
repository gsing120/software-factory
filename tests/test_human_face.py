"""Facial detail geometry: eyes, nose, lips, ears (human_face.py).

Every part must be a watertight manifold solid with positive signed
volume, deterministic for a given variation, and proportioned like the
anatomy it names (caruncle medial, lower lip fuller than upper, ear
taller than wide, nostrils under the tip).
"""

import unittest

from software_factory.human import HumanDNA, build_human_model
from software_factory.human_face import (
    FaceVariation,
    ear_parts,
    eye_detail_parts,
    lip_parts,
    nose_parts,
)
from software_factory.mesh import count_non_manifold_edges, signed_volume

LANDMARKS = {"mouth": 1.5625, "nose": 1.5996, "eye": 1.6298, "brow": 1.6507}


def _skin_front(x: float, z: float) -> float:
    # Smooth synthetic face plane, front-most at the centre column.
    return -0.104 - 0.018 * max(0.0, 1.0 - (x / 0.06) ** 2)


def _bbox(part):
    vs = part.mesh.vertices
    return (
        tuple(min(v[i] for v in vs) for i in range(3)),
        tuple(max(v[i] for v in vs) for i in range(3)),
    )


class _ManifoldMixin:
    def assert_manifold(self, parts):
        for part in parts:
            self.assertEqual(
                count_non_manifold_edges(part.mesh), 0, part.name
            )
            self.assertGreater(signed_volume(part.mesh), 0.0, part.name)
            self.assertEqual(len(part.uvs), len(part.mesh.vertices), part.name)


class TestEyeDetail(_ManifoldMixin, unittest.TestCase):
    def setUp(self):
        self.eye = (0.0336, -0.088, 1.6298)
        self.r = 0.0121
        self.parts = eye_detail_parts(
            self.eye, self.r, "l", FaceVariation()
        )
        self.by_name = {p.name: p for p in self.parts}

    def test_parts_manifold(self):
        self.assert_manifold(self.parts)
        for name in (
            "eye_pupil_l", "caruncle_l", "tear_meniscus_l",
            "lid_margin_upper_l", "lid_margin_lower_l",
        ):
            self.assertIn(name, self.by_name)

    def test_caruncle_is_medial_and_pupil_recessed(self):
        caruncle = _bbox(self.by_name["caruncle_l"])
        self.assertLess(caruncle[1][0], self.eye[0])  # toward the nose
        pupil = _bbox(self.by_name["eye_pupil_l"])
        # Pupil front sits proud of the iris plane but behind where the
        # cornea dome apex sits (eye_y - 1.16r in human.py).
        self.assertLess(pupil[0][1], self.eye[1] - 0.95 * self.r)
        self.assertGreater(pupil[0][1], self.eye[1] - 1.16 * self.r)
        pupil_diam = pupil[1][0] - pupil[0][0]
        self.assertGreater(pupil_diam, 0.0025)
        self.assertLess(pupil_diam, 0.0065)

    def test_almond_aperture_wider_than_tall(self):
        upper = _bbox(self.by_name["lid_margin_upper_l"])
        lower = _bbox(self.by_name["lid_margin_lower_l"])
        width = upper[1][0] - upper[0][0]
        height = upper[1][2] - lower[0][2]
        self.assertGreater(width, 1.8 * height)
        # Tear meniscus hugs the lower margin (below centre at the
        # middle; the outer canthus legitimately sits higher).
        tear_vs = self.by_name["tear_meniscus_l"].mesh.vertices
        centre_z = max(
            v[2] for v in tear_vs if abs(v[0] - self.eye[0]) < 0.002
        )
        self.assertLess(centre_z, self.eye[2])


class TestNose(_ManifoldMixin, unittest.TestCase):
    def setUp(self):
        self.parts = nose_parts(_skin_front, LANDMARKS, FaceVariation())
        self.by_name = {p.name: p for p in self.parts}

    def test_parts_manifold(self):
        self.assert_manifold(self.parts)
        for name in (
            "nose_bridge", "nostril_wing_l", "nostril_wing_r",
            "nostril_l", "nostril_r", "nostril_interior_l", "columella",
        ):
            self.assertIn(name, self.by_name)

    def test_tip_protrudes_and_nostrils_sit_under_it(self):
        bridge = _bbox(self.by_name["nose_bridge"])
        skin_centre = _skin_front(0.0, LANDMARKS["nose"])
        self.assertLess(bridge[0][1], skin_centre - 0.004)
        for side in ("l", "r"):
            nostril = _bbox(self.by_name[f"nostril_{side}"])
            self.assertLess(nostril[1][2], LANDMARKS["nose"])
            self.assertGreater(nostril[0][1], bridge[0][1])  # recessed
        left = _bbox(self.by_name["nostril_l"])
        right = _bbox(self.by_name["nostril_r"])
        self.assertAlmostEqual(left[0][0], -right[1][0], places=6)

    def test_variation_widens_nose(self):
        wide = nose_parts(
            _skin_front, LANDMARKS, FaceVariation(nose_width=1.25)
        )
        wide_bridge = _bbox({p.name: p for p in wide}["nose_bridge"])
        base_bridge = _bbox(self.by_name["nose_bridge"])
        self.assertGreater(
            wide_bridge[1][0] - wide_bridge[0][0],
            base_bridge[1][0] - base_bridge[0][0],
        )


class TestLips(_ManifoldMixin, unittest.TestCase):
    def setUp(self):
        self.parts = lip_parts(_skin_front, LANDMARKS, FaceVariation())
        self.by_name = {p.name: p for p in self.parts}

    def test_parts_manifold(self):
        self.assert_manifold(self.parts)
        for name in (
            "lip_upper", "lip_lower", "mouth_line",
            "vermilion_border_upper", "vermilion_border_lower",
        ):
            self.assertIn(name, self.by_name)

    def test_lower_lip_fuller_and_cupid_bow_dips(self):
        upper = _bbox(self.by_name["lip_upper"])
        lower = _bbox(self.by_name["lip_lower"])
        self.assertLess(lower[0][1], upper[0][1])  # more volume
        # Cupid's bow: border peaks beside a centre dip.
        border = self.by_name["vermilion_border_upper"].mesh.vertices
        centre_z = max(v[2] for v in border if abs(v[0]) < 0.002)
        peak_z = max(v[2] for v in border if 0.005 < abs(v[0]) < 0.011)
        self.assertGreater(peak_z, centre_z + 0.001)
        # Mouth line is recessed behind both lip fronts.
        line = _bbox(self.by_name["mouth_line"])
        self.assertGreater(line[0][1], upper[0][1])


class TestEars(_ManifoldMixin, unittest.TestCase):
    def setUp(self):
        self.anchor = (0.0906, -0.0058, 1.5996)
        self.parts = ear_parts(self.anchor, "l", FaceVariation())
        self.by_name = {p.name: p for p in self.parts}

    def test_parts_manifold(self):
        self.assert_manifold(self.parts)
        for name in (
            "ear_pinna_l", "ear_helix_l", "ear_antihelix_l",
            "ear_concha_l", "ear_canal_l", "ear_tragus_l", "ear_lobe_l",
        ):
            self.assertIn(name, self.by_name)

    def test_ear_proportions_and_lobe_below_canal(self):
        helix = _bbox(self.by_name["ear_helix_l"])
        height = helix[1][2] - helix[0][2]
        depth = helix[1][1] - helix[0][1]
        self.assertGreater(height, 1.5 * depth)
        self.assertGreater(height, 0.05)
        self.assertLess(height, 0.075)
        lobe = _bbox(self.by_name["ear_lobe_l"])
        canal = _bbox(self.by_name["ear_canal_l"])
        self.assertLess(lobe[1][2], canal[0][2])
        # Ear stands proud of the head side anchor.
        self.assertGreater(helix[1][0], self.anchor[0])

    def test_protrusion_variation_moves_ear_out(self):
        out = ear_parts(
            self.anchor, "l", FaceVariation(ear_protrusion=1.0)
        )
        flat = ear_parts(
            self.anchor, "l", FaceVariation(ear_protrusion=0.0)
        )
        out_x = _bbox({p.name: p for p in out}["ear_helix_l"])[1][0]
        flat_x = _bbox({p.name: p for p in flat}["ear_helix_l"])[1][0]
        self.assertGreater(out_x, flat_x + 0.003)


class TestDeterminismAndIntegration(_ManifoldMixin, unittest.TestCase):
    def test_builders_deterministic(self):
        a = nose_parts(_skin_front, LANDMARKS, FaceVariation())
        b = nose_parts(_skin_front, LANDMARKS, FaceVariation())
        self.assertEqual(
            [p.mesh.vertices for p in a], [p.mesh.vertices for p in b]
        )

    def test_full_build_has_face_geometry_and_materials(self):
        dna = HumanDNA(
            age=26, gender_presentation="masculine",
            primary_outfit_style="crew_tee", lighting_preset="studio_dark",
        )
        build = build_human_model(
            dna, subdiv_level=1, texture_res=64, groom_strands=400
        )
        names = {p.name for p in build.parts}
        for name in (
            "caruncle_l", "tear_meniscus_r", "nose_bridge", "nostril_l",
            "lip_upper", "lip_lower", "ear_helix_l", "ear_lobe_r",
            "eye_pupil_l", "lid_margin_upper_r",
        ):
            self.assertIn(name, names)
        face = [
            p for p in build.body_parts
            if p.category in ("eye", "eyelid", "nose", "mouth", "ear")
        ]
        self.assert_manifold(face)
        for part in build.parts:
            self.assertIn(part.material, build.materials, part.name)
        # Iris is anatomical now, not a cartoon disc: ~11.5mm diameter.
        iris = _bbox({p.name: p for p in build.parts}["eye_iris_l"])
        self.assertLess(iris[1][0] - iris[0][0], 0.0135)
        self.assertGreater(iris[1][0] - iris[0][0], 0.010)


if __name__ == "__main__":
    unittest.main()
