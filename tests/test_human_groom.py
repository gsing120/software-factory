"""Tests for strand groom + eyelid generators (software_factory.human_groom)."""

from __future__ import annotations

import hashlib
import math
import time
import unittest

from software_factory.human_groom import (
    brow_strand_parts,
    eyelid_parts,
    groom_parts,
    lash_parts,
    strand_hair_parts,
)
from software_factory.mesh import count_non_manifold_edges, signed_volume

ANCHORS = {
    "head_center": (0.0, -0.01, 1.624),
    "head_radius": 0.115,
    "eye_l": (0.0336, -0.0916, 1.6298),
    "eye_r": (-0.0336, -0.0916, 1.6298),
    "eye_radius": 0.012,
}
LANDMARKS = {"crown": 1.739, "brow": 1.648, "eye": 1.6298, "nose": 1.585, "chin": 1.509}
EYE_Z = 1.6298
EYE_R = 0.012
BROW_Z = 1.648


def _vertex_hash(part) -> str:
    h = hashlib.sha256()
    for v in part.mesh.vertices:
        h.update(f"{v[0]:.6f},{v[1]:.6f},{v[2]:.6f};".encode())
    return h.hexdigest()


def _station_centres(part, segments: int) -> list[list[tuple[float, float, float]]]:
    """Per-strand ring centres (4 verts per station), root first."""
    verts = part.mesh.vertices
    per_strand = 4 * (segments + 1)
    strands = []
    for base in range(0, len(verts), per_strand):
        centres = []
        for station in range(segments + 1):
            ring = verts[base + 4 * station: base + 4 * station + 4]
            centres.append(tuple(sum(v[k] for v in ring) / 4.0 for k in range(3)))
        strands.append(centres)
    return strands


def _assert_closed_outward(case: unittest.TestCase, part) -> None:
    case.assertEqual(count_non_manifold_edges(part.mesh), 0, part.name)
    case.assertGreater(signed_volume(part.mesh), 0.0, part.name)
    case.assertEqual(len(part.normals), len(part.mesh.vertices), part.name)
    case.assertEqual(len(part.uvs), len(part.mesh.vertices), part.name)
    for n in part.normals[::37]:
        case.assertAlmostEqual(math.sqrt(sum(c * c for c in n)), 1.0, places=5)


class TestStrandHair(unittest.TestCase):
    def test_counts_material_and_closed(self) -> None:
        parts = strand_hair_parts(ANCHORS, LANDMARKS, count=600, seed=7, segments=5)
        self.assertEqual(len(parts), 1)
        part = parts[0]
        self.assertEqual((part.name, part.category, part.material),
                         ("hair_strands", "hair", "hair"))
        self.assertEqual(len(part.mesh.vertices), 600 * 4 * 6)
        self.assertEqual(len(part.mesh.triangles), 600 * (5 * 8 + 4))
        _assert_closed_outward(self, part)

    def test_determinism_same_seed_same_hash(self) -> None:
        a = strand_hair_parts(ANCHORS, LANDMARKS, count=400, seed=42)[0]
        b = strand_hair_parts(ANCHORS, LANDMARKS, count=400, seed=42)[0]
        c = strand_hair_parts(ANCHORS, LANDMARKS, count=400, seed=43)[0]
        self.assertEqual(_vertex_hash(a), _vertex_hash(b))
        self.assertNotEqual(_vertex_hash(a), _vertex_hash(c))

    def test_no_roots_or_stations_in_face_zone(self) -> None:
        part = strand_hair_parts(ANCHORS, LANDMARKS, count=3000, seed=3)[0]
        hairline_z = BROW_Z + 0.035
        for centres in _station_centres(part, 5):
            root = centres[0]
            in_face = abs(root[0]) < 0.062 and root[1] < -0.055
            self.assertFalse(in_face and root[2] < hairline_z, f"root in face zone: {root}")
            for x, y, z in centres:
                if abs(x) < 0.065 and y < -0.06:
                    self.assertGreaterEqual(z, BROW_Z + 0.01)

    def test_flow_is_back_and_down_with_side_part(self) -> None:
        part = strand_hair_parts(ANCHORS, LANDMARKS, count=2000, seed=5)[0]
        strands = _station_centres(part, 5)
        root_y = sum(s[0][1] for s in strands) / len(strands)
        tip_y = sum(s[-1][1] for s in strands) / len(strands)
        root_z = sum(s[0][2] for s in strands) / len(strands)
        tip_z = sum(s[-1][2] for s in strands) / len(strands)
        self.assertGreater(tip_y, root_y + 0.02)  # flows back (+Y)
        self.assertLess(tip_z, root_z - 0.01)     # and down

    def test_metadata_dict_and_params_forms(self) -> None:
        meta = {"anchors": ANCHORS, "landmarks_z": LANDMARKS}
        part = strand_hair_parts(meta, count=200, seed=1,
                                 params={"hair_length": 0.2, "hair_volume": 0.5,
                                         "curl_radius": 0.3})[0]
        self.assertEqual(len(part.mesh.vertices), 200 * 24)
        with self.assertRaises(ValueError):
            strand_hair_parts(ANCHORS, LANDMARKS, count=-1)

    def test_build_time_8000_strands(self) -> None:
        start = time.perf_counter()
        part = strand_hair_parts(ANCHORS, LANDMARKS, count=8000, seed=1, segments=5)[0]
        elapsed = time.perf_counter() - start
        self.assertEqual(len(part.mesh.triangles), 8000 * 44)
        self.assertLess(elapsed, 20.0, f"8000 strands took {elapsed:.1f}s")


class TestBrowsAndLashes(unittest.TestCase):
    def test_brow_counts_and_arch(self) -> None:
        parts = brow_strand_parts(ANCHORS, LANDMARKS, count_per_brow=300, seed=9)
        self.assertEqual([p.name for p in parts],
                         ["eyebrow_strands_l", "eyebrow_strands_r"])
        for part in parts:
            self.assertEqual(part.material, "hair")
            self.assertEqual(len(part.mesh.vertices), 300 * 4 * 4)
            _assert_closed_outward(self, part)
            roots = [s[0] for s in _station_centres(part, 3)]
            for x, y, z in roots:
                self.assertGreater(z, BROW_Z - 0.008)
                self.assertLess(z, BROW_Z + 0.012)
                self.assertLess(y, -0.085)  # on the front of the face

    def test_brow_determinism(self) -> None:
        a = brow_strand_parts(ANCHORS, LANDMARKS, count_per_brow=120, seed=2)
        b = brow_strand_parts(ANCHORS, LANDMARKS, count_per_brow=120, seed=2)
        self.assertEqual([_vertex_hash(p) for p in a], [_vertex_hash(p) for p in b])

    def test_lash_counts_and_curl(self) -> None:
        parts = lash_parts(ANCHORS, LANDMARKS, upper_per_eye=75, lower_per_eye=35, seed=4)
        self.assertEqual(
            [p.name for p in parts],
            ["eyelashes_upper_l", "eyelashes_lower_l",
             "eyelashes_upper_r", "eyelashes_lower_r"],
        )
        for part in parts:
            upper = "upper" in part.name
            count = 75 if upper else 35
            self.assertEqual(len(part.mesh.vertices), count * 4 * 5)
            _assert_closed_outward(self, part)
            strands = _station_centres(part, 4)
            root_y = sum(s[0][1] for s in strands) / count
            tip_y = sum(s[-1][1] for s in strands) / count
            root_z = sum(s[0][2] for s in strands) / count
            tip_z = sum(s[-1][2] for s in strands) / count
            self.assertLess(tip_y, root_y)  # tips point forward (-Y)
            if upper:
                self.assertGreater(tip_z, root_z)  # upper lashes curl up
                self.assertGreater(root_z, EYE_Z)
            else:
                self.assertLess(tip_z, root_z)
                self.assertLess(root_z, EYE_Z)


class TestEyelids(unittest.TestCase):
    def test_parts_skin_and_closed(self) -> None:
        parts = eyelid_parts(ANCHORS, LANDMARKS)
        self.assertEqual(
            [p.name for p in parts],
            ["supratarsal_crease_l", "eyelid_upper_l", "eyelid_lower_l",
             "supratarsal_crease_r", "eyelid_upper_r", "eyelid_lower_r"],
        )
        for part in parts:
            self.assertEqual(part.material, "skin")
            _assert_closed_outward(self, part)
            if part.name.startswith("supratarsal"):
                continue
            # Shell sits proud of the eyeball, not inside it.
            eye_x = 0.0336 if part.name.endswith("_l") else -0.0336
            for x, y, z in part.mesh.vertices:
                dist = math.sqrt((x - eye_x) ** 2 + (y + 0.0916) ** 2 + (z - EYE_Z) ** 2)
                self.assertGreater(dist, EYE_R * 0.98)

    def test_aperture_covers_iris_top_and_bottom(self) -> None:
        parts = {p.name: p for p in eyelid_parts(ANCHORS, LANDMARKS)}
        eye_x = 0.0336
        upper = parts["eyelid_upper_l"].mesh.vertices
        lower = parts["eyelid_lower_l"].mesh.vertices

        def margin(verts, x, is_upper):
            cand = [z for vx, _vy, z in verts if abs(vx - x) < 0.0016]
            if not cand:
                return None
            return min(cand) if is_upper else max(cand)

        # Centre margins: upper over the top ~25% of the iris diameter
        # (iris radius 0.56r -> margin at ez + 0.28r), lower over the
        # bottom ~10% (margin at ez - 0.45r).
        upper_centre = margin(upper, eye_x, True)
        lower_centre = margin(lower, eye_x, False)
        self.assertIsNotNone(upper_centre)
        self.assertIsNotNone(lower_centre)
        self.assertAlmostEqual((upper_centre - EYE_Z) / EYE_R, 0.28, delta=0.12)
        self.assertAlmostEqual((lower_centre - EYE_Z) / EYE_R, -0.45, delta=0.12)
        # A real aperture remains between the margins.
        self.assertGreater(upper_centre - lower_centre, 0.5 * EYE_R)

        # Sampled coverage of the eye disc and the iris disc.
        for disc_r, lo, hi in ((EYE_R, 0.55, 0.85), (0.56 * EYE_R, 0.18, 0.42)):
            covered = total = 0
            for i in range(-24, 25):
                for j in range(-24, 25):
                    dx, dz = i / 24 * disc_r, j / 24 * disc_r
                    if dx * dx + dz * dz > disc_r * disc_r:
                        continue
                    total += 1
                    x, z = eye_x + dx, EYE_Z + dz
                    mu, ml = margin(upper, x, True), margin(lower, x, False)
                    if (mu is not None and z > mu) or (ml is not None and z < ml):
                        covered += 1
            frac = covered / total
            self.assertGreater(frac, lo, f"disc r={disc_r}: covered {frac:.2f}")
            self.assertLess(frac, hi, f"disc r={disc_r}: covered {frac:.2f}")


class TestGroomParts(unittest.TestCase):
    def test_full_groom(self) -> None:
        parts = groom_parts(ANCHORS, LANDMARKS, seed=11, hair_count=500)
        names = [p.name for p in parts]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("hair_strands", names)
        self.assertEqual(sum(1 for n in names if n.startswith("eyelid_")), 4)
        self.assertEqual(sum(1 for n in names if n.startswith("eyelashes_")), 4)
        self.assertEqual(sum(1 for n in names if n.startswith("eyebrow_")), 2)
        for part in parts:
            _assert_closed_outward(self, part)


if __name__ == "__main__":
    unittest.main()
