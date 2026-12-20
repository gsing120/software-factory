"""Tests for HQI-100 scoring, anatomy KB, asset catalog, proxy scorer."""

from __future__ import annotations

import dataclasses
import math
import unittest

from software_factory.human import HumanDNA, build_human_model
from software_factory.human_hqi import (
    ASSET_CATALOG,
    BODY_MOVEMENT_RANGES,
    DIMENSIONS,
    FACIAL_BONES,
    FACS_ACTION_UNITS,
    FLOORS,
    WEIGHTS,
    asset_library,
    catalog_entry,
    dna_params_for,
    generate_catalog_variants,
    generate_variants,
    hqi_score,
    score_human_build,
)
from software_factory.rigging import FACS_52_NAMES


def _scores(value: float = 90.0, **overrides: float) -> dict[str, float]:
    scores = {key: value for key in DIMENSIONS}
    scores.update(overrides)
    return scores


class TestHqiFormula(unittest.TestCase):
    def test_weights_sum_to_one_and_floors_match_framework(self) -> None:
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0, places=12)
        self.assertEqual(
            FLOORS,
            {"D1": 75, "D2": 75, "D3": 80, "D4": 75, "D5": 70,
             "D6": 75, "D7": 75, "D8": 70, "D9": 75, "D10": 85})
        self.assertEqual(
            WEIGHTS,
            {"D1": 0.12, "D2": 0.14, "D3": 0.13, "D4": 0.13, "D5": 0.09,
             "D6": 0.10, "D7": 0.10, "D8": 0.08, "D9": 0.07, "D10": 0.04})

    def test_uniform_passing_scores_no_penalty(self) -> None:
        result = hqi_score(_scores(90.0))
        self.assertEqual(result["hqi"], 90.0)
        self.assertEqual(result["raw"], 90.0)
        self.assertEqual(result["verdict"], "PASS")
        self.assertTrue(result["redline_passed"])
        self.assertEqual(result["failed_floors"], [])
        self.assertEqual(result["dispersion_penalty"], 0.0)

    def test_redline_failure_caps_at_49_9(self) -> None:
        # Everything perfect except D5 just under its 70 floor: raw is
        # 97.3 and 0.6*69 + 0.4*97.3 = 80.32, so the 49.9 cap must bind.
        result = hqi_score(_scores(100.0, D5=69.0))
        self.assertEqual(result["verdict"], "REJECT")
        self.assertEqual(result["failed_floors"], ["D5"])
        self.assertTrue(result["cap_applied"])
        self.assertEqual(result["hqi"], 49.9)

    def test_redline_failure_weakest_link_formula_below_cap(self) -> None:
        # Helmet hair (D4=8) with everything else perfect cannot be
        # compensated: final = 0.6*8 + 0.4*raw, raw = 100 - 0.13*92.
        result = hqi_score(_scores(100.0, D4=8.0))
        raw = 100.0 - 0.13 * 92.0
        self.assertAlmostEqual(result["raw"], raw, places=4)
        self.assertAlmostEqual(result["hqi"], 0.6 * 8.0 + 0.4 * raw,
                               places=4)
        self.assertLess(result["hqi"], 49.9)
        self.assertFalse(result["cap_applied"])
        self.assertEqual(result["min_dimension"], "D4")
        self.assertEqual(result["verdict"], "REJECT")

    def test_exactly_at_floor_passes(self) -> None:
        result = hqi_score(dict(FLOORS))
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["failed_floors"], [])

    def test_dispersion_penalty_when_all_pass_but_spread_wide(self) -> None:
        # All floors pass, min is D10=85, raw is high: penalty is
        # 0.15 * (raw - 85 - 15) only when raw exceeds min + 15.
        scores = _scores(100.0, D10=85.0)
        result = hqi_score(scores)
        raw = 100.0 - 0.04 * 15.0
        self.assertAlmostEqual(result["raw"], raw, places=4)
        self.assertAlmostEqual(result["dispersion_penalty"], 0.0, places=4)
        scores = _scores(100.0, D1=75.0, D3=80.0, D10=85.0)
        result = hqi_score(scores)
        raw = 100.0 - 0.12 * 25.0 - 0.13 * 20.0 - 0.04 * 15.0
        penalty = 0.15 * max(0.0, raw - 75.0 - 15.0)
        self.assertAlmostEqual(result["hqi"], raw - penalty, places=4)
        self.assertEqual(result["verdict"], "PASS")

    def test_lowercase_keys_accepted(self) -> None:
        result = hqi_score({key.lower(): 90.0 for key in DIMENSIONS})
        self.assertEqual(result["hqi"], 90.0)

    def test_validation_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):  # missing dimension
            hqi_score({"D1": 90.0})
        with self.assertRaises(ValueError):  # unknown dimension
            hqi_score(_scores(90.0, D11=90.0))
        with self.assertRaises(ValueError):  # out of range
            hqi_score(_scores(90.0, D2=100.1))
        with self.assertRaises(ValueError):
            hqi_score(_scores(90.0, D2=-1.0))
        with self.assertRaises(ValueError):  # non-finite
            hqi_score(_scores(90.0, D2=math.nan))
        with self.assertRaises(ValueError):
            hqi_score(_scores(90.0, D2=math.inf))
        with self.assertRaises(TypeError):  # bool is not a score
            hqi_score(_scores(90.0, D2=True))
        with self.assertRaises(TypeError):  # string is not a score
            hqi_score(_scores(90.0, D2="90"))  # type: ignore[dict-item]
        with self.assertRaises(TypeError):  # not a mapping
            hqi_score([90.0] * 10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):  # duplicate after case-fold
            dup = _scores(90.0)
            dup["d1"] = 91.0
            hqi_score(dup)


class TestAnatomyKB(unittest.TestCase):
    def test_facial_bones_complete(self) -> None:
        expected = {"frontal", "zygomatic", "maxilla", "mandible",
                    "nasal", "lacrimal", "ethmoid", "sphenoid", "temporal",
                    "parietal", "occipital", "palatine", "vomer",
                    "inferior_concha"}
        self.assertEqual(set(FACIAL_BONES), expected)
        dna_fields = {f.name for f in dataclasses.fields(HumanDNA)}
        for name, bone in FACIAL_BONES.items():
            self.assertTrue(bone["role"], name)
            self.assertTrue(bone["landmark_influence"], name)
            self.assertIn(bone["count"], (1, 2), name)
            self.assertLessEqual(set(bone["dna_fields"]), dna_fields, name)
        # Mandible is the one movable facial bone.
        movable = [n for n, b in FACIAL_BONES.items()
                   if b["articulation"] != "fixed"]
        self.assertEqual(movable, ["mandible"])

    def test_facs_action_units_complete_and_mapped(self) -> None:
        required = {f"AU{n}" for n in
                    (1, 2, 4, 5, 6, 7, 9, 10, 12, 15, 17, 20, 23, 25, 26,
                     27, 43, 45)}
        self.assertLessEqual(required, set(FACS_ACTION_UNITS))
        for au, data in FACS_ACTION_UNITS.items():
            self.assertTrue(data["name"], au)
            self.assertTrue(data["muscles"], au)
            self.assertTrue(data["arkit_blendshapes"], au)
            # Every mapped blendshape is a real ARKit/FACS-52 name.
            self.assertLessEqual(set(data["arkit_blendshapes"]),
                                 set(FACS_52_NAMES), au)
        self.assertIn("mouthSmileLeft",
                      FACS_ACTION_UNITS["AU12"]["arkit_blendshapes"])
        self.assertIn("eyeBlinkLeft",
                      FACS_ACTION_UNITS["AU45"]["arkit_blendshapes"])
        self.assertIn("jawOpen",
                      FACS_ACTION_UNITS["AU26"]["arkit_blendshapes"])

    def test_body_movement_ranges(self) -> None:
        for joint in ("neck", "shoulder", "elbow", "wrist", "hip",
                      "knee", "ankle", "spine"):
            self.assertIn(joint, BODY_MOVEMENT_RANGES)
            movements = BODY_MOVEMENT_RANGES[joint]["movements_deg"]
            self.assertTrue(movements, joint)
            for movement, (lo, hi) in movements.items():
                self.assertLessEqual(lo, hi, f"{joint}.{movement}")
                self.assertGreaterEqual(lo, 0, f"{joint}.{movement}")
                self.assertLessEqual(hi, 200, f"{joint}.{movement}")
        # Sanity anchors: elbow/knee do not hyperextend in the table,
        # shoulder reaches overhead, neck rotation is under 90.
        self.assertEqual(
            BODY_MOVEMENT_RANGES["elbow"]["movements_deg"]["extension"],
            (0, 0))
        self.assertEqual(
            BODY_MOVEMENT_RANGES["shoulder"]["movements_deg"]["flexion"][1],
            180)
        self.assertLess(
            BODY_MOVEMENT_RANGES["neck"]["movements_deg"]["rotation"][1], 90)


class TestAssetCatalog(unittest.TestCase):
    def test_catalog_shape_and_dna_fields_valid(self) -> None:
        self.assertEqual(set(ASSET_CATALOG),
                         {"brow_styles", "hair_styles", "skin_tones",
                          "outfits", "expressions"})
        dna_fields = {f.name for f in dataclasses.fields(HumanDNA)}
        for category, entries in ASSET_CATALOG.items():
            self.assertGreaterEqual(len(entries), 6, category)
            ids = [e["id"] for e in entries]
            self.assertEqual(len(ids), len(set(ids)), category)
            for entry in entries:
                self.assertTrue(entry["label"], entry["id"])
                self.assertTrue(entry["dna_params"], entry["id"])
                self.assertLessEqual(set(entry["dna_params"]), dna_fields,
                                     entry["id"])
                # Params must actually construct a HumanDNA unchanged in
                # the categorical fields (no silent fallback to defaults).
                dna = HumanDNA(**entry["dna_params"])
                for field_name, value in entry["dna_params"].items():
                    if isinstance(value, str):
                        self.assertEqual(getattr(dna, field_name), value,
                                         f"{entry['id']}.{field_name}")

    def test_skin_tones_cover_fitzpatrick_i_to_vi(self) -> None:
        tones = ASSET_CATALOG["skin_tones"]
        self.assertEqual([t["parameters"]["fitzpatrick"] for t in tones],
                         ["I", "II", "III", "IV", "V", "VI"])
        melanin = [t["dna_params"]["melanin"] for t in tones]
        self.assertEqual(melanin, sorted(melanin))
        for tone in tones:
            self.assertRegex(tone["dna_params"]["skin_hex"],
                             r"^#[0-9A-F]{6}$")

    def test_hair_and_expression_entries_use_valid_values(self) -> None:
        for entry in ASSET_CATALOG["hair_styles"]:
            dna = HumanDNA(**entry["dna_params"])
            self.assertEqual(dna.hair_style,
                             entry["dna_params"]["hair_style"])
        for entry in ASSET_CATALOG["expressions"]:
            dna = HumanDNA(**entry["dna_params"])
            self.assertEqual(dna.expression,
                             entry["dna_params"]["expression"])
            for au in entry["parameters"]["action_units"]:
                self.assertIn(au, FACS_ACTION_UNITS)
            self.assertLessEqual(
                set(entry["parameters"]["facs_weights"]),
                set(FACS_52_NAMES))

    def test_dna_params_for_merges_selections(self) -> None:
        params = dna_params_for(skin_tones="fitzpatrick_vi",
                                hair_styles="tight_coils",
                                brow_styles="thick_straight",
                                outfits="blazer_turtleneck",
                                expressions="warm_smile")
        dna = HumanDNA(**params)
        self.assertEqual(dna.hair_style, "tight_coils")
        self.assertEqual(dna.expression, "warm_smile")
        self.assertAlmostEqual(dna.melanin, 0.85)
        with self.assertRaises(KeyError):
            dna_params_for(skin_tones="fitzpatrick_vii")
        with self.assertRaises(KeyError):
            catalog_entry("hats", "cap")

    def test_asset_library_returns_isolated_copy(self) -> None:
        library = asset_library()
        library["skin_tones"][0]["dna_params"]["melanin"] = 0.99
        self.assertNotEqual(
            ASSET_CATALOG["skin_tones"][0]["dna_params"]["melanin"], 0.99)


class TestCatalogVariants(unittest.TestCase):
    def test_variants_deterministic(self) -> None:
        first = generate_catalog_variants("skin_tones", "fitzpatrick_iii",
                                          count=5, seed=7)
        second = generate_catalog_variants("skin_tones", "fitzpatrick_iii",
                                           count=5, seed=7)
        self.assertEqual(first, second)
        other_seed = generate_catalog_variants("skin_tones",
                                               "fitzpatrick_iii",
                                               count=5, seed=8)
        self.assertNotEqual(first, other_seed)
        self.assertEqual([v["id"] for v in first],
                         [f"fitzpatrick_iii__v{i}" for i in range(5)])
        self.assertTrue(all(v["variant_of"] == "fitzpatrick_iii"
                            for v in first))

    def test_variant_deltas_are_small_and_categoricals_fixed(self) -> None:
        base = catalog_entry("hair_styles", "long_wavy")
        for variant in generate_variants(base, count=8, seed=3):
            params = variant["dna_params"]
            self.assertEqual(params["hair_style"], "long_wavy")
            self.assertEqual(params["parting"], "center")
            for field_name in ("hair_length", "hair_volume",
                               "curl_radius", "clump_tightness",
                               "flyaway_ratio"):
                self.assertAlmostEqual(params[field_name],
                                       base["dna_params"][field_name],
                                       delta=0.0301, msg=field_name)
            # Variants still construct valid DNA.
            HumanDNA(**params)
        # Hex colors move at most 8 per channel.
        base = catalog_entry("outfits", "casual_jacket")
        for variant in generate_variants(base, count=4, seed=1):
            for field_name in ("primary_top_hex", "primary_bottom_hex"):
                for i in (1, 3, 5):
                    delta = abs(int(variant["dna_params"][field_name][i:i+2], 16)
                                - int(base["dna_params"][field_name][i:i+2], 16))
                    self.assertLessEqual(delta, 8)

    def test_variant_validation(self) -> None:
        entry = catalog_entry("brow_styles", "natural_arch")
        with self.assertRaises(ValueError):
            generate_variants(entry, count=0)
        with self.assertRaises(TypeError):
            generate_variants(entry, count=2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            generate_variants({"label": "no id"})


class TestProxyScoringRealBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.build = build_human_model(HumanDNA(), subdiv_level=0,
                                      texture_res=64)
        cls.result = score_human_build(cls.build)

    def test_default_build_rejects_with_honest_bottlenecks(self) -> None:
        result = self.result
        self.assertEqual(result["verdict"], "REJECT")
        self.assertTrue(result["proxy"])
        self.assertLess(result["hqi"], 49.9)
        # Strand groom replaced the 240-tri helmet; D4 improves but the
        # proxy still keeps it far below the 75 floor without render proof.
        self.assertGreater(result["evidence"]["hair_volume_triangles"], 50000)
        self.assertGreater(result["evidence"]["brow_triangles_per_side"], 1000)
        self.assertLess(result["dimension_scores"]["D4"], 65.0)
        # No tongue/gums, low-res skin, low-poly body: all far from floors.
        for key in ("D1", "D2", "D3", "D5", "D6", "D7", "D8", "D9"):
            self.assertLess(result["dimension_scores"][key], FLOORS[key],
                            key)
            self.assertIn(key, result["failed_floors"])
        # Verifiability is the one genuinely strong dimension.
        self.assertGreaterEqual(result["dimension_scores"]["D10"],
                                FLOORS["D10"])
        self.assertEqual(result["evidence"]["watertight_fraction"], 1.0)
        self.assertEqual(result["evidence"]["morph_target_count"], 52)
        self.assertEqual(result["evidence"]["bone_count"], 65)
        self.assertTrue(result["limitations"])

    def test_proxy_scores_feed_hqi_formula_exactly(self) -> None:
        recomputed = hqi_score(self.result["dimension_scores"])
        self.assertEqual(recomputed["hqi"], self.result["hqi"])
        self.assertEqual(recomputed["verdict"], self.result["verdict"])

    def test_render_stats_only_move_credited_dimensions(self) -> None:
        boosted = score_human_build(
            self.build,
            render_stats={"identity_cosine": 0.85,
                          "relight_albedo_delta_e": 1.5,
                          "blind_win_rate": 0.58,
                          "unknown_key": 123})
        self.assertGreater(boosted["dimension_scores"]["D8"],
                           self.result["dimension_scores"]["D8"])
        self.assertGreater(boosted["dimension_scores"]["D7"],
                           self.result["dimension_scores"]["D7"])
        self.assertGreater(boosted["dimension_scores"]["D9"],
                           self.result["dimension_scores"]["D9"])
        # Structure-bound dimensions do not move on render claims.
        for key in ("D1", "D2", "D3", "D4", "D5", "D6", "D10"):
            self.assertEqual(boosted["dimension_scores"][key],
                             self.result["dimension_scores"][key], key)
        self.assertEqual(boosted["render_stats_used"],
                         ["blind_win_rate", "identity_cosine",
                          "relight_albedo_delta_e"])
        # Even with good render evidence the helmet still rejects.
        self.assertEqual(boosted["verdict"], "REJECT")

    def test_score_validation(self) -> None:
        with self.assertRaises(ValueError):
            score_human_build(object())
        with self.assertRaises(TypeError):
            score_human_build(self.build, render_stats={"lpips": "low"})
        with self.assertRaises(ValueError):
            score_human_build(self.build,
                              render_stats={"lpips": math.nan})


if __name__ == "__main__":
    unittest.main()
