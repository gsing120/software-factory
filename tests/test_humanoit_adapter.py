import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from software_factory.humanoit_adapter import (
    convert_to_our_dna, evaluate_gate, import_asset, licence_verdict,
    neural_finetune_spec, parse_glb, parse_humanoit_project, parse_obj)

OBJ = """o body
v 0 0 0
v 1 0 0
v 1 2 0
v 0 2 0
usemtl skin
f 1 2 3 4
o hair_cap
v 0 2 0
v 1 2 0
v 0.5 2.4 0
f 5 6 7
o shirt
v 0 0.5 0.1
v 1 0.5 0.1
v 1 1.5 0.1
f 8 9 10
"""


def make_glb() -> bytes:
    pos = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    idx = struct.pack("<3H", 0, 1, 2)
    binary = pos + idx
    gltf = {"asset": {"version": "2.0", "generator": "test"},
            "meshes": [{"name": "face", "primitives": [
                {"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{"name": "skin", "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.6, 0.5, 1.0],
                "roughnessFactor": 0.55}}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3,
                 "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3,
                 "type": "SCALAR"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                            {"buffer": 0, "byteOffset": 36, "byteLength": 6}],
            "buffers": [{"byteLength": len(binary)}]}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<4sII", b"glTF", 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


class HumanoitAdapterTests(unittest.TestCase):
    def test_licence_allowlist_and_restricted(self):
        self.assertTrue(licence_verdict("MIT")["licence_clean"])
        self.assertTrue(licence_verdict("CC0-1.0")["train_allowed"])
        self.assertFalse(licence_verdict(None)["licence_clean"])
        self.assertFalse(licence_verdict("MIT", engine="epic")["licence_clean"])
        self.assertFalse(licence_verdict("MIT", has_dna=True)["ship_allowed"])
        self.assertFalse(licence_verdict("Unreal publisher terms")["licence_clean"])

    def test_obj_convert_regions_dna(self):
        converted = convert_to_our_dna(parse_obj(OBJ))
        self.assertEqual(converted["dna"]["height_m"], 2.4)
        self.assertEqual(set(converted["regions"]), {"skin", "hair", "garment"})
        self.assertEqual(converted["total_tris"], 4)

    def test_glb_parse_material(self):
        parsed = parse_glb(make_glb())
        self.assertEqual(parsed["parts"][0].region, "skin")
        self.assertEqual(parsed["parts"][0].material["roughness"], 0.55)
        self.assertEqual(len(parsed["parts"][0].tris), 1)

    def test_humanoit_project_dna_quarantined(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.humanoit"
            with zipfile.ZipFile(path, "w") as zf:
                zf.writestr("project.json", json.dumps(
                    {"version": 3, "engine": "epic", "preset": "ue:test"}))
                zf.writestr("assets/" + "a" * 64, b"DNA\x00rest")
            meta = parse_humanoit_project(path)
            self.assertTrue(meta["has_dna"])
            receipt = import_asset(path, "MIT")
            self.assertTrue(receipt["quarantined"])
            self.assertFalse(receipt["neural"]["train_allowed"])

    def test_clean_import_neural_spec_and_gate(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "clean.obj"
            path.write_text(OBJ)
            receipt = import_asset(path, "CC0")
            self.assertFalse(receipt["quarantined"])
            self.assertTrue(receipt["neural"]["train_allowed"])
            self.assertIn("anchor_moe", receipt["neural"]["hooks"])
        spec = neural_finetune_spec({}, licence_verdict("GPL-3.0"))
        self.assertFalse(spec["train_allowed"])

    def test_gate_promote_and_rollback(self):
        clean = licence_verdict("MIT")
        good = evaluate_gate(verdict=clean, candidate_hqi=30, incumbent_hqi=21.19,
                             preview_s=0.9, final_s=6.0, blind_win=True)
        self.assertTrue(good["promote"])
        slow = evaluate_gate(verdict=clean, candidate_hqi=30, incumbent_hqi=21.19,
                             preview_s=1.8, final_s=14.07, blind_win=True)
        self.assertEqual(slow["action"], "rollback_to_incumbent")
        unblind = evaluate_gate(verdict=clean, candidate_hqi=30,
                                incumbent_hqi=21.19, preview_s=0.9,
                                final_s=6.0, blind_win=None)
        self.assertFalse(unblind["promote"])


if __name__ == "__main__":
    unittest.main()
