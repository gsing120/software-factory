"""Comprehensive tests for the Rattle Scene lane (7 one-sentence-to-3D skills)."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.scene import (
    SCENE_SKILLS,
    check_offline_safe,
    demo_scene,
    rattle_scene_contract_text,
    rattle_scene_source_text,
    render_scene,
    render_seecode_from_source,
    route_skill,
    scaffold_scene,
    verify_scene_receipt,
)

_URL_RE = re.compile(r"https?://[^\s\"'<>)]+", re.IGNORECASE)
_ALLOWED_URLS = {"http://www.w3.org/2000/svg"}


class TestSceneRouting(unittest.TestCase):
    def test_exact_aliases_and_case_insensitivity(self) -> None:
        self.assertEqual(route_skill("TinyCharts"), "tinycharts")
        self.assertEqual(route_skill("SeeCode"), "seecode")
        self.assertEqual(route_skill("factory"), "factory-skill")
        self.assertEqual(route_skill("Factory-Skill"), "factory-skill")
        self.assertEqual(route_skill("TEARDOWN"), "teardown")
        self.assertEqual(route_skill("Anatomy"), "anatomy")
        self.assertEqual(route_skill("Machine"), "machine")
        self.assertEqual(route_skill("Anima"), "anima")

    def test_keyword_routing_for_all_seven_skills(self) -> None:
        cases = {
            "teardown": "Exploded hardware teardown of a smartphone chassis, battery, and camera optics",
            "anatomy": "Layered anatomical cross-section of a human heart with left ventricle and aorta",
            "factory-skill": "Autonomous software factory conveyor with work order intake, Neon planner, and sealed receipt",
            "machine": "Cutaway planetary gearbox machine with rotating gears and reciprocating piston shaft",
            "tinycharts": "Compare latency chart across Q1 42ms, Q2 28ms, Q3 14ms, Q4 6ms",
            "seecode": "Layered codebase architecture call graph connecting cli, router, engine, and database",
            "anima": "Animated DNA double helix bio-demo showing nucleotide unwinding and cellular mitosis",
        }
        for expected, prompt in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(route_skill(prompt), expected)

    def test_default_fallback_is_teardown(self) -> None:
        self.assertEqual(route_skill("A sleek anodized titanium gadget on a drafting table"), "teardown")
        self.assertEqual(route_skill(""), "teardown")


class TestSceneRendering(unittest.TestCase):
    def test_all_seven_skills_render_valid_animated_offline_scenes(self) -> None:
        prompts = {
            "teardown": "Exploded teardown of a compact camera with optics, PCB, heatsink, and chassis",
            "anatomy": "Cross-section anatomy of a human heart showing ventricles and pulsing vessels",
            "factory-skill": "Autonomous software factory assembly line from intake to sealed receipt",
            "machine": "Mechanical gearbox cutaway with rotating spur gears, piston, and 60 Nm torque",
            "tinycharts": "Benchmark throughput Q1 12, Q2 28, Q3 45, Q4 72 ops/sec",
            "seecode": "Architecture call graph across api, planner, worker, gates, ledger, proof",
            "anima": "DNA double helix replication bio-demo with base-pair animation",
        }
        self.assertEqual(tuple(prompts.keys()), SCENE_SKILLS)

        for skill, sentence in prompts.items():
            with self.subTest(skill=skill):
                res = render_scene(sentence, skill=skill)
                self.assertEqual(res["skill"], skill)
                self.assertEqual(res["verdict"], "win")
                self.assertTrue(res["animated"])
                self.assertTrue(res["offline_safe"])

                svg = res["svg"]
                html_doc = res["html"]

                # Valid XML SVG with required namespace and viewBox
                root = ET.fromstring(svg)
                self.assertTrue(root.tag.endswith("svg"))
                self.assertEqual(root.attrib.get("viewBox"), "0 0 800 480")
                self.assertIn('xmlns="http://www.w3.org/2000/svg"', svg)

                # Animation elements (CSS keyframes + SMIL)
                self.assertIn("<style>", svg)
                self.assertIn("@keyframes", svg)
                self.assertTrue(
                    "<animate" in svg or "<animateTransform" in svg,
                    f"{skill} SVG missing SMIL animation tags",
                )

                # Zero external CDN URLs in SVG and HTML
                for label, blob in (("svg", svg), ("html", html_doc)):
                    found_urls = {m.group(0).rstrip(".,;:") for m in _URL_RE.finditer(blob)}
                    disallowed = found_urls - _ALLOWED_URLS
                    self.assertEqual(
                        disallowed,
                        set(),
                        f"{skill} {label} contains disallowed external URLs: {disallowed}",
                    )
                self.assertNotRegex(html_doc, re.compile(r"<script[^>]+src=", re.IGNORECASE))
                self.assertNotRegex(html_doc, re.compile(r"<link[^>]+href=", re.IGNORECASE))

                # Interactive viewer controls & receipt panel
                self.assertIn('id="explode-slider"', html_doc)
                self.assertIn('id="toggle-anim"', html_doc)
                self.assertIn(res["receipt"]["svg_sha256"], html_doc)

                # 3D mesh contract stats vs 2D skills
                if skill in ("tinycharts", "seecode"):
                    self.assertFalse(res["is_3d"])
                    self.assertIsNone(res["mesh_contract"])
                    self.assertIsNone(res["receipt"]["mesh_watertight"])
                    self.assertIsNone(res["receipt"]["mesh_triangles"])
                else:
                    self.assertTrue(res["is_3d"])
                    mc = res["mesh_contract"]
                    self.assertIsNotNone(mc)
                    self.assertEqual(mc["verdict"], "win")
                    self.assertTrue(mc["stats"]["watertight"])
                    self.assertGreater(mc["stats"]["volume"], 0.0)
                    self.assertGreater(mc["stats"]["triangles"], 0)
                    self.assertGreater(mc["stats"]["vertices"], 0)
                    self.assertEqual(len(mc["stats"]["bbox"]), 3)
                    self.assertTrue(res["receipt"]["mesh_watertight"])
                    self.assertEqual(res["receipt"]["mesh_triangles"], mc["stats"]["triangles"])

                # Receipt verification passes
                ok, errors = verify_scene_receipt(res["receipt"])
                self.assertTrue(ok, f"{skill} receipt verification failed: {errors}")
                self.assertEqual(errors, [])

    def test_hostile_prompt_characters_are_escaped(self) -> None:
        hostile = 'Device <script>alert("xss")</script> & "bezel" \'lens\' <img src=x onerror=1>'
        for skill in ("teardown", "tinycharts", "seecode"):
            with self.subTest(skill=skill):
                res = render_scene(hostile, skill=skill)
                self.assertEqual(res["verdict"], "win")
                # SVG must remain valid XML
                ET.fromstring(res["svg"])
                # Raw injected script/img tags must never appear unescaped
                self.assertNotIn("<script>alert", res["svg"])
                self.assertNotIn("<script>alert", res["html"])
                self.assertNotIn("<img src=x", res["svg"])
                self.assertNotIn("<img src=x", res["html"])
                self.assertIn("&lt;script&gt;", res["svg"])
                self.assertIn("&lt;script&gt;", res["html"])

    def test_skill_specific_adaptations(self) -> None:
        # tinycharts extracts exact numbers & labels
        tc = render_scene("Sales Q1 15, Q2 32, Q3 58, Q4 91", skill="tinycharts")
        self.assertIn("Q1", tc["svg"])
        self.assertIn("91", tc["svg"])

        # tinycharts deterministic fallback when prompt has no numbers
        tc_fb1 = render_scene("Quarterly growth sparkline comparison", skill="tinycharts")
        tc_fb2 = render_scene("Quarterly growth sparkline comparison", skill="tinycharts")
        self.assertEqual(tc_fb1["svg"], tc_fb2["svg"])

        # seecode extracts custom module names
        sc = render_scene("Call graph from parser to planner, executor, verifier, store, audit", skill="seecode")
        for mod in ("parser", "planner", "executor", "verifier"):
            self.assertIn(mod, sc["svg"])

        # anatomy adapts to eye/brain/cell
        eye = render_scene("Anatomical cross-section of a human eye cornea and retina", skill="anatomy")
        self.assertIn("OCULAR CROSS-SECTION", eye["svg"])
        brain = render_scene("Anatomical cross-section of a human brain cortex", skill="anatomy")
        self.assertIn("CEREBRAL CROSS-SECTION", brain["svg"])

        # anima adapts to mitosis and neural spike
        mito = render_scene("Animated cellular mitosis bio-demo", skill="anima")
        self.assertIn("PROPHASE", mito["svg"])
        neur = render_scene("Animated neural action potential spike across synapse", skill="anima")
        self.assertIn("DEPOLARIZE", neur["svg"])

        # machine extracts torque & RPM
        mach = render_scene("Planetary gearbox cutaway rated at 125 Nm and 3600 RPM", skill="machine")
        self.assertIn("125 N·m", mach["svg"])
        self.assertIn("3600 RPM", mach["svg"])

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_scene("   ")
        with self.assertRaises(ValueError):
            render_scene("A camera teardown", skill="nonexistent-skill")

    def test_deterministic_output_and_hashes(self) -> None:
        p = "Exploded 3D teardown of a laptop showing PCB, battery, and display"
        r1 = render_scene(p)
        r2 = render_scene(p)
        self.assertEqual(r1["svg"], r2["svg"])
        self.assertEqual(r1["html"], r2["html"])
        self.assertEqual(r1["receipt"], r2["receipt"])


class TestSceneReceiptsAndExport(unittest.TestCase):
    def test_hmac_signing_and_tamper_detection(self) -> None:
        res = render_scene("Cutaway gearbox with rotating gears", signing_key="factory-secret-key")
        receipt = res["receipt"]

        ok, errs = verify_scene_receipt(receipt, signing_key="factory-secret-key")
        self.assertTrue(ok, errs)

        # Wrong key rejected
        ok_wrong, errs_wrong = verify_scene_receipt(receipt, signing_key="wrong-key")
        self.assertFalse(ok_wrong)
        self.assertTrue(any("signature_hmac_sha256" in e for e in errs_wrong))

        # Tampered field rejected
        tampered = dict(receipt)
        tampered["sentence"] = "Tampered sentence"
        ok_tamp, errs_tamp = verify_scene_receipt(tampered, signing_key="factory-secret-key")
        self.assertFalse(ok_tamp)
        self.assertTrue(any("payload_sha256 mismatch" in e for e in errs_tamp))

        # Missing signature when key expected
        unsigned = {k: v for k, v in receipt.items() if k != "signature_hmac_sha256"}
        ok_nosig, errs_nosig = verify_scene_receipt(unsigned, signing_key="factory-secret-key")
        self.assertFalse(ok_nosig)
        self.assertTrue(any("missing signature_hmac_sha256" in e for e in errs_nosig))

    def test_forged_win_invariant_rejected(self) -> None:
        res = render_scene("Exploded teardown of a drone")
        forged = dict(res["receipt"])
        forged["mesh_watertight"] = False
        payload = {k: v for k, v in forged.items() if k not in {"payload_sha256", "signature_hmac_sha256"}}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        forged["payload_sha256"] = hashlib.sha256(canonical).hexdigest()

        ok, errs = verify_scene_receipt(forged)
        self.assertFalse(ok)
        self.assertTrue(any("mesh_watertight" in e for e in errs))

    def test_file_export_with_out_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "scenes"
            res = render_scene("Exploded teardown of a mirrorless camera", out_dir=out)
            files = res["files"]
            self.assertIsNotNone(files)
            svg_path = Path(files["svg"])
            html_path = Path(files["html"])
            receipt_path = Path(files["receipt"])

            self.assertTrue(svg_path.is_file())
            self.assertTrue(html_path.is_file())
            self.assertTrue(receipt_path.is_file())

            svg_bytes = svg_path.read_bytes()
            html_bytes = html_path.read_bytes()
            loaded_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

            self.assertEqual(hashlib.sha256(svg_bytes).hexdigest(), loaded_receipt["svg_sha256"])
            self.assertEqual(hashlib.sha256(html_bytes).hexdigest(), loaded_receipt["html_sha256"])
            ok, errs = verify_scene_receipt(loaded_receipt)
            self.assertTrue(ok, errs)


class TestSceneScaffoldContractAndDemo(unittest.TestCase):
    def test_contract_and_rattle_source_requirements(self) -> None:
        contract = rattle_scene_contract_text()
        self.assertIn("## Requires", contract)
        self.assertIn("effects: none", contract)
        self.assertIn("## Ensures", contract)
        self.assertIn("default deny", contract)
        self.assertIn("## Failure modes", contract)
        self.assertIn("## Assumptions", contract)
        self.assertIn("@assumed(review-by: 2027-01-20)", contract)

        rt_src = rattle_scene_source_text()
        self.assertIn("#[total]", rt_src)
        self.assertIn("ensures", rt_src)

    def test_scaffold_scene_and_rattle_contract_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            written = scaffold_scene(root)
            self.assertEqual(len(written), 3)
            self.assertTrue((root / "contracts" / "rattle-scene.md").is_file())
            self.assertTrue((root / "rattle-scene" / "src" / "lib.rt").is_file())
            self.assertTrue((root / "rattle-scene" / "README.md").is_file())

            # Idempotent on second call
            self.assertEqual(scaffold_scene(root), [])

            gate = check_rattle_contracts(root)
            self.assertTrue(gate.passed, gate.output_tail)

        # Also verify the real workspace passes check_rattle_contracts
        repo_root = Path(__file__).resolve().parent.parent
        repo_gate = check_rattle_contracts(repo_root)
        self.assertTrue(repo_gate.passed, repo_gate.output_tail)

    def test_demo_scene_renders_all_seven_skills_and_five_watertight_meshes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = demo_scene(out_dir=Path(tmp))
            self.assertEqual(summary["verdict"], "win")
            self.assertEqual(summary["skills_rendered"], 7)
            self.assertEqual(summary["watertight_3d_count"], 5)
            self.assertEqual(len(summary["scenes"]), 7)
            skills_seen = [s["skill"] for s in summary["scenes"]]
            self.assertEqual(tuple(skills_seen), SCENE_SKILLS)
            for scene in summary["scenes"]:
                self.assertEqual(scene["verdict"], "win")
                self.assertTrue(scene["receipt_verified"])
                self.assertTrue(scene["offline_safe"])
                self.assertIsNotNone(scene["files"])
                self.assertTrue(Path(scene["files"]["svg"]).is_file())
                self.assertTrue(Path(scene["files"]["html"]).is_file())
                self.assertTrue(Path(scene["files"]["receipt"]).is_file())

    def test_anatomy_distinct_procedural_geometry_and_cad_instrument_mode(self) -> None:
        prompts = {
            "heart": "Anatomical cross-section of a human heart and aorta",
            "eye": "Anatomical cross-section of a human eye cornea and retina",
            "brain": "Anatomical cross-section of a human brain cortex and thalamus",
            "cell": "Anatomical cross-section of a eukaryotic cell nucleus and mitochondria",
            "cad-instrument": "Anatomical cutaway of a precision optical spectrometer sensor instrument",
        }
        svgs = {}
        for mode, prompt in prompts.items():
            res = render_scene(prompt, skill="anatomy")
            self.assertEqual(res["verdict"], "win")
            self.assertTrue(res["offline_safe"])
            ET.fromstring(res["svg"])
            self.assertIn(f'data-anatomy-mode="{mode}"', res["svg"])
            svgs[mode] = res["svg"]
        # Every mode must produce genuinely distinct SVG geometry
        self.assertEqual(len(set(svgs.values())), 5)
        self.assertIn("TECHNICAL ISOMETRIC CAD INSTRUMENT", svgs["cad-instrument"])

    def test_anima_distinct_geometry_and_peer_reviewed_citations(self) -> None:
        prompts = {
            "dna": "Animated DNA double helix bio-demo",
            "mitosis": "Animated cellular mitosis chromatid separation",
            "neuron": "Animated neural action potential across myelinated axon",
            "dopamine": "Animated dopamine receptor GPCR ligand docking cascade",
        }
        svgs = {}
        for mode, prompt in prompts.items():
            res = render_scene(prompt, skill="anima")
            self.assertEqual(res["verdict"], "win")
            self.assertTrue(res["offline_safe"])
            ok_off, errs_off = check_offline_safe(res["svg"], res["html"])
            self.assertTrue(ok_off, errs_off)
            ET.fromstring(res["svg"])
            self.assertIn(f'data-anima-mode="{mode}"', res["svg"])
            svgs[mode] = res["svg"]

            cites = res["citations"]
            self.assertGreaterEqual(len(cites), 2)
            for c in cites:
                for key in ("authors", "year", "title", "journal", "doi", "pmid"):
                    self.assertIn(key, c)
                    self.assertTrue(str(c[key]).strip())
            # Citations rendered in SVG and HTML without violating offline-safe
            self.assertIn(cites[0]["doi"], res["svg"])
            self.assertIn(cites[0]["pmid"], res["html"])

        self.assertEqual(len(set(svgs.values())), 4)
        self.assertEqual(route_skill("Animated dopamine receptor signaling"), "anima")

    def test_render_seecode_from_source_ast_graph(self) -> None:
        src = (
            "class Planner:\n"
            "    def plan(self):\n"
            "        return build_steps()\n\n"
            "def build_steps():\n"
            "    return validate()\n\n"
            "def validate():\n"
            "    return True\n\n"
            "def main():\n"
            "    p = Planner()\n"
            "    return p.plan()\n"
        )
        res = render_seecode_from_source(src, title="Factory AST Call Graph")
        self.assertEqual(res["skill"], "seecode")
        self.assertEqual(res["verdict"], "win")
        self.assertTrue(res["offline_safe"])
        self.assertTrue(res["animated"])
        ET.fromstring(res["svg"])
        for name in ("Planner", "build_steps", "validate", "main"):
            self.assertIn(name, res["nodes"])
            self.assertIn(name, res["svg"])
        self.assertIn(("build_steps", "validate"), res["edges"])
        self.assertIn(("main", "Planner"), res["edges"])
        ok, errs = verify_scene_receipt(res["receipt"])
        self.assertTrue(ok, errs)

    def test_stl_glb_export_and_viewer_a11y_print_theme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            res3d = render_scene("Exploded teardown of a drone chassis", out_dir=out)
            self.assertIn("stl", res3d["files"])
            self.assertIn("glb", res3d["files"])
            stl_bytes = Path(res3d["files"]["stl"]).read_bytes()
            glb_bytes = Path(res3d["files"]["glb"]).read_bytes()
            self.assertGreater(len(stl_bytes), 84)
            self.assertEqual(glb_bytes[:4], b"glTF")

            # 2D skill does not export stl/glb
            res2d = render_scene("Benchmark Q1 10, Q2 25, Q3 50", skill="tinycharts", out_dir=out)
            self.assertNotIn("stl", res2d["files"])
            self.assertNotIn("glb", res2d["files"])

            # Viewer accessibility, print A4 stylesheet, dark/light theme toggle, zero CDN
            html_doc = res3d["html"]
            self.assertIn("prefers-reduced-motion: reduce", html_doc)
            self.assertIn("@media print", html_doc)
            self.assertIn("size: A4", html_doc)
            self.assertIn('id="toggle-theme"', html_doc)
            ok_off, errs_off = check_offline_safe(res3d["svg"], html_doc)
            self.assertTrue(ok_off, errs_off)


if __name__ == "__main__":
    unittest.main()
