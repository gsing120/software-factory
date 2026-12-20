import json
import math
import struct
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.mesh import (
    MaterialSpec,
    Mesh,
    MeshPart,
    box_mesh,
    capsule_mesh,
    check_mesh_contract,
    compute_vertex_normals,
    cone_mesh,
    count_non_manifold_edges,
    cyl_mesh,
    demo_mesh,
    ellipsoid_mesh,
    elliptical_frustum_mesh,
    eval_pipe,
    export_3mf,
    export_glb,
    export_obj_with_mtl,
    export_stl,
    extrude2d_mesh,
    frustum_mesh,
    hex_to_srgb,
    icosphere_mesh,
    merge_parts,
    mesh_clearance,
    mesh_stats,
    mirror_mesh,
    orient_outward,
    part_mesh_stats,
    pipe_mesh,
    revolve_mesh,
    rotate_mesh,
    scaffold_mesh,
    scale_mesh,
    section_mesh,
    signed_volume,
    sphere_mesh,
    srgb_to_hex,
    torus_mesh,
    translate_mesh,
)
from software_factory.scene import (
    SCENE_SKILLS,
    _REGISTERED_ALIASES,
    _REGISTERED_SKILLS,
    build_signed_receipt,
    canonical_json_bytes,
    check_offline_safe,
    project_mesh_svg,
    register_scene_skill,
    render_scene,
    route_skill,
    sha256_bytes,
    verify_scene_receipt,
    verify_signed_receipt,
)


def _parse_glb(raw: bytes) -> tuple[dict, bytes]:
    magic, version, total_len = struct.unpack("<3I", raw[:12])
    assert magic == 0x46546C67, f"bad GLB magic: {magic:#x}"
    assert version == 2, f"bad GLB version: {version}"
    assert total_len == len(raw), f"length mismatch: {total_len} != {len(raw)}"

    json_len, json_type = struct.unpack("<2I", raw[12:20])
    assert json_type == 0x4E4F534A
    assert json_len % 4 == 0
    json_bytes = raw[20 : 20 + json_len]
    doc = json.loads(json_bytes.decode("utf-8"))

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack("<2I", raw[bin_offset : bin_offset + 8])
    assert bin_type == 0x004E4942
    assert bin_len % 4 == 0
    bin_bytes = raw[bin_offset + 8 : bin_offset + 8 + bin_len]
    assert bin_offset + 8 + bin_len == len(raw)
    return doc, bin_bytes


class MeshTests(unittest.TestCase):
    def test_primitives_and_ops_are_watertight_wins(self):
        for pipe in [
            "box(4, 2, 0.4)",
            "box(4, 2, 0.4) | bevel(0.08)",
            "box(3, 2, 1.5) | shell(0.12)",
            "cyl(0.5, 1)",
            "sphere(1)",
            "cone(1, 2)",
            "ellipsoid(1.2, 0.8, 0.5)",
            "frustum(0.8, 0.4, 1.5)",
            "capsule(0.3, 1.2)",
            "cyl(0.2, 0.5) | pattern_radial(6, 1.5)",
            "box(1, 1, 1) | pattern_linear(3, 1.2, 0, 0)",
            "box(1, 2, 3) | rotate(15, 30, 45) | mirror(x)",
            "sphere(0.5) | scale(-1, 1, 1)",
        ]:
            with self.subTest(pipe=pipe):
                check = check_mesh_contract(eval_pipe(pipe))
                self.assertEqual(check["verdict"], "win", check)
                self.assertTrue(check["stats"]["watertight"])
                self.assertTrue(check["stats"]["outward_oriented"])
                self.assertEqual(check["stats"]["non_manifold_edges"], 0)
                self.assertGreater(check["stats"]["volume"], 0)
                self.assertGreater(check["stats"]["signed_volume"], 0)

    def test_sphere_winding_bug_m1_fixed(self):
        s = sphere_mesh(0.5, segments=24)
        sv = signed_volume(s)
        self.assertGreater(sv, 0.5)
        self.assertAlmostEqual(sv, 0.508819, places=5)
        stats = mesh_stats(s)
        self.assertTrue(stats["watertight"])
        self.assertTrue(stats["outward_oriented"])
        self.assertEqual(stats["non_manifold_edges"], 0)
        self.assertAlmostEqual(stats["signed_volume"], 0.508819, places=5)
        self.assertEqual(check_mesh_contract(s)["verdict"], "win")

    def test_inverted_mesh_rejected_and_orient_outward_recovers(self):
        box = box_mesh(2.0, 2.0, 2.0)
        inverted = Mesh(
            vertices=list(box.vertices),
            triangles=[(a, c, b) for a, b, c in box.triangles],
            kind="box-inverted",
        )
        self.assertLess(signed_volume(inverted), 0.0)
        chk = check_mesh_contract(inverted)
        self.assertEqual(chk["verdict"], "rejected")
        self.assertFalse(chk["stats"]["outward_oriented"])
        self.assertTrue(any("inverted" in r for r in chk["reasons"]))

        fixed = orient_outward(inverted)
        self.assertGreater(signed_volume(fixed), 0.0)
        self.assertEqual(check_mesh_contract(fixed)["verdict"], "win")

    def test_tiny_watertight_mesh_exact_signed_volume(self):
        # Millimeter-scale sphere (~4.2e-9 m3) rounds volume to 0.0 at 6 decimals
        tiny = sphere_mesh(0.001, segments=12)
        raw_sv = signed_volume(tiny)
        self.assertGreater(raw_sv, 0.0)
        chk = check_mesh_contract(tiny)
        self.assertEqual(chk["verdict"], "win", chk)
        self.assertTrue(chk["stats"]["outward_oriented"])
        self.assertGreater(chk["stats"]["signed_volume"], 0.0)

    def test_new_primitives_watertight_and_outward(self):
        primitives = [
            ellipsoid_mesh(1.0, 0.6, 0.4, segments=20),
            frustum_mesh(0.8, 0.3, 1.5, segments=20),
            elliptical_frustum_mesh(0.9, 0.5, 0.4, 0.25, 1.2, segments=20),
            capsule_mesh(0.35, 1.0, segments=20, rings=8),
            capsule_mesh(0.35, 0.0, segments=20, rings=8),
        ]
        for m in primitives:
            with self.subTest(kind=m.kind):
                self.assertEqual(count_non_manifold_edges(m), 0)
                self.assertGreater(signed_volume(m), 0.0)
                chk = check_mesh_contract(m)
                self.assertEqual(chk["verdict"], "win", chk)

    def test_transforms_preserve_winding_and_volume(self):
        base = frustum_mesh(0.6, 0.3, 1.2, segments=16)
        base_vol = signed_volume(base)

        moved = translate_mesh(base, 3.0, -2.0, 1.5)
        self.assertAlmostEqual(signed_volume(moved), base_vol, places=6)

        rotated = rotate_mesh(base, 25.0, 40.0, 60.0)
        self.assertAlmostEqual(signed_volume(rotated), base_vol, places=6)

        neg_scaled = scale_mesh(base, -1.0, 2.0, 1.0)
        self.assertAlmostEqual(signed_volume(neg_scaled), base_vol * 2.0, places=6)
        self.assertEqual(check_mesh_contract(neg_scaled)["verdict"], "win")

        for axis in ("x", "y", "z"):
            mirrored = mirror_mesh(base, axis=axis)
            self.assertAlmostEqual(signed_volume(mirrored), base_vol, places=6)
            self.assertEqual(check_mesh_contract(mirrored)["verdict"], "win")

    def test_bevel_keeps_bbox_and_volume_close(self):
        plain = check_mesh_contract(eval_pipe("box(4, 2, 0.4)"))["stats"]
        beveled = check_mesh_contract(eval_pipe("box(4, 2, 0.4) | bevel(0.08)"))["stats"]
        self.assertEqual(beveled["bbox"], plain["bbox"])
        self.assertLess(beveled["volume"], plain["volume"])
        self.assertGreater(beveled["volume"], plain["volume"] * 0.95)

    def test_csg_routes_to_external_engine(self):
        with self.assertRaisesRegex(ValueError, "Sculta"):
            eval_pipe("box(4, 2, 0.4) | cut(cyl(0.5, 1))")

    def test_unknown_and_nonprimitive_start_rejected(self):
        with self.assertRaises(ValueError):
            eval_pipe("bevel(0.1)")
        with self.assertRaises(ValueError):
            eval_pipe("box(1, 1, 1) | frobnicate(2)")

    def test_stl_export_is_deterministic(self):
        mesh = eval_pipe("box(4, 2, 0.4) | bevel(0.08)")
        with tempfile.TemporaryDirectory() as tmp:
            a = export_stl(mesh, Path(tmp) / "a.stl").read_bytes()
            b = export_stl(mesh, Path(tmp) / "b.stl").read_bytes()
            self.assertEqual(a, b)
            self.assertEqual(len(a), 84 + 50 * len(mesh.triangles))

    def test_materials_parts_normals_and_obj_mtl_export(self):
        self.assertEqual(srgb_to_hex(*hex_to_srgb("#3366CC")), "#3366CC")
        mat_a = MaterialSpec(name="ceramic", color_hex="#E6E1D6", roughness=0.35, clearcoat=0.4)
        mat_b = MaterialSpec(name="copper", color_hex="#B87333", roughness=0.25, metallic=0.9)
        self.assertEqual(len(mat_a.linear_rgba()), 4)
        self.assertEqual(mat_a.to_shader_dict()["clearcoat"], 0.4)

        s = sphere_mesh(0.4, segments=12)
        uvs = [(0.5, 0.5) for _ in s.vertices]
        norms = compute_vertex_normals(s)
        self.assertEqual(len(norms), len(s.vertices))
        for nx, ny, nz in norms:
            self.assertAlmostEqual(nx * nx + ny * ny + nz * nz, 1.0, places=5)

        p1 = MeshPart(name="orb", category="head", material="ceramic", mesh=s, uvs=uvs)
        p2 = MeshPart(name="base", category="stand", material="copper", mesh=translate_mesh(box_mesh(0.6, 0.6, 0.2), 0.0, 0.0, -0.5))

        st1 = part_mesh_stats(p1)
        self.assertEqual(st1["verdict"], "win")
        self.assertTrue(st1["outward_oriented"])
        merged = merge_parts([p1, p2], kind="trophy")
        self.assertEqual(check_mesh_contract(merged)["verdict"], "win")

        with tempfile.TemporaryDirectory() as tmp:
            obj_p, mtl_p = export_obj_with_mtl([p1, p2], {"ceramic": mat_a, "copper": mat_b}, Path(tmp) / "model.obj")
            self.assertTrue(obj_p.is_file())
            self.assertTrue(mtl_p.is_file())
            obj_txt = obj_p.read_text(encoding="utf-8")
            mtl_txt = mtl_p.read_text(encoding="utf-8")
            self.assertIn("mtllib model.mtl", obj_txt)
            self.assertIn("o orb", obj_txt)
            self.assertIn("g head", obj_txt)
            self.assertIn("usemtl ceramic", obj_txt)
            self.assertIn("vt 0.500000 0.500000", obj_txt)
            self.assertIn("vn ", obj_txt)
            self.assertIn("f 1/1/1", obj_txt)
            self.assertIn("newmtl ceramic", mtl_txt)
            self.assertIn("newmtl copper", mtl_txt)

    def test_glb_export_full_features(self):
        m = sphere_mesh(0.5, segments=12)
        nv = len(m.vertices)
        uvs = [(i / max(1, nv - 1), 0.5) for i in range(nv)]
        tangents = [(1.0, 0.0, 0.0, 1.0) for _ in range(nv)]
        joints = [(0, 1, 0, 0) for _ in range(nv)]
        weights = [(0.75, 0.25, 0.0, 0.0) for _ in range(nv)]
        morph_targets = {
            "inflate": [(0.05 * x, 0.05 * y, 0.05 * z) for x, y, z in m.vertices],
            "lift": [(0.0, 0.0, 0.1) for _ in m.vertices],
        }

        part = MeshPart(
            name="hero_head",
            category="head",
            material="hero_skin",
            mesh=m,
            uvs=uvs,
            tangents=tangents,
            joints=joints,
            weights=weights,
            morph_targets=morph_targets,
        )

        # Material exercising all KHR extensions + embedded textures
        hero_mat = MaterialSpec(
            name="hero_skin",
            color_hex="#D9A88F",
            roughness=0.45,
            metallic=0.0,
            specular=0.55,
            anisotropy=0.3,
            ior=1.42,
            clearcoat=0.25,
            clearcoat_roughness=0.08,
            sheen_color=(0.2, 0.15, 0.12),
            sheen_roughness=0.4,
            transmission=0.1,
            alpha_mode="MASK",
            alpha_cutoff=0.4,
            textures={"albedo": "skin_albedo", "normal": "skin_normal", "orm": "skin_orm"},
        )

        class DuckPBRMaterial:
            name = "duck_glass"
            textures: dict[str, str] = {}

            def to_gltf_dict(self):
                return {
                    "name": "duck_glass",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.9, 0.95, 1.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.05,
                    },
                    "extensions": {
                        "KHR_materials_transmission": {"transmissionFactor": 0.9},
                    },
                }

        skeleton = {
            "bones": [
                {"name": "root", "parent": None, "head": (0.0, 0.0, 0.0)},
                {"name": "neck", "parent": "root", "head": (0.0, 0.0, 0.5)},
            ]
        }
        fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00"
        textures = {
            "skin_albedo": fake_png,
            "skin_normal": fake_png + b"\x01",
            "skin_orm": fake_png + b"\x02",
        }

        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "hero.glb"
            export_glb(
                [part],
                {"hero_skin": hero_mat, "duck_glass": DuckPBRMaterial()},
                glb_path,
                skeleton=skeleton,
                textures=textures,
                extras={"source": "unit-test"},
            )
            raw = glb_path.read_bytes()
            doc, bin_bytes = _parse_glb(raw)

            self.assertEqual(doc["asset"]["version"], "2.0")
            self.assertEqual(doc["buffers"][0]["byteLength"], len(bin_bytes))
            self.assertEqual(doc["nodes"][0]["extras"], {"source": "unit-test"})

            # Attributes & morph targets
            mesh_doc = doc["meshes"][0]
            prim = mesh_doc["primitives"][0]
            attrs = prim["attributes"]
            for req in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT", "JOINTS_0", "WEIGHTS_0"):
                self.assertIn(req, attrs)
            self.assertEqual(doc["accessors"][attrs["JOINTS_0"]]["componentType"], 5123)
            self.assertEqual(doc["accessors"][attrs["WEIGHTS_0"]]["componentType"], 5126)
            self.assertEqual(len(prim["targets"]), 2)
            self.assertEqual(mesh_doc["extras"]["targetNames"], ["inflate", "lift"])
            for tgt in prim["targets"]:
                acc = doc["accessors"][tgt["POSITION"]]
                self.assertIn("min", acc)
                self.assertIn("max", acc)

            # Skin & skeleton nodes
            self.assertEqual(len(doc["skins"]), 1)
            skin = doc["skins"][0]
            self.assertEqual(len(skin["joints"]), 2)
            self.assertEqual(doc["accessors"][skin["inverseBindMatrices"]]["type"], "MAT4")
            self.assertEqual(doc["nodes"][1]["skin"], 0)

            # Embedded PNG textures
            self.assertEqual(len(doc["images"]), 3)
            self.assertEqual(len(doc["textures"]), 3)
            self.assertEqual(len(doc["samplers"]), 1)
            mat_by_name = {m_doc["name"]: m_doc for m_doc in doc["materials"]}
            skin_mat_doc = mat_by_name["hero_skin"]
            self.assertIn("baseColorTexture", skin_mat_doc["pbrMetallicRoughness"])
            self.assertIn("metallicRoughnessTexture", skin_mat_doc["pbrMetallicRoughness"])
            self.assertIn("normalTexture", skin_mat_doc)
            self.assertIn("occlusionTexture", skin_mat_doc)
            self.assertEqual(skin_mat_doc["alphaMode"], "MASK")

            # KHR extensions
            exts_used = set(doc["extensionsUsed"])
            for ext in (
                "KHR_materials_clearcoat",
                "KHR_materials_sheen",
                "KHR_materials_ior",
                "KHR_materials_transmission",
                "KHR_materials_anisotropy",
                "KHR_materials_specular",
            ):
                self.assertIn(ext, exts_used)

    def test_scene_public_helpers_registry_and_projection(self):
        # check_offline_safe
        ok, errs = check_offline_safe('<svg xmlns="http://www.w3.org/2000/svg"></svg>', "<html></html>")
        self.assertTrue(ok, errs)
        bad_ok, bad_errs = check_offline_safe('<script src="https://cdn.example.com/x.js"></script>')
        self.assertFalse(bad_ok)
        self.assertTrue(any("cdn.example.com" in e for e in bad_errs))

        # canonical_json_bytes & sha256_bytes + build_signed_receipt / verify_signed_receipt
        c1 = canonical_json_bytes({"b": 2, "a": 1})
        c2 = canonical_json_bytes({"a": 1, "b": 2})
        self.assertEqual(c1, c2)
        self.assertEqual(len(sha256_bytes(c1)), 64)

        rcpt = build_signed_receipt("rattle-custom", {"score": 100}, signing_key="secret-k", schema_version="2.0")
        v_ok, v_errs = verify_signed_receipt(rcpt, expected_tool="rattle-custom", signing_key="secret-k")
        self.assertTrue(v_ok, v_errs)
        bad_tool, _ = verify_signed_receipt(rcpt, expected_tool="other-tool", signing_key="secret-k")
        self.assertFalse(bad_tool)
        bad_key, _ = verify_signed_receipt(rcpt, expected_tool="rattle-custom", signing_key="wrong")
        self.assertFalse(bad_key)

        # register_scene_skill (preserves SCENE_SKILLS tuple)
        orig_skills = tuple(SCENE_SKILLS)

        def _cleanup_reg():
            _REGISTERED_SKILLS.pop("custom-rocket", None)
            for k in list(_REGISTERED_ALIASES.keys()):
                if _REGISTERED_ALIASES[k] == "custom-rocket":
                    _REGISTERED_ALIASES.pop(k, None)

        self.addCleanup(_cleanup_reg)

        def _rocket_svg(sentence: str) -> str:
            return (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 480" width="800" height="480">'
                "<style>@keyframes pulse { from { opacity: 0.5; } to { opacity: 1; } }</style>"
                '<circle cx="400" cy="240" r="40" fill="#0284C7">'
                '<animate attributeName="r" values="35;45;35" dur="2s" repeatCount="indefinite"/>'
                "</circle></svg>"
            )

        register_scene_skill(
            "custom-rocket",
            renderer=_rocket_svg,
            mesh_builder=lambda: capsule_mesh(0.4, 1.5, segments=16, rings=6),
            is_3d=True,
            keywords=("rocketship", "booster"),
            aliases=("rocket-demo",),
        )
        self.assertEqual(SCENE_SKILLS, orig_skills)
        self.assertEqual(route_skill("rocket-demo"), "custom-rocket")
        self.assertEqual(route_skill("Launch a custom rocketship booster stage"), "custom-rocket")

        res = render_scene("Launch a custom rocketship booster stage")
        self.assertEqual(res["skill"], "custom-rocket")
        self.assertEqual(res["verdict"], "win")
        self.assertTrue(res["mesh_contract"]["stats"]["watertight"])
        r_ok, r_errs = verify_scene_receipt(res["receipt"])
        self.assertTrue(r_ok, r_errs)

        # project_mesh_svg
        parts = [
            MeshPart(name="body", category="core", material="blue", mesh=capsule_mesh(0.3, 0.8, segments=12, rings=6)),
            MeshPart(name="cap", category="top", material="gold", mesh=translate_mesh(sphere_mesh(0.25, 12), 0.0, 0.0, 0.7)),
        ]
        mats = {
            "blue": MaterialSpec(name="blue", color_hex="#2563EB"),
            "gold": MaterialSpec(name="gold", color_hex="#F59E0B"),
        }
        svg = project_mesh_svg(parts, mats, yaw_deg=35.0, pitch_deg=15.0, width=320, height=480, bg_hex="#F8FAFC")
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertEqual(root.attrib.get("viewBox"), "0 0 320 480")
        self.assertIn('fill="#F8FAFC"', svg)
        self.assertIn("<polygon ", svg)
        safe_svg, _ = check_offline_safe(svg)
        self.assertTrue(safe_svg)

    def test_demo_and_scaffold(self):
        result = demo_mesh()
        self.assertEqual(result["flange"]["verdict"], "win")
        self.assertEqual(result["container"]["verdict"], "win")
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_mesh(Path(tmp))
            self.assertTrue(written)
            contract = (Path(tmp) / "contracts" / "rattle-mesh.md").read_text()
            self.assertIn("watertight", contract)
            self.assertIn("outward-oriented", contract)
            source = (Path(tmp) / "rattle-mesh" / "src" / "lib.rt").read_text()
            self.assertIn("ensures", source)
            self.assertIn("outward_oriented", source)
            self.assertNotIn("unproved", source)
            self.assertNotIn("axioms", source)
            gate = check_rattle_contracts(Path(tmp))
            self.assertTrue(gate.passed, gate.output_tail)

        repo_root = Path(__file__).resolve().parent.parent
        repo_gate = check_rattle_contracts(repo_root)
        self.assertTrue(repo_gate.passed, repo_gate.output_tail)

    def test_positive_finite_dimension_validation(self):
        bad_vals = (0.0, -1.0, float("nan"), float("inf"), float("-inf"))
        for bad in bad_vals:
            with self.assertRaises(ValueError):
                box_mesh(bad, 1.0, 1.0)
            with self.assertRaises(ValueError):
                cyl_mesh(bad, 1.0)
            with self.assertRaises(ValueError):
                cyl_mesh(1.0, bad)
            with self.assertRaises(ValueError):
                sphere_mesh(bad)
            with self.assertRaises(ValueError):
                cone_mesh(bad, 1.0)
            with self.assertRaises(ValueError):
                cone_mesh(1.0, bad)

    def test_mesh_stats_genus_and_bounds(self):
        b = box_mesh(2.0, 4.0, 6.0)
        st = mesh_stats(b)
        self.assertEqual(st["genus"], 0)
        self.assertEqual(st["bounds_min"], [-1.0, -2.0, -3.0])
        self.assertEqual(st["bounds_max"], [1.0, 2.0, 3.0])

        t = torus_mesh(2.0, 0.5, major_segs=20, minor_segs=10)
        st_t = mesh_stats(t)
        self.assertEqual(st_t["genus"], 1)
        self.assertTrue(st_t["watertight"])
        self.assertTrue(st_t["outward_oriented"])

        p = pipe_mesh(1.0, 0.6, 2.0, segments=20)
        st_p = mesh_stats(p)
        self.assertEqual(st_p["genus"], 1)
        self.assertTrue(st_p["watertight"])

    def test_torus_icosphere_pipe_revolve_extrude2d_primitives(self):
        # Torus
        t = torus_mesh(2.0, 0.4, major_segs=24, minor_segs=12)
        self.assertEqual(check_mesh_contract(t)["verdict"], "win")
        expected_torus_vol = 2.0 * (math.pi ** 2) * 2.0 * (0.4 ** 2)
        self.assertAlmostEqual(signed_volume(t), expected_torus_vol, delta=expected_torus_vol * 0.08)

        # Icosphere
        ico = icosphere_mesh(1.2, subdivisions=2)
        self.assertEqual(check_mesh_contract(ico)["verdict"], "win")
        self.assertEqual(len(ico.triangles), 20 * (4 ** 2))
        self.assertEqual(mesh_stats(ico)["genus"], 0)

        # Pipe
        p = pipe_mesh(1.0, 0.5, 3.0, segments=32)
        self.assertEqual(check_mesh_contract(p)["verdict"], "win")
        expected_pipe_vol = math.pi * (1.0 ** 2 - 0.5 ** 2) * 3.0
        self.assertAlmostEqual(signed_volume(p), expected_pipe_vol, delta=expected_pipe_vol * 0.03)

        # Revolve: open vase profile + closed square torus profile
        vase = revolve_mesh([(0.5, 0.0), (1.0, 1.0), (0.6, 2.0)], segments=20)
        self.assertEqual(check_mesh_contract(vase)["verdict"], "win")
        ring = revolve_mesh([(1.0, -0.2), (1.5, -0.2), (1.5, 0.2), (1.0, 0.2), (1.0, -0.2)], segments=20)
        self.assertEqual(check_mesh_contract(ring)["verdict"], "win")
        self.assertEqual(mesh_stats(ring)["genus"], 1)

        # Extrude2D: concave L-shaped polygon (area = 4*4 - 2*2 = 12)
        l_poly = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
        ext = extrude2d_mesh(l_poly, height=2.5)
        self.assertEqual(check_mesh_contract(ext)["verdict"], "win")
        self.assertAlmostEqual(signed_volume(ext), 12.0 * 2.5, places=5)

    def test_export_3mf_valid_and_deterministic(self):
        mesh = torus_mesh(1.5, 0.4, major_segs=16, minor_segs=10)
        with tempfile.TemporaryDirectory() as tmp:
            p1 = export_3mf(mesh, Path(tmp) / "a.3mf")
            p2 = export_3mf(mesh, Path(tmp) / "b.3mf")
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            with zipfile.ZipFile(p1, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"})
                for name in names:
                    ET.fromstring(zf.read(name))
                model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
                self.assertIn("<vertices>", model_xml)
                self.assertIn("<triangles>", model_xml)

    def test_section_mesh_and_mesh_clearance(self):
        b = box_mesh(2.0, 2.0, 2.0)
        segs_mid = section_mesh(b, 0.0)
        self.assertEqual(len(segs_mid), 8)
        perim = sum(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) for p0, p1 in segs_mid)
        self.assertAlmostEqual(perim, 8.0, places=5)
        self.assertEqual(section_mesh(b, 5.0), [])

        b_far = translate_mesh(box_mesh(2.0, 2.0, 2.0), 5.0, 0.0, 0.0)
        clr_far = mesh_clearance(b, b_far)
        self.assertFalse(clr_far["overlap"])
        self.assertFalse(clr_far["bbox_overlap"])
        self.assertAlmostEqual(clr_far["bbox_distance"], 3.0, places=5)
        self.assertAlmostEqual(clr_far["min_vertex_distance"], 3.0, places=5)

        b_near = translate_mesh(box_mesh(2.0, 2.0, 2.0), 1.0, 0.0, 0.0)
        clr_near = mesh_clearance(b, b_near)
        self.assertTrue(clr_near["overlap"])
        self.assertTrue(clr_near["bbox_overlap"])
        self.assertEqual(clr_near["bbox_distance"], 0.0)

    def test_eval_pipe_extended_primitives_aliases_and_subsurf(self):
        for pipe in (
            "torus(2.0, 0.5, 20, 10)",
            "icosphere(1.0, 2)",
            "pipe(1.0, 0.6, 2.0, 20)",
            "box(1, 2, 3) | move(1, 2, 3) | rot(0, 45, 90)",
            "box(2, 2, 2) | subsurf(levels=1)",
            "icosphere(1.0, 1) | subsurf(1)",
        ):
            with self.subTest(pipe=pipe):
                m = eval_pipe(pipe)
                chk = check_mesh_contract(m)
                self.assertEqual(chk["verdict"], "win", chk)
        sub_box = eval_pipe("box(2, 2, 2) | subsurf(levels=1)")
        self.assertEqual(len(sub_box.triangles), 12 * 4)


if __name__ == "__main__":
    unittest.main()
