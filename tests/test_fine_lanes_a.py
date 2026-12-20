"""Fine-lanes A: features added after the fine-features gap audit.

Covers only genuinely-missing items (post-audit builds already had
fastlane profile/inspect, mesh torus/section/3MF, recall BM25/upsert,
browse selector/session, shield SARIF/diff, scene citations/theme/export).
Pure stdlib; HTTP test binds loopback on an ephemeral port only.
"""
import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from software_factory.browse import (
    extract_images, extract_structured_data, fetch_batch,
    parse_robots_txt, robots_allows,
)
from software_factory.fastlane import check_diff_scope, fast_doctor, parse_diff_changed_files
from software_factory.mesh import (
    Mesh, MeshScene, eval_pipe, eval_pipe_with_material, export_svg_blueprint,
    gear_mesh, loft_mesh, mesh_stats, parse_material_dsl,
)
from software_factory.recall import RecallIndex, RecallNamespaces, make_recall_http_server
from software_factory.scene import (
    export_scene_citations, format_scene_citations, scene_citations_for,
    validate_citations,
)
from software_factory.shield import (
    apply_shield_baseline, build_shield_baseline,
    format_shield_github_annotations, scan_text, shield_finding_fingerprint,
)

DIFF = """diff --git a/src/hot.py b/src/hot.py
--- a/src/hot.py
+++ b/src/hot.py
@@ -1 +1 @@
-x
+y
diff --git a/docs/readme.md b/docs/readme.md
--- a/docs/readme.md
+++ b/docs/readme.md
@@ -1 +1 @@
-a
+b
"""


class FastlaneFineTest(unittest.TestCase):
    def test_doctor(self):
        report = fast_doctor()
        self.assertTrue(report["profilers"]["cProfile"])
        self.assertTrue(report["profilers"]["tracemalloc"])
        self.assertIn(report["verdict"], ("win", "inconclusive"))
        self.assertIn("python3", report["runtimes"])

    def test_diff_scope(self):
        self.assertEqual(parse_diff_changed_files(DIFF), ["src/hot.py", "docs/readme.md"])
        self.assertEqual(check_diff_scope(["src/"], diff_text=DIFF)["verdict"], "rejected")
        ok = check_diff_scope(["src/hot.py", "docs/*.md"], diff_text=DIFF)
        self.assertEqual(ok["verdict"], "win")
        self.assertEqual(check_diff_scope(["src/"], diff_text="")["verdict"], "inconclusive")
        renamed = "rename from old.py\nrename to src/new.py\n"
        self.assertEqual(parse_diff_changed_files(renamed), ["src/new.py"])


class MeshFineTest(unittest.TestCase):
    def test_gear_and_loft_watertight(self):
        for mesh in (gear_mesh(0.5, 12, 0.4), loft_mesh([(0, 1), (1, 0.5), (2, 0.8)]),
                     eval_pipe("gear(0.5, 16, 0.3) | rotate(0, 0, 15)")):
            stats = mesh_stats(mesh)
            self.assertTrue(stats["watertight"], stats)
            self.assertGreater(stats["volume"], 0)
        with self.assertRaises(ValueError):
            gear_mesh(0.5, 3, 0.4)
        with self.assertRaises(ValueError):
            loft_mesh([(1, 1), (0, 1)])

    def test_material_dsl_and_scene_transactions(self):
        mat = parse_material_dsl("mat(name='steel', color='#8a94a6', metallic=0.9, roughness=0.35)")
        self.assertEqual((mat.name, mat.color_hex, mat.metallic), ("steel", "#8A94A6", 0.9))
        part, material = eval_pipe_with_material("box(1,1,1) | mat(name='oak', color='#B08968')")
        self.assertEqual(part.material, material.name)

        scene = MeshScene(strict=True)
        scene.add_pipe("base", "box(2,2,0.4) | mat(name='steel', metallic=0.9)")
        scene.checkpoint("v1")
        scene.add_pipe("gear", "gear(0.5, 12, 0.4) | translate(0, 0, 1)")
        self.assertEqual(scene.stats()["parts"], ["base", "gear"])
        self.assertTrue(scene.rollback("v1"))
        self.assertEqual(scene.stats()["parts"], ["base"])
        self.assertTrue(scene.undo())  # undo the rollback
        self.assertEqual(scene.stats()["parts"], ["base", "gear"])
        self.assertTrue(mesh_stats(scene.merged())["watertight"])
        with self.assertRaises(ValueError):  # strict refuses open mesh, no mutation
            scene.add_part(type(part)(name="open", category="x", material="m",
                                      mesh=Mesh(vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                                                triangles=[(0, 1, 2)])))
        self.assertNotIn("open", scene.parts)

    def test_blueprint_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bp.svg"
            svg = export_svg_blueprint(gear_mesh(), out, title="gear")
            self.assertIn("XY (front)", svg)
            self.assertEqual(out.read_text(encoding="utf-8").strip(), svg)


class RecallFineTest(unittest.TestCase):
    def _manager(self):
        mgr = RecallNamespaces()
        mgr.upsert("docs", "d1", "docs/a.md", "watertight mesh contract manifold edges volume")
        mgr.upsert("code", "c1", "src/b.py", "benchmark speedup latency noise floor median")
        return mgr

    def test_namespaces_isolated_and_merged(self):
        mgr = self._manager()
        self.assertEqual(mgr.names(), ["code", "docs"])
        self.assertTrue(mgr.query("docs", "watertight mesh")["hits"])
        merged = mgr.query_all("mesh benchmark")
        self.assertEqual({h["namespace"] for h in merged["hits"]}, {"code", "docs"})
        with self.assertRaises(KeyError):
            mgr.query("nope", "mesh")
        with tempfile.TemporaryDirectory() as tmp:
            path = mgr.save_all(Path(tmp) / "ns.json")
            loaded = RecallNamespaces.load_all(path)
            self.assertEqual(loaded.names(), ["code", "docs"])
            self.assertTrue(loaded.query("code", "speedup latency")["hits"])

    def test_loopback_http(self):
        with self.assertRaises(ValueError):
            make_recall_http_server(RecallIndex(), host="0.0.0.0")
        server = make_recall_http_server(self._manager(), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as resp:
                self.assertTrue(json.load(resp)["ok"])
            req = urllib.request.Request(
                base + "/v1/search",
                data=json.dumps({"query": "watertight mesh", "namespace": "docs"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertTrue(json.load(resp)["hits"])
            req = urllib.request.Request(
                base + "/upsert",
                data=json.dumps({"namespace": "docs", "doc_id": "d2", "source": "docs/c.md",
                                 "text": "capsule primitive rounded cylinder ends"}).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertGreaterEqual(json.load(resp)["chunks_added"], 1)
        finally:
            server.shutdown()
            server.server_close()


HTML = """<html><head><title>T</title>
<meta property="og:title" content="OG Title"><meta name="twitter:card" content="summary">
<link rel="canonical" href="/canonical">
<script type="application/ld+json">{"@type": "Article", "headline": "Hi"}</script>
</head><body><img src="/a.png" alt="A" width="10"><img data-src="b.jpg" alt="B"></body></html>"""

ROBOTS = """User-agent: *
Disallow: /private/
Allow: /private/public.html
Crawl-delay: 2
Sitemap: https://example.com/sitemap.xml

User-agent: rattlebot
Disallow: /
"""


class BrowseFineTest(unittest.TestCase):
    def test_batch_order_and_isolation(self):
        pages = ["<html><head><title>One</title></head><body>alpha</body></html>",
                 "javascript:alert(1)",
                 "<html><head><title>Two</title></head><body>beta</body></html>"]
        results = fetch_batch(pages, max_workers=3, allow_network=False)
        self.assertEqual([r["verdict"] for r in results], ["win", "rejected", "win"])
        self.assertEqual(results[0]["title"], "One")
        self.assertEqual(fetch_batch([]), [])

    def test_robots(self):
        rules = parse_robots_txt(ROBOTS)
        self.assertEqual(rules["sitemaps"], ["https://example.com/sitemap.xml"])
        self.assertFalse(robots_allows(rules, "https://example.com/private/x")["allowed"])
        self.assertTrue(robots_allows(rules, "/private/public.html")["allowed"])  # longest match
        self.assertTrue(robots_allows(ROBOTS, "/index.html")["allowed"])
        self.assertFalse(robots_allows(ROBOTS, "/index.html", user_agent="rattlebot")["allowed"])
        self.assertEqual(robots_allows(ROBOTS, "/")["crawl_delay"], 2.0)

    def test_structured_data_and_images(self):
        data = extract_structured_data(HTML, base_url="https://example.com/page")
        self.assertEqual(data["open_graph"]["title"], "OG Title")
        self.assertEqual(data["twitter"]["card"], "summary")
        self.assertEqual(data["canonical"], "https://example.com/canonical")
        self.assertEqual(data["json_ld"][0]["@type"], "Article")
        images = extract_images(HTML, base_url="https://example.com/dir/")
        self.assertEqual(images[0]["src"], "https://example.com/a.png")
        self.assertEqual(images[1]["src"], "https://example.com/dir/b.jpg")


class ShieldFineTest(unittest.TestCase):
    def test_baseline_new_only_and_annotations(self):
        code_v1 = "import pickle\ndef f(blob):\n    return pickle.loads(blob)\n"
        findings = scan_text(code_v1, filename="app.py")
        self.assertTrue(findings)
        baseline = build_shield_baseline({"findings": findings})
        same = apply_shield_baseline({"findings": findings, "files_scanned": 1}, baseline)
        self.assertEqual(same["new_count"], 0)
        self.assertEqual(same["verdict"], "pass")
        # Line shift does not resurrect a baselined finding.
        shifted = scan_text("\n\n\n" + code_v1, filename="app.py")
        self.assertEqual(apply_shield_baseline(
            {"findings": shifted, "files_scanned": 1}, baseline)["new_count"], 0)
        fixed = apply_shield_baseline({"findings": [], "files_scanned": 1}, baseline)
        self.assertEqual(len(fixed["fixed_fingerprints"]), baseline["count"])
        annotations = format_shield_github_annotations({"findings": findings})
        self.assertTrue(annotations[0].startswith("::"))
        self.assertIn("file=app.py", annotations[0])
        self.assertEqual(len(shield_finding_fingerprint(findings[0])), 16)


class SceneFineTest(unittest.TestCase):
    def test_citation_validation_and_export(self):
        citations = scene_citations_for("how DNA replication works")
        self.assertTrue(validate_citations(citations)["ok"])
        md = format_scene_citations(citations, fmt="markdown")
        self.assertIn("DOI:", md)
        bib = format_scene_citations("dna double helix", fmt="bibtex")
        self.assertIn("@article{", bib)
        self.assertIn("doi = {", bib)
        self.assertEqual(json.loads(format_scene_citations(citations, fmt="json")), citations)
        with self.assertRaises(ValueError):
            format_scene_citations([{"authors": "X", "year": 2020, "journal": "J",
                                     "doi": "not-a-doi", "pmid": "abc"}])
        with tempfile.TemporaryDirectory() as tmp:
            out = export_scene_citations(citations, Path(tmp) / "refs.bib")
            self.assertIn("@article{", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
