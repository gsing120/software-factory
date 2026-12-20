"""Tests for the Rattle Rune-UI headless declarative UI lane."""

from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from software_factory.gates import check_rattle_contracts
from software_factory.rune_ui import (
    Event, Framebuffer, HeadlessApp, Spring, Style, Tween, bench_rune_ui,
    box, button, checkbox, col, completeness_inventory, contrast_ratio,
    decode_png, demo_app, demo_rune_ui, diff_framebuffers, diff_pngs,
    grid, image, input_field, inspect_text, inspect_tree, layout,
    material_style, parse_color, progress, render_png, render_svg, row,
    rune_ui_is_win, scaffold_rune_ui, scroll, slider, spacer, switch,
    text, visual_gate,
)

ROOT = Path(__file__).resolve().parent.parent


class TestColourAndStyle(unittest.TestCase):
    def test_parse_color_forms(self) -> None:
        self.assertEqual(parse_color("#f00"), (255, 0, 0, 255))
        self.assertEqual(parse_color("#2563eb"), (37, 99, 235, 255))
        self.assertEqual(parse_color("#2563eb80"), (37, 99, 235, 128))
        self.assertEqual(parse_color("rgb(1,2,3)"), (1, 2, 3, 255))
        with self.assertRaises(ValueError):
            parse_color("#12")
        with self.assertRaises(ValueError):
            parse_color("chartreuse-ish")

    def test_contrast(self) -> None:
        self.assertAlmostEqual(contrast_ratio("#000000", "#ffffff"), 21.0, places=1)
        self.assertAlmostEqual(contrast_ratio("#777777", "#777777"), 1.0, places=6)

    def test_materials(self) -> None:
        for name in ("flat", "glass", "metal", "neon", "paper", "matte"):
            self.assertIsNotNone(material_style(name).bg)
        with self.assertRaises(ValueError):
            material_style("chrome-9000")


class TestLayout(unittest.TestCase):
    def test_flex_grow_and_gap(self) -> None:
        tree = row(box(key="a", width=100, height=50),
                   box(key="b", height=50, flex_grow=1),
                   box(key="c", width=100, height=50), key="root", gap=10)
        node = layout(tree, 420, 100)
        self.assertEqual(node.find("a").bounds.x, 0)
        self.assertEqual(node.find("b").bounds.w, 200)  # 420-200-20 gap
        self.assertEqual(node.find("c").bounds.right, 420)

    def test_justify_and_align_center(self) -> None:
        tree = row(box(key="a", width=50, height=20), key="root",
                   style=Style(justify="center", align="center"))
        b = layout(tree, 200, 100).find("a").bounds
        self.assertEqual((b.x, b.y), (75, 40))

    def test_space_between(self) -> None:
        tree = row(box(key="a", width=50, height=10), box(key="b", width=50, height=10),
                   key="root", style=Style(justify="space-between"))
        node = layout(tree, 300, 50)
        self.assertEqual(node.find("b").bounds.right, 300)

    def test_grid_fr_columns(self) -> None:
        tree = grid(*[box(key=f"g{i}", height=30) for i in range(4)], cols=[1, 3], key="root", gap=0)
        node = layout(tree, 400, 100)
        self.assertEqual(node.find("g0").bounds.w, 100)
        self.assertEqual(node.find("g1").bounds.w, 300)
        self.assertEqual(node.find("g2").bounds.y, 30)

    def test_padding_and_intrinsic_text(self) -> None:
        tree = col(text("HELLO", key="t"), key="root", padding=10, gap=4)
        node = layout(tree, 200, 100)
        self.assertEqual(node.find("t").bounds.x, 10)
        self.assertGreater(node.find("t").bounds.w, 30)

    def test_deterministic_and_naive_identical(self) -> None:
        tree = col(row(button("A", key="a"), button("B", key="b"), key="r", gap=6),
                   text("body", key="t"), key="root", padding=12, gap=8)
        fast = [n.bounds.as_dict() for n in layout(tree, 400, 300).walk()]
        naive = [n.bounds.as_dict() for n in layout(tree, 400, 300, naive=True).walk()]
        again = [n.bounds.as_dict() for n in layout(tree, 400, 300).walk()]
        self.assertEqual(fast, naive)
        self.assertEqual(fast, again)

    def test_bad_viewport_and_kind(self) -> None:
        with self.assertRaises(ValueError):
            layout(box(key="x"), 0, 100)
        with self.assertRaises(ValueError):
            box(key="x").__class__(kind="widget9000")


class TestRenderInspect(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = col(
            text("Dashboard <script>", key="title", style=Style(font_size=20, font_weight=700)),
            row(button("Save", key="save"), checkbox("On", checked=True, key="on"),
                key="actions", gap=8),
            slider(30, key="vol"), progress(0.5, key="bar"),
            image(alt="chart", key="img"),
            key="root", padding=16, gap=10, style=Style(bg="#f8fafc", padding=16, gap=10))

    def test_png_round_trip_and_crc(self) -> None:
        png = render_png(self.tree, 480, 420)
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        fb = decode_png(png)
        self.assertEqual((fb.width, fb.height), (480, 420))
        self.assertEqual(fb.to_png(), png)  # deterministic re-encode
        bad = bytearray(png)
        bad[-20] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_png(bytes(bad))

    def test_svg_well_formed_and_escaped(self) -> None:
        svg = render_svg(self.tree, 480, 420)
        ET.fromstring(svg)
        self.assertIn("&lt;script&gt;", svg)
        self.assertNotIn("<script>", svg)

    def test_inspection_tree_and_hit_test(self) -> None:
        node = layout(self.tree, 480, 420)
        dump = inspect_tree(node)
        self.assertEqual(dump["key"], "root")
        self.assertIn("button#save", inspect_text(node))
        save = node.find("save")
        hit = node.hit_test(*save.bounds.center)
        self.assertEqual(hit.element.key, "save")
        self.assertEqual(hit.element.role, "button")
        self.assertIsNone(node.hit_test(-5, -5))


class TestSyntheticInput(unittest.TestCase):
    def test_demo_app_script(self) -> None:
        app = demo_app()
        app.run_script([{"click": "inc"}, {"click": "inc"}, {"focus": "name"},
                        {"type": "Ada"}, {"click": "notify"}])
        self.assertEqual(app.state["count"], 2)
        self.assertEqual(app.state["name"], "Ada")
        self.assertFalse(app.state["notify"])

    def test_tab_focus_and_keyboard_activation(self) -> None:
        app = demo_app()
        app.press("Tab")
        first = app.focus_key
        app.press("Tab")
        self.assertNotEqual(app.focus_key, first)
        app.dispatch(Event("focus", target_key="inc"))
        app.press("Enter")
        self.assertEqual(app.state["count"], 1)

    def test_text_editing_keys(self) -> None:
        app = demo_app()
        app.dispatch(Event("focus", target_key="name"))
        app.type_text("hello")
        app.press("Backspace")
        app.press("ArrowLeft")
        app.type_text("X")
        self.assertEqual(app.state["name"], "helXl")
        app.dispatch(Event("paste", text="!!"))
        self.assertTrue(app.state["name"].endswith("!!") or "!!" in app.state["name"])

    def test_slider_click_and_keys(self) -> None:
        app = demo_app()
        node = app.node.find("volume")
        app.dispatch(Event("click", x=node.bounds.x + node.bounds.w * 0.8,
                           y=node.bounds.center[1]))
        self.assertAlmostEqual(app.state["volume"], 80.0, delta=2)
        app.dispatch(Event("focus", target_key="volume"))
        app.press("Home")
        self.assertEqual(app.state["volume"], 0.0)

    def test_mouse_press_release_and_hover(self) -> None:
        clicks = []
        def view(s):
            return col(button("Go", key="go", on_click=lambda a, e, el: clicks.append(1)),
                       key="root", padding=10)
        app = HeadlessApp(view, {}, 200, 120)
        cx, cy = app.node.find("go").bounds.center
        app.dispatch(Event("mousemove", x=cx, y=cy))
        self.assertEqual(app.hover_key, "go")
        app.dispatch(Event("mousedown", x=cx, y=cy))
        self.assertEqual(clicks, [])  # not until release on same element
        app.dispatch(Event("mouseup", x=cx, y=cy))
        self.assertEqual(clicks, [1])

    def test_scroll_wheel(self) -> None:
        tree = scroll(*[box(key=f"i{i}", height=60) for i in range(10)], key="sc")
        app = HeadlessApp(lambda s: tree, {}, 200, 200)
        app.dispatch(Event("wheel", x=50, y=50, delta_y=120))
        self.assertEqual(tree.props["scroll_y"], 120)

    def test_unknown_event_and_key(self) -> None:
        app = demo_app()
        with self.assertRaises(ValueError):
            app.dispatch(Event("teleport"))
        with self.assertRaises(KeyError):
            app.click_key("nope")


class TestSpringsAndGate(unittest.TestCase):
    def test_spring_settles_on_target(self) -> None:
        s = Spring(value=0, target=100, stiffness=170, damping=26)
        for _ in range(600):
            s.step(1 / 60)
        self.assertTrue(s.settled)
        self.assertEqual(s.value, 100)

    def test_underdamped_spring_overshoots(self) -> None:
        s = Spring(value=0, target=100, stiffness=200, damping=4)
        peak = max(s.step(1 / 240) for _ in range(480))
        self.assertGreater(peak, 100)

    def test_tween(self) -> None:
        t = Tween(0, 10, duration=1.0)
        t.step(0.5)
        self.assertAlmostEqual(t.value, 5.0, places=6)
        t.step(0.6)
        self.assertTrue(t.done)
        self.assertEqual(t.value, 10)

    def test_diff_identical_and_changed(self) -> None:
        a = render_png(col(text("A", key="t"), key="r", padding=8), 200, 100)
        b = render_png(col(text("B", key="t"), key="r", padding=8), 200, 100)
        self.assertTrue(diff_pngs(a, a)["identical"])
        d = diff_pngs(a, b)
        self.assertFalse(d["identical"])
        self.assertIsNotNone(d["bbox"])
        self.assertFalse(diff_framebuffers(Framebuffer(10, 10), Framebuffer(20, 10))["same_size"])

    def test_visual_gate_win_and_reject(self) -> None:
        good = col(text("Hello", key="t"), button("OK", key="ok"), key="root",
                   padding=16, gap=8)
        self.assertEqual(visual_gate(good, 320, 200)["verdict"], "win")
        bad = col(text("faint", key="t", style=Style(fg="#eeeeee", bg="#ffffff")),
                  box(key="wide", width=900, height=40), key="root")
        gate = visual_gate(bad, 320, 200)
        self.assertEqual(gate["verdict"], "reject")
        kinds = {f["kind"] for f in gate["findings"]}
        self.assertIn("contrast", kinds)
        self.assertIn("overflow", kinds)

    def test_verdict_core(self) -> None:
        self.assertTrue(rune_ui_is_win(rendered=True, inspected=True, overflow_count=0,
                                       contrast_failures=0, duplicate_keys=0,
                                       diff_pct=0.1, diff_budget_pct=0.5))
        self.assertFalse(rune_ui_is_win(rendered=True, inspected=False, overflow_count=0,
                                        contrast_failures=0, duplicate_keys=0,
                                        diff_pct=0.0, diff_budget_pct=0.5))


class TestInventoryBenchContract(unittest.TestCase):
    def test_completeness_honest(self) -> None:
        inv = completeness_inventory()
        self.assertGreater(inv["counts"]["implemented"], 8)
        self.assertGreater(inv["counts"]["missing"], 0)  # GPU/text shaping absent
        self.assertLess(inv["score"], 1.0)

    def test_bench_identical_output(self) -> None:
        result = bench_rune_ui(100)
        self.assertTrue(result["layout_identical"])
        self.assertTrue(result["render_identical"])
        self.assertGreater(result["render_speedup"], 5)

    def test_demo(self) -> None:
        demo = demo_rune_ui()
        self.assertEqual(demo["gate_verdict"], "win")
        self.assertFalse(demo["diff"]["identical"])

    def test_scaffold_and_contract_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            written = scaffold_rune_ui(tmp)
            self.assertEqual(len(written), 2)
            for path in written:
                self.assertTrue(Path(path).exists())
        self.assertTrue((ROOT / "contracts" / "rattle-rune-ui.md").exists())
        rt = (ROOT / "rattle-rune-ui" / "src" / "lib.rt").read_text()
        self.assertIn("ensures", rt)
        self.assertIn("rune_ui_is_win", rt)
        result = check_rattle_contracts(ROOT)
        self.assertTrue(result.passed, result.output_tail)


if __name__ == "__main__":
    unittest.main()
