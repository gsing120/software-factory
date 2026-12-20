from __future__ import annotations

import unittest

from software_factory.gpu import detect_gpu, select_render_backend
from software_factory.rune_ui import (
    box, col, demo_app, render_png, render_png_with_backend, text,
)


def _no_gpu(**overrides):
    kwargs = dict(
        env={}, which=lambda tool: None, exists=lambda path: False,
        find_spec=lambda name: None, system="Linux",
    )
    kwargs.update(overrides)
    return detect_gpu(**kwargs)


class DetectGpuTests(unittest.TestCase):
    def test_no_gpu_detected_honest_cpu_fallback(self) -> None:
        report = _no_gpu()
        self.assertFalse(report["hardware_detected"])
        self.assertFalse(report["gpu_backend_implemented"])
        self.assertFalse(report["gpu_usable_by_this_lane"])
        self.assertEqual(report["selected_backend"], "cpu-stdlib")
        self.assertTrue(report["fallback"])
        self.assertEqual(report["fallback_reason"], "no_gpu_detected")

    def test_gpu_hardware_detected_but_not_claimed_as_used(self) -> None:
        report = _no_gpu(
            exists=lambda path: path in ("/dev/nvidia0", "/usr/lib/libcuda.so"),
            which=lambda tool: "/usr/bin/nvidia-smi" if tool == "nvidia-smi" else None,
        )
        self.assertTrue(report["hardware_detected"])
        self.assertIn("/dev/nvidia0", report["device_nodes"])
        self.assertFalse(report["gpu_usable_by_this_lane"])
        self.assertEqual(report["selected_backend"], "cpu-stdlib")
        self.assertIn("no_gpu_backend_implemented", report["fallback_reason"])

    def test_env_disable_and_software_only_signals(self) -> None:
        disabled = _no_gpu(env={"CUDA_VISIBLE_DEVICES": "-1"},
                           exists=lambda path: path == "/dev/nvidia0")
        self.assertEqual(disabled["disabled_by_env"], "CUDA_VISIBLE_DEVICES")
        self.assertIn("gpu_disabled_by_env", disabled["fallback_reason"])
        software_only = _no_gpu(find_spec=lambda name: object() if name == "torch" else None)
        self.assertFalse(software_only["hardware_detected"])
        self.assertEqual(software_only["optional_modules_present_not_imported"], ["torch"])
        self.assertIn("software_signals_only", software_only["fallback_reason"])

    def test_select_render_backend_gpu_request_falls_back(self) -> None:
        selection = select_render_backend("gpu", detection=_no_gpu())
        self.assertEqual(selection["requested_backend"], "gpu")
        self.assertEqual(selection["selected_backend"], "cpu-stdlib")
        self.assertFalse(selection["gpu_used"])
        self.assertTrue(selection["fallback"])
        with self.assertRaises(ValueError):
            select_render_backend("quantum", detection=_no_gpu())


class RuneGpuFallbackTests(unittest.TestCase):
    def test_render_png_with_backend_gpu_falls_back_identical_pixels(self) -> None:
        tree = col(text("GPU?", key="t"), box(key="b", width=80, height=40), key="root")
        png, report = render_png_with_backend(tree, 240, 160, backend="gpu")
        self.assertEqual(png, render_png(tree, 240, 160))  # CPU raster ran
        self.assertEqual(report["selected_backend"], "cpu-stdlib-raster")
        self.assertFalse(report["gpu_used"])
        self.assertIn("detection", report)
        app_png, app_report = render_png_with_backend(
            demo_app().root, 320, 240, backend="auto")
        self.assertTrue(app_png.startswith(b"\x89PNG"))
        self.assertFalse(app_report["gpu_used"])


if __name__ == "__main__":
    unittest.main()
