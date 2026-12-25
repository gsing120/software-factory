"""The optional software-Vulkan lane. None of these needs Vulkan, VROOOM or a GPU."""
from __future__ import annotations

import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from software_factory import check, vk_icd
from software_factory.check import run_check
from software_factory.findings import Verdict
from software_factory.ids import HmacKey
from tests.test_check import CheckCase

SWIFTSHADER = {"file_format_version": "1.0.0",
               "ICD": {"library_path": "./libvk_swiftshader.so", "api_version": "1.0.5"}}


def completed(code: int, payload: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=json.dumps(payload), stderr="")


def answering(driver: str, device: str = "Dev") -> vk_icd.Runner:
    body = {"loader": "libvulkan.so.1", "instance_version": "1.3.275",
            "devices": [{"driver_name": driver, "device_name": device, "api_version": "1.4.0",
                         "conformance_version": "0.0.0.0"}]}
    return lambda *args, **kwargs: completed(0, body)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.tmp = Path(holder.name)
        empty = self.tmp / "empty"
        empty.mkdir()
        self.env = {"XDG_CONFIG_HOME": str(empty), "XDG_DATA_HOME": str(empty), "XDG_DATA_DIRS": str(empty)}
        patcher = mock.patch.object(vk_icd, "ETC_ICD_DIR", empty)
        patcher.start()
        self.addCleanup(patcher.stop)

    def manifest(self, name: str, library: str = "./libfake.so", folder: str = "icd", make_library: bool = True) -> Path:
        target = self.tmp / folder
        target.mkdir(exist_ok=True)
        path = target / name
        path.write_text(json.dumps({"file_format_version": "1.0.0",
                                    "ICD": {"library_path": library, "api_version": "1.4.0"}}))
        if make_library and "/" in library:
            (target / library).write_bytes(b"\x7fELF-fake " + name.encode())
        return path

    def parsed(self, name: str, **kwargs: str) -> vk_icd.IcdManifest:
        path = self.manifest(name, **kwargs)
        return vk_icd.parse_icd_manifest(path, path.read_text())


class Manifests(Base):
    def test_manifest_parse_valid(self) -> None:
        found = self.parsed("vrooom_icd.json")
        self.assertEqual(found.api_version, "1.4.0")
        self.assertTrue(found.library_exists)
        self.assertEqual(len(found.manifest_sha256), 64)
        self.assertEqual(len(found.library_sha256 or ""), 64)

    def test_manifest_parse_swiftshader_shape(self) -> None:
        found = vk_icd.parse_icd_manifest(self.tmp / "vk_swiftshader_icd.json", json.dumps(SWIFTSHADER))
        self.assertEqual((found.file_format_version, found.api_version), ("1.0.0", "1.0.5"))
        self.assertEqual(found.library_resolved, self.tmp / "libvk_swiftshader.so")
        self.assertFalse(found.library_exists)

    def test_manifest_errors(self) -> None:
        good = {"file_format_version": "1.0.0", "ICD": {"library_path": "x.so", "api_version": "1.3"}}
        cases = {
            "not_json": "{",
            "missing_icd": json.dumps({"file_format_version": "1.0.0"}),
            "missing_library_path": json.dumps({**good, "ICD": {"api_version": "1.3"}}),
            "bad_api_version": json.dumps({**good, "ICD": {"library_path": "x.so", "api_version": "one"}}),
            "unsupported_format": json.dumps({**good, "file_format_version": "2.0.0"}),
        }
        for code, text in cases.items():
            with self.subTest(code), self.assertRaises(vk_icd.IcdManifestError) as caught:
                vk_icd.parse_icd_manifest(self.tmp / "m.json", text)
            self.assertEqual(caught.exception.code, code)

    def test_relative_library_resolves_from_manifest_folder(self) -> None:
        found = self.parsed("a.json", library="./sub.so", folder="deep")
        self.assertEqual(found.library_resolved, self.tmp / "deep" / "sub.so")

    def test_bare_soname_is_marked_unverified(self) -> None:
        found = self.parsed("lvp_icd.json", library="libvulkan_lvp.so")
        self.assertIsNone(found.library_resolved)
        self.assertIsNone(found.library_sha256)
        self.env["VK_DRIVER_FILES"] = str(found.path)
        report = vk_icd.vk_doctor("lavapipe", env=self.env)
        self.assertEqual(report["state"], "detected_unprobed")
        self.assertEqual(report["icd"]["library_status"], "unverified_bare_soname")


class Detection(Base):
    def test_detection_absent(self) -> None:
        report = vk_icd.vk_doctor(env=self.env)
        self.assertEqual((report["state"], report["reason"]), ("absent", "no_icd_manifest_found"))
        self.assertTrue(report["searched"])
        self.assertEqual(report["conformance_caveat"], vk_icd.CTS_CAVEAT)

    def test_detection_present_fixture(self) -> None:
        self.env["SF_VK_ICD_DIRS"] = str(self.manifest("vrooom_icd.json").parent)
        report = vk_icd.vk_doctor(env=self.env)
        self.assertEqual(report["state"], "detected_unprobed")
        self.assertEqual(len(report["icd"]["manifest_sha256"]), 64)
        self.assertEqual(len(report["icd"]["library_sha256"]), 64)

    def test_missing_library_and_broken_explicit_path(self) -> None:
        self.env["SF_VROOOM_ICD"] = str(self.manifest("x.json", make_library=False))
        self.assertEqual(vk_icd.vk_doctor(env=self.env)["state"], "library_missing")
        self.env["SF_VROOOM_ICD"] = str(self.tmp / "nowhere.json")
        self.assertEqual(vk_icd.vk_doctor(env=self.env)["state"], "manifest_invalid")

    def test_env_override_order(self) -> None:
        explicit = self.manifest("vrooom_a.json", folder="explicit")
        driver_files = self.manifest("vrooom_b.json", folder="driver_files")
        filenames = self.manifest("vrooom_c.json", folder="filenames")
        folder = self.manifest("vrooom_d.json", folder="dirs")
        self.env.update(SF_VROOOM_ICD=str(explicit), VK_DRIVER_FILES=str(driver_files),
                        VK_ICD_FILENAMES=str(filenames), SF_VK_ICD_DIRS=str(folder.parent))
        order = [m.path.name for m in vk_icd.discover_icds(self.env) if isinstance(m, vk_icd.IcdManifest)]
        self.assertEqual(order, ["vrooom_a.json", "vrooom_b.json", "vrooom_c.json", "vrooom_d.json"])
        for gone, expected in (("SF_VROOOM_ICD", "vrooom_b.json"), ("VK_DRIVER_FILES", "vrooom_c.json"),
                               ("VK_ICD_FILENAMES", "vrooom_d.json")):
            del self.env[gone]
            found = [m for m in vk_icd.discover_icds(self.env) if isinstance(m, vk_icd.IcdManifest)]
            chosen = vk_icd.select_icd(found, "vrooom", self.env)
            self.assertEqual(chosen.path.name if chosen else None, expected)

    def test_role_by_name_and_by_env(self) -> None:
        plain = self.manifest("driver.json", library="./libother.so")
        lvp = self.manifest("lvp_icd.x86_64.json", library="./liblvp.so")
        self.env["VK_DRIVER_FILES"] = f"{plain}:{lvp}"
        found = [m for m in vk_icd.discover_icds(self.env) if isinstance(m, vk_icd.IcdManifest)]
        self.assertIsNone(vk_icd.select_icd(found, "vrooom", self.env))
        chosen = vk_icd.select_icd(found, "lavapipe", self.env)
        self.assertEqual(chosen.path if chosen else None, lvp)
        self.env["SF_VROOOM_ICD"] = str(plain)
        found = [m for m in vk_icd.discover_icds(self.env) if isinstance(m, vk_icd.IcdManifest)]
        chosen = vk_icd.select_icd(found, "vrooom", self.env)
        self.assertEqual(chosen.path if chosen else None, plain)
        with self.assertRaises(ValueError):
            vk_icd.select_icd(found, "cuda", self.env)


class Probing(Base):
    def test_probe_runs_only_in_child(self) -> None:
        found = self.parsed("vrooom_icd.json")
        with mock.patch.object(ctypes, "CDLL", side_effect=AssertionError("native load in parent")):
            result = vk_icd.probe(found, runner=answering("vrooom"))
        self.assertEqual(result.state, vk_icd.VkState.READY)
        calls: list[list[str]] = []
        vk_icd.probe(found, runner=lambda argv, **kw: calls.append(argv) or completed(3, {"error": "x"}))
        self.assertEqual(calls[0][:2], [sys.executable, "-I"])
        self.assertEqual(Path(calls[0][2]).name, "_vk_probe_child.py")

    def test_probe_states(self) -> None:
        found = self.parsed("vrooom_icd.json")

        def timeout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd="child", timeout=1)

        cases = [
            (lambda *a, **k: completed(3, {"error": "vkCreateInstance returned -9"}), "probe_failed"),
            (timeout, "probe_timeout"),
            (lambda *a, **k: completed(-11, {}), "probe_crashed"),
            (lambda *a, **k: completed(4, {"error": "no Vulkan loader"}), "loader_missing"),
            (answering("SwiftShader driver"), "mismatch"),
            (answering("vrooom"), "ready"),
            (lambda *a, **k: completed(0, {"devices": []}), "probe_failed"),
        ]
        for runner, expected in cases:
            with self.subTest(expected):
                self.assertEqual(vk_icd.probe(found, runner=runner).state.value, expected)

    def test_child_env_is_exact(self) -> None:
        found = self.parsed("vrooom_icd.json")
        base = {"PATH": "/bin", "VK_LAYER_PATH": "/x", "VK_DRIVER_FILES": "/other", "SF_RECEIPT_KEY": "k",
                "GITHUB_TOKEN": "t", "SF_VROOOM_THREADS_ENV": "VROOOM_THREADS"}
        env = vk_icd.child_env(found, base, 3)
        self.assertEqual({k for k in env if k.startswith("VK_")},
                         {"VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_LOADER_LAYERS_DISABLE"})
        self.assertEqual(env["VK_DRIVER_FILES"], str(found.path))
        self.assertEqual(env["VK_ICD_FILENAMES"], str(found.path))
        self.assertEqual(env["VK_LOADER_LAYERS_DISABLE"], "~all~")
        self.assertEqual(env["VROOOM_THREADS"], "3")
        self.assertNotIn("SF_RECEIPT_KEY", env)
        self.assertNotIn("GITHUB_TOKEN", env)

    def test_thread_control_is_unverified_unless_named(self) -> None:
        vrooom = self.parsed("vrooom_icd.json")
        lavapipe = self.parsed("lvp_icd.json", library="./liblvp.so")
        self.assertEqual(vk_icd.thread_variable(vrooom, {}), "")
        self.assertEqual(vk_icd.thread_variable(vrooom, {"SF_VROOOM_THREADS_ENV": "VK_DRIVER_FILES"}), "")
        self.assertEqual(vk_icd.thread_variable(lavapipe, {}), "LP_NUM_THREADS")


class Receipts(Base):
    def report(self) -> dict[str, object]:
        self.env["SF_VK_ICD_DIRS"] = str(self.manifest("vrooom_icd.json").parent)
        return vk_icd.vk_doctor(env=self.env)

    def test_receipt_shape(self) -> None:
        report = self.report()
        receipt = vk_icd.build_vk_receipt(report, HmacKey("unit-test-key"))
        expected = {"schema", "lane", "role", "state", "reason", "searched", "driver", "icd", "threads", "resolution",
                    "msaa", "workload", "frame", "timings", "scores", "rows", "conformance_caveat",
                    "claims_certified", "attribution", "host", "payload_sha256", "signed", "signature"}
        self.assertEqual(set(receipt), expected)
        self.assertEqual(receipt["schema"], "sf-vk/1")
        self.assertIs(receipt["claims_certified"], False)
        self.assertEqual(receipt["conformance_caveat"], vk_icd.CTS_CAVEAT)
        self.assertEqual(receipt["attribution"], vk_icd.ATTRIBUTION)
        for value in receipt["icd"].values():
            self.assertNotIn("/", value)
            self.assertNotIn("\\", value)
        again = vk_icd.build_vk_receipt(report, HmacKey("unit-test-key"))
        self.assertEqual(receipt["payload_sha256"], again["payload_sha256"])
        self.assertEqual(vk_icd.verify_vk_receipt(receipt, HmacKey("unit-test-key")), (True, []))

    def test_receipt_tamper_fails_verify(self) -> None:
        receipt = vk_icd.build_vk_receipt(self.report(), HmacKey("unit-test-key"))
        for field, value in (("state", "ready"), ("claims_certified", True), ("signature", "0" * 64)):
            with self.subTest(field):
                ok, errors = vk_icd.verify_vk_receipt({**receipt, field: value}, HmacKey("unit-test-key"))
                self.assertFalse(ok)
                self.assertTrue(errors)
        self.assertFalse(vk_icd.verify_vk_receipt(receipt, HmacKey("another-key"))[0])

    def test_home_folder_is_not_written_out(self) -> None:
        self.env["HOME"] = str(self.tmp)
        report = vk_icd.vk_doctor(env=self.env)
        self.assertNotIn(str(self.tmp), json.dumps(report["searched"]))


def row(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {"state": "ran", "workload": "clear_readback", "width": 8, "height": 8,
                               "threads": None, "ms_median": 11.0}
    return {**base, **changes}


class Numbers(unittest.TestCase):
    def test_bench_stats(self) -> None:
        stats = vk_icd.bench_stats([50, 10, 12, 11, 11], drop_first=True)
        self.assertEqual((stats["first_run_ms"], stats["ms_min"], stats["ms_median"], stats["ms_mean"]),
                         (50, 10, 11, 11))
        self.assertAlmostEqual(stats["ms_stdev"], statistics.pstdev([10, 12, 11, 11]), places=3)
        self.assertEqual(vk_icd.bench_stats([50, 10], drop_first=True)["ms_median"], 30)
        self.assertIsNone(vk_icd.bench_stats([], drop_first=True)["ms_median"])

    def test_speedup_null_when_workloads_differ(self) -> None:
        self.assertIsNone(vk_icd.speedup_milli(row(), row(workload="scene_raster")))

    def test_speedup_null_when_not_run(self) -> None:
        self.assertIsNone(vk_icd.speedup_milli(row(), row(state="not_run")))

    def test_speedup_null_when_threads_uncontrolled(self) -> None:
        self.assertIsNone(vk_icd.speedup_milli(row(threads=4), row(threads=None)))
        self.assertIn("thread", vk_icd.speedup_reason(row(threads=4), row()))

    def test_speedup_value(self) -> None:
        self.assertEqual(vk_icd.speedup_milli(row(ms_median=22.0), row(ms_median=11.0)), 2000)

    def test_frame_hash_definition(self) -> None:
        pixels = bytes(range(64))
        changed = bytes([pixels[0] ^ 1]) + pixels[1:]
        self.assertNotEqual(vk_icd.frame_sha256(4, 4, pixels), vk_icd.frame_sha256(4, 4, changed))
        self.assertNotEqual(vk_icd.frame_sha256(4, 4, pixels), vk_icd.frame_sha256(8, 2, pixels))
        with self.assertRaises(ValueError):
            vk_icd.frame_sha256(4, 4, pixels[:-1])

    def test_score_frame_calls_compare_rgba_metrics(self) -> None:
        with mock.patch("software_factory.rattle_render.compare_rgba_metrics", return_value={"psnr_db": 7}) as fn:
            self.assertEqual(vk_icd.score_frame(b"a" * 4, b"b" * 4, 1, 1), {"psnr_db": 7})
        fn.assert_called_once_with(b"a" * 4, b"b" * 4, 1, 1)


class Bench(Base):
    def test_not_run_rows_are_labelled_never_omitted(self) -> None:
        with mock.patch.dict("os.environ", self.env, clear=True):
            report = vk_icd.run_vk_bench(width=8, height=8, runs=1, threads=None,
                                         roles=["vrooom", "lavapipe", "swiftshader"])
        rows = report["rows"]
        self.assertEqual([(r["backend"], r["workload"]) for r in rows],
                         [("tier0_stdlib", "scene_raster")]
                         + [(role, load) for role in ("vrooom", "lavapipe", "swiftshader")
                            for load in ("clear_readback", "scene_raster")])
        self.assertEqual(rows[0]["state"], "ran")
        for r in rows[1:]:
            self.assertEqual(r["state"], "not_run")
            self.assertTrue(r["not_run_reason"])
            self.assertIsNone(r["speedup_milli"])
        self.assertEqual(report["state"], "absent")
        self.assertTrue(vk_icd.verify_vk_receipt(vk_icd.build_vk_receipt(report))[0])

    def test_helper_contract(self) -> None:
        helper = self.tmp / "helper.py"
        helper.write_text(textwrap.dedent("""
            import argparse, json
            ap = argparse.ArgumentParser()
            for name in ("scene", "width", "height", "out", "meta"):
                ap.add_argument("--" + name)
            a = ap.parse_args()
            open(a.out, "wb").write(bytes([9, 8, 7, 255]) * (int(a.width) * int(a.height)))
            open(a.meta, "w").write(json.dumps({"ms": 2.5, "threads": 1}))
        """))
        found = self.parsed("vrooom_icd.json")
        command = json.dumps([sys.executable, str(helper)])
        with mock.patch.dict("os.environ", {"SF_VK_FRAME_CMD": command}):
            outcome = vk_icd.helper_frame(found, self.tmp / "scene.json", 4, 4, runs=3, threads=1,
                                          timeout_s=vk_icd.Seconds(30.0))
        self.assertEqual(outcome["state"], "ran", outcome)
        self.assertEqual(outcome["frame_sha256"], vk_icd.frame_sha256(4, 4, bytes([9, 8, 7, 255]) * 16))
        self.assertEqual((outcome["threads"], outcome["deterministic"]), (1, True))
        helper.write_text(helper.read_text().replace("bytes([9, 8, 7, 255])", "__import__('os').urandom(4)"))
        with mock.patch.dict("os.environ", {"SF_VK_FRAME_CMD": command}):
            noisy = vk_icd.helper_frame(found, self.tmp / "scene.json", 4, 4, runs=3, threads=1,
                                        timeout_s=vk_icd.Seconds(30.0))
        self.assertEqual((noisy["state"], noisy["not_run_reason"]), ("not_run", "frames_differ_between_runs"))
        with mock.patch.dict("os.environ", {"SF_VK_FRAME_CMD": "not json"}):
            bad = vk_icd.helper_frame(found, self.tmp / "scene.json", 4, 4, runs=1, threads=None,
                                      timeout_s=vk_icd.Seconds(30.0))
        self.assertEqual(bad["not_run_reason"], "bad_frame_helper_cmd")


class Surface(Base):
    def cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = {"PATH": "/usr/bin:/bin", **self.env, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
        return subprocess.run([sys.executable, "-m", "software_factory", "render", "vrooom", *args], env=env,
                              cwd=self.tmp, capture_output=True, text=True, timeout=120)

    def test_doctor_require_exits_3_when_absent(self) -> None:
        self.assertEqual(self.cli("doctor").returncode, 0)
        # /etc/vulkan/icd.d is read by the child too; a host with VROOOM there would be ready.
        done = self.cli("doctor", "--require", "--json")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertNotEqual(json.loads(done.stdout)["state"], "ready")

    def test_vk_lane_not_in_check_registry(self) -> None:
        names = [spec.name for spec in check.REGISTRY]
        self.assertFalse([n for n in names if "vk" in n or "vulkan" in n or "vrooom" in n])


class CheckIgnoresTheLane(CheckCase):
    def test_check_wins_with_broken_sf_vrooom_icd(self) -> None:
        os.environ["SF_VROOOM_ICD"] = str(self.repo / "nowhere.json")
        report = run_check(self.repo)
        self.assertEqual(report.verdict, Verdict.WIN, [(c.name, c.state, c.reason) for c in report.checks])


if __name__ == "__main__":
    unittest.main()
