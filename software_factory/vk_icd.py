"""Optional software-Vulkan lane: find a driver, ask it who it is, time it, say so.

Three levels, each proving more than the last:

0. parse ICD manifests and hash the files (no native code);
1. ask the driver for its identity, in a child process;
2. clear an offscreen image and read it back, in the same child.

Rendering the factory's scene through Vulkan needs an external frame helper
(``SF_VK_FRAME_CMD``); the factory ships none. A missing driver is a normal
answer, never an error: this lane is not part of ``sf check``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Final, NewType

from .ids import HmacKey, Sha256Hex
from .worktree import sanitized_env

VK_SCHEMA: Final = "sf-vk/1"
CTS_CAVEAT: Final = (
    "Google VROOOM (google/vrooom) is described by its developers as a Vulkan 1.4 software driver in Rust with a "
    "Cranelift JIT for SPIR-V. It is not Khronos CTS-certified. Its conformanceVersion is reported as 0.0.0.0, and "
    "the CTS figures (about 961k passed, about 70% unsupported, zero driver failures) are developer-reported."
)
ATTRIBUTION: Final = "VROOOM (google/vrooom) is licensed under Apache-2.0. Not vendored; used only if installed."
WINDOWS_NOTE: Final = "Windows registry discovery is not supported; only environment variables are read there."

CHILD: Final = Path(__file__).with_name("_vk_probe_child.py")
ETC_ICD_DIR = Path("/etc/vulkan/icd.d")
ROLE_NEEDLES: Final[Mapping[str, str]] = {"vrooom": "vrooom", "lavapipe": "lvp", "swiftshader": "swiftshader"}
_DRIVER_LIST_VARS: Final = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES")
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_API_VERSION = re.compile(r"^\d+\.\d+(\.\d+)?$")
_MAX_SIDE = 4096
_MAX_RUNS = 100

Seconds = NewType("Seconds", float)
JsonValue = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"
Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class VkState(StrEnum):
    ABSENT = "absent"
    MANIFEST_INVALID = "manifest_invalid"
    LIBRARY_MISSING = "library_missing"
    LOADER_MISSING = "loader_missing"
    DETECTED_UNPROBED = "detected_unprobed"
    PROBE_FAILED = "probe_failed"
    PROBE_TIMEOUT = "probe_timeout"
    PROBE_CRASHED = "probe_crashed"
    MISMATCH = "mismatch"
    READY = "ready"


class IcdManifestError(ValueError):
    """A manifest that cannot be used. ``code`` says which rule it broke."""

    def __init__(self, code: str, message: str, path: Path, source: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.path, self.source = code, path, source


@dataclass(frozen=True, slots=True)
class IcdManifest:
    path: Path
    file_format_version: str
    library_path: str
    api_version: str
    library_resolved: Path | None
    library_exists: bool
    manifest_sha256: Sha256Hex
    library_sha256: Sha256Hex | None
    source: str  # which environment variable or folder found it


@dataclass(frozen=True, slots=True)
class ProbeResult:
    state: VkState
    reason: str
    instance_version: str
    probe_ms: int
    devices: tuple[Mapping[str, object], ...]
    loader: str = ""


# -- level 0: manifests --------------------------------------------------------

def _sha(data: bytes) -> Sha256Hex:
    return Sha256Hex(hashlib.sha256(data).hexdigest())


def parse_icd_manifest(path: Path, text: str) -> IcdManifest:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise IcdManifestError("not_json", str(exc), path) from exc
    if not isinstance(data, dict):
        raise IcdManifestError("not_json", "top level is not an object", path)
    file_format = data.get("file_format_version")
    if not isinstance(file_format, str) or not file_format.startswith("1."):
        raise IcdManifestError("unsupported_format", f"file_format_version {file_format!r}", path)
    icd = data.get("ICD")
    if not isinstance(icd, dict):
        raise IcdManifestError("missing_icd", "no ICD object", path)
    library = icd.get("library_path")
    if not isinstance(library, str) or not library:
        raise IcdManifestError("missing_library_path", "no ICD.library_path", path)
    api = icd.get("api_version")
    if not isinstance(api, str) or not _API_VERSION.match(api):
        raise IcdManifestError("bad_api_version", f"api_version {api!r}", path)
    resolved: Path | None = None
    if "/" in library or "\\" in library:
        # Relative paths are relative to the manifest's own folder.
        resolved = Path(os.path.normpath(path.parent / library))
    # A bare name is resolved by the system loader, so nothing here can verify it.
    exists = resolved is not None and resolved.is_file()
    return IcdManifest(
        path=path, file_format_version=file_format, library_path=library, api_version=api,
        library_resolved=resolved, library_exists=exists, manifest_sha256=_sha(text.encode()),
        library_sha256=_sha(resolved.read_bytes()) if resolved is not None and exists else None, source="",
    )


def _split_paths(value: str) -> list[Path]:
    return [Path(part) for part in value.split(os.pathsep) if part]


def icd_search_dirs(env: Mapping[str, str], platform: str = sys.platform) -> list[Path]:
    dirs = _split_paths(env.get("SF_VK_ICD_DIRS", ""))
    if platform.startswith("win"):
        return dirs
    home = env.get("HOME", "")
    config = env.get("XDG_CONFIG_HOME") or (f"{home}/.config" if home else "")
    data_home = env.get("XDG_DATA_HOME") or (f"{home}/.local/share" if home else "")
    if config:
        dirs.append(Path(config) / "vulkan" / "icd.d")
    dirs.append(ETC_ICD_DIR)
    if data_home:
        dirs.append(Path(data_home) / "vulkan" / "icd.d")
    for base in _split_paths(env.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"):
        dirs.append(base / "vulkan" / "icd.d")
    return list(dict.fromkeys(dirs))


def _candidates(env: Mapping[str, str]) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    if env.get("SF_VROOOM_ICD"):
        found.append((Path(env["SF_VROOOM_ICD"]), "SF_VROOOM_ICD"))
    for name in _DRIVER_LIST_VARS:
        for entry in _split_paths(env.get(name, "")):
            found.extend((p, name) for p in (sorted(entry.glob("*.json")) if entry.is_dir() else [entry]))
    for folder in icd_search_dirs(env):
        if folder.is_dir():
            found.extend((p, str(folder)) for p in sorted(folder.glob("*.json")))
    return found


def discover_icds(env: Mapping[str, str] | None = None) -> list[IcdManifest | IcdManifestError]:
    env = os.environ if env is None else env
    seen: set[str] = set()
    result: list[IcdManifest | IcdManifestError] = []
    for path, source in _candidates(env):
        key = os.path.realpath(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            text = path.read_text(encoding="utf-8")
            result.append(replace(parse_icd_manifest(path.absolute(), text), source=source))
        except IcdManifestError as exc:
            exc.source = source
            result.append(exc)
        except (OSError, UnicodeDecodeError) as exc:
            result.append(IcdManifestError("not_json", f"cannot read: {type(exc).__name__}", path, source))
    return result


def _matches(manifest: IcdManifest, role: str) -> bool:
    needle = ROLE_NEEDLES[role]
    return needle in manifest.path.name.lower() or needle in manifest.library_path.lower()


def _expects_vrooom(manifest: IcdManifest) -> bool:
    return manifest.source == "SF_VROOOM_ICD" or _matches(manifest, "vrooom")


def select_icd(found: Sequence[IcdManifest], role: str, env: Mapping[str, str]) -> IcdManifest | None:
    if role not in ROLE_NEEDLES:
        raise ValueError(f"unknown role {role!r}; expected one of {', '.join(ROLE_NEEDLES)}")
    if role == "vrooom" and env.get("SF_VROOOM_ICD"):
        return next((m for m in found if m.source == "SF_VROOOM_ICD"), None)
    return next((m for m in found if _matches(m, role)), None)


# -- threads and the child's environment ---------------------------------------

def thread_variable(manifest: IcdManifest, env: Mapping[str, str]) -> str:
    """The variable that sets this driver's thread count, or "" when unknown."""
    if _expects_vrooom(manifest):
        name = env.get("SF_VROOOM_THREADS_ENV", "").strip()
        return name if _ENV_NAME.match(name) and not name.startswith("VK_") else ""
    return "LP_NUM_THREADS" if _matches(manifest, "lavapipe") else ""


def child_env(manifest: IcdManifest, base: Mapping[str, str], threads: int | None) -> dict[str, str]:
    """Parent environment without ``VK_*`` or secrets, pinned to one manifest."""
    env = {k: v for k, v in sanitized_env(dict(base)).items() if not k.startswith("VK_")}
    env["VK_DRIVER_FILES"] = env["VK_ICD_FILENAMES"] = str(manifest.path)
    env["VK_LOADER_LAYERS_DISABLE"] = "~all~"
    variable = thread_variable(manifest, base)
    if threads and variable:
        env[variable] = str(threads)
    return env


def _threads_record(manifest: IcdManifest | None, env: Mapping[str, str], threads: int | None) -> dict[str, object]:
    variable = thread_variable(manifest, env) if manifest is not None else ""
    return {"requested": threads, "control": variable or "unverified",
            "effective": threads if variable and threads else None}


# -- levels 1 and 2: the child process -----------------------------------------

def _child_json(stdout: str) -> dict[str, object]:
    for line in reversed(stdout.splitlines()):
        if line.startswith("{"):
            try:
                data = json.loads(line)
            except ValueError:
                break
            if isinstance(data, dict):
                return data
    return {}


def _run_child(argv: list[str], env: dict[str, str], timeout_s: Seconds, runner: Runner) -> tuple[
        VkState | None, str, dict[str, object]]:
    """Run the native child. A None state means it succeeded."""
    if struct.calcsize("P") != 8:
        return VkState.PROBE_FAILED, "unsupported_abi", {}
    try:
        done = runner([sys.executable, "-I", str(CHILD), *argv], env=env, capture_output=True, text=True,
                      timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return VkState.PROBE_TIMEOUT, f"no answer within {timeout_s:g}s", {}
    except OSError as exc:
        return VkState.PROBE_FAILED, f"cannot start the child: {type(exc).__name__}", {}
    data = _child_json(done.stdout or "")
    reason = str(data.get("error") or f"child exited {done.returncode}")
    if done.returncode < 0:
        return VkState.PROBE_CRASHED, f"child killed by signal {-done.returncode}", data
    if done.returncode == 4:
        return VkState.LOADER_MISSING, reason, data
    if done.returncode != 0:
        return VkState.PROBE_FAILED, reason, data
    return None, "", data


def _devices(data: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw = data.get("devices")
    return tuple(d for d in raw if isinstance(d, dict)) if isinstance(raw, list) else ()


def probe(manifest: IcdManifest, *, timeout_s: Seconds = Seconds(20.0), runner: Runner = subprocess.run) -> ProbeResult:
    started = time.monotonic()
    state, reason, data = _run_child(["probe"], child_env(manifest, os.environ, None), timeout_s, runner)
    elapsed = int((time.monotonic() - started) * 1000)
    devices = _devices(data)
    if state is None:
        answered = " ".join(f"{d.get('driver_name', '')} {d.get('device_name', '')}" for d in devices)
        if not devices:
            state, reason = VkState.PROBE_FAILED, "no_physical_device"
        elif _expects_vrooom(manifest) and "vrooom" not in answered.lower():
            state, reason = VkState.MISMATCH, f"another driver answered: {answered.strip()}"
        else:
            state = VkState.READY
    return ProbeResult(state=state, reason=reason, instance_version=str(data.get("instance_version", "")),
                       probe_ms=elapsed, devices=devices, loader=str(data.get("loader", "")))


def frame_sha256(width: int, height: int, rgba: bytes) -> Sha256Hex:
    if len(rgba) != width * height * 4:
        raise ValueError("RGBA buffer does not match width * height * 4")
    return _sha(f"sf-frame/1 {width}x{height}\n".encode() + rgba)


def _check_size(width: int, height: int, runs: int) -> None:
    if not (0 < width <= _MAX_SIDE and 0 < height <= _MAX_SIDE and 0 < runs <= _MAX_RUNS):
        raise ValueError(f"width and height must be 1..{_MAX_SIDE} and runs 1..{_MAX_RUNS}")


def _not_run(reason: str) -> dict[str, object]:
    return {"state": "not_run", "not_run_reason": reason}


def _floats(value: JsonValue) -> list[float]:
    return [float(v) for v in value if isinstance(v, (int, float))] if isinstance(value, list) else []


def clear_readback(manifest: IcdManifest, width: int, height: int, *, runs: int = 5, threads: int | None = None,
                   timeout_s: Seconds = Seconds(60.0)) -> dict[str, object]:
    """Clear an offscreen image, copy it to a buffer, read it back. Not a render."""
    _check_size(width, height, runs)
    with tempfile.TemporaryDirectory(prefix="sf-vk-") as tmp:
        out = Path(tmp) / "frame.rgba"
        argv = ["clear", str(width), str(height), str(runs), str(out)]
        state, reason, data = _run_child(argv, child_env(manifest, os.environ, threads), timeout_s, subprocess.run)
        if state is not None:
            return _not_run(f"{state.value}: {reason}")
        rgba = out.read_bytes() if out.is_file() else b""
    if len(rgba) != width * height * 4:
        return _not_run("short_frame")
    if data.get("wrong_bytes"):
        return _not_run(f"readback_wrong_pixels: {data['wrong_bytes']} bytes differ from the clear colour")
    hashes = data.get("raw_sha256")
    return {
        "state": "ran", "not_run_reason": "", "samples_ms": _floats(data.get("samples_ms")),
        "frame_sha256": frame_sha256(width, height, rgba), "byte_length": len(rgba),
        "deterministic": isinstance(hashes, list) and len(set(map(str, hashes))) == 1,
        "devices": list(_devices(data)), "rgba": rgba,
    }


def helper_command(env: Mapping[str, str]) -> list[str] | None:
    """``SF_VK_FRAME_CMD`` as an argument list, or None when unset or malformed."""
    try:
        value = json.loads(env.get("SF_VK_FRAME_CMD", "") or "null")
    except ValueError:
        return None
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return [str(v) for v in value]
    return None


def helper_frame(manifest: IcdManifest, scene_json: Path, width: int, height: int, *, runs: int,
                 threads: int | None, timeout_s: Seconds) -> dict[str, object]:
    """Run the external frame helper ``runs`` times under the contract in docs/VROOOM.md."""
    _check_size(width, height, runs)
    command = helper_command(os.environ)
    if command is None:
        return _not_run("bad_frame_helper_cmd" if os.environ.get("SF_VK_FRAME_CMD") else "no_frame_helper")
    env = child_env(manifest, os.environ, threads)
    samples: list[float] = []
    hashes: list[str] = []
    reported: set[int | None] = set()
    first = b""
    with tempfile.TemporaryDirectory(prefix="sf-vk-") as tmp:
        for index in range(runs):
            out, meta = Path(tmp) / f"{index}.rgba", Path(tmp) / f"{index}.json"
            argv = [*command, "--scene", str(scene_json), "--width", str(width), "--height", str(height),
                    "--out", str(out), "--meta", str(meta)]
            try:
                done = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout_s)
                if done.returncode != 0:
                    return _not_run(f"frame_helper_failed: exit {done.returncode}")
                rgba = out.read_bytes()
                info = json.loads(meta.read_text(encoding="utf-8"))
                samples.append(float(info["ms"]))
                said = info.get("threads")
                reported.add(said if isinstance(said, int) else None)
                hashes.append(frame_sha256(width, height, rgba))
            except subprocess.TimeoutExpired:
                return _not_run("frame_helper_timeout")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return _not_run(f"frame_helper_bad_output: {type(exc).__name__}")
            first = first or rgba
    if not any(first):
        return _not_run("empty_frame")
    if len(set(hashes)) != 1:
        return _not_run("frames_differ_between_runs")
    return {
        "state": "ran", "not_run_reason": "", "samples_ms": samples, "frame_sha256": hashes[0],
        "byte_length": len(first), "deterministic": len(set(hashes)) == 1,
        "threads": reported.pop() if len(reported) == 1 else None, "rgba": first,
    }


# -- numbers -------------------------------------------------------------------

def score_frame(rgba: bytes, reference: bytes, width: int, height: int) -> dict[str, object]:
    from .rattle_render import compare_rgba_metrics  # heavy module, only needed to score

    return dict(compare_rgba_metrics(rgba, reference, width, height))


def bench_stats(samples_ms: Sequence[float], *, drop_first: bool) -> dict[str, object]:
    """With three or more runs the first (warm-up) is reported apart from the rest."""
    values = list(samples_ms)
    rest = values[1:] if drop_first and len(values) >= 3 else values
    if not rest:
        return {"runs": 0, "first_run_ms": None, "ms_min": None, "ms_median": None, "ms_mean": None,
                "ms_stdev": None}
    return {
        "runs": len(values), "first_run_ms": round(values[0], 3), "ms_min": round(min(rest), 3),
        "ms_median": round(statistics.median(rest), 3), "ms_mean": round(statistics.fmean(rest), 3),
        "ms_stdev": round(statistics.pstdev(rest), 3),
    }


def speedup_reason(baseline: Mapping[str, object], other: Mapping[str, object]) -> str:
    """Why no speed ratio may be quoted between two rows; "" when one may."""
    if baseline.get("state") != "ran" or other.get("state") != "ran":
        return "a row did not run"
    for field in ("workload", "width", "height"):
        if baseline.get(field) != other.get(field):
            return f"{field} differs"
    if baseline.get("threads") != other.get("threads"):
        return "thread counts are not comparable"
    median = other.get("ms_median")
    if not isinstance(median, (int, float)) or median <= 0 or not isinstance(baseline.get("ms_median"), (int, float)):
        return "no usable median"
    return ""


def speedup_milli(baseline: Mapping[str, object], other: Mapping[str, object]) -> int | None:
    if speedup_reason(baseline, other):
        return None
    top, bottom = baseline["ms_median"], other["ms_median"]
    assert isinstance(top, (int, float)) and isinstance(bottom, (int, float))  # speedup_reason checked both
    return int(1000 * top // bottom)


# -- doctor --------------------------------------------------------------------

def _tilde(path: Path, env: Mapping[str, str]) -> str:
    text, home = str(path), env.get("HOME", "")
    return "~" + text[len(home):] if home and (text == home or text.startswith(home + os.sep)) else text


def _host() -> dict[str, object]:
    return {"machine": platform.machine(), "cpu_count": os.cpu_count(), "python": platform.python_version()}


def _driver_record(result: ProbeResult | None) -> dict[str, object]:
    device: Mapping[str, object] = result.devices[0] if result is not None and result.devices else {}
    return {
        "name": device.get("driver_name", ""), "info": device.get("driver_info", ""),
        "device_name": device.get("device_name", ""), "driver_id": device.get("driver_id"),
        "driver_version_raw": device.get("driver_version_raw"), "api_version": device.get("api_version", ""),
        "conformance_version": device.get("conformance_version", ""),
        "instance_version": result.instance_version if result is not None else "",
        "loader": result.loader if result is not None else "",
    }


def _icd_record(manifest: IcdManifest | None) -> dict[str, object]:
    if manifest is None:
        return {"manifest_path_sha256": "", "manifest_sha256": "", "library_sha256": "", "api_version_declared": "",
                "file_format_version": "", "library_status": ""}
    if manifest.library_resolved is None:
        status = "unverified_bare_soname"
    else:
        status = "found" if manifest.library_exists else "missing"
    return {
        "manifest_path_sha256": _sha(os.path.realpath(manifest.path).encode()),
        "manifest_sha256": manifest.manifest_sha256, "library_sha256": manifest.library_sha256 or "",
        "api_version_declared": manifest.api_version, "file_format_version": manifest.file_format_version,
        "library_status": status,
    }


def _locate(role: str, env: Mapping[str, str]) -> tuple[
        IcdManifest | None, VkState, str, list[IcdManifest], list[IcdManifestError]]:
    """Level 0: which manifest plays ``role``, and what state that leaves us in."""
    everything = discover_icds(env)
    good = [m for m in everything if isinstance(m, IcdManifest)]
    bad = [m for m in everything if isinstance(m, IcdManifestError)]
    chosen = select_icd(good, role, env)
    if chosen is None:
        named = [e for e in bad if ROLE_NEEDLES[role] in e.path.name.lower()
                 or (role == "vrooom" and e.source == "SF_VROOOM_ICD")]
        if named:
            return None, VkState.MANIFEST_INVALID, named[0].code, good, bad
        return None, VkState.ABSENT, "no_icd_manifest_found", good, bad
    if chosen.library_resolved is not None and not chosen.library_exists:
        return chosen, VkState.LIBRARY_MISSING, "the manifest names a library that is not there", good, bad
    reason = "library resolved by the loader, not verified" if chosen.library_resolved is None else ""
    return chosen, VkState.DETECTED_UNPROBED, reason, good, bad


def vk_doctor(role: str = "vrooom", *, do_probe: bool = False, env: Mapping[str, str] | None = None) -> dict[str, object]:
    env = os.environ if env is None else env
    chosen, state, reason, good, bad = _locate(role, env)
    result: ProbeResult | None = None
    if do_probe and chosen is not None and state is VkState.DETECTED_UNPROBED:
        result = probe(chosen)
        state, reason = result.state, result.reason
    return {
        "schema": VK_SCHEMA, "lane": "render.vrooom", "role": role, "state": state.value, "reason": reason,
        "searched": [_tilde(d, env) for d in icd_search_dirs(env)],
        "manifests_found": len(good),
        "manifest_errors": [{"code": e.code, "file": e.path.name} for e in bad],
        "platform_note": WINDOWS_NOTE if sys.platform.startswith("win") else "",
        "driver": _driver_record(result), "icd": _icd_record(chosen),
        "threads": _threads_record(chosen, env, None),
        "resolution": {"width": 256, "height": 256}, "workload": "clear_readback",
        "frame": {"sha256": "", "byte_length": 0, "deterministic": None, "runs": 0},
        "timings": {"probe_ms": result.probe_ms if result is not None else None, "first_run_ms": None,
                    "ms_min": None, "ms_median": None, "ms_mean": None, "ms_stdev": None},
        "scores": None, "rows": [],
        "conformance_caveat": CTS_CAVEAT, "claims_certified": False, "attribution": ATTRIBUTION,
    }


# -- bench ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class BenchRow:
    backend: str
    state: str
    not_run_reason: str
    workload: str
    width: int
    height: int
    threads: int | None = None
    runs: int = 0
    first_run_ms: float | None = None
    ms_min: float | None = None
    ms_median: float | None = None
    ms_mean: float | None = None
    ms_stdev: float | None = None
    frame_sha256: str = ""
    deterministic: bool | None = None
    scores: Mapping[str, object] | None = None


def _measured(backend: str, workload: str, width: int, height: int, threads: int | None,
              outcome: Mapping[str, object], scores: Mapping[str, object] | None = None) -> BenchRow:
    if outcome.get("state") != "ran":
        return BenchRow(backend, "not_run", str(outcome.get("not_run_reason", "")), workload, width, height, threads)
    stats = bench_stats(_floats(outcome.get("samples_ms")), drop_first=True)
    deterministic = outcome.get("deterministic")
    return replace(
        BenchRow(backend, "ran", "", workload, width, height, threads),
        frame_sha256=str(outcome.get("frame_sha256", "")),
        deterministic=deterministic if isinstance(deterministic, bool) else None, scores=scores, **_typed(stats),
    )


def _typed(stats: Mapping[str, object]) -> dict[str, float]:
    return {k: v for k, v in stats.items() if isinstance(v, (int, float))}


def export_scene(path: Path, width: int, height: int) -> Path:
    """Write the scene a frame helper must draw: the one ``sf render bench`` uses."""
    from .rattle_render import build_human_bust_benchmark_scene

    scene = build_human_bust_benchmark_scene(width=width, height=height)
    parts = [
        {"name": part.name, "vertices": part.mesh.vertices, "triangles": part.mesh.triangles,
         "normals": part.normals,
         "base_color_linear": list(getattr(scene["materials"].get(part.material), "base_color_linear", (1, 1, 1, 1)))}
        for part in scene["parts"]
    ]
    payload = {"schema": "sf-vk-scene/1", "width": width, "height": height, "camera": asdict(scene["camera"]),
               "key_light": asdict(scene["lights"]), "parts": parts}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _tier0_row(width: int, height: int, runs: int) -> tuple[BenchRow, bytes]:
    """The current stdlib rasteriser on the same scene. Always run."""
    from .rattle_render import build_human_bust_benchmark_scene
    from .render import render_parts_to_rgba

    scene = build_human_bust_benchmark_scene(width=width, height=height)
    samples: list[float] = []
    hashes: list[str] = []
    rgba = b""
    for _ in range(runs):
        started = time.perf_counter()
        rgba, _mask, _stats = render_parts_to_rgba(scene["parts"], scene["materials"], scene["camera"],
                                                   scene["lights"])
        samples.append((time.perf_counter() - started) * 1000)
        hashes.append(frame_sha256(width, height, rgba))
    outcome = {"state": "ran", "samples_ms": samples, "frame_sha256": hashes[0],
               "deterministic": len(set(hashes)) == 1}
    return _measured("tier0_stdlib", "scene_raster", width, height, 1, outcome), rgba


def _role_rows(role: str, width: int, height: int, runs: int, threads: int | None, reference: bytes,
               work: Path) -> tuple[list[BenchRow], IcdManifest | None, ProbeResult | None, VkState, str]:
    chosen, state, reason, _good, _bad = _locate(role, os.environ)
    result: ProbeResult | None = None
    if chosen is not None and state is VkState.DETECTED_UNPROBED:
        result = probe(chosen)
        state, reason = result.state, result.reason
    if chosen is None or state is not VkState.READY:
        why = reason if state is VkState.ABSENT else f"{state.value}: {reason}"
        rows = [BenchRow(role, "not_run", why, load, width, height) for load in ("clear_readback", "scene_raster")]
        return rows, chosen, result, state, reason
    effective = threads if thread_variable(chosen, os.environ) and threads else None
    clear = clear_readback(chosen, width, height, runs=runs, threads=threads)
    rows = [_measured(role, "clear_readback", width, height, effective, clear)]
    if helper_command(os.environ) is None:
        why = "bad_frame_helper_cmd" if os.environ.get("SF_VK_FRAME_CMD") else "no_frame_helper"
        rows.append(BenchRow(role, "not_run", why, "scene_raster", width, height, effective))
    else:
        scene = export_scene(work / "scene.json", width, height)
        drawn = helper_frame(chosen, scene, width, height, runs=runs, threads=threads, timeout_s=Seconds(120.0))
        frame = drawn.get("rgba")
        scores = score_frame(frame, reference, width, height) if isinstance(frame, bytes) else None
        said = drawn.get("threads")
        rows.append(_measured(role, "scene_raster", width, height, said if isinstance(said, int) else None,
                              drawn, scores))
    return rows, chosen, result, state, reason


def run_vk_bench(*, width: int, height: int, runs: int, threads: int | None, roles: Sequence[str]) -> dict[str, object]:
    """One Tier-0 row and two rows per role (clear_readback and scene_raster); none is ever dropped."""
    _check_size(width, height, runs)
    unknown = [r for r in roles if r not in ROLE_NEEDLES]
    if unknown:
        raise ValueError(f"unknown role(s): {', '.join(unknown)}")
    tier0, reference = _tier0_row(width, height, runs)
    rows = [tier0]
    primary: tuple[str, IcdManifest | None, ProbeResult | None, VkState, str] | None = None
    with tempfile.TemporaryDirectory(prefix="sf-vk-") as tmp:
        for role in roles:
            found, chosen, result, state, reason = _role_rows(role, width, height, runs, threads, reference, Path(tmp))
            rows.extend(found)
            primary = primary or (role, chosen, result, state, reason)
    role, chosen, result, state, reason = primary or ("vrooom", None, None, VkState.ABSENT, "no role requested")

    table: list[dict[str, object]] = []
    baselines: dict[str, dict[str, object]] = {}
    for row in rows:
        entry = asdict(row)
        base = baselines.setdefault(row.workload, entry) if row.state == "ran" else baselines.get(row.workload)
        if base is not None and base is not entry:
            entry["speedup_milli"] = speedup_milli(base, entry)
            entry["speedup_baseline"] = base["backend"]
            entry["speedup_reason"] = speedup_reason(base, entry)
        else:
            entry["speedup_milli"], entry["speedup_baseline"] = None, ""
            entry["speedup_reason"] = "no other measured row does the same work"
        table.append(entry)

    lead = next((r for r in table if r["backend"] == role and r["state"] == "ran"), None)
    lead = lead or {}
    return {
        "schema": VK_SCHEMA, "lane": "render.vrooom", "role": role, "state": state.value, "reason": reason,
        "searched": [_tilde(d, os.environ) for d in icd_search_dirs(os.environ)],
        "driver": _driver_record(result), "icd": _icd_record(chosen),
        "threads": _threads_record(chosen, os.environ, threads),
        "resolution": {"width": width, "height": height}, "workload": lead.get("workload", "clear_readback"),
        "frame": {"sha256": lead.get("frame_sha256", ""), "byte_length": width * height * 4 if lead else 0,
                  "deterministic": lead.get("deterministic"), "runs": lead.get("runs", 0)},
        "timings": {"probe_ms": result.probe_ms if result is not None else None,
                    **{k: lead.get(k) for k in ("first_run_ms", "ms_min", "ms_median", "ms_mean", "ms_stdev")}},
        "scores": lead.get("scores"), "rows": table,
        "conformance_caveat": CTS_CAVEAT, "claims_certified": False, "attribution": ATTRIBUTION,
    }


# -- receipt -------------------------------------------------------------------

_RECEIPT_KEYS: Final = ("schema", "lane", "role", "state", "reason", "searched", "driver", "icd", "threads",
                        "resolution", "workload", "frame", "timings", "scores", "rows")
_UNHASHED: Final = ("payload_sha256", "signed", "signature")


def _payload_sha256(body: Mapping[str, object]) -> Sha256Hex:
    kept = {k: v for k, v in body.items() if k not in _UNHASHED}
    return _sha(json.dumps(kept, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def build_vk_receipt(report: Mapping[str, object], signing_key: HmacKey | None = None) -> dict[str, object]:
    key = signing_key or HmacKey.from_env()
    body = {name: report.get(name) for name in _RECEIPT_KEYS}
    body.update(msaa=1, conformance_caveat=CTS_CAVEAT, claims_certified=False, attribution=ATTRIBUTION,
                host=_host())
    digest = _payload_sha256(body)
    body.update(payload_sha256=digest, signed=key is not None, signature=key.sign(digest.encode()) if key else "")
    return body


def verify_vk_receipt(data: Mapping[str, object], signing_key: HmacKey | None = None) -> tuple[bool, list[str]]:
    key = signing_key or HmacKey.from_env()
    errors: list[str] = []
    if data.get("schema") != VK_SCHEMA:
        errors.append("wrong schema")
    if data.get("claims_certified") is not False:
        errors.append("claims_certified must be false")
    if data.get("conformance_caveat") != CTS_CAVEAT or data.get("attribution") != ATTRIBUTION:
        errors.append("caveat or attribution text changed")
    digest = _payload_sha256(data)
    if data.get("payload_sha256") != digest:
        errors.append("payload_sha256 does not match the content")
    if data.get("signed"):
        if key is None:
            errors.append("signed receipt but no key to check it with")
        elif not hmac.compare_digest(str(data.get("signature", "")), key.sign(digest.encode())):
            errors.append("signature does not verify")
    elif signing_key is not None:
        errors.append("expected a signed receipt")
    return not errors, errors
