"""GPU-optional path detection with honest CPU fallback (stdlib only).

This module *detects* whether GPU hardware / drivers / optional GPU Python
packages appear to be present, using only cheap, side-effect-free probes:
environment variables, device-node existence, ``shutil.which`` for vendor
tools, common shared-library paths, and ``importlib.util.find_spec`` for
optional packages (presence only -- they are never imported here).

Honest boundary: no lane in this factory ships a GPU renderer/solver yet.
Detection therefore never selects a GPU backend; ``selected_backend`` is
always the deterministic CPU stdlib path, and ``fallback_reason`` says
exactly why (no device detected, GPU disabled by env, or device detected
but no GPU backend implemented in this lane). Nothing here claims GPU
acceleration that did not happen.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
from typing import Any, Callable, Mapping, Optional, Sequence

GPU_SCHEMA_VERSION = "1.0"
CPU_BACKEND = "cpu-stdlib"

_DEVICE_NODES = (
    "/dev/nvidia0", "/dev/nvidiactl", "/dev/kfd",
    "/dev/dri/renderD128", "/dev/dri/renderD129",
    "/dev/dri/card0", "/dev/dri/card1",
)
_VENDOR_TOOLS = ("nvidia-smi", "rocm-smi", "vulkaninfo", "glxinfo", "clinfo")
_LIBRARY_NAMES = ("libcuda.so", "libvulkan.so", "libOpenCL.so", "libEGL.so", "libGLESv2.so")
_LIBRARY_DIRS = ("/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu",
                 "/usr/local/cuda/lib64", "/opt/rocm/lib")
_OPTIONAL_MODULES = ("torch", "cupy", "wgpu", "moderngl", "OpenGL", "jax")
_DISABLE_VARS = ("SF_DISABLE_GPU", "RATTLE_DISABLE_GPU", "CUDA_VISIBLE_DEVICES",
                 "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def _env_disabled(env: Mapping[str, str]) -> Optional[str]:
    for var in ("SF_DISABLE_GPU", "RATTLE_DISABLE_GPU"):
        if str(env.get(var, "")).strip().lower() in ("1", "true", "yes"):
            return var
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        value = env.get(var)
        if value is not None and value.strip() in ("", "-1", "NoDevFiles"):
            return var
    return None


def software_vulkan(env: Mapping[str, str]) -> dict[str, object]:
    """Manifest count and VROOOM state from files alone; nothing native is loaded."""
    from .vk_icd import vk_doctor

    report = vk_doctor("vrooom", env=env)
    return {"icd_manifests": report["manifests_found"], "vrooom_state": report["state"]}


def detect_gpu(
    *,
    env: Optional[Mapping[str, str]] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    exists: Callable[[str], bool] = os.path.exists,
    find_spec: Callable[[str], Any] = importlib.util.find_spec,
    system: Optional[str] = None,
    library_dirs: Sequence[str] = _LIBRARY_DIRS,
) -> dict[str, Any]:
    """Probe for GPU presence; always report the honest selected backend.

    All probes are injectable so tests can simulate GPU-present and
    GPU-absent machines without touching real hardware.
    """
    environ: Mapping[str, str] = os.environ if env is None else env
    os_name = system if system is not None else platform.system()
    disabled_by = _env_disabled(environ)

    device_nodes = [node for node in _DEVICE_NODES if exists(node)]
    vendor_tools = {tool: which(tool) for tool in _VENDOR_TOOLS}
    vendor_tools_found = {k: v for k, v in vendor_tools.items() if v}
    libraries = []
    for directory in library_dirs:
        for name in _LIBRARY_NAMES:
            path = os.path.join(directory, name)
            if exists(path):
                libraries.append(path)
    modules_present = []
    for name in _OPTIONAL_MODULES:
        try:
            if find_spec(name) is not None:
                modules_present.append(name)
        except (ImportError, ValueError):
            continue
    metal_possible = os_name == "Darwin"  # OS-level only; no stdlib Metal API
    vulkan_icd = environ.get("VK_ICD_FILENAMES") or None

    signals: list[str] = []
    if device_nodes:
        signals.append("device_nodes")
    if vendor_tools_found:
        signals.append("vendor_tools")
    if libraries:
        signals.append("gpu_libraries")
    if modules_present:
        signals.append("optional_python_gpu_modules")
    if vulkan_icd:
        signals.append("vulkan_icd_env")
    if metal_possible:
        signals.append("macos_metal_possible_unverified")

    # A device node or vendor tool is hardware evidence; libraries/modules
    # alone only prove software was installed, not that a GPU is present.
    hardware_detected = bool(device_nodes or vendor_tools_found)
    if disabled_by:
        fallback_reason = f"gpu_disabled_by_env:{disabled_by}"
    elif hardware_detected:
        fallback_reason = "gpu_hardware_detected_but_no_gpu_backend_implemented_in_this_lane"
    elif signals:
        fallback_reason = "gpu_software_signals_only_no_hardware_evidence"
    else:
        fallback_reason = "no_gpu_detected"

    return {
        "schema": GPU_SCHEMA_VERSION,
        "os": os_name,
        "hardware_detected": hardware_detected,
        "disabled_by_env": disabled_by,
        "device_nodes": device_nodes,
        "vendor_tools": vendor_tools_found,
        "libraries": libraries,
        "optional_modules_present_not_imported": modules_present,
        "vulkan_icd_filenames": vulkan_icd,
        "software_vulkan": software_vulkan(environ),
        "metal_possible_unverified": metal_possible,
        "signals": signals,
        # The honest part: detection is not acceleration.
        "gpu_backend_implemented": False,
        "gpu_usable_by_this_lane": False,
        "selected_backend": CPU_BACKEND,
        "fallback": True,
        "fallback_reason": fallback_reason,
        "note": (
            "GPU-optional detection only. No GPU renderer/solver ships in "
            "this lane yet, so work runs on the deterministic CPU stdlib "
            "path; a detected GPU is reported, never claimed as used."
        ),
    }


def select_render_backend(
    requested: str = "auto",
    *,
    cpu_backend: str = CPU_BACKEND,
    detection: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Resolve a requested backend (auto|cpu|gpu) to what will actually run.

    ``gpu`` never raises and never pretends: it falls back to the CPU path
    with the detection report attached so callers can surface the reason.
    """
    mode = (requested or "auto").strip().lower()
    if mode not in ("auto", "cpu", "gpu", "gpu-optional"):
        raise ValueError(f"unknown render backend request: {requested!r}")
    report = detection if detection is not None else detect_gpu()
    if mode == "cpu":
        reason = "cpu_requested"
    elif mode == "auto":
        reason = report["fallback_reason"]
    else:
        reason = report["fallback_reason"]
    return {
        "requested_backend": mode,
        "selected_backend": cpu_backend,
        "gpu_used": False,
        "fallback": mode in ("gpu", "gpu-optional") or report["fallback"],
        "fallback_reason": reason,
        "detection": report,
    }
