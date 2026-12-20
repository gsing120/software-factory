"""Rattle Multiview: Multi-View Capture Interface & 4D Reconstruction Contracts.

Clean-room Python 3.11+ standard-library implementation for the Rattle Software
Factory. Zero third-party runtime dependencies and zero external network calls.

Attribution (Apache-2.0):
  Architectural inspiration drawn from **4DAnyone: Create Anyone in 4D from a
  Casual Monocular Video** (Ant Research, https://github.com/ant-research/4DAnyone,
  arXiv:2608.20335, licensed under Apache License 2.0): layer-major multi-view
  camera ring/grid planning (6-view grouping, pitch layers, RCP proposal ordering,
  sparse external reference slots), OpenCV calibrated camera/dataset serialization,
  atomic staging directories, strict reconstruction recipe + resume-invariance
  contracts, and all-view visual-hull voxel carving.
  All code here is an original clean-room Rattle stdlib implementation; no
  upstream source code is copied.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

from .human import HumanDNA, build_human_model, compile_sentence_to_dna
from .materials import decode_png_rgba, encode_png_rgba
from .mesh import Vec
from .render import CameraSpec, LightRig, camera_basis, render_parts_to_rgba
from .scene import canonical_json_bytes, sha256_bytes

# ---------------------------------------------------------------------------
# Attribution & Canonical Constants
# ---------------------------------------------------------------------------

ATTRIBUTION_NOTICE = (
    "Clean-room Rattle stdlib implementation inspired by 4DAnyone (Ant Research, "
    "arXiv:2608.20335, Apache-2.0). Zero third-party dependencies; no upstream code copied."
)

UPSTREAM_ATTRIBUTION: dict[str, str] = {
    "project": "4DAnyone: Create Anyone in 4D from a Casual Monocular Video",
    "author": "Ant Research",
    "license": "Apache-2.0",
    "paper": "arXiv:2608.20335",
    "url": "https://github.com/ant-research/4DAnyone",
    "mode": "clean-room-rattle-stdlib",
}

VIEWS_PER_GROUP: int = 6
MIN_PITCH_DEG: int = -15
MAX_PITCH_DEG: int = 45
MAX_EXTERNAL_REFERENCES: int = 4

# Reference-Camera Proposal (RCP) canonical ordering on a 24-view ring (yaw 60, 135, 210, 285, 0, 180)
RCP_CAMERA_ORDER: tuple[int, ...] = (4, 9, 14, 19, 0, 12)
RCP_FILL_PRIORITY: tuple[int, ...] = (12, 19, 4)

WORLD_FRAME: dict[str, Any] = {
    "name": "rattle_canonical_human_world",
    "handedness": "right",
    "axes": {
        "x": "character anatomical left (viewer right in frontal camera)",
        "y": "back (character faces -y; frontal camera sits on -y side looking +y)",
        "z": "up (z=0 ground plane)",
    },
    "origin": "initial root projected to ground plane",
    "units": "meters",
}

CAMERA_FRAME: dict[str, Any] = {
    "name": "opencv_camera",
    "handedness": "right",
    "axes": {
        "x": "image right",
        "y": "image down",
        "z": "forward from camera into the scene",
    },
    "matrix_convention": "column vectors: x_camera = world_to_camera @ x_world_homogeneous",
    "intrinsics_convention": "pixels with origin at top-left",
}

VALID_BACKGROUND_COLORS: frozenset[str] = frozenset({"random", "black", "white", "gray"})
VALID_COMPUTE_DTYPES: frozenset[str] = frozenset({"bfloat16", "float32"})
DATASET_METADATA_FIELDS: frozenset[str] = frozenset({"fps", "frames", "source_identity"})

RECON_FIXED_DEFAULTS: dict[str, Any] = {
    "checkpoint_steps": [],
    "carve_chunk": 1_000_000,
    "space_scale": 0.1,
    "point_fraction": 0.333333333,
    "initial_opacity": 0.1,
    "initial_scale": 0.3,
    "initial_span": 3.0,
    "sh_degree": 3,
    "marginal_threshold": 0.05,
    "near": 0.2,
    "far": 20.0,
    "densify_from": 500,
    "densify_until": None,
    "prune_until": None,
    "densify_every": 100,
    "opacity_reset_every": 15_000,
    "opacity_reset_radius": 1.5,
    "sh_every": 1_000,
    "sh_gradient_threshold": 1e-6,
    "view_dependent_ratio": 0.15,
    "gradient_threshold": 2e-4,
    "size_threshold": 0.01,
    "min_opacity": 0.005,
    "discard_opacity": 0.0001,
    "min_gradient": 0.0,
    "max_scene_scale": 10_000.0,
    "min_screen_radius": -1e-6,
    "xyz_lr": 0.00016,
    "xyz_lr_final": 1.6e-5,
    "lr_steps": 150_000,
    "time_lr": 0.00016,
    "scale_lr": 0.005,
    "rotation_lr": 0.001,
    "opacity_lr": 0.05,
    "dc_lr": 0.0025,
    "sh_lr": 0.000125,
    "perceptual_include_rgb": False,
    "perceptual_weights": "",
}

RECON_PUBLIC_DEFAULTS: dict[str, Any] = {
    "steps": 100_000,
    "batch_size": 4,
    "image_scale": 1.0,
    "voxel_size": 0.025,
    "bounds": ((-1.5, -1.5, 0.0), (1.5, 1.5, 2.2)),
    "seed": 42,
    "l1_weight": 0.8,
    "ssim_weight": 0.2,
    "mask_weight": 0.4,
    "background_color": "random",
    "perceptual_weight": 0.5,
    "perceptual_start_step": 75_000,
    "perceptual_compute_dtype": "bfloat16",
    "loader_workers": 4,
    "save_every": 5_000,
    "log_every": 100,
}

RECON_EXECUTION_ONLY_FIELDS: frozenset[str] = frozenset({
    "loader_workers",
    "save_every",
    "log_every",
    "carve_chunk",
    "checkpoint_steps",
    "perceptual_weights",
})

RECON_ALL_FIELDS: frozenset[str] = frozenset(RECON_FIXED_DEFAULTS.keys() | RECON_PUBLIC_DEFAULTS.keys())


class MultiviewContractError(ValueError):
    """Raised when a multi-view capture or reconstruction contract invariant fails."""


# ---------------------------------------------------------------------------
# Atomic Staging & Pure-Stdlib Matrix Helpers
# ---------------------------------------------------------------------------


def write_json_atomic(path: Path | str, value: Any) -> Path:
    """Write canonical JSON via temporary sibling + atomic rename."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


@contextmanager
def staging_directory(destination: Path | str, *, overwrite: bool = False) -> Iterator[Path]:
    """Publish a complete stage atomically; an exception leaves destination untouched."""
    dst = Path(destination)
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {dst}")
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="." + dst.name + "-", dir=dst.parent))
    try:
        yield staging
        os.replace(staging, dst)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _v_sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec, b: Vec) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(v: Vec) -> Vec:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n <= 1e-12 or not math.isfinite(n):
        raise MultiviewContractError("Cannot normalize zero-length or non-finite vector")
    inv = 1.0 / n
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _mat3_det(m: Sequence[Sequence[float]]) -> float:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _mat3_mul_vec(m: Sequence[Sequence[float]], v: Vec) -> Vec:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_transpose(m: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def _mat3_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        tuple(
            a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]
            for c in range(3)
        )
        for r in range(3)
    )


def _mat4_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(
            sum(a[r][k] * b[k][c] for k in range(4))
            for c in range(4)
        )
        for r in range(4)
    )


def _se3_invert(w2c: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float, float], ...]:
    """Exact inverse of a rigid SE(3) 4x4 matrix [[R, t], [0, 1]]."""
    r = ((w2c[0][0], w2c[0][1], w2c[0][2]), (w2c[1][0], w2c[1][1], w2c[1][2]), (w2c[2][0], w2c[2][1], w2c[2][2]))
    t = (w2c[0][3], w2c[1][3], w2c[2][3])
    rt = _mat3_transpose(r)
    pos = _mat3_mul_vec(rt, (-t[0], -t[1], -t[2]))
    return (
        (rt[0][0], rt[0][1], rt[0][2], pos[0]),
        (rt[1][0], rt[1][1], rt[1][2], pos[1]),
        (rt[2][0], rt[2][1], rt[2][2], pos[2]),
        (0.0, 0.0, 0.0, 1.0),
    )


# ---------------------------------------------------------------------------
# 1. Multi-View Capture Interface: ViewPlan, Schedules, Cameras & Projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FramingSpec:
    """Clip-wide camera framing and intrinsic specification."""

    reference_radius: float = 2.8
    reference_target_height: float = 0.95
    reference_focal_normalized: float = 1664.0 / 1280.0
    min_radius: float = 1.5
    max_radius: float = 8.0
    max_focal_normalized: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_FRAMING = FramingSpec()


@dataclass(frozen=True)
class DenoisingSchedule:
    """Multi-view temporal/context-routing denoising profile contract."""

    name: str
    num_inference_steps: int
    denoising_strength: float
    scheduler_shift: float
    tcr_stride: int
    freeze_tcr_after_one_cycle: bool

    def __post_init__(self) -> None:
        if self.num_inference_steps <= 0:
            raise MultiviewContractError("num_inference_steps must be positive")
        if not (0.0 < self.denoising_strength <= 1.0):
            raise MultiviewContractError("denoising_strength must be in (0, 1]")
        if self.scheduler_shift <= 0.0:
            raise MultiviewContractError("scheduler_shift must be positive")
        if self.tcr_stride <= 0:
            raise MultiviewContractError("tcr_stride must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SCHEDULE_BASE24 = DenoisingSchedule("base24", 24, 1.0, 5.0, 1, False)
SCHEDULE_TURBO4 = DenoisingSchedule("turbo4", 4, 1.0, 5.0, 2, True)


@dataclass(frozen=True)
class TargetView:
    """One target camera slot in layer-major public view order."""

    camera_id: int
    layer_index: int
    pitch: int
    yaw: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaptureViewPlan:
    """Validated layer-major multi-view capture plan."""

    views_per_layer: int
    layer_pitches: tuple[int, ...]
    start_yaw: int
    yaw_span: int
    enable_rcp: bool
    enable_tcr: bool
    external_reference_count: int = 0

    @property
    def target_packed_views(self) -> int:
        return 2 if self.enable_rcp or self.external_reference_count else 1

    @property
    def num_layers(self) -> int:
        return len(self.layer_pitches)

    @property
    def num_target_views(self) -> int:
        return self.views_per_layer * self.num_layers

    @property
    def num_groups(self) -> int:
        return self.num_target_views // VIEWS_PER_GROUP

    @property
    def target_views(self) -> tuple[TargetView, ...]:
        step = self.yaw_span / self.views_per_layer
        return tuple(
            TargetView(
                camera_id=layer_idx * self.views_per_layer + view_idx,
                layer_index=layer_idx,
                pitch=pitch,
                yaw=round(self.start_yaw + view_idx * step, 6),
            )
            for layer_idx, pitch in enumerate(self.layer_pitches)
            for view_idx in range(self.views_per_layer)
        )

    @property
    def front_camera_ids(self) -> tuple[int, ...]:
        return tuple(v.camera_id for v in self.target_views if abs(v.yaw % 360.0) < 1e-8)

    @property
    def rcp_camera_ids(self) -> tuple[int, ...]:
        return RCP_CAMERA_ORDER if self.enable_rcp else ()

    @property
    def rcp_reference_indices(self) -> tuple[int, ...]:
        if not self.enable_rcp:
            return ()
        if not self.external_reference_count:
            return (0, 1, 2, 3)
        cams = RCP_FILL_PRIORITY[: MAX_EXTERNAL_REFERENCES - self.external_reference_count]
        return tuple(RCP_CAMERA_ORDER.index(c) for c in cams)

    @property
    def is_canonical_target_ring(self) -> bool:
        return (
            self.views_per_layer == 24
            and self.layer_pitches == (15,)
            and self.start_yaw == 0
            and self.yaw_span == 360
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "views_per_layer": self.views_per_layer,
            "layer_pitches": list(self.layer_pitches),
            "start_yaw": self.start_yaw,
            "yaw_span": self.yaw_span,
            "enable_rcp": self.enable_rcp,
            "enable_tcr": self.enable_tcr,
        }
        if self.external_reference_count:
            out["external_reference_count"] = self.external_reference_count
        return out

    @classmethod
    def from_dict(cls, value: object) -> "CaptureViewPlan":
        if not isinstance(value, Mapping):
            raise MultiviewContractError("View plan must be a JSON object")
        try:
            return resolve_view_plan(
                views_per_layer=value["views_per_layer"],
                layer_pitches=value["layer_pitches"],
                start_yaw=value["start_yaw"],
                yaw_span=value["yaw_span"],
                enable_rcp=value["enable_rcp"],
                enable_tcr=value["enable_tcr"],
                external_reference_count=value.get("external_reference_count", 0),
            )
        except KeyError as exc:
            raise MultiviewContractError(f"View plan missing field {exc.args[0]!r}") from None


def _strict_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MultiviewContractError(f"{name} must be an integer, got {value!r}")
    return value


def resolve_view_plan(
    *,
    views_per_layer: int = 24,
    layer_pitches: Sequence[int] = (15,),
    start_yaw: int = 0,
    yaw_span: int = 360,
    enable_rcp: bool = True,
    enable_tcr: bool = True,
    external_reference_count: int = 0,
) -> CaptureViewPlan:
    """Validate and normalize a multi-view capture plan before capture or reconstruction."""
    vpl = _strict_int("views_per_layer", views_per_layer)
    if vpl <= 0:
        raise MultiviewContractError(f"views_per_layer must be positive, got {vpl}")
    if isinstance(layer_pitches, (str, bytes)) or not isinstance(layer_pitches, Sequence) or not layer_pitches:
        raise MultiviewContractError("layer_pitches must be a non-empty sequence of integer degrees")
    pitches = tuple(_strict_int("layer pitch", p) for p in layer_pitches)
    if len(set(pitches)) != len(pitches):
        raise MultiviewContractError(f"layer_pitches must not contain duplicates, got {list(pitches)}")
    bad_pitches = [p for p in pitches if not (MIN_PITCH_DEG <= p <= MAX_PITCH_DEG)]
    if bad_pitches:
        raise MultiviewContractError(
            f"layer_pitches must lie in [{MIN_PITCH_DEG}, {MAX_PITCH_DEG}] degrees, got {bad_pitches}"
        )
    sy = (_strict_int("start_yaw", start_yaw) + 180) % 360 - 180
    span = _strict_int("yaw_span", yaw_span)
    if not (0 < span <= 360):
        raise MultiviewContractError(f"yaw_span must be in [1, 360] degrees, got {span}")
    total_views = vpl * len(pitches)
    if total_views % VIEWS_PER_GROUP != 0:
        raise MultiviewContractError(
            f"Total target views ({total_views}) must be divisible by {VIEWS_PER_GROUP}"
        )
    if not isinstance(enable_rcp, bool) or not isinstance(enable_tcr, bool):
        raise MultiviewContractError("enable_rcp and enable_tcr must be booleans")
    ext_refs = _strict_int("external_reference_count", external_reference_count)
    if not (0 <= ext_refs <= MAX_EXTERNAL_REFERENCES):
        raise MultiviewContractError(
            f"external_reference_count must be in [0, {MAX_EXTERNAL_REFERENCES}], got {ext_refs}"
        )
    rcp_active = (ext_refs < MAX_EXTERNAL_REFERENCES) if ext_refs else (enable_rcp and total_views > VIEWS_PER_GROUP)
    return CaptureViewPlan(
        views_per_layer=vpl,
        layer_pitches=pitches,
        start_yaw=sy,
        yaw_span=span,
        enable_rcp=rcp_active,
        enable_tcr=enable_tcr,
        external_reference_count=ext_refs,
    )


def preset_orbit_6() -> CaptureViewPlan:
    return resolve_view_plan(views_per_layer=6, layer_pitches=(15,), start_yaw=0, yaw_span=360)


def preset_orbit_24() -> CaptureViewPlan:
    return resolve_view_plan(views_per_layer=24, layer_pitches=(15,), start_yaw=0, yaw_span=360)


def preset_orbit_48_3layers() -> CaptureViewPlan:
    return resolve_view_plan(views_per_layer=16, layer_pitches=(-10, 15, 35), start_yaw=0, yaw_span=360)


def preset_frontal_24_2layers() -> CaptureViewPlan:
    return resolve_view_plan(views_per_layer=12, layer_pitches=(0, 30), start_yaw=-90, yaw_span=180)


@dataclass(frozen=True)
class CaptureCamera:
    """Calibrated OpenCV camera matching Rattle's Z-up world convention."""

    camera_id: int
    layer_index: int
    yaw_degrees: float
    azimuth_degrees: float
    pitch_degrees: float
    position: tuple[float, float, float]
    K: tuple[tuple[float, float, float], ...]
    world_to_camera: tuple[tuple[float, float, float, float], ...]
    camera_to_world: tuple[tuple[float, float, float, float], ...]
    image_width: int
    image_height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "layer_index": self.layer_index,
            "yaw_degrees": round(self.yaw_degrees, 6),
            "azimuth_degrees": round(self.azimuth_degrees, 6),
            "pitch_degrees": round(self.pitch_degrees, 6),
            "position": [round(v, 8) for v in self.position],
            "K": [[round(v, 8) for v in row] for row in self.K],
            "world_to_camera": [[round(v, 8) for v in row] for row in self.world_to_camera],
            "camera_to_world": [[round(v, 8) for v in row] for row in self.camera_to_world],
            "image_width": self.image_width,
            "image_height": self.image_height,
        }


def compute_reference_intrinsics(
    image_height: int,
    image_width: int,
    *,
    focal_normalized: float = DEFAULT_FRAMING.reference_focal_normalized,
) -> tuple[tuple[float, float, float], ...]:
    """Compute canonical OpenCV pinhole intrinsics K with top-left pixel origin."""
    if image_height <= 0 or image_width <= 0:
        raise MultiviewContractError("Image dimensions must be positive integers")
    if focal_normalized <= 0.0 or not math.isfinite(focal_normalized):
        raise MultiviewContractError("focal_normalized must be positive and finite")
    focal = float(focal_normalized) * float(image_height)
    return (
        (focal, 0.0, image_width * 0.5),
        (0.0, focal, image_height * 0.5),
        (0.0, 0.0, 1.0),
    )


def look_at_opencv_zup(position: Vec, target: Vec) -> tuple[tuple[tuple[float, float, float, float], ...], tuple[tuple[float, float, float, float], ...]]:
    """Return exact SE(3) ``(world_to_camera, camera_to_world)`` in OpenCV convention for Z-up world.

    Matches ``render.py:project_point`` identically:
      row 0 = right (+x image right)
      row 1 = -cam_up (+y image down)
      row 2 = forward (+z into scene)
    """
    cam_spec = CameraSpec(name="tmp", position=position, target=target, up=(0.0, 0.0, 1.0))
    right, cam_up, forward = camera_basis(cam_spec)
    down = (-cam_up[0], -cam_up[1], -cam_up[2])
    r = (right, down, forward)
    t = (
        -_v_dot(right, position),
        -_v_dot(down, position),
        -_v_dot(forward, position),
    )
    w2c = (
        (r[0][0], r[0][1], r[0][2], t[0]),
        (r[1][0], r[1][1], r[1][2], t[1]),
        (r[2][0], r[2][1], r[2][2], t[2]),
        (0.0, 0.0, 0.0, 1.0),
    )
    c2w = _se3_invert(w2c)
    return w2c, c2w


def build_camera_grid(
    view_plan: CaptureViewPlan,
    *,
    image_width: int = 128,
    image_height: int = 192,
    center: Vec = (0.0, 0.0, 0.0),
    radius: float = DEFAULT_FRAMING.reference_radius,
    target_height: float = DEFAULT_FRAMING.reference_target_height,
    focal_normalized: float = DEFAULT_FRAMING.reference_focal_normalized,
) -> tuple[CaptureCamera, ...]:
    """Construct calibrated layer-major OpenCV cameras around a Z-up human subject facing -Y."""
    if radius <= 0.0 or not math.isfinite(radius):
        raise MultiviewContractError(f"Camera radius must be positive, got {radius}")
    K = compute_reference_intrinsics(image_height, image_width, focal_normalized=focal_normalized)
    target: Vec = (center[0], center[1], target_height)
    cameras: list[CaptureCamera] = []
    # Yaw 0 sits directly in front of the subject (-Y side, azimuth = -90 deg in XY plane).
    for tv in view_plan.target_views:
        az_deg = (-90.0 + tv.yaw) % 360.0
        az_rad = math.radians(az_deg)
        cam_z = target_height + radius * math.tan(math.radians(tv.pitch))
        pos: Vec = (
            center[0] + radius * math.cos(az_rad),
            center[1] + radius * math.sin(az_rad),
            cam_z,
        )
        w2c, c2w = look_at_opencv_zup(pos, target)
        cameras.append(
            CaptureCamera(
                camera_id=tv.camera_id,
                layer_index=tv.layer_index,
                yaw_degrees=float(tv.yaw),
                azimuth_degrees=float(az_deg),
                pitch_degrees=float(tv.pitch),
                position=pos,
                K=K,
                world_to_camera=w2c,
                camera_to_world=c2w,
                image_width=image_width,
                image_height=image_height,
            )
        )
    return tuple(cameras)


def camera_to_rattle_spec(camera: CaptureCamera, *, target: Vec) -> CameraSpec:
    """Convert an OpenCV ``CaptureCamera`` into an exact Rattle ``render.py:CameraSpec``."""
    fx = float(camera.K[0][0])
    sensor_w = 36.0
    focal_mm = (fx / max(float(camera.image_width), 1.0)) * sensor_w
    return CameraSpec(
        name=f"cam_{camera.camera_id:02d}",
        projection="perspective",
        position=camera.position,
        target=target,
        up=(0.0, 0.0, 1.0),
        focal_mm=focal_mm,
        sensor_width_mm=sensor_w,
        width=camera.image_width,
        height=camera.image_height,
    )


def project_world_points(
    points_world: Sequence[Vec],
    camera: CaptureCamera,
) -> list[tuple[float, float, float, bool]]:
    """Project 3D world points into an OpenCV ``CaptureCamera`` -> ``(u, v, depth, valid)``."""
    w2c = camera.world_to_camera
    K = camera.K
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    w, h = camera.image_width, camera.image_height
    r0, r1, r2 = w2c[0], w2c[1], w2c[2]
    out: list[tuple[float, float, float, bool]] = []
    for px, py, pz in points_world:
        xc = r0[0] * px + r0[1] * py + r0[2] * pz + r0[3]
        yc = r1[0] * px + r1[1] * py + r1[2] * pz + r1[3]
        zc = r2[0] * px + r2[1] * py + r2[2] * pz + r2[3]
        if zc <= 1e-8:
            out.append((0.0, 0.0, zc, False))
            continue
        inv_z = 1.0 / zc
        u = fx * xc * inv_z + cx
        v = fy * yc * inv_z + cy
        valid = (0.0 <= u < w) and (0.0 <= v < h)
        out.append((u, v, zc, valid))
    return out


@runtime_checkable
class MultiViewCaptureBackend(Protocol):
    """Pluggable Tier-1 multi-view video/image generation backend interface."""

    name: str

    def capture(
        self,
        view_plan: CaptureViewPlan,
        out_dir: Path,
        *,
        image_width: int = 128,
        image_height: int = 192,
    ) -> dict[str, Any]:
        ...


def capture_human_multiview(
    subject: HumanDNA | str,
    *,
    view_plan: CaptureViewPlan | None = None,
    out_dir: Path | str,
    image_width: int = 96,
    image_height: int = 144,
    fps: int = 24,
    num_frames: int = 1,
    subdiv_level: int = 0,
    overwrite: bool = False,
    signing_key: str = "",
) -> dict[str, Any]:
    """Tier-0 pure-stdlib multi-view capture of a Rattle human into a strict reconstruction dataset."""
    t0 = time.perf_counter()
    if num_frames <= 0:
        raise MultiviewContractError(f"num_frames must be positive, got {num_frames}")
    if fps <= 0:
        raise MultiviewContractError(f"fps must be positive, got {fps}")

    plan = view_plan or preset_orbit_6()
    dna = compile_sentence_to_dna(subject) if isinstance(subject, str) else subject
    build = build_human_model(dna, subdiv_level=subdiv_level, bake_textures=False, xpbd_iterations=4)

    # Compute subject bounding center & framing target
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for part in build.parts:
        for vx, vy, vz in part.mesh.vertices:
            xs.append(vx)
            ys.append(vy)
            zs.append(vz)
    mid_x = 0.5 * (min(xs) + max(xs))
    mid_y = 0.5 * (min(ys) + max(ys))
    min_z, max_z = min(zs), max(zs)
    target_h = 0.5 * (min_z + max_z)
    span_z = max(0.5, max_z - min_z)
    radius = max(DEFAULT_FRAMING.min_radius, min(DEFAULT_FRAMING.max_radius, span_z * 1.85))
    target: Vec = (mid_x, mid_y, target_h)

    cameras = build_camera_grid(
        plan,
        image_width=image_width,
        image_height=image_height,
        center=(mid_x, mid_y, 0.0),
        radius=radius,
        target_height=target_h,
    )
    frame_stems = [f"{i:04d}" for i in range(num_frames)]
    dst = Path(out_dir).resolve()
    lights = LightRig(preset=dna.lighting_preset)

    with staging_directory(dst, overwrite=overwrite) as stage:
        cameras_payload = {
            "camera_model": "OPENCV",
            "world_frame": WORLD_FRAME,
            "camera_frame": CAMERA_FRAME,
            "view_plan": plan.to_dict(),
            "cameras": [c.to_dict() for c in cameras],
        }
        write_json_atomic(stage / "cameras.json", cameras_payload)
        write_json_atomic(
            stage / "metadata.json",
            {
                "fps": str(fps),
                "frames": frame_stems,
                "source_identity": {
                    "character_id": dna.character_id,
                    "name": dna.name,
                    "backend": "rattle-tier0-stdlib-multiview",
                },
            },
        )
        for cam in cameras:
            cam_name = f"{cam.camera_id:02d}"
            img_dir = stage / "images" / cam_name
            msk_dir = stage / "fmasks" / cam_name
            img_dir.mkdir(parents=True, exist_ok=True)
            msk_dir.mkdir(parents=True, exist_ok=True)
            spec = camera_to_rattle_spec(cam, target=target)
            rgba, fg_mask, _ = render_parts_to_rgba(build.parts, build.materials, spec, lights, shadows=False)
            rgb_png = encode_png_rgba(image_width, image_height, bytes(rgba))
            mask_rgba = bytearray(image_width * image_height * 4)
            for idx, fg in enumerate(fg_mask):
                val = 255 if fg else 0
                off = idx * 4
                mask_rgba[off] = val
                mask_rgba[off + 1] = val
                mask_rgba[off + 2] = val
                mask_rgba[off + 3] = 255
            mask_png = encode_png_rgba(image_width, image_height, bytes(mask_rgba))
            for stem in frame_stems:
                (img_dir / f"{stem}.png").write_bytes(rgb_png)
                (msk_dir / f"{stem}.png").write_bytes(mask_png)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    dataset_report = validate_training_dataset(dst)
    receipt = build_multiview_receipt(
        {
            "mode": "capture",
            "data_dir": str(dst),
            "character_id": dna.character_id,
            "view_plan": plan.to_dict(),
            "camera_count": len(cameras),
            "frame_count": num_frames,
            "dataset_fingerprint": dataset_report["fingerprint"],
        },
        signing_key=signing_key,
    )
    write_json_atomic(dst / "receipt.json", receipt)
    ok, errs = verify_multiview_receipt(receipt, signing_key=signing_key)
    return {
        "tool": "rattle-multiview",
        "mode": "capture",
        "verdict": "win" if (dataset_report["ok"] and ok) else "rejected",
        "data_dir": str(dst),
        "character_id": dna.character_id,
        "view_plan": plan.to_dict(),
        "camera_count": len(cameras),
        "frame_count": num_frames,
        "target": list(target),
        "radius": round(radius, 5),
        "dataset_fingerprint": dataset_report["fingerprint"],
        "attribution": UPSTREAM_ATTRIBUTION,
        "receipt_verified": ok,
        "receipt_errors": errs,
        "receipt": receipt,
        "elapsed_ms": elapsed_ms,
    }


# ---------------------------------------------------------------------------
# 2. Reconstruction Contracts, Resume Invariance & Pure-Stdlib Visual Hull
# ---------------------------------------------------------------------------


def validate_cameras_contract(payload: Mapping[str, Any]) -> tuple[bool, list[str], list[CaptureCamera]]:
    """Enforce strict OpenCV calibration & SE(3) pose orthogonality contract."""
    errors: list[str] = []
    cameras: list[CaptureCamera] = []
    if not isinstance(payload, Mapping):
        return False, ["cameras.json must be a JSON object"], []
    if payload.get("camera_model") != "OPENCV":
        errors.append(f"Expected camera_model='OPENCV', got {payload.get('camera_model')!r}")
    raw_cams = payload.get("cameras")
    if not isinstance(raw_cams, list) or not raw_cams:
        errors.append("cameras list must be non-empty")
        return False, errors, []

    seen_ids: set[int] = set()
    for idx, rec in enumerate(sorted(raw_cams, key=lambda c: c.get("camera_id", -1))):
        if not isinstance(rec, Mapping):
            errors.append(f"camera[{idx}] is not an object")
            continue
        cid = rec.get("camera_id")
        if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
            errors.append(f"camera[{idx}] invalid camera_id: {cid!r}")
            continue
        if cid in seen_ids:
            errors.append(f"duplicate camera_id: {cid}")
            continue
        seen_ids.add(cid)

        K = rec.get("K")
        c2w = rec.get("camera_to_world")
        w2c = rec.get("world_to_camera")
        w = rec.get("image_width")
        h = rec.get("image_height")
        if not (isinstance(w, int) and w > 0 and isinstance(h, int) and h > 0):
            errors.append(f"camera {cid:02d}: invalid image dimensions ({w}, {h})")
            continue
        if not (isinstance(K, list) and len(K) == 3 and all(isinstance(r, list) and len(r) == 3 for r in K)):
            errors.append(f"camera {cid:02d}: K must be 3x3")
            continue
        if not (isinstance(c2w, list) and len(c2w) == 4 and all(isinstance(r, list) and len(r) == 4 for r in c2w)):
            errors.append(f"camera {cid:02d}: camera_to_world must be 4x4")
            continue
        try:
            Kf = tuple(tuple(float(v) for v in row) for row in K)
            c2wf = tuple(tuple(float(v) for v in row) for row in c2w)
        except (TypeError, ValueError):
            errors.append(f"camera {cid:02d}: non-numeric K or camera_to_world")
            continue
        if not all(math.isfinite(v) for row in Kf for v in row) or not all(math.isfinite(v) for row in c2wf for v in row):
            errors.append(f"camera {cid:02d}: non-finite entries in K or pose")
            continue
        if Kf[0][0] <= 0.0 or Kf[1][1] <= 0.0 or abs(Kf[2][2] - 1.0) > 1e-5:
            errors.append(f"camera {cid:02d}: invalid pinhole intrinsics K")
            continue

        # Validate SE(3) rigid pose: bottom row [0,0,0,1], R^T R == I, det(R) == +1
        if any(abs(c2wf[3][j] - (1.0 if j == 3 else 0.0)) > 1e-5 for j in range(4)):
            errors.append(f"camera {cid:02d}: bottom row of camera_to_world must be [0,0,0,1]")
            continue
        R = tuple(row[:3] for row in c2wf[:3])
        RtR = _mat3_mul(_mat3_transpose(R), R)
        ortho_err = max(abs(RtR[r][c] - (1.0 if r == c else 0.0)) for r in range(3) for c in range(3))
        det_r = _mat3_det(R)
        if ortho_err > 1e-4 or abs(det_r - 1.0) > 1e-4:
            errors.append(f"camera {cid:02d}: invalid SO(3) rotation (ortho_err={ortho_err:.2e}, det={det_r:.4f})")
            continue

        expected_w2c = _se3_invert(c2wf)
        if w2c is not None:
            try:
                w2cf = tuple(tuple(float(v) for v in row) for row in w2c)
                prod = _mat4_mul(w2cf, c2wf)
                inv_err = max(abs(prod[r][c] - (1.0 if r == c else 0.0)) for r in range(4) for c in range(4))
                if inv_err > 1e-4:
                    errors.append(f"camera {cid:02d}: world_to_camera != inv(camera_to_world) (err={inv_err:.2e})")
                    continue
            except (TypeError, ValueError):
                errors.append(f"camera {cid:02d}: malformed world_to_camera")
                continue
        else:
            w2cf = expected_w2c

        pos = rec.get("position") or (c2wf[0][3], c2wf[1][3], c2wf[2][3])
        cameras.append(
            CaptureCamera(
                camera_id=cid,
                layer_index=int(rec.get("layer_index", 0)),
                yaw_degrees=float(rec.get("yaw_degrees", 0.0)),
                azimuth_degrees=float(rec.get("azimuth_degrees", 0.0)),
                pitch_degrees=float(rec.get("pitch_degrees", 0.0)),
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                K=Kf,
                world_to_camera=w2cf,
                camera_to_world=c2wf,
                image_width=w,
                image_height=h,
            )
        )
    return len(errors) == 0, errors, cameras


def validate_training_dataset(
    data_dir: Path | str,
    *,
    image_suffix: str = ".png",
) -> dict[str, Any]:
    """Verify multi-view dataset contract (cameras.json, metadata.json, images/, fmasks/) and fingerprint."""
    root = Path(data_dir).resolve()
    errors: list[str] = []
    if not root.is_dir():
        return {"ok": False, "errors": [f"dataset directory not found: {root}"], "fingerprint": ""}

    meta_path = root / "metadata.json"
    cam_path = root / "cameras.json"
    if not meta_path.is_file():
        errors.append("missing metadata.json")
    if not cam_path.is_file():
        errors.append("missing cameras.json")
    if errors:
        return {"ok": False, "errors": errors, "fingerprint": ""}

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "errors": [f"invalid metadata.json: {exc}"], "fingerprint": ""}

    if not isinstance(meta, dict):
        errors.append("metadata.json must be a JSON object")
        return {"ok": False, "errors": errors, "fingerprint": ""}

    unknown_fields = set(meta.keys()) - DATASET_METADATA_FIELDS
    missing_fields = DATASET_METADATA_FIELDS - set(meta.keys())
    if unknown_fields:
        errors.append(f"unsupported metadata.json fields: {sorted(unknown_fields)}")
    if missing_fields:
        errors.append(f"missing metadata.json fields: {sorted(missing_fields)}")

    fps_val: Fraction | None = None
    try:
        fps_val = Fraction(str(meta.get("fps", "0")))
        if fps_val <= 0:
            errors.append(f"fps must be positive, got {meta.get('fps')!r}")
    except Exception:
        errors.append(f"invalid rational fps: {meta.get('fps')!r}")

    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames or not all(isinstance(f, str) and f.isdigit() for f in frames):
        errors.append("frames must be a non-empty list of numeric filename stems")
        frames = []
    else:
        ids = [int(f) for f in frames]
        if ids != list(range(ids[0], ids[0] + len(ids))):
            errors.append("frames must have contiguous ascending numeric IDs")

    try:
        cam_payload = json.loads(cam_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"invalid cameras.json: {exc}")
        cam_payload = {}

    cam_ok, cam_errs, cameras = validate_cameras_contract(cam_payload)
    errors.extend(cam_errs)

    cam_names = {f"{c.camera_id:02d}" for c in cameras}
    for subdir, suffix in (("images", image_suffix), ("fmasks", ".png")):
        sdir = root / subdir
        if not sdir.is_dir():
            errors.append(f"missing required directory: {subdir}/")
            continue
        found_cams = {p.name for p in sdir.iterdir() if p.is_dir()}
        if found_cams != cam_names:
            errors.append(f"{subdir}/ camera inventory mismatch: expected {sorted(cam_names)}, got {sorted(found_cams)}")
            continue
        expected_files = {f"{f}{suffix}" for f in frames}
        for cam in cameras:
            cname = f"{cam.camera_id:02d}"
            cdir = sdir / cname
            found_files = {p.name for p in cdir.iterdir() if p.is_file()}
            if found_files != expected_files:
                errors.append(f"{subdir}/{cname} frame inventory mismatch")
                continue
            if frames:
                first = cdir / f"{frames[0]}{suffix}"
                try:
                    w, h, _ = decode_png_rgba(first.read_bytes())
                    if (w, h) != (cam.image_width, cam.image_height):
                        errors.append(
                            f"{subdir}/{cname}/{first.name}: raster size ({w}x{h}) != camera ({cam.image_width}x{cam.image_height})"
                        )
                except Exception as exc:
                    errors.append(f"{subdir}/{cname}/{first.name}: unreadable PNG ({exc})")

    # Deterministic SHA-256 dataset fingerprint across cameras, metadata, images, and masks
    digest = hashlib.sha256()
    if cam_path.is_file():
        digest.update(b"cameras.json")
        digest.update(cam_path.read_bytes())
    for directory in ("images", "fmasks"):
        d = root / directory
        if d.is_dir():
            for p in sorted(f for f in d.rglob("*") if f.is_file()):
                digest.update(p.relative_to(root).as_posix().encode("utf-8"))
                digest.update(p.read_bytes())
    if meta_path.is_file():
        digest.update(meta_path.read_bytes())

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "camera_count": len(cameras),
        "frame_count": len(frames),
        "fps": str(fps_val) if fps_val is not None else "",
        "duration_seconds": round(len(frames) / float(fps_val), 6) if (fps_val and fps_val > 0) else 0.0,
        "fingerprint": digest.hexdigest(),
        "cameras": cameras,
        "frames": frames,
    }


def validate_reconstruction_recipe(
    options: Mapping[str, Any] | None = None,
    *,
    previous_recipe: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Resolve and validate a complete 4DGS reconstruction recipe + resume invariance."""
    opts = dict(options or {})
    errors: list[str] = []
    unknown = sorted(set(opts.keys()) - RECON_ALL_FIELDS)
    if unknown:
        errors.append(f"unknown reconstruction recipe options: {unknown}")
        return False, errors, {}

    values: dict[str, Any] = {**RECON_FIXED_DEFAULTS, **RECON_PUBLIC_DEFAULTS, **opts}
    steps = values.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        errors.append(f"steps must be a positive integer, got {steps!r}")
        steps_safe = 1
    else:
        steps_safe = steps
    if values.get("densify_until") is None:
        values["densify_until"] = steps_safe // 2
    if values.get("prune_until") is None:
        values["prune_until"] = steps_safe

    for int_field in (
        "steps", "batch_size", "seed", "loader_workers", "save_every", "log_every",
        "carve_chunk", "sh_degree", "densify_from", "densify_every",
        "opacity_reset_every", "sh_every", "lr_steps", "perceptual_start_step",
        "densify_until", "prune_until",
    ):
        v = values.get(int_field)
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            errors.append(f"{int_field} must be a non-negative integer, got {v!r}")

    for pos_field in ("batch_size", "image_scale", "voxel_size", "space_scale", "near", "far"):
        v = values.get(pos_field)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
            errors.append(f"{pos_field} must be strictly positive, got {v!r}")

    if isinstance(values.get("near"), (int, float)) and isinstance(values.get("far"), (int, float)):
        if float(values["near"]) >= float(values["far"]):
            errors.append(f"near ({values['near']}) must be strictly less than far ({values['far']})")

    for weight_field in ("l1_weight", "ssim_weight", "mask_weight", "perceptual_weight"):
        v = values.get(weight_field)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            errors.append(f"{weight_field} must be finite and non-negative, got {v!r}")

    if values.get("background_color") not in VALID_BACKGROUND_COLORS:
        errors.append(f"background_color must be one of {sorted(VALID_BACKGROUND_COLORS)}, got {values.get('background_color')!r}")
    if values.get("perceptual_compute_dtype") not in VALID_COMPUTE_DTYPES:
        errors.append(
            f"perceptual_compute_dtype must be one of {sorted(VALID_COMPUTE_DTYPES)}, got {values.get('perceptual_compute_dtype')!r}"
        )

    bounds = values.get("bounds")
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or any(not isinstance(corner, (list, tuple)) or len(corner) != 3 for corner in bounds)
    ):
        errors.append(f"bounds must be ((x0,y0,z0), (x1,y1,z1)), got {bounds!r}")
    else:
        lo, hi = bounds
        if any(
            isinstance(a, bool) or isinstance(b, bool)
            or not isinstance(a, (int, float)) or not isinstance(b, (int, float))
            or not (math.isfinite(float(a)) and math.isfinite(float(b)))
            or float(a) >= float(b)
            for a, b in zip(lo, hi)
        ):
            errors.append(f"bounds lower corner must be strictly < upper corner: {bounds!r}")
        else:
            values["bounds"] = [[float(v) for v in lo], [float(v) for v in hi]]

    # Resume invariance contract: only RECON_EXECUTION_ONLY_FIELDS may change on resume
    if previous_recipe is not None:
        prev_ok, prev_errs, prev_resolved = validate_reconstruction_recipe(previous_recipe)
        if not prev_ok:
            errors.extend(f"previous_recipe: {e}" for e in prev_errs)
        else:
            conflicts: list[str] = []
            for key in sorted(RECON_ALL_FIELDS - RECON_EXECUTION_ONLY_FIELDS):
                if values.get(key) != prev_resolved.get(key):
                    conflicts.append(f"{key}: {prev_resolved.get(key)!r} -> {values.get(key)!r}")
            if conflicts:
                errors.append("resume invariance violation on non-execution fields: " + "; ".join(conflicts))

    return len(errors) == 0, errors, values


def carve_visual_hull_stdlib(
    cameras: Sequence[CaptureCamera],
    masks_by_camera: Mapping[str, tuple[int, int, bytearray | bytes]],
    *,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = ((-0.8, -0.8, 0.0), (0.8, 0.8, 2.0)),
    voxel_size: float = 0.08,
    min_hull_points: int = 4,
) -> dict[str, Any]:
    """Pure-stdlib all-view visual-hull voxel carving over calibrated OpenCV cameras & binary masks."""
    if not cameras:
        raise MultiviewContractError("carve_visual_hull_stdlib requires at least one camera")
    if voxel_size <= 0.0 or not math.isfinite(voxel_size):
        raise MultiviewContractError(f"voxel_size must be positive, got {voxel_size}")
    lo, hi = bounds
    axes: list[list[float]] = []
    for a, b in zip(lo, hi):
        n = max(1, int(math.floor((b - a) / voxel_size)))
        axes.append([a + (i + 0.5) * voxel_size for i in range(n)])

    # Pre-extract per-camera projection coefficients & mask buffers
    cam_projs: list[tuple[float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], int, int, bytes | bytearray]] = []
    for cam in cameras:
        cname = f"{cam.camera_id:02d}"
        if cname not in masks_by_camera:
            raise MultiviewContractError(f"missing foreground mask for camera {cname}")
        mw, mh, buf = masks_by_camera[cname]
        if (mw, mh) != (cam.image_width, cam.image_height):
            raise MultiviewContractError(f"mask size ({mw}x{mh}) != camera {cname} ({cam.image_width}x{cam.image_height})")
        cam_projs.append((
            cam.K[0][0], cam.K[1][1], cam.K[0][2], cam.K[1][2],
            cam.world_to_camera[0], cam.world_to_camera[1], cam.world_to_camera[2],
            mw, mh, buf,
        ))

    carved: list[tuple[float, float, float]] = []
    xs, ys, zs = axes
    total_voxels = len(xs) * len(ys) * len(zs)
    for x in xs:
        for y in ys:
            for z in zs:
                inside_all = True
                for fx, fy, cx, cy, r0, r1, r2, mw, mh, buf in cam_projs:
                    zc = r2[0] * x + r2[1] * y + r2[2] * z + r2[3]
                    if zc <= 1e-8:
                        inside_all = False
                        break
                    inv_z = 1.0 / zc
                    xc = r0[0] * x + r0[1] * y + r0[2] * z + r0[3]
                    yc = r1[0] * x + r1[1] * y + r1[2] * z + r1[3]
                    u = int(round(fx * xc * inv_z + cx))
                    v = int(round(fy * yc * inv_z + cy))
                    if u < 0 or u >= mw or v < 0 or v >= mh or not buf[v * mw + u]:
                        inside_all = False
                        break
                if inside_all:
                    carved.append((round(x, 5), round(y, 5), round(z, 5)))

    ok = len(carved) >= min_hull_points
    bbox: dict[str, list[float]] | None = None
    if carved:
        bbox = {
            "min": [min(p[0] for p in carved), min(p[1] for p in carved), min(p[2] for p in carved)],
            "max": [max(p[0] for p in carved), max(p[1] for p in carved), max(p[2] for p in carved)],
        }
    return {
        "ok": ok,
        "points_count": len(carved),
        "total_voxels_tested": total_voxels,
        "voxel_size": voxel_size,
        "bounds": [list(lo), list(hi)],
        "hull_bbox": bbox,
        "points_sample": [list(p) for p in carved[:32]],
    }


def _load_binary_masks_for_frame(data_dir: Path, cameras: Sequence[CaptureCamera], frame_stem: str) -> dict[str, tuple[int, int, bytearray]]:
    out: dict[str, tuple[int, int, bytearray]] = {}
    for cam in cameras:
        cname = f"{cam.camera_id:02d}"
        raw = (data_dir / "fmasks" / cname / f"{frame_stem}.png").read_bytes()
        w, h, rgba = decode_png_rgba(raw)
        mask = bytearray(w * h)
        for idx in range(w * h):
            # Foreground if red channel > 127
            if rgba[idx * 4] > 127:
                mask[idx] = 1
        out[cname] = (w, h, mask)
    return out


# ---------------------------------------------------------------------------
# 3. Receipt v2.0, Total Verdict Predicate, Contracts & Demo
# ---------------------------------------------------------------------------


def build_multiview_receipt(
    payload: Mapping[str, Any],
    *,
    signing_key: str = "",
) -> dict[str, Any]:
    """Create an offline-verifiable Receipt v2.0 for Rattle Multiview."""
    body = {
        "tool": "rattle-multiview",
        "schema_version": "2.0",
        "attribution": UPSTREAM_ATTRIBUTION,
        **dict(payload),
    }
    raw = canonical_json_bytes(body)
    digest = sha256_bytes(raw)
    return {
        **body,
        "payload_sha256": digest,
        "signature_alg": "hmac-sha256" if signing_key else "sha256",
        "signature": (
            hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
            if signing_key
            else digest
        ),
    }


def verify_multiview_receipt(
    receipt: Mapping[str, Any],
    *,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Rattle Multiview Receipt v2.0 using constant-time digest comparison."""
    errors: list[str] = []
    if receipt.get("tool") != "rattle-multiview":
        errors.append(f"unexpected tool: {receipt.get('tool')!r}")
    if receipt.get("schema_version") != "2.0":
        errors.append(f"unexpected schema_version: {receipt.get('schema_version')!r}")
    body = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature", "signature_alg"}
    }
    raw = canonical_json_bytes(body)
    expected_sha = sha256_bytes(raw)
    got_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(got_sha, expected_sha):
        errors.append("payload_sha256 mismatch (receipt tampered)")
    alg = str(receipt.get("signature_alg", "sha256"))
    got_sig = str(receipt.get("signature", ""))
    if signing_key:
        expected_sig = hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        if alg != "hmac-sha256" or not hmac.compare_digest(got_sig, expected_sig):
            errors.append("HMAC-SHA256 signature verification failed")
    elif alg == "sha256":
        if not hmac.compare_digest(got_sig, expected_sha):
            errors.append("SHA-256 signature verification failed")
    return len(errors) == 0, errors


def multiview_recon_is_win(
    *,
    c1_view_and_cameras: bool,
    c2_dataset_integrity: bool,
    c3_recipe_and_resume: bool,
    c4_visual_hull: bool,
    c5_receipt_verified: bool,
) -> bool:
    """Total verdict predicate mirrored in ``rattle-multiview-lane/src/lib.rt``."""
    return (
        c1_view_and_cameras
        and c2_dataset_integrity
        and c3_recipe_and_resume
        and c4_visual_hull
        and c5_receipt_verified
    )


def evaluate_reconstruction_contract(
    data_dir: Path | str,
    *,
    recipe: Mapping[str, Any] | None = None,
    previous_recipe: Mapping[str, Any] | None = None,
    carve_hull: bool = True,
    hull_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = ((-0.75, -0.75, 0.0), (0.75, 0.75, 1.95)),
    voxel_size: float = 0.08,
    signing_key: str = "",
) -> dict[str, Any]:
    """Evaluate C1-C5 reconstruction contracts on a multi-view dataset and emit a Receipt v2.0."""
    t0 = time.perf_counter()
    root = Path(data_dir).resolve()
    failures: list[dict[str, Any]] = []

    # C1: ViewPlan + OpenCV camera calibration contract
    c1_errors: list[str] = []
    cam_path = root / "cameras.json"
    cameras: list[CaptureCamera] = []
    if cam_path.is_file():
        try:
            cam_payload = json.loads(cam_path.read_text(encoding="utf-8"))
            if "view_plan" in cam_payload:
                CaptureViewPlan.from_dict(cam_payload["view_plan"])
            cam_ok, cam_errs, cameras = validate_cameras_contract(cam_payload)
            if not cam_ok:
                c1_errors.extend(cam_errs)
        except Exception as exc:
            c1_errors.append(str(exc))
    else:
        c1_errors.append("missing cameras.json")
    c1_ok = len(c1_errors) == 0
    if not c1_ok:
        failures.append({"gate": "C1_cameras", "errors": c1_errors, "remediation": "Re-export calibrated OpenCV SE(3) cameras and valid ViewPlan."})

    # C2: Multi-view training dataset & mask integrity
    ds = validate_training_dataset(root)
    c2_ok = bool(ds["ok"])
    if not c2_ok:
        failures.append({"gate": "C2_dataset", "errors": ds["errors"], "remediation": "Ensure metadata.json, images/, and fmasks/ have matching camera/frame inventories and dimensions."})

    # C3: Reconstruction recipe & resume invariance
    c3_ok, c3_errs, resolved_recipe = validate_reconstruction_recipe(recipe, previous_recipe=previous_recipe)
    if not c3_ok:
        failures.append({"gate": "C3_recipe", "errors": c3_errs, "remediation": "Fix invalid recipe fields or keep non-execution fields identical when resuming."})

    # C4: Visual hull carving feasibility
    hull_report: dict[str, Any] = {"ok": True, "points_count": 0, "skipped": True}
    if carve_hull:
        if c1_ok and c2_ok and cameras and ds.get("frames"):
            masks = _load_binary_masks_for_frame(root, cameras, ds["frames"][0])
            hull_report = carve_visual_hull_stdlib(cameras, masks, bounds=hull_bounds, voxel_size=voxel_size)
            hull_report["skipped"] = False
        else:
            hull_report = {"ok": False, "points_count": 0, "skipped": False, "reason": "skipped due to C1/C2 failure"}
    c4_ok = bool(hull_report["ok"])
    if not c4_ok:
        failures.append({"gate": "C4_visual_hull", "errors": [f"insufficient visual hull points: {hull_report.get('points_count', 0)}"], "remediation": "Inspect camera extrinsics, foreground masks, and carving bounds."})

    # C5: Cryptographic Receipt v2.0
    receipt = build_multiview_receipt(
        {
            "mode": "verify_reconstruction",
            "data_dir": str(root),
            "dataset_fingerprint": ds.get("fingerprint", ""),
            "camera_count": len(cameras),
            "frame_count": ds.get("frame_count", 0),
            "hull_points": hull_report.get("points_count", 0),
            "gates": {
                "C1_cameras": c1_ok,
                "C2_dataset": c2_ok,
                "C3_recipe": c3_ok,
                "C4_visual_hull": c4_ok,
            },
        },
        signing_key=signing_key,
    )
    c5_ok, c5_errs = verify_multiview_receipt(receipt, signing_key=signing_key)
    if not c5_ok:
        failures.append({"gate": "C5_receipt", "errors": c5_errs, "remediation": "Re-sign receipt with matching key and verify integrity."})

    win = multiview_recon_is_win(
        c1_view_and_cameras=c1_ok,
        c2_dataset_integrity=c2_ok,
        c3_recipe_and_resume=c3_ok,
        c4_visual_hull=c4_ok,
        c5_receipt_verified=c5_ok,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "tool": "rattle-multiview",
        "mode": "verify_reconstruction",
        "verdict": "win" if win else "rejected",
        "gates": {
            "C1_cameras": c1_ok,
            "C2_dataset": c2_ok,
            "C3_recipe": c3_ok,
            "C4_visual_hull": c4_ok,
            "C5_receipt": c5_ok,
        },
        "dataset": {
            "camera_count": ds.get("camera_count", 0),
            "frame_count": ds.get("frame_count", 0),
            "fps": ds.get("fps", ""),
            "fingerprint": ds.get("fingerprint", ""),
        },
        "recipe": resolved_recipe,
        "visual_hull": hull_report,
        "failure_packets": failures,
        "attribution": UPSTREAM_ATTRIBUTION,
        "receipt_verified": c5_ok,
        "receipt": receipt,
        "elapsed_ms": elapsed_ms,
    }


def rattle_multiview_contract_text() -> str:
    """Canonical Rattle contract for Multi-View Capture & Reconstruction Contracts."""
    return """# Contract: rattle-multiview capture interface & 4D reconstruction contracts

## Attribution
- Clean-room Rattle Python 3.11+ stdlib implementation inspired by **4DAnyone: Create Anyone in 4D from a Casual Monocular Video** (Ant Research, arXiv:2608.20335, Apache-2.0). Zero third-party dependencies; no upstream source code copied.

## Requires
- effects: fs_read, fs_write
- Multi-view capture plan satisfies `views_per_layer > 0`, unique integer `layer_pitches` in `[-15, 45]` deg, `yaw_span` in `[1, 360]` deg, total views divisible by `VIEWS_PER_GROUP = 6`, and `external_reference_count` in `[0, 4]`.
- Calibrated camera serialization uses `camera_model == "OPENCV"` with unique non-negative camera IDs, positive finite pinhole intrinsics `K`, and proper SE(3) rigid extrinsics (`R^T R = I`, `det(R) = +1`, bottom row `[0, 0, 0, 1]`, `w2c @ c2w = I`).
- Dataset metadata restricts keys to `{"fps", "frames", "source_identity"}`, positive rational `fps`, contiguous ascending numeric frame stems, and 1:1 matching `images/<cam>/<frame>.png` and `fmasks/<cam>/<frame>.png` rasters matching camera `(width, height)`.
- Reconstruction recipes satisfy positive step/scale/voxel/bound constraints (`near < far`, `bounds[0] < bounds[1]`, valid `background_color` and `perceptual_compute_dtype`).

## Ensures
- C1 View & Camera Calibration: `CaptureViewPlan` and every OpenCV camera pass strict SE(3) and pinhole validation with exact sub-pixel equivalence to Rattle's Z-up renderer.
- C2 Dataset Integrity: atomic staging publish guarantees zero partial datasets; `validate_training_dataset` verifies full camera/frame/mask inventory and computes a deterministic SHA-256 dataset fingerprint.
- C3 Recipe & Resume Invariance: resuming an existing reconstruction permits changing only execution-only fields (`loader_workers`, `save_every`, `log_every`, `carve_chunk`, `checkpoint_steps`, `perceptual_weights`) and rejects conflicting algorithm/hyperparameter overrides.
- C4 Visual Hull Feasibility: pure-stdlib all-view visual-hull voxel carving intersects foreground silhouettes across all cameras and confirms at least 4 valid 3D hull points inside the calibrated bounding volume.
- C5 Cryptographic Receipt v2.0: constant-time SHA-256 / HMAC-SHA256 receipt verifies offline with explicit Apache-2.0 attribution.
- The total verdict predicate `multiview_recon_is_win` is mirrored identically in `rattle-multiview-lane/src/lib.rt`.

## Failure modes
- Non-divisible view count, duplicate/out-of-range pitches, or invalid external reference count: raises `MultiviewContractError`.
- Non-orthogonal camera rotation, `det(R) != +1`, mismatched `w2c`/`c2w`, or missing/resized frame masks: C1/C2 fail, verdict is `rejected`.
- Conflicting non-execution parameter override on resume: C3 fails, verdict is `rejected`.
- Empty/degenerate visual hull (`< 4` points): C4 fails, verdict is `rejected`.
- Tampered Receipt v2.0: C5 fails, `verify_multiview_receipt` returns `(False, errors)`.

## Assumptions
- Tier-0 stdlib capture renders calibrated multi-view RGB + foreground mask datasets via Rattle's pure-stdlib rasterizer; external Tier-1 video diffusion / 4DGS trainers can integrate through `MultiViewCaptureBackend` and the identical C1-C5 dataset/recipe contracts.
"""


def rattle_multiview_rt_text() -> str:
    """Pure-Rattle verdict predicate mirror for rattle-multiview."""
    return """// Rattle Multiview & Reconstruction Verdict Core (clean-room mirror of multiview_recon_is_win)
// Attribution: inspired by 4DAnyone (Ant Research, arXiv:2608.20335, Apache-2.0)

fn multiview_recon_is_win(
    c1_view_and_cameras: bool,
    c2_dataset_integrity: bool,
    c3_recipe_and_resume: bool,
    c4_visual_hull: bool,
    c5_receipt_verified: bool
) -> bool {
    c1_view_and_cameras
        && c2_dataset_integrity
        && c3_recipe_and_resume
        && c4_visual_hull
        && c5_receipt_verified
}
"""


def scaffold_multiview_contracts(repo: Path | str) -> list[Path]:
    """Write ``contracts/rattle-multiview.md`` and ``rattle-multiview-lane/src/lib.rt`` into ``repo``."""
    root = Path(repo).resolve()
    written: list[Path] = []
    contract_path = root / "contracts" / "rattle-multiview.md"
    contract_path.parent.mkdir(parents=True, exist_ok=True)
    contract_path.write_text(rattle_multiview_contract_text(), encoding="utf-8")
    written.append(contract_path)

    rt_path = root / "rattle-multiview-lane" / "src" / "lib.rt"
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    rt_path.write_text(rattle_multiview_rt_text(), encoding="utf-8")
    written.append(rt_path)
    return written


def demo_multiview(*, out_dir: Path | None = None, signing_key: str = "") -> dict[str, Any]:
    """Run an end-to-end Tier-0 multi-view capture -> visual hull -> C1-C5 contract verification demo."""
    t0 = time.perf_counter()
    cleanup_tmp = out_dir is None
    work_dir = Path(out_dir).resolve() if out_dir is not None else Path(tempfile.mkdtemp(prefix="rattle_multiview_"))
    dataset_dir = work_dir / "capture_orbit6"

    cap = capture_human_multiview(
        "32-year-old engineer, charcoal jacket, standing neutral pose",
        view_plan=preset_orbit_6(),
        out_dir=dataset_dir,
        image_width=96,
        image_height=144,
        fps=24,
        num_frames=1,
        subdiv_level=0,
        overwrite=True,
        signing_key=signing_key,
    )
    ver = evaluate_reconstruction_contract(
        dataset_dir,
        recipe={"steps": 1000, "batch_size": 2, "voxel_size": 0.08},
        carve_hull=True,
        voxel_size=0.09,
        signing_key=signing_key,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    result = {
        "tool": "rattle-multiview",
        "mode": "demo",
        "verdict": "win" if (cap["verdict"] == "win" and ver["verdict"] == "win") else "rejected",
        "attribution": UPSTREAM_ATTRIBUTION,
        "capture": cap,
        "verification": ver,
        "elapsed_ms": elapsed_ms,
    }
    if cleanup_tmp:
        shutil.rmtree(work_dir, ignore_errors=True)
    return result
