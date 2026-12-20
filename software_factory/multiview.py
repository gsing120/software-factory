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

import fcntl
import hashlib
import hmac
import json
import math
import os
import shutil
import struct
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

VALID_TRAINING_BACKGROUNDS: tuple[str, ...] = ("black", "random")
VALID_RENDER_BACKGROUNDS: tuple[str, ...] = ("black", "white", "gray")
VALID_BACKGROUND_COLORS: frozenset[str] = frozenset(VALID_TRAINING_BACKGROUNDS) | frozenset(VALID_RENDER_BACKGROUNDS)
VALID_SH_DEGREES: frozenset[int] = frozenset({0, 1, 2, 3})
VALID_COMPUTE_DTYPES: frozenset[str] = frozenset({"bfloat16", "float32"})
VALID_4DGS_DTYPES: frozenset[str] = frozenset({"float16", "bfloat16", "float32"})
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

    def _is_strict_int(val: object) -> bool:
        return not isinstance(val, bool) and isinstance(val, int)

    def _is_finite_num(val: object) -> bool:
        return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))

    # Strictly positive integer fields (> 0)
    for pos_int_field in (
        "steps",
        "batch_size",
        "densify_every",
        "opacity_reset_every",
        "sh_every",
        "lr_steps",
        "save_every",
        "log_every",
        "carve_chunk",
    ):
        v = values.get(pos_int_field)
        if not _is_strict_int(v) or int(v) <= 0:
            errors.append(f"{pos_int_field} must be a positive integer, got {v!r}")

    # Non-negative integer fields (>= 0)
    for nonneg_int_field in (
        "seed",
        "loader_workers",
        "densify_from",
        "densify_until",
        "prune_until",
        "perceptual_start_step",
    ):
        v = values.get(nonneg_int_field)
        if not _is_strict_int(v) or int(v) < 0:
            errors.append(f"{nonneg_int_field} must be a non-negative integer, got {v!r}")

    # sh_degree in {0, 1, 2, 3}
    sh_deg = values.get("sh_degree")
    if not _is_strict_int(sh_deg) or sh_deg not in VALID_SH_DEGREES:
        errors.append(f"sh_degree must be an integer in {sorted(VALID_SH_DEGREES)}, got {sh_deg!r}")

    # Half-open unit intervals (0, 1]
    for unit_hi_field in ("point_fraction", "image_scale"):
        v = values.get(unit_hi_field)
        if not _is_finite_num(v) or not (0.0 < float(v) <= 1.0):
            errors.append(f"{unit_hi_field} must be finite and in (0, 1], got {v!r}")

    # Strictly open unit intervals (0, 1)
    for open_unit_field in ("marginal_threshold", "initial_opacity"):
        v = values.get(open_unit_field)
        if not _is_finite_num(v) or not (0.0 < float(v) < 1.0):
            errors.append(f"{open_unit_field} must be finite and in (0, 1), got {v!r}")

    # Strictly positive finite floats (> 0)
    for pos_float_field in (
        "voxel_size",
        "space_scale",
        "initial_scale",
        "initial_span",
        "near",
        "far",
        "opacity_reset_radius",
        "max_scene_scale",
    ):
        v = values.get(pos_float_field)
        if not _is_finite_num(v) or float(v) <= 0.0:
            errors.append(f"{pos_float_field} must be finite and strictly positive, got {v!r}")

    if _is_finite_num(values.get("near")) and _is_finite_num(values.get("far")):
        if float(values["near"]) >= float(values["far"]):
            errors.append(f"near ({values['near']}) must be strictly less than far ({values['far']})")

    # Non-negative finite learning rates, weights & thresholds (>= 0)
    for nonneg_float_field in (
        "l1_weight",
        "ssim_weight",
        "mask_weight",
        "perceptual_weight",
        "sh_gradient_threshold",
        "gradient_threshold",
        "size_threshold",
        "min_gradient",
        "xyz_lr",
        "xyz_lr_final",
        "time_lr",
        "scale_lr",
        "rotation_lr",
        "opacity_lr",
        "dc_lr",
        "sh_lr",
    ):
        v = values.get(nonneg_float_field)
        if not _is_finite_num(v) or float(v) < 0.0:
            errors.append(f"{nonneg_float_field} must be finite and non-negative, got {v!r}")

    # Bounded non-negative opacity/ratio thresholds
    for opacity_thresh_field in ("min_opacity", "discard_opacity"):
        v = values.get(opacity_thresh_field)
        if not _is_finite_num(v) or not (0.0 <= float(v) < 1.0):
            errors.append(f"{opacity_thresh_field} must be finite and in [0, 1), got {v!r}")

    vdr = values.get("view_dependent_ratio")
    if not _is_finite_num(vdr) or not (0.0 <= float(vdr) <= 1.0):
        errors.append(f"view_dependent_ratio must be finite and in [0, 1], got {vdr!r}")

    # min_screen_radius may be negative (default -1e-6) but must be finite numeric
    msr = values.get("min_screen_radius")
    if not _is_finite_num(msr):
        errors.append(f"min_screen_radius must be a finite number, got {msr!r}")

    # Boolean / string fields
    if not isinstance(values.get("perceptual_include_rgb"), bool):
        errors.append(
            f"perceptual_include_rgb must be a boolean, got {values.get('perceptual_include_rgb')!r}"
        )
    if not isinstance(values.get("perceptual_weights"), str):
        errors.append(
            f"perceptual_weights must be a string, got {values.get('perceptual_weights')!r}"
        )

    # checkpoint_steps: sequence of positive integers
    ckpt_steps = values.get("checkpoint_steps")
    if isinstance(ckpt_steps, (str, bytes)) or not isinstance(ckpt_steps, (list, tuple)):
        errors.append(f"checkpoint_steps must be a list/tuple of positive integers, got {ckpt_steps!r}")
    else:
        bad_ckpts = [s for s in ckpt_steps if not _is_strict_int(s) or int(s) <= 0]
        if bad_ckpts:
            errors.append(f"checkpoint_steps entries must be positive integers, got {bad_ckpts!r}")
        else:
            values["checkpoint_steps"] = [int(s) for s in ckpt_steps]

    # Training background must be black or random (white/gray are render-only)
    if values.get("background_color") not in VALID_TRAINING_BACKGROUNDS:
        errors.append(
            f"background_color must be one of {list(VALID_TRAINING_BACKGROUNDS)} for training "
            f"(render-only backgrounds {list(VALID_RENDER_BACKGROUNDS)} are rejected during training), "
            f"got {values.get('background_color')!r}"
        )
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



# ---------------------------------------------------------------------------
# 4. TCR Hamiltonian-Cycle Camera Router (Clean-Room 2D Grid Routing)
# ---------------------------------------------------------------------------


def _grid_hamiltonian_cycle(rows: int, cols: int) -> list[tuple[int, int]]:
    """Construct a snake Hamiltonian cycle on a 2D ``rows x cols`` grid.

    For ``rows == 1`` or ``cols == 1`` returns the 1D path. For ``rows >= 2`` and
    ``cols >= 2``, ``rows * cols`` must be even:
    - When ``rows`` is even (including odd yaw ``cols`` / even layers ``rows``),
      snakes horizontally across rows with col 0 as the return spine.
    - When ``rows`` is odd and ``cols`` is even, transposes the even-row cycle so
      every consecutive pair (including wraparound) has grid Manhattan distance 1.
    """
    if rows <= 0 or cols <= 0:
        raise MultiviewContractError(f"Grid dimensions must be positive, got ({rows}, {cols})")
    if rows == 1:
        return [(0, c) for c in range(cols)]
    if cols == 1:
        return [(r, 0) for r in range(rows)]
    if (rows * cols) % 2 != 0:
        raise MultiviewContractError(
            f"2D grid ({rows}x{cols}) has odd cell count and admits no Hamiltonian cycle"
        )
    if rows % 2 == 0:
        cycle: list[tuple[int, int]] = [(0, c) for c in range(cols)]
        for r in range(1, rows - 1):
            if r % 2 == 1:
                cycle.extend((r, c) for c in range(cols - 1, 0, -1))
            else:
                cycle.extend((r, c) for c in range(1, cols))
        # Last row (odd index) walks right-to-left all the way to col 0
        cycle.extend((rows - 1, c) for c in range(cols - 1, -1, -1))
        # Return spine up col 0 to close back to (0, 0)
        cycle.extend((r, 0) for r in range(rows - 2, 0, -1))
        return cycle
    # Odd rows, even cols: transpose the even-row solution
    transposed = _grid_hamiltonian_cycle(cols, rows)
    return [(c, r) for (r, c) in transposed]


def denoising_camera_order(view_plan: CaptureViewPlan) -> tuple[int, ...]:
    """Return a Hamiltonian-cycle camera ordering over the 2D pitch x yaw view grid.

    Layers are ordered monotonically by pitch so consecutive cameras in the cycle
    are always neighbors in pitch or yaw (including across odd-yaw / even-layer
    transposed grids).
    """
    if not isinstance(view_plan, CaptureViewPlan):
        raise MultiviewContractError(f"Expected CaptureViewPlan, got {type(view_plan).__name__}")
    sorted_layers = sorted(range(view_plan.num_layers), key=lambda idx: view_plan.layer_pitches[idx])
    vpl = view_plan.views_per_layer
    grid_cycle = _grid_hamiltonian_cycle(view_plan.num_layers, vpl)
    return tuple(sorted_layers[r] * vpl + c for (r, c) in grid_cycle)


def cyclic_groups(
    order: Sequence[int],
    group_size: int = VIEWS_PER_GROUP,
    shift: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Rotate ``order`` cyclically by ``shift`` and partition into disjoint groups of ``group_size``."""
    gsize = _strict_int("group_size", group_size)
    sh = _strict_int("shift", shift)
    if gsize <= 0:
        raise MultiviewContractError(f"group_size must be positive, got {gsize}")
    if isinstance(order, (str, bytes)) or not isinstance(order, Sequence) or not order:
        raise MultiviewContractError("order must be a non-empty sequence of camera IDs")
    seq = tuple(_strict_int("camera_id", cid) for cid in order)
    n = len(seq)
    if n % gsize != 0:
        raise MultiviewContractError(f"order length ({n}) must be divisible by group_size ({gsize})")
    offset = sh % n
    rotated = seq[offset:] + seq[:offset]
    return tuple(rotated[i : i + gsize] for i in range(0, n, gsize))


def routing_steps(
    view_plan: CaptureViewPlan,
    schedule: DenoisingSchedule = SCHEDULE_BASE24,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Build per-denoising-step TCR camera routing groups for ``view_plan`` and ``schedule``.

    Applies ``schedule.tcr_stride`` cyclic shifts per step. When
    ``schedule.freeze_tcr_after_one_cycle`` is True, once ``step * tcr_stride``
    completes one full group cycle (``>= VIEWS_PER_GROUP``), routing freezes back
    to the canonical unshifted grouping (``shift = 0``).
    """
    if not isinstance(view_plan, CaptureViewPlan):
        raise MultiviewContractError(f"Expected CaptureViewPlan, got {type(view_plan).__name__}")
    if not isinstance(schedule, DenoisingSchedule):
        raise MultiviewContractError(f"Expected DenoisingSchedule, got {type(schedule).__name__}")
    order = denoising_camera_order(view_plan)
    n = len(order)
    steps: list[tuple[tuple[int, ...], ...]] = []
    for step_idx in range(schedule.num_inference_steps):
        if not view_plan.enable_tcr or view_plan.num_groups <= 1:
            shift = 0
        else:
            raw_shift = step_idx * schedule.tcr_stride
            if schedule.freeze_tcr_after_one_cycle and raw_shift >= VIEWS_PER_GROUP:
                shift = 0
            else:
                shift = raw_shift % n
        steps.append(cyclic_groups(order, group_size=VIEWS_PER_GROUP, shift=shift))
    return tuple(steps)


def validate_routes(
    routes: Sequence[Sequence[Sequence[int]]],
    num_views: int,
) -> tuple[bool, list[str]]:
    """Verify that every routing step forms an exact disjoint partition of ``[0..num_views-1]``."""
    errors: list[str] = []
    if isinstance(num_views, bool) or not isinstance(num_views, int) or num_views <= 0:
        return False, [f"num_views must be a positive integer, got {num_views!r}"]
    if isinstance(routes, (str, bytes)) or not isinstance(routes, Sequence) or not routes:
        return False, ["routes must be a non-empty sequence of steps"]

    expected = set(range(num_views))
    for step_idx, groups in enumerate(routes):
        if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence) or not groups:
            errors.append(f"step {step_idx}: groups must be a non-empty sequence")
            continue
        seen: set[int] = set()
        step_valid = True
        for grp_idx, grp in enumerate(groups):
            if isinstance(grp, (str, bytes)) or not isinstance(grp, Sequence) or not grp:
                errors.append(f"step {step_idx} group {grp_idx}: group must be non-empty")
                step_valid = False
                continue
            for cid in grp:
                if isinstance(cid, bool) or not isinstance(cid, int):
                    errors.append(f"step {step_idx} group {grp_idx}: non-integer camera_id {cid!r}")
                    step_valid = False
                    continue
                if cid in seen:
                    errors.append(f"step {step_idx}: duplicate camera_id {cid} across groups")
                    step_valid = False
                seen.add(cid)
        if step_valid and seen != expected:
            missing = sorted(expected - seen)
            extra = sorted(seen - expected)
            errors.append(
                f"step {step_idx}: partition mismatch (missing={missing}, extra={extra})"
            )
    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 5. Deterministic Cropping, Intrinsics Transform & Reference Path Normalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Crop:
    """Pixel-aligned deterministic image crop box ``[left, left+width) x [top, top+height)``."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        left = _strict_int("left", self.left)
        top = _strict_int("top", self.top)
        width = _strict_int("width", self.width)
        height = _strict_int("height", self.height)
        if left < 0 or top < 0:
            raise MultiviewContractError(f"Crop origin must be non-negative, got ({left}, {top})")
        if width <= 0 or height <= 0:
            raise MultiviewContractError(f"Crop dimensions must be positive, got ({width}, {height})")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def to_dict(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def center_crop(w: int, h: int, target_aspect: float) -> Crop:
    """Compute a centered crop of ``(w, h)`` matching ``target_aspect = width / height``."""
    wi = _strict_int("w", w)
    hi = _strict_int("h", h)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if isinstance(target_aspect, bool) or not isinstance(target_aspect, (int, float)) or not math.isfinite(float(target_aspect)) or float(target_aspect) <= 0.0:
        raise MultiviewContractError(f"target_aspect must be positive and finite, got {target_aspect!r}")
    ta = float(target_aspect)
    src_aspect = wi / hi
    if src_aspect > ta:
        crop_h = hi
        crop_w = max(1, min(wi, int(round(hi * ta))))
    else:
        crop_w = wi
        crop_h = max(1, min(hi, int(round(wi / ta))))
    left = (wi - crop_w) // 2
    top = (hi - crop_h) // 2
    return Crop(left=left, top=top, width=crop_w, height=crop_h)


def mask_bounds(
    mask_grid: Sequence[Sequence[float | int | bool]],
    threshold: float = 0.5,
) -> tuple[int, int, int, int] | None:
    """Return half-open foreground bounding box ``(x0, y0, x1, y1)`` from a 2D mask grid, or ``None`` if empty."""
    if not mask_grid:
        raise MultiviewContractError("mask_grid must be non-empty")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise MultiviewContractError(f"threshold must be finite, got {threshold!r}")
    th = float(threshold)
    width = len(mask_grid[0])
    if width <= 0:
        raise MultiviewContractError("mask_grid rows must be non-empty")
    min_x, min_y = width, len(mask_grid)
    max_x, max_y = -1, -1
    for y, row in enumerate(mask_grid):
        if len(row) != width:
            raise MultiviewContractError(f"mask_grid row {y} length {len(row)} != {width}")
        for x, val in enumerate(row):
            if float(val) >= th:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < 0:
        return None
    return (min_x, min_y, max_x + 1, max_y + 1)


def expand_bounds(
    bounds: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    *,
    margin_ratio: float = 0.1,
    margin_top: float | None = None,
    margin_bottom: float | None = None,
    margin_left: float | None = None,
    margin_right: float | None = None,
) -> tuple[float, float, float, float]:
    """Expand half-open ``(x0, y0, x1, y1)`` bounds by fractional margins and clamp to image frame."""
    wi = _strict_int("image_width", image_width)
    hi = _strict_int("image_height", image_height)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if len(bounds) != 4:
        raise MultiviewContractError(f"bounds must have 4 elements (x0, y0, x1, y1), got {bounds!r}")
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        raise MultiviewContractError(f"bounds must satisfy x0 < x1 and y0 < y1, got {bounds!r}")
    ml = margin_ratio if margin_left is None else margin_left
    mr = margin_ratio if margin_right is None else margin_right
    mt = margin_ratio if margin_top is None else margin_top
    mb = margin_ratio if margin_bottom is None else margin_bottom
    for name, val in (("margin_left", ml), ("margin_right", mr), ("margin_top", mt), ("margin_bottom", mb)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise MultiviewContractError(f"{name} must be finite and non-negative, got {val!r}")
    bw = x1 - x0
    bh = y1 - y0
    nx0 = max(0.0, x0 - bw * float(ml))
    ny0 = max(0.0, y0 - bh * float(mt))
    nx1 = min(float(wi), x1 + bw * float(mr))
    ny1 = min(float(hi), y1 + bh * float(mb))
    return (nx0, ny0, nx1, ny1)


def crop_from_bounds(
    bounds: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    *,
    target_aspect: float | None = None,
) -> Crop:
    """Convert half-open ``(x0, y0, x1, y1)`` bounds into a valid integer ``Crop``, optionally matching ``target_aspect``."""
    wi = _strict_int("image_width", image_width)
    hi = _strict_int("image_height", image_height)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if len(bounds) != 4:
        raise MultiviewContractError(f"bounds must have 4 elements, got {bounds!r}")
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        raise MultiviewContractError(f"Invalid bounds {bounds!r}")

    if target_aspect is None:
        left = max(0, min(wi - 1, int(math.floor(x0))))
        top = max(0, min(hi - 1, int(math.floor(y0))))
        right = max(left + 1, min(wi, int(math.ceil(x1))))
        bottom = max(top + 1, min(hi, int(math.ceil(y1))))
        return Crop(left=left, top=top, width=right - left, height=bottom - top)

    if isinstance(target_aspect, bool) or not isinstance(target_aspect, (int, float)) or not math.isfinite(float(target_aspect)) or float(target_aspect) <= 0.0:
        raise MultiviewContractError(f"target_aspect must be positive and finite, got {target_aspect!r}")
    ta = float(target_aspect)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = x1 - x0
    bh = y1 - y0
    if bw / bh < ta:
        w = bh * ta
        h = bh
    else:
        w = bw
        h = bw / ta
    if w > wi or h > hi:
        scale = min(wi / w, hi / h)
        w *= scale
        h *= scale
    crop_w = max(1, min(wi, int(round(w))))
    crop_h = max(1, min(hi, int(round(h))))
    left = max(0, min(wi - crop_w, int(round(cx - 0.5 * crop_w))))
    top = max(0, min(hi - crop_h, int(round(cy - 0.5 * crop_h))))
    return Crop(left=left, top=top, width=crop_w, height=crop_h)


def transform_intrinsics(
    K: Sequence[Sequence[float]],
    crop: Crop,
    dst_w: int,
    dst_h: int,
) -> tuple[tuple[float, float, float], ...]:
    """Update 3x3 OpenCV intrinsics ``K`` under pixel ``crop`` followed by resize to ``(dst_w, dst_h)``."""
    if not isinstance(crop, Crop):
        raise MultiviewContractError(f"Expected Crop instance, got {type(crop).__name__}")
    dw = _strict_int("dst_w", dst_w)
    dh = _strict_int("dst_h", dst_h)
    if dw <= 0 or dh <= 0:
        raise MultiviewContractError(f"Destination dimensions must be positive, got ({dw}, {dh})")
    if len(K) != 3 or any(len(row) != 3 for row in K):
        raise MultiviewContractError("K must be a 3x3 matrix")
    Kf = tuple(tuple(float(v) for v in row) for row in K)
    if not all(math.isfinite(v) for row in Kf for v in row):
        raise MultiviewContractError("K contains non-finite values")
    if Kf[0][0] <= 0.0 or Kf[1][1] <= 0.0:
        raise MultiviewContractError("Focal lengths fx and fy in K must be positive")

    sx = float(dw) / float(crop.width)
    sy = float(dh) / float(crop.height)
    return (
        (Kf[0][0] * sx, Kf[0][1] * sx, (Kf[0][2] - float(crop.left)) * sx),
        (0.0, Kf[1][1] * sy, (Kf[1][2] - float(crop.top)) * sy),
        (0.0, 0.0, 1.0),
    )


def normalize_reference_paths(
    source_path: Path | str,
    reference_paths: Sequence[Path | str] | None = None,
    *,
    must_exist: bool = False,
) -> tuple[Path, ...]:
    """Validate and resolve up to 4 unique external reference paths not duplicating ``source_path``."""
    if not isinstance(source_path, (str, Path)) or not str(source_path).strip():
        raise MultiviewContractError("source_path must be a non-empty path")
    src_resolved = Path(source_path).expanduser().resolve()
    if must_exist and not src_resolved.is_file():
        raise MultiviewContractError(f"source_path does not exist: {src_resolved}")
    if reference_paths is None:
        return ()
    if isinstance(reference_paths, (str, bytes, Path)) or not isinstance(reference_paths, Sequence):
        raise MultiviewContractError("reference_paths must be a sequence of paths")
    if len(reference_paths) > MAX_EXTERNAL_REFERENCES:
        raise MultiviewContractError(
            f"At most {MAX_EXTERNAL_REFERENCES} reference paths allowed, got {len(reference_paths)}"
        )
    resolved: list[Path] = []
    seen: set[Path] = {src_resolved}
    for raw in reference_paths:
        if not isinstance(raw, (str, Path)) or not str(raw).strip():
            raise MultiviewContractError(f"Invalid reference path: {raw!r}")
        p = Path(raw).expanduser().resolve()
        if p == src_resolved:
            raise MultiviewContractError(f"Reference path duplicates source_path: {p}")
        if p in seen:
            raise MultiviewContractError(f"Duplicate reference path: {p}")
        if must_exist and not p.is_file():
            raise MultiviewContractError(f"Reference path does not exist: {p}")
        seen.add(p)
        resolved.append(p)
    return tuple(resolved)


# ---------------------------------------------------------------------------
# 6. Source-Aware Clip Framing Solver
# ---------------------------------------------------------------------------


def _points_fit_orbit_frame(
    points_3d: Sequence[Vec],
    focal_normalized: float,
    aspect: float,
    target_height: float,
    radius: float,
    height_ratio: float,
    width_ratio: float,
) -> bool:
    """Check whether all 3D points stay inside ``(height_ratio, width_ratio)`` across all 360-deg orbit azimuths."""
    half_h = 0.5 * height_ratio
    half_w = 0.5 * width_ratio
    f_over_aspect = focal_normalized / aspect
    r2 = radius * radius
    for px, py, pz in points_3d:
        rho = math.hypot(px, py)
        if radius <= rho + 1e-6:
            return False
        # Worst-case vertical extent occurs when point is closest to camera (depth = radius - rho)
        v_half = focal_normalized * abs(pz - target_height) / (radius - rho)
        if v_half > half_h:
            return False
        # Exact worst-case horizontal angular tangent to circle of radius rho from distance radius
        h_half = f_over_aspect * rho / math.sqrt(r2 - rho * rho)
        if h_half > half_w:
            return False
    return True


def solve_radius(
    points_3d: Sequence[Vec],
    focal_normalized: float,
    image_w: int,
    image_h: int,
    target_height: float,
    height_ratio: float = 0.80,
    width_ratio: float = 0.90,
    *,
    min_radius: float = DEFAULT_FRAMING.min_radius,
    max_radius: float = DEFAULT_FRAMING.max_radius,
    iterations: int = 24,
) -> float:
    """Solve tightest orbit radius in ``[1.5, 8.0]m`` via 24-iteration binary search."""
    if not points_3d:
        raise MultiviewContractError("points_3d must be non-empty")
    wi = _strict_int("image_w", image_w)
    hi = _strict_int("image_h", image_h)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if not math.isfinite(focal_normalized) or focal_normalized <= 0.0:
        raise MultiviewContractError(f"focal_normalized must be positive and finite, got {focal_normalized!r}")
    if not math.isfinite(target_height):
        raise MultiviewContractError(f"target_height must be finite, got {target_height!r}")
    if not (0.0 < height_ratio <= 1.0) or not (0.0 < width_ratio <= 1.0):
        raise MultiviewContractError("height_ratio and width_ratio must lie in (0, 1]")
    if min_radius <= 0.0 or min_radius >= max_radius:
        raise MultiviewContractError(f"Invalid radius bracket [{min_radius}, {max_radius}]")

    aspect = wi / hi
    pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points_3d]
    if _points_fit_orbit_frame(pts, focal_normalized, aspect, target_height, min_radius, height_ratio, width_ratio):
        return float(min_radius)
    if not _points_fit_orbit_frame(pts, focal_normalized, aspect, target_height, max_radius, height_ratio, width_ratio):
        return float(max_radius)

    lo = float(min_radius)
    hi_r = float(max_radius)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi_r)
        if _points_fit_orbit_frame(pts, focal_normalized, aspect, target_height, mid, height_ratio, width_ratio):
            hi_r = mid
        else:
            lo = mid
    return hi_r


def solve_clip_framing(
    frames_points_3d: Sequence[Sequence[Vec]],
    image_w: int,
    image_h: int,
    target_ratio: float = 0.80,
    *,
    width_ratio: float = 0.90,
    min_radius: float = DEFAULT_FRAMING.min_radius,
    max_radius: float = DEFAULT_FRAMING.max_radius,
    min_focal_normalized: float = DEFAULT_FRAMING.reference_focal_normalized,
    max_focal_normalized: float = DEFAULT_FRAMING.max_focal_normalized,
    iterations: int = 24,
) -> dict[str, Any]:
    """Solve clip-wide ``target_height``, ``radius``, and ``focal_normalized`` in ``[1.3, 4.0]``."""
    if not frames_points_3d:
        raise MultiviewContractError("frames_points_3d must contain at least one frame")
    all_pts: list[Vec] = []
    for frame in frames_points_3d:
        for p in frame:
            if len(p) != 3 or not all(math.isfinite(float(c)) for c in p):
                raise MultiviewContractError(f"Invalid 3D point in clip framing: {p!r}")
            all_pts.append((float(p[0]), float(p[1]), float(p[2])))
    if not all_pts:
        raise MultiviewContractError("frames_points_3d contains zero 3D points")

    wi = _strict_int("image_w", image_w)
    hi = _strict_int("image_h", image_h)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if not (0.0 < target_ratio <= 1.0) or not (0.0 < width_ratio <= 1.0):
        raise MultiviewContractError("target_ratio and width_ratio must lie in (0, 1]")
    if min_focal_normalized <= 0.0 or min_focal_normalized > max_focal_normalized:
        raise MultiviewContractError(
            f"Invalid focal bracket [{min_focal_normalized}, {max_focal_normalized}]"
        )

    z_min = min(p[2] for p in all_pts)
    z_max = max(p[2] for p in all_pts)
    target_height = 0.5 * (z_min + z_max)
    max_radial = max(math.hypot(p[0], p[1]) for p in all_pts)
    aspect = wi / hi

    focal_norm = float(min_focal_normalized)
    radius = solve_radius(
        all_pts,
        focal_norm,
        wi,
        hi,
        target_height,
        height_ratio=target_ratio,
        width_ratio=width_ratio,
        min_radius=min_radius,
        max_radius=max_radius,
        iterations=iterations,
    )

    # If subject already fits easily at min_radius with base focal length, zoom focal_normalized
    # via binary search in [min_focal_normalized, max_focal_normalized] to reach target framing.
    if radius <= min_radius + 1e-6 and _points_fit_orbit_frame(
        all_pts, focal_norm, aspect, target_height, min_radius, target_ratio, width_ratio
    ):
        if _points_fit_orbit_frame(
            all_pts, max_focal_normalized, aspect, target_height, min_radius, target_ratio, width_ratio
        ):
            focal_norm = float(max_focal_normalized)
        else:
            f_lo = float(min_focal_normalized)
            f_hi = float(max_focal_normalized)
            for _ in range(iterations):
                f_mid = 0.5 * (f_lo + f_hi)
                if _points_fit_orbit_frame(
                    all_pts, f_mid, aspect, target_height, min_radius, target_ratio, width_ratio
                ):
                    f_lo = f_mid
                else:
                    f_hi = f_mid
            focal_norm = f_lo

    fits = _points_fit_orbit_frame(
        all_pts, focal_norm, aspect, target_height, radius, target_ratio, width_ratio
    )
    return {
        "target_height": target_height,
        "radius": radius,
        "focal_normalized": focal_norm,
        "z_min": z_min,
        "z_max": z_max,
        "max_radial_extent": max_radial,
        "fits_frame": fits,
    }


# ---------------------------------------------------------------------------
# 7. Coordinate Conversions, Visual-Hull Center, Colored Hull, Binary PLY & Nerfstudio Export
# ---------------------------------------------------------------------------

_YUP_TO_ZUP_4X4: tuple[tuple[float, float, float, float], ...] = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def opencv_to_opengl_matrix() -> tuple[tuple[float, float, float, float], ...]:
    """Return the 4x4 orthogonal flip matrix mapping OpenCV (+X right, +Y down, +Z fwd) to OpenGL (+X right, +Y up, -Z fwd)."""
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


def camera_to_nerfstudio(
    cam: CaptureCamera,
    y_up_input: bool = False,
) -> dict[str, Any]:
    """Convert an OpenCV ``CaptureCamera`` into a Nerfstudio OpenGL Z-up camera record."""
    if not isinstance(cam, CaptureCamera):
        raise MultiviewContractError(f"Expected CaptureCamera, got {type(cam).__name__}")
    c2w_gl = _mat4_mul(cam.camera_to_world, opencv_to_opengl_matrix())
    if y_up_input:
        c2w_gl = _mat4_mul(_YUP_TO_ZUP_4X4, c2w_gl)
    return {
        "camera_id": cam.camera_id,
        "camera_model": "OPENCV",
        "w": cam.image_width,
        "h": cam.image_height,
        "fl_x": float(cam.K[0][0]),
        "fl_y": float(cam.K[1][1]),
        "cx": float(cam.K[0][2]),
        "cy": float(cam.K[1][2]),
        "transform_matrix": [[float(v) for v in row] for row in c2w_gl],
    }


def points_to_nerfstudio(
    pts: Sequence[Vec],
    y_up_input: bool = False,
) -> list[tuple[float, float, float]]:
    """Convert 3D world points into Nerfstudio Z-up coordinates (identity if already Z-up)."""
    out: list[tuple[float, float, float]] = []
    for p in pts:
        if len(p) != 3:
            raise MultiviewContractError(f"Expected 3D point, got {p!r}")
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if y_up_input:
            out.append((x, -z, y))
        else:
            out.append((x, y, z))
    return out


def _solve_linear_3x3(
    A: Sequence[Sequence[float]],
    b: Sequence[float],
) -> tuple[float, float, float]:
    """Solve 3x3 linear system ``A x = b`` via Gaussian elimination with partial pivoting."""
    m = [
        [float(A[0][0]), float(A[0][1]), float(A[0][2]), float(b[0])],
        [float(A[1][0]), float(A[1][1]), float(A[1][2]), float(b[1])],
        [float(A[2][0]), float(A[2][1]), float(A[2][2]), float(b[2])],
    ]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-10:
            raise MultiviewContractError("Singular 3x3 system (degenerate or parallel camera rays)")
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        piv_val = m[col][col]
        for r in range(col + 1, 3):
            factor = m[r][col] / piv_val
            for c in range(col, 4):
                m[r][c] -= factor * m[col][c]
    x = [0.0, 0.0, 0.0]
    for r in range(2, -1, -1):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return (x[0], x[1], x[2])


def visual_hull_center(cameras: Sequence[CaptureCamera]) -> tuple[float, float, float]:
    """Closed-form least-squares 3D intersection of camera optical axes: ``sum(I - d d^T) x = sum((I - d d^T) c)``."""
    if len(cameras) < 2:
        raise MultiviewContractError("visual_hull_center requires at least 2 cameras")
    A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = [0.0, 0.0, 0.0]
    for cam in cameras:
        c2w = cam.camera_to_world
        c = (float(c2w[0][3]), float(c2w[1][3]), float(c2w[2][3]))
        # OpenCV optical axis is +Z column of camera_to_world
        d = _v_norm((float(c2w[0][2]), float(c2w[1][2]), float(c2w[2][2])))
        for r in range(3):
            for col in range(3):
                p_rc = (1.0 if r == col else 0.0) - d[r] * d[col]
                A[r][col] += p_rc
                b[r] += p_rc * c[col]
    return _solve_linear_3x3(A, b)


def carve_colored_visual_hull(
    dataset_dir: Path | str,
    cameras: Sequence[CaptureCamera] | None = None,
    frame_index: int = 0,
    voxel_size: float = 0.08,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Carve full all-view visual hull XYZ points and averaged multi-view RGB colors from a dataset."""
    root = Path(dataset_dir).resolve()
    if voxel_size <= 0.0 or not math.isfinite(voxel_size):
        raise MultiviewContractError(f"voxel_size must be positive and finite, got {voxel_size!r}")
    meta_path = root / "metadata.json"
    if not meta_path.is_file():
        raise MultiviewContractError(f"Missing metadata.json in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    frames = meta.get("frames") or []
    fidx = _strict_int("frame_index", frame_index)
    if not (0 <= fidx < len(frames)):
        raise MultiviewContractError(f"frame_index {fidx} out of range for {len(frames)} frames")
    frame_stem = str(frames[fidx])

    if cameras is None:
        cam_payload = json.loads((root / "cameras.json").read_text(encoding="utf-8"))
        ok, errs, parsed = validate_cameras_contract(cam_payload)
        if not ok:
            raise MultiviewContractError("Invalid cameras.json: " + "; ".join(errs))
        cam_list = parsed
    else:
        cam_list = list(cameras)
    if not cam_list:
        raise MultiviewContractError("carve_colored_visual_hull requires at least one camera")

    if bounds is None:
        if len(cam_list) >= 2:
            try:
                cx, cy, cz = visual_hull_center(cam_list)
            except MultiviewContractError:
                cx, cy, cz = (0.0, 0.0, 0.95)
        else:
            cx, cy, cz = (0.0, 0.0, 0.95)
        bounds = ((cx - 0.85, cy - 0.85, max(0.0, cz - 1.05)), (cx + 0.85, cy + 0.85, cz + 1.05))

    lo, hi = bounds
    axes: list[list[float]] = []
    for a, b in zip(lo, hi):
        if a >= b:
            raise MultiviewContractError(f"Invalid carving bounds: {bounds!r}")
        n = max(1, int(math.floor((b - a) / voxel_size)))
        axes.append([a + (i + 0.5) * voxel_size for i in range(n)])

    cam_data: list[tuple[float, float, float, float, tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], int, int, bytearray, bytes]] = []
    for cam in cam_list:
        cname = f"{cam.camera_id:02d}"
        mw, mh, mask_rgba = decode_png_rgba((root / "fmasks" / cname / f"{frame_stem}.png").read_bytes())
        iw, ih, img_rgba = decode_png_rgba((root / "images" / cname / f"{frame_stem}.png").read_bytes())
        if (mw, mh) != (cam.image_width, cam.image_height) or (iw, ih) != (cam.image_width, cam.image_height):
            raise MultiviewContractError(
                f"Image/mask dimensions mismatch for camera {cname}: img=({iw}x{ih}) mask=({mw}x{mh}) cam=({cam.image_width}x{cam.image_height})"
            )
        mask_bin = bytearray(mw * mh)
        for idx in range(mw * mh):
            if mask_rgba[idx * 4] > 127:
                mask_bin[idx] = 1
        cam_data.append((
            cam.K[0][0], cam.K[1][1], cam.K[0][2], cam.K[1][2],
            cam.world_to_camera[0], cam.world_to_camera[1], cam.world_to_camera[2],
            mw, mh, mask_bin, img_rgba,
        ))

    points_xyz: list[tuple[float, float, float]] = []
    colors_rgb: list[tuple[int, int, int]] = []
    xs, ys, zs = axes
    n_cams = len(cam_data)
    for x in xs:
        for y in ys:
            for z in zs:
                r_sum = 0
                g_sum = 0
                b_sum = 0
                inside_all = True
                for fx, fy, cx, cy, r0, r1, r2, mw, mh, mask_bin, img_rgba in cam_data:
                    zc = r2[0] * x + r2[1] * y + r2[2] * z + r2[3]
                    if zc <= 1e-8:
                        inside_all = False
                        break
                    inv_z = 1.0 / zc
                    xc = r0[0] * x + r0[1] * y + r0[2] * z + r0[3]
                    yc = r1[0] * x + r1[1] * y + r1[2] * z + r1[3]
                    u = int(round(fx * xc * inv_z + cx))
                    v = int(round(fy * yc * inv_z + cy))
                    if u < 0 or u >= mw or v < 0 or v >= mh:
                        inside_all = False
                        break
                    pix = v * mw + u
                    if not mask_bin[pix]:
                        inside_all = False
                        break
                    off = pix * 4
                    r_sum += img_rgba[off]
                    g_sum += img_rgba[off + 1]
                    b_sum += img_rgba[off + 2]
                if inside_all:
                    points_xyz.append((round(x, 6), round(y, 6), round(z, 6)))
                    colors_rgb.append((
                        min(255, max(0, int(round(r_sum / n_cams)))),
                        min(255, max(0, int(round(g_sum / n_cams)))),
                        min(255, max(0, int(round(b_sum / n_cams)))),
                    ))

    return {
        "ok": len(points_xyz) > 0,
        "points_xyz": points_xyz,
        "colors_rgb": colors_rgb,
        "points_count": len(points_xyz),
        "frame_index": fidx,
        "frame_stem": frame_stem,
        "voxel_size": voxel_size,
        "bounds": [list(lo), list(hi)],
    }


def write_sparse_point_cloud_ply(
    path: Path | str,
    points_xyz: Sequence[Vec],
    colors_rgb: Sequence[tuple[int, int, int]],
) -> Path:
    """Write a standard binary little-endian PLY point cloud (``<fffBBB`` per vertex) atomically."""
    if len(points_xyz) != len(colors_rgb):
        raise MultiviewContractError(
            f"points_xyz ({len(points_xyz)}) and colors_rgb ({len(colors_rgb)}) length mismatch"
        )
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points_xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    payload = bytearray(header)
    for pt, col in zip(points_xyz, colors_rgb):
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise MultiviewContractError(f"Non-finite vertex coordinate: {pt!r}")
        r, g, b = int(col[0]), int(col[1]), int(col[2])
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise MultiviewContractError(f"RGB color out of [0, 255]: {col!r}")
        payload.extend(struct.pack("<fffBBB", x, y, z, r, g, b))

    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(bytes(payload))
    os.replace(tmp, dst)
    return dst


def export_nerfstudio(
    dataset_dir: Path | str,
    out_dir: Path | str,
    frame_index: int = 0,
    voxel_size: float = 0.08,
    *,
    overwrite: bool = True,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
    y_up_input: bool = False,
) -> dict[str, Any]:
    """Export a calibrated multi-view dataset frame to Nerfstudio format (``transforms.json``, RGBA images, ``sparse_pcd.ply``)."""
    src = Path(dataset_dir).resolve()
    ds = validate_training_dataset(src)
    if not ds["ok"]:
        raise MultiviewContractError("Cannot export invalid dataset: " + "; ".join(ds["errors"]))
    cameras: list[CaptureCamera] = ds["cameras"]
    frames_stems: list[str] = ds["frames"]
    fidx = _strict_int("frame_index", frame_index)
    if not (0 <= fidx < len(frames_stems)):
        raise MultiviewContractError(f"frame_index {fidx} out of range for {len(frames_stems)} frames")
    frame_stem = frames_stems[fidx]

    hull = carve_colored_visual_hull(
        src, cameras=cameras, frame_index=fidx, voxel_size=voxel_size, bounds=bounds
    )
    ns_points = points_to_nerfstudio(hull["points_xyz"], y_up_input=y_up_input)

    dst = Path(out_dir).resolve()
    with staging_directory(dst, overwrite=overwrite) as stage:
        img_out_dir = stage / "images"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        ns_frames: list[dict[str, Any]] = []
        for cam in cameras:
            cname = f"{cam.camera_id:02d}"
            iw, ih, img_rgba = decode_png_rgba((src / "images" / cname / f"{frame_stem}.png").read_bytes())
            _, _, mask_rgba = decode_png_rgba((src / "fmasks" / cname / f"{frame_stem}.png").read_bytes())
            rgba_masked = bytearray(iw * ih * 4)
            for idx in range(iw * ih):
                off = idx * 4
                alpha = mask_rgba[off]
                if alpha > 0:
                    rgba_masked[off] = img_rgba[off]
                    rgba_masked[off + 1] = img_rgba[off + 1]
                    rgba_masked[off + 2] = img_rgba[off + 2]
                    rgba_masked[off + 3] = alpha
                else:
                    rgba_masked[off] = 0
                    rgba_masked[off + 1] = 0
                    rgba_masked[off + 2] = 0
                    rgba_masked[off + 3] = 0
            rel_img = f"images/cam_{cname}.png"
            (stage / rel_img).write_bytes(encode_png_rgba(iw, ih, bytes(rgba_masked)))
            frame_entry = camera_to_nerfstudio(cam, y_up_input=y_up_input)
            frame_entry["file_path"] = rel_img
            ns_frames.append(frame_entry)

        write_sparse_point_cloud_ply(stage / "sparse_pcd.ply", ns_points, hull["colors_rgb"])
        first = ns_frames[0]
        transforms_payload: dict[str, Any] = {
            "camera_model": "OPENCV",
            "w": first["w"],
            "h": first["h"],
            "fl_x": first["fl_x"],
            "fl_y": first["fl_y"],
            "cx": first["cx"],
            "cy": first["cy"],
            "ply_file_path": "sparse_pcd.ply",
            "frames": ns_frames,
        }
        write_json_atomic(stage / "transforms.json", transforms_payload)

    return {
        "out_dir": str(dst),
        "transforms_path": str(dst / "transforms.json"),
        "ply_path": str(dst / "sparse_pcd.ply"),
        "camera_count": len(cameras),
        "points_count": hull["points_count"],
        "frame_index": fidx,
        "frame_stem": frame_stem,
    }


# ---------------------------------------------------------------------------
# 8. 4D Gaussian Math Core, 4dgs-render/1 Schema Validator & Pure-Stdlib SSIM/L1
# ---------------------------------------------------------------------------


def _quat_normalize(q: Sequence[float], name: str = "quaternion") -> tuple[float, float, float, float]:
    if len(q) != 4:
        raise MultiviewContractError(f"{name} must have 4 components, got {len(q)}")
    vals = tuple(float(v) for v in q)
    if not all(math.isfinite(v) for v in vals):
        raise MultiviewContractError(f"{name} contains non-finite entries")
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-12:
        raise MultiviewContractError(f"{name} has near-zero norm")
    inv = 1.0 / norm
    return (vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv)


def rotation4(
    q_left: Sequence[float],
    q_right: Sequence[float],
) -> tuple[tuple[float, float, float, float], ...]:
    """Build a proper SO(4) 4x4 orthogonal rotation matrix from a pair of unit quaternions ``(q_left, q_right)``."""
    a, b, c, d = _quat_normalize(q_left, "q_left")
    p, q, r, s = _quat_normalize(q_right, "q_right")
    L = (
        (a, -b, -c, -d),
        (b, a, -d, c),
        (c, d, a, -b),
        (d, -c, b, a),
    )
    R = (
        (p, -q, -r, -s),
        (q, p, s, -r),
        (r, -s, p, q),
        (s, r, -q, p),
    )
    return _mat4_mul(L, R)


def covariance4(
    q_left: Sequence[float],
    q_right: Sequence[float],
    scale4: Sequence[float],
) -> tuple[tuple[float, float, float, float], ...]:
    """Build a symmetric positive-definite 4x4 Gaussian covariance ``R diag(s^2) R^T`` from SO(4) rotor and 4D scales."""
    if len(scale4) != 4:
        raise MultiviewContractError(f"scale4 must have 4 entries, got {len(scale4)}")
    sc = tuple(float(v) for v in scale4)
    if any(not math.isfinite(v) or v <= 0.0 for v in sc):
        raise MultiviewContractError(f"scale4 entries must be finite and strictly positive, got {scale4!r}")
    R = rotation4(q_left, q_right)
    RS = tuple(tuple(R[i][j] * sc[j] for j in range(4)) for i in range(4))
    return tuple(
        tuple(sum(RS[i][k] * RS[j][k] for k in range(4)) for j in range(4))
        for i in range(4)
    )


def evaluate_conditional_4d(
    mean4: Sequence[float],
    cov4: Sequence[Sequence[float]],
    t: float,
) -> dict[str, Any]:
    """Condition a 4D Gaussian ``N(mean4, cov4)`` at time ``t`` via exact Schur complement."""
    if len(mean4) != 4 or not all(math.isfinite(float(v)) for v in mean4):
        raise MultiviewContractError(f"mean4 must be 4 finite floats, got {mean4!r}")
    if len(cov4) != 4 or any(len(row) != 4 for row in cov4):
        raise MultiviewContractError("cov4 must be a 4x4 matrix")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)):
        raise MultiviewContractError(f"t must be finite, got {t!r}")
    mu = tuple(float(v) for v in mean4)
    S = tuple(tuple(float(v) for v in row) for row in cov4)
    if not all(math.isfinite(v) for row in S for v in row):
        raise MultiviewContractError("cov4 contains non-finite values")
    sigma_t2 = S[3][3]
    if sigma_t2 <= 1e-12:
        raise MultiviewContractError(f"Temporal variance cov4[3][3] must be positive, got {sigma_t2!r}")

    s_xt = (S[0][3], S[1][3], S[2][3])
    vel = (s_xt[0] / sigma_t2, s_xt[1] / sigma_t2, s_xt[2] / sigma_t2)
    dt = float(t) - mu[3]
    mean3 = (mu[0] + vel[0] * dt, mu[1] + vel[1] * dt, mu[2] + vel[2] * dt)
    cov3 = tuple(
        tuple(S[i][j] - vel[i] * vel[j] * sigma_t2 for j in range(3))
        for i in range(3)
    )
    marginal_weight = math.exp(-0.5 * (dt * dt) / sigma_t2)
    return {
        "mean3": mean3,
        "velocity": vel,
        "cov3": cov3,
        "marginal_weight": marginal_weight,
        "sigma_t": math.sqrt(sigma_t2),
        "dt": dt,
    }


_SH_C0: float = 0.28209479177387814
_SH_C1: float = 0.4886025119029199
_SH_C2: tuple[float, ...] = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
_SH_C3: tuple[float, ...] = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def sh_color(
    sh_coeffs: Sequence[Sequence[float]],
    view_dir: Vec,
    degree: int = 3,
    *,
    offset: float = 0.5,
    clamp: bool = True,
) -> tuple[float, float, float]:
    """Evaluate real spherical harmonics RGB color for degrees 0..3 (up to 16 basis functions)."""
    deg = _strict_int("degree", degree)
    if deg not in VALID_SH_DEGREES:
        raise MultiviewContractError(f"degree must be in {sorted(VALID_SH_DEGREES)}, got {deg}")
    num_bases = (deg + 1) * (deg + 1)
    if len(sh_coeffs) < num_bases:
        raise MultiviewContractError(
            f"sh_coeffs needs at least {num_bases} RGB coefficients for degree {deg}, got {len(sh_coeffs)}"
        )
    x, y, z = _v_norm((float(view_dir[0]), float(view_dir[1]), float(view_dir[2])))
    basis: list[float] = [_SH_C0]
    if deg >= 1:
        basis.extend((-_SH_C1 * y, _SH_C1 * z, -_SH_C1 * x))
    if deg >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        basis.extend((
            _SH_C2[0] * xy,
            _SH_C2[1] * yz,
            _SH_C2[2] * (2.0 * zz - xx - yy),
            _SH_C2[3] * xz,
            _SH_C2[4] * (xx - yy),
        ))
    if deg >= 3:
        xx, yy, zz = x * x, y * y, z * z
        xy = x * y
        basis.extend((
            _SH_C3[0] * y * (3.0 * xx - yy),
            _SH_C3[1] * xy * z,
            _SH_C3[2] * y * (4.0 * zz - xx - yy),
            _SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            _SH_C3[4] * x * (4.0 * zz - xx - yy),
            _SH_C3[5] * z * (xx - yy),
            _SH_C3[6] * x * (xx - 3.0 * yy),
        ))

    rgb = [float(offset), float(offset), float(offset)]
    for k in range(num_bases):
        coeff = sh_coeffs[k]
        if len(coeff) != 3:
            raise MultiviewContractError(f"sh_coeffs[{k}] must have 3 RGB channels, got {len(coeff)}")
        bk = basis[k]
        rgb[0] += bk * float(coeff[0])
        rgb[1] += bk * float(coeff[1])
        rgb[2] += bk * float(coeff[2])
    if clamp:
        rgb = [min(1.0, max(0.0, c)) for c in rgb]
    return (rgb[0], rgb[1], rgb[2])


def validate_4dgs_render_schema(payload: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Validate standalone ``4dgs-render/1`` checkpoint/export schema fields, dtypes, and shapes."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return False, ["4dgs-render payload must be a mapping"]

    fmt = payload.get("format")
    if fmt != "4dgs-render/1":
        errors.append(f"Expected format='4dgs-render/1', got {fmt!r}")

    sh_deg = payload.get("sh_degree")
    if isinstance(sh_deg, bool) or not isinstance(sh_deg, int) or sh_deg not in VALID_SH_DEGREES:
        errors.append(f"sh_degree must be an integer in {sorted(VALID_SH_DEGREES)}, got {sh_deg!r}")
        sh_deg_safe = 0
    else:
        sh_deg_safe = sh_deg

    if "marginal_threshold" in payload:
        mt = payload["marginal_threshold"]
        if isinstance(mt, bool) or not isinstance(mt, (int, float)) or not math.isfinite(float(mt)) or not (0.0 < float(mt) < 1.0):
            errors.append(f"marginal_threshold must be in (0, 1), got {mt!r}")

    if "time_range" in payload:
        tr = payload["time_range"]
        if (
            not isinstance(tr, (list, tuple))
            or len(tr) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in tr)
            or float(tr[0]) >= float(tr[1])
        ):
            errors.append(f"time_range must be [t_min, t_max] with t_min < t_max, got {tr!r}")

    if "fps" in payload:
        fps_v = payload["fps"]
        try:
            if isinstance(fps_v, bool):
                raise ValueError("bool")
            if Fraction(str(fps_v)) <= 0:
                errors.append(f"fps must be positive, got {fps_v!r}")
        except Exception:
            errors.append(f"invalid fps: {fps_v!r}")

    tensors = payload.get("tensors")
    if not isinstance(tensors, Mapping) or not tensors:
        errors.append("tensors must be a non-empty mapping of tensor descriptors")
        return False, errors

    declared_n = payload.get("num_gaussians")
    expected_n: int | None = None
    if declared_n is not None:
        if isinstance(declared_n, bool) or not isinstance(declared_n, int) or declared_n <= 0:
            errors.append(f"num_gaussians must be a positive integer, got {declared_n!r}")
        else:
            expected_n = declared_n

    rest_bases = (sh_deg_safe + 1) * (sh_deg_safe + 1) - 1
    required_specs: dict[str, tuple[tuple[int, ...], ...]] = {
        "xyz": ((3,),),
        "time": ((1,), ()),
        "scale": ((4,),),
        "rot_left": ((4,),),
        "rot_right": ((4,),),
        "opacity": ((1,), ()),
        "sh_dc": ((1, 3), (3,)),
    }
    if rest_bases > 0:
        required_specs["sh_rest"] = ((rest_bases, 3), (rest_bases * 3,))

    for field_name, allowed_tails in required_specs.items():
        if field_name not in tensors:
            errors.append(f"missing required tensor: {field_name!r}")
            continue
        desc = tensors[field_name]
        if not isinstance(desc, Mapping):
            errors.append(f"tensor {field_name!r} descriptor must be a mapping")
            continue
        dtype = desc.get("dtype")
        if dtype not in VALID_4DGS_DTYPES:
            errors.append(f"tensor {field_name!r}: invalid dtype {dtype!r} (expected one of {sorted(VALID_4DGS_DTYPES)})")
        shape = desc.get("shape")
        if (
            not isinstance(shape, (list, tuple))
            or not shape
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        ):
            errors.append(f"tensor {field_name!r}: invalid shape {shape!r}")
            continue
        n_dim = int(shape[0])
        if expected_n is None:
            expected_n = n_dim
        elif n_dim != expected_n:
            errors.append(f"tensor {field_name!r}: leading dim {n_dim} != expected num_gaussians {expected_n}")
        tail = tuple(int(d) for d in shape[1:])
        if tail not in allowed_tails:
            errors.append(
                f"tensor {field_name!r}: trailing shape {tail} not in allowed {list(allowed_tails)}"
            )

    return len(errors) == 0, errors


def _decode_image_rgb_planes(
    img: bytes | bytearray | Sequence[float],
    width: int,
    height: int,
) -> tuple[list[float], list[float], list[float]]:
    n_pix = width * height
    if isinstance(img, (bytes, bytearray)):
        if len(img) == n_pix * 4:
            stride = 4
        elif len(img) == n_pix * 3:
            stride = 3
        else:
            raise MultiviewContractError(
                f"Byte image length {len(img)} does not match {width}x{height} RGB or RGBA"
            )
        inv255 = 1.0 / 255.0
        r = [img[i * stride] * inv255 for i in range(n_pix)]
        g = [img[i * stride + 1] * inv255 for i in range(n_pix)]
        b = [img[i * stride + 2] * inv255 for i in range(n_pix)]
        return r, g, b
    if len(img) == n_pix * 4:
        stride = 4
    elif len(img) == n_pix * 3:
        stride = 3
    else:
        raise MultiviewContractError(
            f"Sequence image length {len(img)} does not match {width}x{height} RGB or RGBA"
        )
    r = [float(img[i * stride]) for i in range(n_pix)]
    g = [float(img[i * stride + 1]) for i in range(n_pix)]
    b = [float(img[i * stride + 2]) for i in range(n_pix)]
    return r, g, b


def _gaussian_blur_2d_separable(
    plane: Sequence[float],
    width: int,
    height: int,
    kernel: Sequence[float],
) -> list[float]:
    half = len(kernel) // 2
    # Horizontal pass
    tmp = [0.0] * (width * height)
    for y in range(height):
        row_off = y * width
        for x in range(width):
            acc = 0.0
            for k_idx, w_k in enumerate(kernel):
                sx = x + k_idx - half
                if sx < 0:
                    sx = 0
                elif sx >= width:
                    sx = width - 1
                acc += w_k * plane[row_off + sx]
            tmp[row_off + x] = acc
    # Vertical pass
    out = [0.0] * (width * height)
    for y in range(height):
        row_off = y * width
        for x in range(width):
            acc = 0.0
            for k_idx, w_k in enumerate(kernel):
                sy = y + k_idx - half
                if sy < 0:
                    sy = 0
                elif sy >= height:
                    sy = height - 1
                acc += w_k * tmp[sy * width + x]
            out[row_off + x] = acc
    return out


def compute_ssim_l1_loss(
    img_a: bytes | bytearray | Sequence[float],
    img_b: bytes | bytearray | Sequence[float],
    width: int,
    height: int,
    *,
    l1_weight: float = 0.8,
    ssim_weight: float = 0.2,
    window_size: int = 11,
    sigma: float = 1.5,
) -> dict[str, Any]:
    """Pure-stdlib 11x11 Gaussian-windowed SSIM + L1 photometric evaluator over RGB/RGBA images."""
    wi = _strict_int("width", width)
    hi = _strict_int("height", height)
    ws = _strict_int("window_size", window_size)
    if wi <= 0 or hi <= 0:
        raise MultiviewContractError(f"Image dimensions must be positive, got ({wi}, {hi})")
    if ws <= 0 or ws % 2 == 0:
        raise MultiviewContractError(f"window_size must be a positive odd integer, got {ws}")
    if not math.isfinite(sigma) or sigma <= 0.0:
        raise MultiviewContractError(f"sigma must be positive and finite, got {sigma!r}")

    planes_a = _decode_image_rgb_planes(img_a, wi, hi)
    planes_b = _decode_image_rgb_planes(img_b, wi, hi)
    n_pix = wi * hi

    # Separable 1D Gaussian kernel (equivalent to exact 2D window_size x window_size Gaussian)
    half = ws // 2
    raw_k = [math.exp(-0.5 * ((i - half) / sigma) ** 2) for i in range(ws)]
    k_sum = sum(raw_k)
    kernel = [v / k_sum for v in raw_k]

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    l1_acc = 0.0
    mse_acc = 0.0
    ssim_acc = 0.0

    for ch in range(3):
        pa = planes_a[ch]
        pb = planes_b[ch]
        for i in range(n_pix):
            diff = pa[i] - pb[i]
            l1_acc += abs(diff)
            mse_acc += diff * diff
        mu_a = _gaussian_blur_2d_separable(pa, wi, hi, kernel)
        mu_b = _gaussian_blur_2d_separable(pb, wi, hi, kernel)
        pa2 = [v * v for v in pa]
        pb2 = [v * v for v in pb]
        pab = [pa[i] * pb[i] for i in range(n_pix)]
        mu_a2 = _gaussian_blur_2d_separable(pa2, wi, hi, kernel)
        mu_b2 = _gaussian_blur_2d_separable(pb2, wi, hi, kernel)
        mu_ab = _gaussian_blur_2d_separable(pab, wi, hi, kernel)
        for i in range(n_pix):
            ma = mu_a[i]
            mb = mu_b[i]
            ma2 = ma * ma
            mb2 = mb * mb
            sig_a2 = max(0.0, mu_a2[i] - ma2)
            sig_b2 = max(0.0, mu_b2[i] - mb2)
            sig_ab = mu_ab[i] - ma * mb
            num = (2.0 * ma * mb + c1) * (2.0 * sig_ab + c2)
            den = (ma2 + mb2 + c1) * (sig_a2 + sig_b2 + c2)
            ssim_acc += num / den

    denom = float(n_pix * 3)
    l1 = l1_acc / denom
    mse = mse_acc / denom
    ssim = ssim_acc / denom
    ssim_loss = 1.0 - ssim
    total_loss = l1_weight * l1 + ssim_weight * ssim_loss
    psnr = float("inf") if mse <= 1e-15 else -10.0 * math.log10(mse)
    return {
        "l1": l1,
        "ssim": ssim,
        "ssim_loss": ssim_loss,
        "loss": total_loss,
        "psnr": psnr,
        "width": wi,
        "height": hi,
        "window_size": ws,
    }


# ---------------------------------------------------------------------------
# 9. Periodic Cubic B-Spline Orbit Trajectory, Viewer Orbit Camera, Lock & SHA-256
# ---------------------------------------------------------------------------


def _rotmat_to_quat(R: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Convert a 3x3 SO(3) rotation matrix to a unit quaternion ``(w, x, y, z)`` via Shepperd's method."""
    r00, r01, r02 = R[0][0], R[0][1], R[0][2]
    r10, r11, r12 = R[1][0], R[1][1], R[1][2]
    r20, r21, r22 = R[2][0], R[2][1], R[2][2]
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 >= r11 and r00 >= r22:
        s = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 >= r22:
        s = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    return _quat_normalize((w, x, y, z))


def _quat_to_rotmat(q: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    """Convert a unit quaternion ``(w, x, y, z)`` to a 3x3 SO(3) rotation matrix."""
    w, x, y, z = _quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _quat_dot(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


def _cubic_bspline_weights(t: float) -> tuple[float, float, float, float]:
    t2 = t * t
    t3 = t2 * t
    omt = 1.0 - t
    return (
        (omt * omt * omt) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )


def build_orbit_trajectory(
    cameras: Sequence[CaptureCamera],
    num_steps: int = 36,
    mode: str = "orbit360",
) -> list[CaptureCamera]:
    """Generate a smooth periodic cubic B-spline orbit trajectory (``orbit360`` or ``orbit180``) with hemisphere-aligned quaternion interpolation."""
    n_steps = _strict_int("num_steps", num_steps)
    if n_steps <= 0:
        raise MultiviewContractError(f"num_steps must be positive, got {n_steps}")
    if mode not in ("orbit360", "orbit180"):
        raise MultiviewContractError(f"mode must be 'orbit360' or 'orbit180', got {mode!r}")
    if len(cameras) < 3:
        raise MultiviewContractError("build_orbit_trajectory requires at least 3 cameras")

    # Sort ring cameras monotonically by yaw around mean center, starting at the frontal-most camera
    cx = sum(c.position[0] for c in cameras) / len(cameras)
    cy = sum(c.position[1] for c in cameras) / len(cameras)
    cz = sum(c.position[2] for c in cameras) / len(cameras)
    ordered = sorted(
        cameras,
        key=lambda c: (math.atan2(c.position[0] - cx, -(c.position[1] - cy)) + 1e-9) % (2.0 * math.pi),
    )
    front_idx = min(
        range(len(ordered)),
        key=lambda i: abs(math.atan2(ordered[i].position[0] - cx, -(ordered[i].position[1] - cy))),
    )
    ordered = ordered[front_idx:] + ordered[:front_idx]
    m = len(ordered)
    positions = [c.position for c in ordered]
    quats: list[tuple[float, float, float, float]] = [
        _rotmat_to_quat(tuple(row[:3] for row in c.camera_to_world[:3]))
        for c in ordered
    ]
    # Global consecutive hemisphere alignment along the ring
    for i in range(1, m):
        if _quat_dot(quats[i - 1], quats[i]) < 0.0:
            q = quats[i]
            quats[i] = (-q[0], -q[1], -q[2], -q[3])

    ref = ordered[0]
    trajectory: list[CaptureCamera] = []
    for k in range(n_steps):
        if mode == "orbit360":
            u = (k / float(n_steps)) * m
        else:
            frac = 0.5 if n_steps == 1 else k / float(n_steps - 1)
            # 180-deg sweep from -90 deg to +90 deg centered at frontal control point 0
            u = ((-0.25 + 0.5 * frac) * m) % m

        base_i = int(math.floor(u)) % m
        frac_t = u - math.floor(u)
        w0, w1, w2, w3 = _cubic_bspline_weights(frac_t)
        idxs = ((base_i - 1) % m, base_i, (base_i + 1) % m, (base_i + 2) % m)

        p0, p1, p2, p3 = (positions[i] for i in idxs)
        pos = (
            w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
            w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
            w0 * p0[2] + w1 * p1[2] + w2 * p2[2] + w3 * p3[2],
        )

        # Local hemisphere alignment on the 4-point B-spline stencil to guarantee C2 wraparound
        q_ref = quats[idxs[1]]
        aligned_q: list[tuple[float, float, float, float]] = []
        for idx in idxs:
            qi = quats[idx]
            if _quat_dot(q_ref, qi) < 0.0:
                qi = (-qi[0], -qi[1], -qi[2], -qi[3])
            aligned_q.append(qi)
        q_interp = _quat_normalize((
            w0 * aligned_q[0][0] + w1 * aligned_q[1][0] + w2 * aligned_q[2][0] + w3 * aligned_q[3][0],
            w0 * aligned_q[0][1] + w1 * aligned_q[1][1] + w2 * aligned_q[2][1] + w3 * aligned_q[3][1],
            w0 * aligned_q[0][2] + w1 * aligned_q[1][2] + w2 * aligned_q[2][2] + w3 * aligned_q[3][2],
            w0 * aligned_q[0][3] + w1 * aligned_q[1][3] + w2 * aligned_q[2][3] + w3 * aligned_q[3][3],
        ))
        R = _quat_to_rotmat(q_interp)
        c2w = (
            (R[0][0], R[0][1], R[0][2], pos[0]),
            (R[1][0], R[1][1], R[1][2], pos[1]),
            (R[2][0], R[2][1], R[2][2], pos[2]),
            (0.0, 0.0, 0.0, 1.0),
        )
        w2c = _se3_invert(c2w)
        dx, dy, dz = pos[0] - cx, pos[1] - cy, pos[2] - cz
        horiz = math.hypot(dx, dy)
        yaw_deg = math.degrees(math.atan2(dx, -dy)) % 360.0
        az_deg = math.degrees(math.atan2(dy, dx)) % 360.0
        pitch_deg = math.degrees(math.atan2(dz, max(horiz, 1e-9)))
        trajectory.append(
            CaptureCamera(
                camera_id=k,
                layer_index=0,
                yaw_degrees=yaw_deg,
                azimuth_degrees=az_deg,
                pitch_degrees=pitch_deg,
                position=pos,
                K=ref.K,
                world_to_camera=w2c,
                camera_to_world=c2w,
                image_width=ref.image_width,
                image_height=ref.image_height,
            )
        )
    return trajectory


def viewer_orbit_camera(
    center: Vec,
    radius: float,
    yaw_deg: float,
    pitch_deg: float,
    world_up: Vec = (0.0, 0.0, 1.0),
    *,
    image_width: int = 128,
    image_height: int = 192,
    focal_normalized: float = DEFAULT_FRAMING.reference_focal_normalized,
) -> CaptureCamera:
    """Build an OpenCV interactive viewer orbit camera around ``center`` at spherical ``(radius, yaw_deg, pitch_deg)``."""
    if not math.isfinite(radius) or radius <= 0.0:
        raise MultiviewContractError(f"radius must be positive and finite, got {radius!r}")
    if not math.isfinite(yaw_deg) or not math.isfinite(pitch_deg):
        raise MultiviewContractError("yaw_deg and pitch_deg must be finite")
    if not (-89.9 <= pitch_deg <= 89.9):
        raise MultiviewContractError(f"pitch_deg must lie in [-89.9, 89.9], got {pitch_deg!r}")

    up_w = _v_norm((float(world_up[0]), float(world_up[1]), float(world_up[2])))
    # Choose horizontal reference front direction orthogonal to world_up (matches -Y front for Z-up)
    seed_front: Vec = (0.0, -1.0, 0.0) if abs(up_w[2]) > 0.9 else (0.0, 0.0, 1.0)
    proj = _v_dot(seed_front, up_w)
    front_ref = _v_norm((
        seed_front[0] - proj * up_w[0],
        seed_front[1] - proj * up_w[1],
        seed_front[2] - proj * up_w[2],
    ))
    right_ref = _v_norm(_v_cross(up_w, front_ref))

    yaw_r = math.radians(yaw_deg)
    pitch_r = math.radians(pitch_deg)
    cos_p = math.cos(pitch_r)
    sin_p = math.sin(pitch_r)
    cos_y = math.cos(yaw_r)
    sin_y = math.sin(yaw_r)

    offset = (
        radius * (cos_p * (cos_y * front_ref[0] + sin_y * right_ref[0]) + sin_p * up_w[0]),
        radius * (cos_p * (cos_y * front_ref[1] + sin_y * right_ref[1]) + sin_p * up_w[1]),
        radius * (cos_p * (cos_y * front_ref[2] + sin_y * right_ref[2]) + sin_p * up_w[2]),
    )
    ctr = (float(center[0]), float(center[1]), float(center[2]))
    pos = (ctr[0] + offset[0], ctr[1] + offset[1], ctr[2] + offset[2])

    forward = _v_norm(_v_sub(ctr, pos))
    right = _v_norm(_v_cross(forward, up_w))
    cam_up = _v_norm(_v_cross(right, forward))
    down = (-cam_up[0], -cam_up[1], -cam_up[2])
    t = (-_v_dot(right, pos), -_v_dot(down, pos), -_v_dot(forward, pos))
    w2c = (
        (right[0], right[1], right[2], t[0]),
        (down[0], down[1], down[2], t[1]),
        (forward[0], forward[1], forward[2], t[2]),
        (0.0, 0.0, 0.0, 1.0),
    )
    c2w = _se3_invert(w2c)
    K = compute_reference_intrinsics(image_height, image_width, focal_normalized=focal_normalized)
    az_deg = (-90.0 + yaw_deg) % 360.0
    return CaptureCamera(
        camera_id=0,
        layer_index=0,
        yaw_degrees=float(yaw_deg),
        azimuth_degrees=float(az_deg),
        pitch_degrees=float(pitch_deg),
        position=pos,
        K=K,
        world_to_camera=w2c,
        camera_to_world=c2w,
        image_width=image_width,
        image_height=image_height,
    )


def initial_viewer_pose(cameras: Sequence[CaptureCamera]) -> dict[str, Any]:
    """Derive an initial interactive orbit viewer pose ``(center, radius, yaw_deg, pitch_deg)`` from a camera rig."""
    if not cameras:
        raise MultiviewContractError("initial_viewer_pose requires at least one camera")
    if len(cameras) >= 2:
        try:
            center = visual_hull_center(cameras)
        except MultiviewContractError:
            c0 = cameras[0]
            d0 = (c0.camera_to_world[0][2], c0.camera_to_world[1][2], c0.camera_to_world[2][2])
            center = (
                c0.position[0] + DEFAULT_FRAMING.reference_radius * d0[0],
                c0.position[1] + DEFAULT_FRAMING.reference_radius * d0[1],
                c0.position[2] + DEFAULT_FRAMING.reference_radius * d0[2],
            )
    else:
        c0 = cameras[0]
        d0 = (c0.camera_to_world[0][2], c0.camera_to_world[1][2], c0.camera_to_world[2][2])
        center = (
            c0.position[0] + DEFAULT_FRAMING.reference_radius * d0[0],
            c0.position[1] + DEFAULT_FRAMING.reference_radius * d0[1],
            c0.position[2] + DEFAULT_FRAMING.reference_radius * d0[2],
        )

    radii = [
        math.sqrt(
            (c.position[0] - center[0]) ** 2
            + (c.position[1] - center[1]) ** 2
            + (c.position[2] - center[2]) ** 2
        )
        for c in cameras
    ]
    radius = sum(radii) / len(radii)
    ref_cam = min(cameras, key=lambda c: abs(((c.yaw_degrees + 180.0) % 360.0) - 180.0))
    off = _v_sub(ref_cam.position, center)
    dist = max(math.sqrt(_v_dot(off, off)), 1e-9)
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, off[2] / dist))))
    yaw_deg = math.degrees(math.atan2(off[0], -off[1]))
    cam = viewer_orbit_camera(
        center,
        radius,
        yaw_deg,
        pitch_deg,
        image_width=ref_cam.image_width,
        image_height=ref_cam.image_height,
    )
    return {
        "center": center,
        "radius": radius,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "world_up": (0.0, 0.0, 1.0),
        "camera": cam,
    }


@contextmanager
def lock_output(output_dir: Path | str, *, blocking: bool = True) -> Iterator[Path]:
    """Acquire an exclusive crash-safe advisory lock (``fcntl.flock`` + ``os.O_NOFOLLOW``) for ``output_dir``."""
    dst = Path(output_dir).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst.parent / f".{dst.name}.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags, 0o600)
    try:
        op = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, op)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def sha256_file(path: Path | str, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute streaming chunked SHA-256 hex digest of a file without loading it all into memory."""
    cs = _strict_int("chunk_size", chunk_size)
    if cs <= 0:
        raise MultiviewContractError(f"chunk_size must be positive, got {cs}")
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(cs)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Fine features wave 2 (4DAnyone F11/F14/F17/F27/F32)
# Clean-room stdlib; Apache-2.0 attribution in module docstring preserved.
# Excluded upstream parts (GVHMR/Sapiens2/Wan LoRA/SMPL-X) not used.
# ---------------------------------------------------------------------------

CANONICAL_FPS: tuple[Fraction,...]=tuple(Fraction(a,b) for a,b in
    ((12,1),(15,1),(24000,1001),(24,1),(25,1),(30000,1001),(30,1),(48,1),(50,1),(60000,1001),(60,1)))

def choose_canonical_fps(timestamps,*,candidates=CANONICAL_FPS):
    """F11: PTS-aware rational CFR clock selection.

    Scores each candidate by mean absolute deviation of frame PTS from the
    ideal CFR grid anchored at first PTS (duplicates/drops counted via
    nearest grid index collisions/gaps). Returns best Fraction + report.
    """
    pts=[Fraction(str(t)).limit_denominator(10**6) if not isinstance(t,Fraction) else t for t in timestamps]
    if len(pts)<2: raise MultiviewContractError("need >=2 timestamps")
    if any(pts[i+1]<=pts[i] for i in range(len(pts)-1)): raise MultiviewContractError("timestamps must strictly increase")
    best=None
    for fps in candidates:
        fps=Fraction(fps)
        if fps<=0: continue
        idx=[round(float((t-pts[0])*fps)) for t in pts]
        err=sum(abs(float(t-pts[0])-i/float(fps)) for t,i in zip(pts,idx))/len(pts)
        dups=len(idx)-len(set(idx)); gaps=(idx[-1]+1)-len(set(idx)) if idx else 0
        score=err+ (dups+gaps)/float(fps)/max(len(pts),1)
        rec={"fps":fps,"fps_float":float(fps),"mean_abs_error_s":err,"duplicate_slots":dups,
             "dropped_slots":max(gaps,0),"frame_count":len(pts),
             "duration_s":float(pts[-1]-pts[0]),"score":score}
        if best is None or score<best["score"]: best=rec
    if best is None: raise MultiviewContractError("no positive fps candidates")
    return best

# Rattle-own skeleton topology (not Sapiens2/Goliath/MHR schema)
RATTLE_SKELETON_BONES: tuple[tuple[str,str],...]=(
    ("pelvis","spine"),("spine","chest"),("chest","neck"),("neck","head"),
    ("chest","shoulder_l"),("shoulder_l","elbow_l"),("elbow_l","wrist_l"),
    ("chest","shoulder_r"),("shoulder_r","elbow_r"),("elbow_r","wrist_r"),
    ("pelvis","hip_l"),("hip_l","knee_l"),("knee_l","ankle_l"),
    ("pelvis","hip_r"),("hip_r","knee_r"),("knee_r","ankle_r"))

def render_skeleton_2d(joints,width,height,*,bones=RATTLE_SKELETON_BONES,thickness=2):
    """F14: depth-aware 2D skeleton raster -> RGBA bytearray.

    joints: name -> (x_px,y_px[,depth]); nearer (smaller depth) drawn brighter
    and last (painter's order far-to-near).
    """
    if width<=0 or height<=0 or thickness<1: raise MultiviewContractError("bad canvas/thickness")
    buf=bytearray(width*height*4)
    segs=[]
    for a,b in bones:
        if a not in joints or b not in joints: continue
        ja,jb=joints[a],joints[b]
        depth=0.5*((ja[2] if len(ja)>2 else 1.0)+(jb[2] if len(jb)>2 else 1.0))
        segs.append((depth,ja,jb))
    if not segs: raise MultiviewContractError("no drawable bones (joint names mismatch)")
    dmin=min(s[0] for s in segs); dmax=max(s[0] for s in segs); span=max(dmax-dmin,1e-9)
    for depth,ja,jb in sorted(segs,key=lambda s:-s[0]):
        bright=int(120+135*(1-(depth-dmin)/span))
        steps=max(2,int(math.hypot(jb[0]-ja[0],jb[1]-ja[1])*2))
        for i in range(steps+1):
            x=ja[0]+(jb[0]-ja[0])*i/steps; y=ja[1]+(jb[1]-ja[1])*i/steps
            for dy in range(thickness):
                for dx in range(thickness):
                    px,py=int(round(x))+dx,int(round(y))+dy
                    if 0<=px<width and 0<=py<height:
                        o=(py*width+px)*4; buf[o:o+4]=bytes((bright,bright//2,255-bright,255))
    for j in joints.values():
        px,py=int(round(j[0])),int(round(j[1]))
        if 0<=px<width and 0<=py<height:
            o=(py*width+px)*4; buf[o:o+4]=bytes((255,255,255,255))
    return buf

def estimate_body_height(joints):
    """F14: height from limb-ratio chain ankle->knee->hip->pelvis->...->head.

    Works on 2D or 3D joints (same units as input); averages left/right legs,
    adds head radius proxy = 0.5*neck-head segment. Falls back to y/z extent.
    """
    def dist(a,b):
        ja,jb=joints[a],joints[b]
        return math.sqrt(sum((float(ja[i])-float(jb[i]))**2 for i in range(min(len(ja),len(jb)))))
    chains=[]
    for side in ("l","r"):
        names=[f"ankle_{side}",f"knee_{side}",f"hip_{side}","pelvis","spine","chest","neck","head"]
        if all(n in joints for n in names):
            chains.append(sum(dist(names[i],names[i+1]) for i in range(len(names)-1))
                          +0.5*dist("neck","head"))
    if chains: return sum(chains)/len(chains)
    if not joints: raise MultiviewContractError("joints empty")
    axis=2 if all(len(j)>2 for j in joints.values()) else 1
    vals=[float(j[axis]) for j in joints.values()]
    return max(vals)-min(vals)

RUN_REQUEST_SCHEMA="rattle-run-request/1"
def _run_request_payload(source,references,view_plan,options):
    refs=normalize_reference_paths(source,references)
    plan=view_plan.to_dict() if hasattr(view_plan,"to_dict") else dict(view_plan or {})
    return {"schema":RUN_REQUEST_SCHEMA,"source":str(Path(source).expanduser().resolve()),
            "references":[str(p) for p in refs],"view_plan":plan,"options":dict(options or {})}
def save_run_request(output_dir,source,*,references=None,view_plan=None,options=None):
    """F17: persist run_request.json; forward-only (identical ok, differing refused)."""
    dst=Path(output_dir); dst.mkdir(parents=True,exist_ok=True)
    payload=_run_request_payload(source,references,view_plan,options)
    path=dst/"run_request.json"
    if path.exists():
        existing=json.loads(path.read_text(encoding="utf-8"))
        if existing!=payload: raise MultiviewContractError("run_request.json already exists with different request (forward-only)")
        return path
    write_json_atomic(path,payload); return path
def read_run_request(output_dir):
    path=Path(output_dir)/"run_request.json"
    if not path.is_file(): raise MultiviewContractError(f"missing run_request.json in {output_dir}")
    payload=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload,Mapping) or payload.get("schema")!=RUN_REQUEST_SCHEMA:
        raise MultiviewContractError("invalid run_request schema")
    # re-validate references against source (dedup/count rules)
    normalize_reference_paths(payload["source"],payload.get("references") or [])
    return dict(payload)

class OutputDirectory:
    """F17: forward-only output dir bound to one run request."""
    def __init__(self,path,source,**kw):
        self.path=Path(path); self.request_path=save_run_request(self.path,source,**kw)
        self.request=read_run_request(self.path)
    def product_path(self,name):
        p=(self.path/name).resolve()
        if self.path.resolve() not in p.parents and p!=self.path.resolve():
            raise MultiviewContractError("product path escapes output directory")
        return p

def initialize_from_hull(points,*,previous_points=None,k=4,dt=1.0,opacity=0.1):
    """F27: per-point Gaussian init: kNN scale + nearest-prev velocity."""
    pts=[tuple(float(c) for c in p) for p in points]
    if not pts or any(len(p)!=3 for p in pts): raise MultiviewContractError("points must be non-empty Vec3 list")
    if k<1 or dt<=0 or not 0<opacity<1: raise MultiviewContractError("bad k/dt/opacity")
    prev=[tuple(float(c) for c in p) for p in (previous_points or [])]
    out=[]
    for i,p in enumerate(pts):
        dists=sorted(math.dist(p,q) for j,q in enumerate(pts) if j!=i)
        neigh=dists[:k]
        scale=(sum(neigh)/len(neigh)) if neigh else 0.01
        scale=max(scale,1e-4)
        vel=(0.0,0.0,0.0)
        if prev:
            q=min(prev,key=lambda q:math.dist(p,q))
            vel=tuple((p[a]-q[a])/dt for a in range(3))
        out.append({"position":p,"scale":scale,"log_scale":math.log(scale),
                    "velocity":vel,"opacity":opacity,"rotation_xyzw":(0.0,0.0,0.0,1.0)})
    return out

class PipelineLifecycle:
    """F32: resumable pipeline with .restart.json source-identity guard.

    begin() creates/validates restart marker; checkpoint(stage) records
    progress; resume with different source fingerprint is refused;
    cleanup_products() removes only named products inside the dir;
    complete() removes the marker.
    """
    STAGES=("capture","carve","train","export")
    def __init__(self,output_dir,source_fingerprint):
        if not str(source_fingerprint).strip(): raise MultiviewContractError("source_fingerprint required")
        self.dir=Path(output_dir); self.fingerprint=str(source_fingerprint)
        self.marker=self.dir/".restart.json"; self.state=None
    def begin(self):
        self.dir.mkdir(parents=True,exist_ok=True)
        if self.marker.exists():
            data=json.loads(self.marker.read_text(encoding="utf-8"))
            if data.get("source_fingerprint")!=self.fingerprint:
                raise MultiviewContractError(".restart.json source identity mismatch; refusing resume")
            self.state=data; return dict(data)
        self.state={"source_fingerprint":self.fingerprint,"completed_stages":[],"products":[]}
        write_json_atomic(self.marker,self.state); return dict(self.state)
    def checkpoint(self,stage,*,products=()):
        if self.state is None: self.begin()
        if stage not in self.STAGES: raise MultiviewContractError(f"unknown stage {stage!r}")
        if stage not in self.state["completed_stages"]: self.state["completed_stages"].append(stage)
        for prod in products:
            name=str(prod)
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise MultiviewContractError("product must be relative inside output dir")
            if name not in self.state["products"]: self.state["products"].append(name)
        write_json_atomic(self.marker,self.state); return dict(self.state)
    def next_stage(self):
        if self.state is None: self.begin()
        for s in self.STAGES:
            if s not in self.state["completed_stages"]: return s
        return None
    def cleanup_products(self):
        if self.state is None: self.begin()
        removed=[]
        for name in list(self.state["products"]):
            p=(self.dir/name).resolve()
            if self.dir.resolve() not in p.parents: raise MultiviewContractError("product escapes output dir")
            if p.is_dir(): shutil.rmtree(p); removed.append(name)
            elif p.exists(): p.unlink(); removed.append(name)
        self.state["products"]=[]; write_json_atomic(self.marker,self.state)
        return removed
    def complete(self):
        if self.next_stage() is not None: raise MultiviewContractError("cannot complete: stages remain")
        self.marker.unlink(missing_ok=True); self.state=None
