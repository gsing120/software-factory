"""Rattle Head Morph: Parametric Head Sliders, Semantic Sampling & Photo-Fit Interface.

Clean-room Python 3.11+ standard-library implementation for the Rattle Software
Factory. Zero third-party runtime dependencies and zero external network calls.

Attribution (Apache-2.0):
  Architectural inspiration drawn from **GNM: Generative aNthropometric Model**
  (Google LLC, https://github.com/google/gnm, arXiv:2607.23687, licensed under
  Apache License 2.0): disentangled head identity/expression/pose sliders,
  Mari/OpenUSD UDIM 1001-1007 head region layout, 20-class semantic expression
  and demographic-axis identity sampling/blending, 68-channel OpenXR blendshape
  mapping, and multi-stage photo-fit optimization scenario contracts.
  All code here is an original clean-room Rattle stdlib implementation; no GNM
  source code or binary model weights are copied.
"""

from __future__ import annotations

import abc
import ast
import collections
import hashlib
import hmac
import json
import math
import random
import statistics
import struct
import tempfile
import time
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .human import (
    HumanDNA,
    build_human_model,
    compile_sentence_to_dna,
    match_reference_images,
)
from .materials import chromophore_skin_rgb, decode_png_rgba, delta_e_2000, srgb_to_hex, srgb_to_lab
from .mesh import Mesh, Vec
from .render import LightRig, make_portrait_camera, render_parts_to_png, render_parts_to_rgba
from .rigging import FACS_52_NAMES
from .scene import canonical_json_bytes, sha256_bytes

# ---------------------------------------------------------------------------
# Attribution & Canonical Constants
# ---------------------------------------------------------------------------

ATTRIBUTION_NOTICE = (
    "Clean-room Rattle stdlib implementation inspired by GNM (Generative aNthropometric Model, "
    "Google LLC, arXiv:2607.23687, Apache-2.0). Zero third-party dependencies; no upstream code copied."
)

UPSTREAM_ATTRIBUTION: dict[str, str] = {
    "project": "GNM (Generative aNthropometric Model)",
    "author": "Google LLC",
    "license": "Apache-2.0",
    "paper": "arXiv:2607.23687",
    "url": "https://github.com/google/gnm",
    "mode": "clean-room-rattle-stdlib",
}

UDIM_FIRST_TILE: int = 1001
UDIM_TILES_PER_ROW: int = 10

TEMPORAL_LOSS_TERMS: tuple[str, ...] = (
    "expression_temporal",
    "pose_temporal",
    "translation_temporal",
    "temporal_vertex_velocity",
    "temporal_vertex_acceleration",
)

SUPPORTED_DECODER_ACTIVATIONS: frozenset[str] = frozenset({"relu", "linear"})


class UdimTile(IntEnum):
    """Mari/OpenUSD UDIM tiles (1001-1007) separating head anatomical surfaces."""

    SKIN = 1001
    LEFT_EYE_INTERIOR = 1002
    LEFT_EYE_EXTERIOR = 1003
    RIGHT_EYE_INTERIOR = 1004
    RIGHT_EYE_EXTERIOR = 1005
    TEETH_AND_GUMS = 1006
    TONGUE = 1007


UDIM_TILE_REGIONS: dict[UdimTile, tuple[str, ...]] = {
    UdimTile.SKIN: ("skin", "body_skin", "head_skin"),
    UdimTile.LEFT_EYE_INTERIOR: ("eye_iris_l", "eye_sclera_l", "left_eye_interior"),
    UdimTile.LEFT_EYE_EXTERIOR: ("eye_cornea_l", "left_eye_exterior"),
    UdimTile.RIGHT_EYE_INTERIOR: ("eye_iris_r", "eye_sclera_r", "right_eye_interior"),
    UdimTile.RIGHT_EYE_EXTERIOR: ("eye_cornea_r", "right_eye_exterior"),
    UdimTile.TEETH_AND_GUMS: ("teeth", "upper_teeth", "lower_teeth", "gums"),
    UdimTile.TONGUE: ("tongue",),
}


def udim_tile_for_part(part_name: str) -> UdimTile:
    """Resolve a Rattle head mesh part name to its canonical UDIM tile."""
    low = str(part_name or "").strip().lower()
    for tile, aliases in UDIM_TILE_REGIONS.items():
        if any(alias in low for alias in aliases):
            return tile
    return UdimTile.SKIN


def offset_uvs_to_udim(
    uvs: Sequence[tuple[float, float]],
    tile: UdimTile | int,
) -> list[tuple[float, float]]:
    """Translate unit-square UVs into their non-overlapping Mari/OpenUSD UDIM tile."""
    tile_num = int(tile)
    if tile_num < UDIM_FIRST_TILE or tile_num > 1100:
        raise ValueError(f"UDIM tile must be in [1001, 1100], got {tile_num}")
    idx = tile_num - UDIM_FIRST_TILE
    u_off = float(idx % UDIM_TILES_PER_ROW)
    v_off = float(idx // UDIM_TILES_PER_ROW)
    return [(round(float(u) + u_off, 6), round(float(v) + v_off, 6)) for u, v in uvs]


def tile_from_udim_uv(u: float, v: float) -> int:
    """Recover UDIM tile index (1001 + int(u) + 10 * int(v)) from UDIM UV coordinates."""
    return UDIM_FIRST_TILE + int(math.floor(u)) + UDIM_TILES_PER_ROW * int(math.floor(v))


def split_triangles_by_tile(
    triangles: Sequence[tuple[int, int, int]],
    uvs: Sequence[Any],
    *,
    check_disjoint: bool = True,
) -> dict[int, dict[str, Any]]:
    """Split mesh triangles by UDIM tile using min-of-corners boundary assignment.

    Accepts ``uvs`` as either per-face corner UVs of shape ``(F, 3, 2)`` or
    per-vertex UVs of shape ``(V, 2)`` indexed by ``triangles``.

    Using the component-wise minimum of the three triangle corners places a
    triangle touching the upper integer boundary of a tile (e.g., ``u == 1.0``)
    into the lower tile rather than spilling into the next tile. When
    ``check_disjoint`` is True, raises ``ValueError`` if any triangle spans
    strictly across a tile boundary.
    """
    if not triangles:
        return {}

    first_uv = uvs[0]
    per_face_uvs = (
        isinstance(first_uv, (tuple, list))
        and len(first_uv) == 3
        and isinstance(first_uv[0], (tuple, list))
    )
    if per_face_uvs and len(uvs) != len(triangles):
        raise ValueError(
            f"Per-face uvs length ({len(uvs)}) does not match triangles length ({len(triangles)})"
        )

    split: dict[int, dict[str, Any]] = {}
    assigned_indices: set[int] = set()
    eps = 1e-5

    for f_idx, tri in enumerate(triangles):
        if len(tri) != 3:
            raise ValueError(f"Triangle {f_idx} must have 3 vertex indices, got {len(tri)}")
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if per_face_uvs:
            corners = tuple((float(c[0]), float(c[1])) for c in uvs[f_idx])
        else:
            corners = (
                (float(uvs[i0][0]), float(uvs[i0][1])),
                (float(uvs[i1][0]), float(uvs[i1][1])),
                (float(uvs[i2][0]), float(uvs[i2][1])),
            )
        for u, v in corners:
            if not (math.isfinite(u) and math.isfinite(v)):
                raise ValueError(f"Non-finite UV coordinate in triangle {f_idx}: {corners}")

        u_min = min(c[0] for c in corners)
        v_min = min(c[1] for c in corners)
        u_max = max(c[0] for c in corners)
        v_max = max(c[1] for c in corners)
        u_off = int(math.floor(u_min))
        v_off = int(math.floor(v_min))

        if check_disjoint and ((u_max - u_off) > 1.0 + eps or (v_max - v_off) > 1.0 + eps):
            raise ValueError(
                f"Triangle {f_idx} crosses UDIM tile boundary: U in [{u_min}, {u_max}], V in [{v_min}, {v_max}]"
            )

        tile = UDIM_FIRST_TILE + u_off + UDIM_TILES_PER_ROW * v_off
        local_corners = tuple(
            (round(u - u_off, 6), round(v - v_off, 6)) for u, v in corners
        )
        bucket = split.setdefault(
            tile,
            {"triangle_indices": [], "triangles": [], "local_uvs": []},
        )
        bucket["triangle_indices"].append(f_idx)
        bucket["triangles"].append((i0, i1, i2))
        bucket["local_uvs"].append(local_corners)
        assigned_indices.add(f_idx)

    if check_disjoint:
        total_assigned = sum(len(b["triangle_indices"]) for b in split.values())
        if total_assigned != len(triangles) or len(assigned_indices) != len(triangles):
            raise ValueError("UDIM tile split failed disjointness invariant")

    return split


# ---------------------------------------------------------------------------
# 1. Head Morph Sliders & OpenXR 68-Channel Bridge
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SliderSpec:
    """Metadata and mapping contract for one parametric head morph slider."""

    name: str
    group: str
    dna_field: str
    min_value: float = -3.0
    max_value: float = 3.0
    default_value: float = 0.0
    dna_center: float = 1.0
    dna_step_per_sigma: float = 0.08
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


IDENTITY_SLIDER_SPECS: tuple[SliderSpec, ...] = (
    # Craniofacial & jaw (8)
    SliderSpec("head_scale", "craniofacial", "head_size", -3.0, 3.0, 0.0, 1.0, 0.032, "Overall cranial scale"),
    SliderSpec("jaw_width", "craniofacial", "jaw_width", -3.0, 3.0, 0.0, 1.0, 0.085, "Bigonial jaw width"),
    SliderSpec("jaw_angle", "craniofacial", "jaw_angle", -3.0, 3.0, 0.0, 1.0, 0.085, "Mandibular gonial angle"),
    SliderSpec("chin_length", "craniofacial", "chin_length", -3.0, 3.0, 0.0, 1.0, 0.085, "Vertical chin height"),
    SliderSpec("chin_protrusion", "craniofacial", "chin_protrusion", -3.0, 3.0, 0.0, 1.0, 0.085, "Anterior chin projection"),
    SliderSpec("cheekbone_width", "craniofacial", "cheekbone_width", -3.0, 3.0, 0.0, 1.0, 0.085, "Bizygomatic breadth"),
    SliderSpec("cheekbone_height", "craniofacial", "cheekbone_height", -3.0, 3.0, 0.0, 1.0, 0.085, "Zygomatic elevation"),
    SliderSpec("cheek_fullness", "craniofacial", "cheek_fullness", -3.0, 3.0, 0.0, 1.0, 0.085, "Buccal tissue fullness"),
    # Forehead & brows (5)
    SliderSpec("forehead_height", "eyes_brows", "forehead_height", -3.0, 3.0, 0.0, 1.0, 0.085, "Frontal bone height"),
    SliderSpec("forehead_slope", "eyes_brows", "forehead_slope", -3.0, 3.0, 0.0, 0.5, 0.14, "Forehead inclination"),
    SliderSpec("brow_ridge", "eyes_brows", "brow_ridge", -3.0, 3.0, 0.0, 1.0, 0.085, "Supraorbital prominence"),
    SliderSpec("brow_arch", "eyes_brows", "brow_arch", -3.0, 3.0, 0.0, 0.5, 0.14, "Lateral brow arch"),
    SliderSpec("brow_thickness", "eyes_brows", "brow_thickness", -3.0, 3.0, 0.0, 1.0, 0.085, "Eyebrow density/thickness"),
    # Eyes (4)
    SliderSpec("eye_spacing", "eyes_brows", "eye_spacing", -3.0, 3.0, 0.0, 1.0, 0.075, "Interpupillary spacing"),
    SliderSpec("eye_size", "eyes_brows", "eye_size", -3.0, 3.0, 0.0, 1.0, 0.08, "Palpebral aperture size"),
    SliderSpec("eye_tilt", "eyes_brows", "eye_tilt", -3.0, 3.0, 0.0, 0.0, 0.11, "Canthal tilt"),
    SliderSpec("eye_depth", "eyes_brows", "eye_depth", -3.0, 3.0, 0.0, 1.0, 0.08, "Orbital recess depth"),
    # Nose (4)
    SliderSpec("nose_length", "nose", "nose_length", -3.0, 3.0, 0.0, 1.0, 0.085, "Nasion-to-subnasale length"),
    SliderSpec("nose_width", "nose", "nose_width", -3.0, 3.0, 0.0, 1.0, 0.085, "Alar base width"),
    SliderSpec("nose_bridge", "nose", "nose_bridge", -3.0, 3.0, 0.0, 1.0, 0.085, "Nasal dorsum prominence"),
    SliderSpec("nose_tip_tilt", "nose", "nose_tip_tilt", -3.0, 3.0, 0.0, 0.0, 0.11, "Nasolabial tip rotation"),
    # Mouth & ears (5)
    SliderSpec("lip_fullness_upper", "mouth_ears", "lip_fullness_upper", -3.0, 3.0, 0.0, 1.0, 0.085, "Upper vermilion fullness"),
    SliderSpec("lip_fullness_lower", "mouth_ears", "lip_fullness_lower", -3.0, 3.0, 0.0, 1.0, 0.085, "Lower vermilion fullness"),
    SliderSpec("mouth_width", "mouth_ears", "mouth_width", -3.0, 3.0, 0.0, 1.0, 0.085, "Oral commissure width"),
    SliderSpec("ear_size", "mouth_ears", "ear_size", -3.0, 3.0, 0.0, 1.0, 0.085, "Pinna overall scale"),
    SliderSpec("ear_protrusion", "mouth_ears", "ear_protrusion", -3.0, 3.0, 0.0, 0.5, 0.14, "Auricular flare"),
)

IDENTITY_SLIDER_MAP: dict[str, SliderSpec] = {spec.name: spec for spec in IDENTITY_SLIDER_SPECS}

POSE_SLIDER_BOUNDS: dict[str, tuple[float, float]] = {
    "neck_yaw_deg": (-65.0, 65.0),
    "neck_pitch_deg": (-40.0, 40.0),
    "neck_roll_deg": (-35.0, 35.0),
    "eye_yaw_deg": (-30.0, 30.0),
    "eye_pitch_deg": (-22.0, 22.0),
    "jaw_open_deg": (0.0, 35.0),
}

# 68 OpenXR XR_FB_face_tracking2 / Android XR blendshape channels:
# 52 core FACS-aligned channels + 16 extended tongue/lip/cheek channels.
OPENXR_EXTRA_16_NAMES: tuple[str, ...] = (
    "jawThrust",
    "lipSuckUpperLeft",
    "lipSuckUpperRight",
    "lipSuckLowerLeft",
    "lipSuckLowerRight",
    "lipTightenerLeft",
    "lipTightenerRight",
    "chinRaiserBottom",
    "chinRaiserTop",
    "tongueTipInterdental",
    "tongueTipAlveolar",
    "tongueFrontDorsalPalate",
    "tongueMidDorsalPalate",
    "tongueBackDorsalVelar",
    "tongueTipDown",
    "tongueRetreat",
)

OPENXR_68_NAMES: tuple[str, ...] = tuple(FACS_52_NAMES) + OPENXR_EXTRA_16_NAMES

_FACS_SET: frozenset[str] = frozenset(FACS_52_NAMES)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def facs_to_openxr_weights(facs_weights: Mapping[str, float]) -> dict[str, float]:
    """Map 52 FACS weights into the 68-channel OpenXR facial blendshape vector."""
    clean = {k: round(_clamp(float(v), 0.0, 1.0), 5) for k, v in facs_weights.items() if k in _FACS_SET}
    out: dict[str, float] = {name: clean.get(name, 0.0) for name in FACS_52_NAMES}
    roll_u = clean.get("mouthRollUpper", 0.0)
    roll_l = clean.get("mouthRollLower", 0.0)
    press_l = clean.get("mouthPressLeft", 0.0)
    press_r = clean.get("mouthPressRight", 0.0)
    shrug_u = clean.get("mouthShrugUpper", 0.0)
    shrug_l = clean.get("mouthShrugLower", 0.0)
    tongue = clean.get("tongueOut", 0.0)
    out.update({
        "jawThrust": round(clean.get("jawForward", 0.0) * 0.85, 5),
        "lipSuckUpperLeft": round(roll_u * 0.9, 5),
        "lipSuckUpperRight": round(roll_u * 0.9, 5),
        "lipSuckLowerLeft": round(roll_l * 0.9, 5),
        "lipSuckLowerRight": round(roll_l * 0.9, 5),
        "lipTightenerLeft": round(press_l * 0.85, 5),
        "lipTightenerRight": round(press_r * 0.85, 5),
        "chinRaiserBottom": round(shrug_l * 0.85, 5),
        "chinRaiserTop": round(shrug_u * 0.85, 5),
        "tongueTipInterdental": round(tongue * 0.5, 5),
        "tongueTipAlveolar": round(tongue * 0.25, 5),
        "tongueFrontDorsalPalate": round(tongue * 0.2, 5),
        "tongueMidDorsalPalate": round(tongue * 0.15, 5),
        "tongueBackDorsalVelar": 0.0,
        "tongueTipDown": round(tongue * 0.25, 5),
        "tongueRetreat": round(max(0.0, 0.15 * clean.get("mouthClose", 0.0) * (1.0 - tongue)), 5),
    })
    return out


def openxr_to_facs_weights(openxr_weights: Mapping[str, float]) -> dict[str, float]:
    """Project 68-channel OpenXR blendshape weights back to the 52 FACS channels."""
    out: dict[str, float] = {}
    for name in FACS_52_NAMES:
        val = float(openxr_weights.get(name, 0.0))
        if val > 1e-6:
            out[name] = round(_clamp(val, 0.0, 1.0), 5)
    # Fold OpenXR extended lip-suck/tightener channels back when base FACS channel is unset
    if "mouthRollUpper" not in out:
        suck_u = 0.5 * (float(openxr_weights.get("lipSuckUpperLeft", 0.0)) + float(openxr_weights.get("lipSuckUpperRight", 0.0)))
        if suck_u > 1e-5:
            out["mouthRollUpper"] = round(_clamp(suck_u, 0.0, 1.0), 5)
    if "mouthRollLower" not in out:
        suck_l = 0.5 * (float(openxr_weights.get("lipSuckLowerLeft", 0.0)) + float(openxr_weights.get("lipSuckLowerRight", 0.0)))
        if suck_l > 1e-5:
            out["mouthRollLower"] = round(_clamp(suck_l, 0.0, 1.0), 5)
    if "jawForward" not in out and float(openxr_weights.get("jawThrust", 0.0)) > 1e-5:
        out["jawForward"] = round(_clamp(float(openxr_weights["jawThrust"]), 0.0, 1.0), 5)
    return out


# Canonical Khronos XR_ANDROID_face_tracking 68-channel table (63 facial + 5 tongue).
XR_ANDROID_68_NAMES: tuple[str, ...] = (
    "BrowLowererL",
    "BrowLowererR",
    "CheekPuffL",
    "CheekPuffR",
    "CheekRaiserL",
    "CheekRaiserR",
    "CheekSuckL",
    "CheekSuckR",
    "ChinRaiserB",
    "ChinRaiserT",
    "DimplerL",
    "DimplerR",
    "EyesClosedL",
    "EyesClosedR",
    "EyesLookDownL",
    "EyesLookDownR",
    "EyesLookLeftL",
    "EyesLookLeftR",
    "EyesLookRightL",
    "EyesLookRightR",
    "EyesLookUpL",
    "EyesLookUpR",
    "InnerBrowRaiserL",
    "InnerBrowRaiserR",
    "JawDrop",
    "JawSidewaysLeft",
    "JawSidewaysRight",
    "JawThrust",
    "LidTightenerL",
    "LidTightenerR",
    "LipCornerDepressorL",
    "LipCornerDepressorR",
    "LipCornerPullerL",
    "LipCornerPullerR",
    "LipFunnelerLB",
    "LipFunnelerLT",
    "LipFunnelerRB",
    "LipFunnelerRT",
    "LipPressorL",
    "LipPressorR",
    "LipPuckerL",
    "LipPuckerR",
    "LipStretcherL",
    "LipStretcherR",
    "LipSuckLB",
    "LipSuckLT",
    "LipSuckRB",
    "LipSuckRT",
    "LipTightenerL",
    "LipTightenerR",
    "LipsToward",
    "LowerLipDepressorL",
    "LowerLipDepressorR",
    "MouthLeft",
    "MouthRight",
    "NoseWrinklerL",
    "NoseWrinklerR",
    "OuterBrowRaiserL",
    "OuterBrowRaiserR",
    "UpperLidRaiserL",
    "UpperLidRaiserR",
    "UpperLipRaiserL",
    "UpperLipRaiserR",
    "TongueOut",
    "TongueLeft",
    "TongueRight",
    "TongueUp",
    "TongueDown",
)

_XR_ANDROID_NORM_TO_IDX: dict[str, int] = {
    name.lower().replace("_", ""): idx for idx, name in enumerate(XR_ANDROID_68_NAMES)
}


class _XrAndroidIdx(IntEnum):
    """Canonical Khronos XR_ANDROID_face_tracking channel indices."""

    EYES_CLOSED_L = 12
    EYES_CLOSED_R = 13
    EYES_LOOK_DOWN_L = 14
    EYES_LOOK_DOWN_R = 15
    EYES_LOOK_LEFT_L = 16
    EYES_LOOK_LEFT_R = 17
    EYES_LOOK_RIGHT_L = 18
    EYES_LOOK_RIGHT_R = 19
    EYES_LOOK_UP_L = 20
    EYES_LOOK_UP_R = 21
    JAW_DROP = 24
    LID_TIGHTENER_L = 28
    LID_TIGHTENER_R = 29
    LIPS_TOWARD = 50
    TONGUE_OUT = 63
    TONGUE_LEFT = 64
    TONGUE_RIGHT = 65
    TONGUE_UP = 66
    TONGUE_DOWN = 67


def facs_to_xr_android_68(expr: Mapping[str, float]) -> dict[str, float]:
    """Map 52 FACS weights into the canonical 68 Khronos ``XR_ANDROID_face_tracking`` channels."""
    c = {k: round(_clamp(float(v), 0.0, 1.0), 5) for k, v in expr.items() if k in _FACS_SET}
    g = c.get
    raw: dict[str, float] = {
        "BrowLowererL": g("browDownLeft", 0.0),
        "BrowLowererR": g("browDownRight", 0.0),
        "CheekPuffL": g("cheekPuff", 0.0),
        "CheekPuffR": g("cheekPuff", 0.0),
        "CheekRaiserL": g("cheekSquintLeft", 0.0),
        "CheekRaiserR": g("cheekSquintRight", 0.0),
        "CheekSuckL": 0.0,
        "CheekSuckR": 0.0,
        "ChinRaiserB": g("mouthShrugLower", 0.0),
        "ChinRaiserT": g("mouthShrugUpper", 0.0),
        "DimplerL": g("mouthDimpleLeft", 0.0),
        "DimplerR": g("mouthDimpleRight", 0.0),
        "EyesClosedL": g("eyeBlinkLeft", 0.0),
        "EyesClosedR": g("eyeBlinkRight", 0.0),
        "EyesLookDownL": g("eyeLookDownLeft", 0.0),
        "EyesLookDownR": g("eyeLookDownRight", 0.0),
        "EyesLookLeftL": g("eyeLookOutLeft", 0.0),
        "EyesLookLeftR": g("eyeLookInRight", 0.0),
        "EyesLookRightL": g("eyeLookInLeft", 0.0),
        "EyesLookRightR": g("eyeLookOutRight", 0.0),
        "EyesLookUpL": g("eyeLookUpLeft", 0.0),
        "EyesLookUpR": g("eyeLookUpRight", 0.0),
        "InnerBrowRaiserL": g("browInnerUp", 0.0),
        "InnerBrowRaiserR": g("browInnerUp", 0.0),
        "JawDrop": g("jawOpen", 0.0),
        "JawSidewaysLeft": g("jawLeft", 0.0),
        "JawSidewaysRight": g("jawRight", 0.0),
        "JawThrust": g("jawForward", 0.0),
        "LidTightenerL": g("eyeSquintLeft", 0.0),
        "LidTightenerR": g("eyeSquintRight", 0.0),
        "LipCornerDepressorL": g("mouthFrownLeft", 0.0),
        "LipCornerDepressorR": g("mouthFrownRight", 0.0),
        "LipCornerPullerL": g("mouthSmileLeft", 0.0),
        "LipCornerPullerR": g("mouthSmileRight", 0.0),
        "LipFunnelerLB": g("mouthFunnel", 0.0),
        "LipFunnelerLT": g("mouthFunnel", 0.0),
        "LipFunnelerRB": g("mouthFunnel", 0.0),
        "LipFunnelerRT": g("mouthFunnel", 0.0),
        "LipPressorL": g("mouthPressLeft", 0.0),
        "LipPressorR": g("mouthPressRight", 0.0),
        "LipPuckerL": g("mouthPucker", 0.0),
        "LipPuckerR": g("mouthPucker", 0.0),
        "LipStretcherL": g("mouthStretchLeft", 0.0),
        "LipStretcherR": g("mouthStretchRight", 0.0),
        "LipSuckLB": g("mouthRollLower", 0.0),
        "LipSuckLT": g("mouthRollUpper", 0.0),
        "LipSuckRB": g("mouthRollLower", 0.0),
        "LipSuckRT": g("mouthRollUpper", 0.0),
        "LipTightenerL": round(g("mouthPressLeft", 0.0) * 0.85, 5),
        "LipTightenerR": round(g("mouthPressRight", 0.0) * 0.85, 5),
        "LipsToward": g("mouthClose", 0.0),
        "LowerLipDepressorL": g("mouthLowerDownLeft", 0.0),
        "LowerLipDepressorR": g("mouthLowerDownRight", 0.0),
        "MouthLeft": g("mouthLeft", 0.0),
        "MouthRight": g("mouthRight", 0.0),
        "NoseWrinklerL": g("noseSneerLeft", 0.0),
        "NoseWrinklerR": g("noseSneerRight", 0.0),
        "OuterBrowRaiserL": g("browOuterUpLeft", 0.0),
        "OuterBrowRaiserR": g("browOuterUpRight", 0.0),
        "UpperLidRaiserL": g("eyeWideLeft", 0.0),
        "UpperLidRaiserR": g("eyeWideRight", 0.0),
        "UpperLipRaiserL": g("mouthUpperUpLeft", 0.0),
        "UpperLipRaiserR": g("mouthUpperUpRight", 0.0),
        "TongueOut": g("tongueOut", 0.0),
        "TongueLeft": 0.0,
        "TongueRight": 0.0,
        "TongueUp": 0.0,
        "TongueDown": 0.0,
    }
    return {name: raw[name] for name in XR_ANDROID_68_NAMES}


def xr_android_68_to_facs(weights: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
    """Project canonical 68-channel ``XR_ANDROID_face_tracking`` weights back to 52 FACS channels."""
    vec = [0.0] * len(XR_ANDROID_68_NAMES)
    if isinstance(weights, Mapping):
        for key, val in weights.items():
            idx = _XR_ANDROID_NORM_TO_IDX.get(str(key).strip().lower().replace("_", ""))
            if idx is not None:
                v = float(val)
                if math.isfinite(v):
                    vec[idx] = _clamp(v, 0.0, 1.0)
    else:
        if len(weights) < len(XR_ANDROID_68_NAMES):
            raise ValueError(
                f"Expected at least {len(XR_ANDROID_68_NAMES)} XR_ANDROID weights, got {len(weights)}"
            )
        for idx in range(len(XR_ANDROID_68_NAMES)):
            v = float(weights[idx])
            if math.isfinite(v):
                vec[idx] = _clamp(v, 0.0, 1.0)

    def _w(name: str) -> float:
        return vec[_XR_ANDROID_NORM_TO_IDX[name.lower()]]

    raw_facs: dict[str, float] = {
        "eyeBlinkLeft": _w("EyesClosedL"),
        "eyeBlinkRight": _w("EyesClosedR"),
        "eyeLookDownLeft": _w("EyesLookDownL"),
        "eyeLookDownRight": _w("EyesLookDownR"),
        "eyeLookInLeft": _w("EyesLookRightL"),
        "eyeLookInRight": _w("EyesLookLeftR"),
        "eyeLookOutLeft": _w("EyesLookLeftL"),
        "eyeLookOutRight": _w("EyesLookRightR"),
        "eyeLookUpLeft": _w("EyesLookUpL"),
        "eyeLookUpRight": _w("EyesLookUpR"),
        "eyeSquintLeft": _w("LidTightenerL"),
        "eyeSquintRight": _w("LidTightenerR"),
        "eyeWideLeft": _w("UpperLidRaiserL"),
        "eyeWideRight": _w("UpperLidRaiserR"),
        "jawForward": _w("JawThrust"),
        "jawLeft": _w("JawSidewaysLeft"),
        "jawRight": _w("JawSidewaysRight"),
        "jawOpen": _w("JawDrop"),
        "mouthClose": _w("LipsToward"),
        "mouthFunnel": 0.25 * (_w("LipFunnelerLB") + _w("LipFunnelerLT") + _w("LipFunnelerRB") + _w("LipFunnelerRT")),
        "mouthPucker": 0.5 * (_w("LipPuckerL") + _w("LipPuckerR")),
        "mouthLeft": _w("MouthLeft"),
        "mouthRight": _w("MouthRight"),
        "mouthSmileLeft": _w("LipCornerPullerL"),
        "mouthSmileRight": _w("LipCornerPullerR"),
        "mouthFrownLeft": _w("LipCornerDepressorL"),
        "mouthFrownRight": _w("LipCornerDepressorR"),
        "mouthDimpleLeft": _w("DimplerL"),
        "mouthDimpleRight": _w("DimplerR"),
        "mouthStretchLeft": _w("LipStretcherL"),
        "mouthStretchRight": _w("LipStretcherR"),
        "mouthRollLower": 0.5 * (_w("LipSuckLB") + _w("LipSuckRB")),
        "mouthRollUpper": 0.5 * (_w("LipSuckLT") + _w("LipSuckRT")),
        "mouthShrugLower": _w("ChinRaiserB"),
        "mouthShrugUpper": _w("ChinRaiserT"),
        "mouthPressLeft": _w("LipPressorL") if _w("LipPressorL") > 1e-6 else _w("LipTightenerL"),
        "mouthPressRight": _w("LipPressorR") if _w("LipPressorR") > 1e-6 else _w("LipTightenerR"),
        "mouthLowerDownLeft": _w("LowerLipDepressorL"),
        "mouthLowerDownRight": _w("LowerLipDepressorR"),
        "mouthUpperUpLeft": _w("UpperLipRaiserL"),
        "mouthUpperUpRight": _w("UpperLipRaiserR"),
        "browDownLeft": _w("BrowLowererL"),
        "browDownRight": _w("BrowLowererR"),
        "browInnerUp": 0.5 * (_w("InnerBrowRaiserL") + _w("InnerBrowRaiserR")),
        "browOuterUpLeft": _w("OuterBrowRaiserL"),
        "browOuterUpRight": _w("OuterBrowRaiserR"),
        "cheekPuff": 0.5 * (_w("CheekPuffL") + _w("CheekPuffR")),
        "cheekSquintLeft": _w("CheekRaiserL"),
        "cheekSquintRight": _w("CheekRaiserR"),
        "noseSneerLeft": _w("NoseWrinklerL"),
        "noseSneerRight": _w("NoseWrinklerR"),
        "tongueOut": _w("TongueOut"),
    }
    return {
        k: round(_clamp(v, 0.0, 1.0), 5)
        for k, v in raw_facs.items()
        if v > 1e-6
    }


# ---------------------------------------------------------------------------
# 1b. Singularity-Free SO(3) Rodrigues Math, EyeLookConverter & Postprocessors
# ---------------------------------------------------------------------------


def axis_angle_to_rotation_matrix(
    rv: Sequence[float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert an axis-angle rotation vector (radians) to a 3x3 SO(3) matrix.

    Uses Rodrigues' formula with a Taylor series near ``||rv|| == 0`` so the
    mapping is singularity-free and accurate at both ``0`` and ``pi``.
    """
    if len(rv) != 3:
        raise ValueError(f"axis_angle_to_rotation_matrix expects 3 elements, got {len(rv)}")
    rx, ry, rz = float(rv[0]), float(rv[1]), float(rv[2])
    if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)):
        raise ValueError(f"Non-finite axis-angle vector: {rv!r}")

    theta2 = rx * rx + ry * ry + rz * rz
    theta = math.sqrt(theta2)
    if theta < 1e-6:
        # sin(theta)/theta and (1 - cos(theta))/theta^2 via Taylor expansion
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2

    # K = [[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]]
    # K^2 = [[-ry^2-rz^2, rx*ry, rx*rz], [rx*ry, -rx^2-rz^2, ry*rz], [rx*rz, ry*rz, -rx^2-ry^2]]
    r00 = 1.0 + b * (-(ry * ry + rz * rz))
    r01 = a * (-rz) + b * (rx * ry)
    r02 = a * ry + b * (rx * rz)

    r10 = a * rz + b * (rx * ry)
    r11 = 1.0 + b * (-(rx * rx + rz * rz))
    r12 = a * (-rx) + b * (ry * rz)

    r20 = a * (-ry) + b * (rx * rz)
    r21 = a * rx + b * (ry * rz)
    r22 = 1.0 + b * (-(rx * rx + ry * ry))
    return ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22))


def rotation_matrix_to_axis_angles(R: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Convert a 3x3 SO(3) rotation matrix to an axis-angle vector in radians.

    Extracts a unit quaternion using Shepperd's 4-branch method (avoiding
    singularities at ``theta == 0`` and ``theta == pi``), enforces ``w >= 0``
    so ``||rv|| in [0, pi]``, and converts via ``2 * atan2(||q_xyz||, w)``.
    """
    if len(R) != 3 or any(len(row) != 3 for row in R):
        raise ValueError("rotation_matrix_to_axis_angles expects a 3x3 matrix")
    m00, m01, m02 = float(R[0][0]), float(R[0][1]), float(R[0][2])
    m10, m11, m12 = float(R[1][0]), float(R[1][1]), float(R[1][2])
    m20, m21, m22 = float(R[2][0]), float(R[2][1]), float(R[2][2])
    if any(not math.isfinite(v) for v in (m00, m01, m02, m10, m11, m12, m20, m21, m22)):
        raise ValueError("rotation_matrix_to_axis_angles received non-finite entries")

    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 2.0 * math.sqrt(max(trace + 1.0, 1e-15))
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(max(1.0 + m00 - m11 - m22, 1e-15))
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(max(1.0 + m11 - m00 - m22, 1e-15))
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + m22 - m00 - m11, 1e-15))
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z

    d = math.sqrt(x * x + y * y + z * z)
    if d < 1e-12:
        return (2.0 * x, 2.0 * y, 2.0 * z)
    scale = (2.0 * math.atan2(d, w)) / d
    return (x * scale, y * scale, z * scale)


def _mat3_vec(R: Sequence[Sequence[float]], v: Vec) -> Vec:
    return (
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    )


def _rotation_matrix_to_euler_xyz(R: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """Extract extrinsic XYZ Euler angles ``(rx, ry, rz)`` from ``R = Rz @ Ry @ Rx``."""
    sy = _clamp(-float(R[2][0]), -1.0, 1.0)
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-7:
        rx = math.atan2(float(R[2][1]), float(R[2][2]))
        rz = math.atan2(float(R[1][0]), float(R[0][0]))
    else:
        rx = math.atan2(-float(R[1][2]), float(R[1][1]))
        rz = 0.0
    return (rx, ry, rz)


_EYE_LOOK_REQUIRED_KEYS: tuple[str, ...] = (
    "eyesclosedl",
    "eyesclosedr",
    "eyeslookdownl",
    "eyeslookdownr",
    "eyeslookleftl",
    "eyeslookleftr",
    "eyeslookrightl",
    "eyeslookrightr",
    "eyeslookupl",
    "eyeslookupr",
)


class EyeLookConverter:
    """Convert left/right eye axis-angle rotations to OpenXR ``EyesLook*`` weights.

    Mirrors GNM's ``EyeLookConverter``:
    - Converts axis-angle rotations (radians) to extrinsic XYZ Euler angles.
    - Scales by inverse max angles (up=15 deg, down=30 deg, in=30 deg, out=35 deg).
    - Linearly damps look weights once ``EyesClosedL/R`` exceeds ``eye_close_cutoff`` (0.5).
    - Reduces ``EyesClosedL/R`` by ``eye_close_cutoff * EyesLookDownL/R`` during downward gaze.
    """

    def __init__(
        self,
        expression_names: Sequence[str] = XR_ANDROID_68_NAMES,
        *,
        up_angle_max_deg: float = 15.0,
        down_angle_max_deg: float = 30.0,
        in_angle_max_deg: float = 30.0,
        out_angle_max_deg: float = 35.0,
        eye_close_cutoff: float = 0.5,
    ) -> None:
        if not (0.0 <= eye_close_cutoff < 1.0):
            raise ValueError(f"eye_close_cutoff must be in [0.0, 1.0), got {eye_close_cutoff!r}")
        for label, deg in (
            ("up_angle_max_deg", up_angle_max_deg),
            ("down_angle_max_deg", down_angle_max_deg),
            ("in_angle_max_deg", in_angle_max_deg),
            ("out_angle_max_deg", out_angle_max_deg),
        ):
            if not math.isfinite(deg) or deg <= 0.0:
                raise ValueError(f"{label} must be positive and finite, got {deg!r}")

        names = list(expression_names)
        norm_to_idx = {n.lower().replace("_", ""): i for i, n in enumerate(names)}
        missing = [k for k in _EYE_LOOK_REQUIRED_KEYS if k not in norm_to_idx]
        if missing:
            raise ValueError(f"expression_names missing required eye channels: {missing}")

        self.expression_names = tuple(names)
        self.up_angle_max_deg = float(up_angle_max_deg)
        self.down_angle_max_deg = float(down_angle_max_deg)
        self.in_angle_max_deg = float(in_angle_max_deg)
        self.out_angle_max_deg = float(out_angle_max_deg)
        self.eye_close_cutoff = float(eye_close_cutoff)

        self._idx = {k: norm_to_idx[k] for k in _EYE_LOOK_REQUIRED_KEYS}
        self._key_name = {k: names[norm_to_idx[k]] for k in _EYE_LOOK_REQUIRED_KEYS}
        self._up_scale = 1.0 / math.radians(self.up_angle_max_deg)
        self._down_scale = 1.0 / math.radians(self.down_angle_max_deg)
        self._in_scale = 1.0 / math.radians(self.in_angle_max_deg)
        self._out_scale = 1.0 / math.radians(self.out_angle_max_deg)

    def __call__(
        self,
        openxr_parameters: Mapping[str, float] | Sequence[float],
        left_eye_rotation: Sequence[float],
        right_eye_rotation: Sequence[float],
    ) -> dict[str, float] | list[float]:
        lx, ly, _ = _rotation_matrix_to_euler_xyz(axis_angle_to_rotation_matrix(left_eye_rotation))
        rx, ry, _ = _rotation_matrix_to_euler_xyz(axis_angle_to_rotation_matrix(right_eye_rotation))

        is_mapping = isinstance(openxr_parameters, Mapping)
        if is_mapping:
            out_map: dict[str, float] = {str(k): float(v) for k, v in openxr_parameters.items()}
            norm_existing = {k.lower().replace("_", ""): k for k in out_map}

            def _get(norm_k: str) -> float:
                actual = norm_existing.get(norm_k, self._key_name[norm_k])
                return float(out_map.get(actual, 0.0))

            def _set(norm_k: str, val: float) -> None:
                actual = norm_existing.get(norm_k, self._key_name[norm_k])
                out_map[actual] = val
        else:
            if len(openxr_parameters) != len(self.expression_names):
                raise ValueError(
                    f"Expected {len(self.expression_names)} OpenXR channels, got {len(openxr_parameters)}"
                )
            out_vec = [float(v) for v in openxr_parameters]

            def _get(norm_k: str) -> float:
                return out_vec[self._idx[norm_k]]

            def _set(norm_k: str, val: float) -> None:
                out_vec[self._idx[norm_k]] = val

        cutoff = self.eye_close_cutoff
        inv_span = 1.0 / (1.0 - cutoff)

        # Left eye
        closed_l = _get("eyesclosedl")
        damp_l = max(1.0 - max(closed_l - cutoff, 0.0) * inv_span, 0.0)
        down_l = _clamp(lx * self._down_scale * damp_l, 0.0, 1.0)
        up_l = _clamp(-lx * self._up_scale * damp_l, 0.0, 1.0)
        left_l = _clamp(ly * self._out_scale * damp_l, 0.0, 1.0)
        right_l = _clamp(-ly * self._in_scale * damp_l, 0.0, 1.0)
        _set("eyeslookdownl", down_l)
        _set("eyeslookupl", up_l)
        _set("eyeslookleftl", left_l)
        _set("eyeslookrightl", right_l)
        _set("eyesclosedl", max(closed_l - cutoff * down_l, 0.0))

        # Right eye
        closed_r = _get("eyesclosedr")
        damp_r = max(1.0 - max(closed_r - cutoff, 0.0) * inv_span, 0.0)
        down_r = _clamp(rx * self._down_scale * damp_r, 0.0, 1.0)
        up_r = _clamp(-rx * self._up_scale * damp_r, 0.0, 1.0)
        left_r = _clamp(ry * self._in_scale * damp_r, 0.0, 1.0)
        right_r = _clamp(-ry * self._out_scale * damp_r, 0.0, 1.0)
        _set("eyeslookdownr", down_r)
        _set("eyeslookupr", up_r)
        _set("eyeslookleftr", left_r)
        _set("eyeslookrightr", right_r)
        _set("eyesclosedr", max(closed_r - cutoff * down_r, 0.0))

        return out_map if is_mapping else out_vec

    convert = __call__


def _unpack_xr_frame(
    frame: Mapping[str, float] | Sequence[float],
) -> tuple[list[float], bool, dict[str, str], dict[str, float]]:
    """Convert a single XR_ANDROID_68 frame (dict or sequence) into an indexed float vector."""
    if isinstance(frame, Mapping):
        vec = [0.0] * len(XR_ANDROID_68_NAMES)
        raw_map = {str(k): float(v) for k, v in frame.items()}
        norm_to_orig: dict[str, str] = {}
        for k, v in raw_map.items():
            nk = k.lower().replace("_", "")
            norm_to_orig[nk] = k
            idx = _XR_ANDROID_NORM_TO_IDX.get(nk)
            if idx is not None:
                vec[idx] = v
        return vec, True, norm_to_orig, raw_map
    if len(frame) < len(XR_ANDROID_68_NAMES):
        raise ValueError(
            f"Expected single frame of at least {len(XR_ANDROID_68_NAMES)} OpenXR channels, got {len(frame)}"
        )
    return [float(v) for v in frame], False, {}, {}


def _repack_xr_frame(
    vec: list[float],
    is_mapping: bool,
    norm_to_orig: dict[str, str],
    raw_map: dict[str, float],
    modified_indices: Sequence[int],
) -> dict[str, float] | list[float]:
    if not is_mapping:
        return vec
    out = dict(raw_map)
    for idx in modified_indices:
        canon = XR_ANDROID_68_NAMES[idx]
        key = norm_to_orig.get(canon.lower(), canon)
        out[key] = vec[idx]
    return out


class AnimationSignalPostprocessor(abc.ABC):
    """Stateful per-frame OpenXR blendshape animation signal postprocessor."""

    @abc.abstractmethod
    def postprocess(
        self, expression_parameters: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float] | list[float]:
        raise NotImplementedError

    def __call__(
        self, expression_parameters: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float] | list[float]:
        return self.postprocess(expression_parameters)


class SelectiveSmoothingPostprocessor(AnimationSignalPostprocessor):
    """Adaptive mid-range temporal smoothing for jittery OpenXR channels (JawDrop, TongueOut).

    Applies maximum smoothing near 0.5 and decays quadratically to 0 at 0.0 and 1.0,
    preserving crisp closed/extreme poses while damping mid-range flicker.
    """

    _INDICES: tuple[int, ...] = (_XrAndroidIdx.JAW_DROP, _XrAndroidIdx.TONGUE_OUT)

    def __init__(self, *, max_smoothing: float = 0.8, momentum: float = 0.75) -> None:
        if not (0.0 <= max_smoothing <= 1.0):
            raise ValueError(f"max_smoothing must be in [0.0, 1.0], got {max_smoothing!r}")
        if not (0.0 <= momentum <= 2.0):
            raise ValueError(f"momentum must be in [0.0, 2.0], got {momentum!r}")
        self.max_smoothing = float(max_smoothing)
        self.momentum = float(momentum)
        self._previous: list[float] | None = None

    def reset(self) -> None:
        self._previous = None

    def postprocess(
        self, expression_parameters: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float] | list[float]:
        vec, is_map, norm_to_orig, raw_map = _unpack_xr_frame(expression_parameters)
        if self._previous is None:
            self._previous = list(vec)
            return _repack_xr_frame(list(vec), is_map, norm_to_orig, raw_map, ())

        out = list(vec)
        for idx in self._INDICES:
            curr = vec[idx]
            prev = self._previous[idx]
            term1 = abs(0.5 - curr)
            term2 = abs(0.5 - prev)
            term3 = self.momentum * abs(0.5 - 0.5 * (prev + curr))
            inner_max = max(term1, term2, term3)
            clamped = _clamp(2.0 * inner_max, 0.0, 1.0)
            weight = (1.0 - clamped) ** 2
            smooth_factor = weight * self.max_smoothing
            out[idx] = prev * smooth_factor + curr * (1.0 - smooth_factor)

        self._previous = list(out)
        return _repack_xr_frame(out, is_map, norm_to_orig, raw_map, self._INDICES)


class TonguePostprocessor(AnimationSignalPostprocessor):
    """9-frame median filter on TongueOut + jaw-opening and lips-toward collision rules."""

    _MODIFIED_INDICES: tuple[int, ...] = (
        _XrAndroidIdx.JAW_DROP,
        _XrAndroidIdx.LIPS_TOWARD,
        _XrAndroidIdx.TONGUE_OUT,
        _XrAndroidIdx.TONGUE_UP,
        _XrAndroidIdx.TONGUE_DOWN,
    )

    def __init__(self, *, median_window: int = 9) -> None:
        if median_window < 1:
            raise ValueError(f"median_window must be >= 1, got {median_window!r}")
        self.median_window = int(median_window)
        self._history: collections.deque[float] = collections.deque(maxlen=self.median_window)

    def reset(self) -> None:
        self._history.clear()

    @staticmethod
    def _open_mouth_for_tongue(
        out: list[float],
        expr_idx: int,
        min_jaw_drop: float,
        low_threshold: float,
        high_threshold: float,
    ) -> None:
        jaw_idx = _XrAndroidIdx.JAW_DROP
        t_out_idx = _XrAndroidIdx.TONGUE_OUT
        if out[jaw_idx] < min_jaw_drop and (
            out[t_out_idx] > low_threshold or out[expr_idx] > low_threshold
        ):
            t = (max(out[expr_idx], out[t_out_idx]) - low_threshold) / (high_threshold - low_threshold)
            t = _clamp(t, 0.0, 1.0)
            out[jaw_idx] = max(out[jaw_idx], t * min_jaw_drop + (1.0 - t) * out[jaw_idx])

    def postprocess(
        self, expression_parameters: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float] | list[float]:
        vec, is_map, norm_to_orig, raw_map = _unpack_xr_frame(expression_parameters)
        out = list(vec)

        t_out_idx = _XrAndroidIdx.TONGUE_OUT
        self._history.append(out[t_out_idx])
        if len(self._history) >= 3:
            out[t_out_idx] = float(statistics.median(self._history))

        self._open_mouth_for_tongue(out, _XrAndroidIdx.TONGUE_DOWN, 0.45, 0.15, 0.30)
        self._open_mouth_for_tongue(out, _XrAndroidIdx.TONGUE_UP, 0.55, 0.10, 0.25)

        jaw_drop = out[_XrAndroidIdx.JAW_DROP]
        new_tongue_out = min(jaw_drop / 0.3, out[t_out_idx])
        new_tongue_down = min(out[_XrAndroidIdx.TONGUE_DOWN], new_tongue_out * new_tongue_out)
        new_tongue_up = min(out[_XrAndroidIdx.TONGUE_UP], new_tongue_out * new_tongue_out)
        new_lips_toward = min(
            out[_XrAndroidIdx.LIPS_TOWARD],
            max(0.0, 1.0 - new_tongue_out / 0.5),
        )

        out[t_out_idx] = new_tongue_out
        out[_XrAndroidIdx.TONGUE_DOWN] = new_tongue_down
        out[_XrAndroidIdx.TONGUE_UP] = new_tongue_up
        out[_XrAndroidIdx.LIPS_TOWARD] = new_lips_toward
        return _repack_xr_frame(out, is_map, norm_to_orig, raw_map, self._MODIFIED_INDICES)


class EyeWinkPostprocessor(AnimationSignalPostprocessor):
    """Lid-tightener threshold interpolation (0.70 -> 0.80) ensuring crisp eye closure on winks."""

    _MODIFIED_INDICES: tuple[int, ...] = (
        _XrAndroidIdx.EYES_CLOSED_L,
        _XrAndroidIdx.EYES_CLOSED_R,
    )

    def __init__(
        self,
        *,
        eye_close_threshold: float = 0.80,
        eye_start_closing_threshold: float = 0.70,
    ) -> None:
        if eye_close_threshold <= eye_start_closing_threshold:
            raise ValueError(
                f"eye_close_threshold ({eye_close_threshold}) must exceed "
                f"eye_start_closing_threshold ({eye_start_closing_threshold})"
            )
        self.eye_close_threshold = float(eye_close_threshold)
        self.eye_start_closing_threshold = float(eye_start_closing_threshold)

    def _interp_close(self, eye_closed: float, lid_tightener: float) -> float:
        eye_wink = min(1.0, eye_closed + lid_tightener * 0.5)
        fully_closed = 1.0 - lid_tightener * 0.5
        if eye_wink > self.eye_close_threshold:
            return fully_closed
        if eye_wink > self.eye_start_closing_threshold:
            t = (eye_wink - self.eye_start_closing_threshold) / (
                self.eye_close_threshold - self.eye_start_closing_threshold
            )
            return eye_closed * (1.0 - t) + fully_closed * t
        return eye_closed

    def postprocess(
        self, expression_parameters: Mapping[str, float] | Sequence[float]
    ) -> dict[str, float] | list[float]:
        vec, is_map, norm_to_orig, raw_map = _unpack_xr_frame(expression_parameters)
        out = list(vec)
        out[_XrAndroidIdx.EYES_CLOSED_L] = self._interp_close(
            out[_XrAndroidIdx.EYES_CLOSED_L], out[_XrAndroidIdx.LID_TIGHTENER_L]
        )
        out[_XrAndroidIdx.EYES_CLOSED_R] = self._interp_close(
            out[_XrAndroidIdx.EYES_CLOSED_R], out[_XrAndroidIdx.LID_TIGHTENER_R]
        )
        return _repack_xr_frame(out, is_map, norm_to_orig, raw_map, self._MODIFIED_INDICES)


@dataclass
class HeadMorphSliders:
    """Disentangled parametric head controller: identity, expression, pose, translation."""

    identity: dict[str, float] = field(default_factory=dict)
    expression: dict[str, float] = field(default_factory=dict)
    pose: dict[str, float] = field(default_factory=dict)
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        norm_id: dict[str, float] = {}
        for spec in IDENTITY_SLIDER_SPECS:
            raw = self.identity.get(spec.name, spec.default_value)
            val = float(raw)
            if not math.isfinite(val):
                val = spec.default_value
            norm_id[spec.name] = round(_clamp(val, spec.min_value, spec.max_value), 5)
        self.identity = norm_id

        norm_expr: dict[str, float] = {}
        for key, raw in sorted((self.expression or {}).items()):
            if key not in _FACS_SET:
                continue
            val = float(raw)
            if math.isfinite(val) and val > 1e-6:
                norm_expr[key] = round(_clamp(val, 0.0, 1.0), 5)
        self.expression = norm_expr

        norm_pose: dict[str, float] = {}
        for key, (lo, hi) in POSE_SLIDER_BOUNDS.items():
            raw = (self.pose or {}).get(key, 0.0)
            val = float(raw)
            if not math.isfinite(val):
                val = 0.0
            norm_pose[key] = round(_clamp(val, lo, hi), 4)
        self.pose = norm_pose

        tx, ty, tz = self.translation
        self.translation = (
            round(_clamp(float(tx), -0.5, 0.5), 5),
            round(_clamp(float(ty), -0.5, 0.5), 5),
            round(_clamp(float(tz), -0.5, 0.5), 5),
        )

    @property
    def morph_hash(self) -> str:
        return sha256_bytes(canonical_json_bytes(self.to_dict()))[:16]

    def openxr_weights(self) -> dict[str, float]:
        return facs_to_openxr_weights(self.expression)

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": dict(self.identity),
            "expression": dict(self.expression),
            "pose": dict(self.pose),
            "translation": list(self.translation),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HeadMorphSliders":
        tr = data.get("translation", (0.0, 0.0, 0.0))
        if not isinstance(tr, (list, tuple)) or len(tr) != 3:
            tr = (0.0, 0.0, 0.0)
        return cls(
            identity=dict(data.get("identity") or {}),
            expression=dict(data.get("expression") or {}),
            pose=dict(data.get("pose") or {}),
            translation=(float(tr[0]), float(tr[1]), float(tr[2])),
        )


def head_morph_from_dna(dna: HumanDNA, *, expression: Mapping[str, float] | None = None) -> HeadMorphSliders:
    """Invert a ``HumanDNA`` facial parameter set into normalized ``HeadMorphSliders``."""
    ident: dict[str, float] = {}
    for spec in IDENTITY_SLIDER_SPECS:
        dna_val = float(getattr(dna, spec.dna_field, spec.dna_center))
        sigma = (dna_val - spec.dna_center) / max(spec.dna_step_per_sigma, 1e-6)
        ident[spec.name] = _clamp(sigma, spec.min_value, spec.max_value)
    return HeadMorphSliders(identity=ident, expression=dict(expression or {}))


def apply_head_morph_to_dna(dna: HumanDNA, morph: HeadMorphSliders) -> HumanDNA:
    """Return a new ``HumanDNA`` updated with ``morph.identity`` slider values."""
    data = dna.to_dict()
    for spec in IDENTITY_SLIDER_SPECS:
        sigma = float(morph.identity.get(spec.name, 0.0))
        data[spec.dna_field] = spec.dna_center + sigma * spec.dna_step_per_sigma
    return HumanDNA.from_dict(data)


def morph_head_mesh(
    mesh: Mesh,
    morph: HeadMorphSliders,
    *,
    head_center: Vec = (0.0, 0.0, 1.58),
    head_radius: float = 0.115,
) -> Mesh:
    """Apply smooth anatomical head-morph, pose rotation, and translation to a Z-up mesh.

    Topology (triangle indices) is preserved identically so outward winding and
    manifoldness remain invariant under morph edits.
    """
    cx, cy, cz = head_center
    inv_r = 1.0 / max(head_radius, 1e-4)

    jaw_w = morph.identity["jaw_width"] * 0.012
    cheek_w = morph.identity["cheekbone_width"] * 0.011
    chin_l = morph.identity["chin_length"] * 0.010
    chin_p = morph.identity["chin_protrusion"] * 0.009
    nose_l = morph.identity["nose_length"] * 0.008
    nose_w = morph.identity["nose_width"] * 0.006
    forehead_h = morph.identity["forehead_height"] * 0.010
    brow_r = morph.identity["brow_ridge"] * 0.006
    head_sc = 1.0 + morph.identity["head_scale"] * 0.025

    smile = 0.5 * (morph.expression.get("mouthSmileLeft", 0.0) + morph.expression.get("mouthSmileRight", 0.0))
    jaw_open = max(
        morph.expression.get("jawOpen", 0.0),
        morph.pose["jaw_open_deg"] / 35.0,
    )
    brow_up = morph.expression.get("browInnerUp", 0.0)

    yaw = math.radians(morph.pose["neck_yaw_deg"])
    pitch = math.radians(morph.pose["neck_pitch_deg"])
    roll = math.radians(morph.pose["neck_roll_deg"])
    eye_yaw = math.radians(morph.pose["eye_yaw_deg"])
    eye_pitch = math.radians(morph.pose["eye_pitch_deg"])
    has_eye_pose = abs(eye_yaw) > 1e-7 or abs(eye_pitch) > 1e-7
    left_eye_pivot = (0.30 * head_radius, -0.72 * head_radius, 0.15 * head_radius)
    right_eye_pivot = (-0.30 * head_radius, -0.72 * head_radius, 0.15 * head_radius)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    tx, ty, tz = morph.translation

    new_verts: list[Vec] = []
    for vx, vy, vz in mesh.vertices:
        dx = (vx - cx) * head_sc
        dy = (vy - cy) * head_sc
        dz = (vz - cz) * head_sc
        nx = dx * inv_r
        ny = dy * inv_r
        nz = dz * inv_r

        # Smooth Gaussian regional weights in Z-up, -Y-front convention
        front_w = max(0.0, min(1.0, (-ny + 0.15) * 1.1))
        jaw_mask = math.exp(-((nz + 0.65) ** 2) * 3.2) * front_w
        cheek_mask = math.exp(-((nz + 0.08) ** 2) * 4.5) * math.exp(-((abs(nx) - 0.65) ** 2) * 4.0) * front_w
        chin_mask = math.exp(-((nz + 0.90) ** 2) * 5.0) * math.exp(-(nx * nx) * 5.0) * front_w
        nose_mask = math.exp(-((nz + 0.05) ** 2) * 7.0) * math.exp(-(nx * nx) * 9.0) * max(0.0, -ny)
        forehead_mask = math.exp(-((nz - 0.65) ** 2) * 3.5)
        brow_mask = math.exp(-((nz - 0.30) ** 2) * 8.0) * front_w
        mouth_corner_mask = math.exp(-((nz + 0.42) ** 2) * 8.0) * math.exp(-((abs(nx) - 0.38) ** 2) * 7.0) * front_w

        dx += math.copysign(jaw_w * jaw_mask, dx) if abs(dx) > 1e-6 else 0.0
        dx += math.copysign(cheek_w * cheek_mask, dx) if abs(dx) > 1e-6 else 0.0
        dx += math.copysign(nose_w * nose_mask, dx) if abs(dx) > 1e-6 else 0.0
        dy -= (chin_p * chin_mask + brow_r * brow_mask + nose_l * 0.5 * nose_mask)
        dz += (
            forehead_h * forehead_mask
            - chin_l * chin_mask
            - nose_l * 0.5 * nose_mask
            + brow_up * 0.008 * brow_mask
            + smile * 0.009 * mouth_corner_mask
            - jaw_open * 0.018 * (jaw_mask + chin_mask) * 0.6
        )

        # Apply eye-region SO(3) rotation around left/right eyeball pivots when eye pose is non-zero
        if has_eye_pose and ny < 0.0:
            eye_front = max(0.0, -ny)
            l_w = math.exp(-((nx - 0.30) ** 2 + (nz - 0.15) ** 2) * 18.0) * eye_front
            r_w = math.exp(-((nx + 0.30) ** 2 + (nz - 0.15) ** 2) * 18.0) * eye_front
            if l_w >= r_w and l_w > 1e-5:
                r_eye = axis_angle_to_rotation_matrix((eye_pitch * l_w, 0.0, eye_yaw * l_w))
                px, py, pz = left_eye_pivot
                rx, ry, rz = _mat3_vec(r_eye, (dx - px, dy - py, dz - pz))
                dx, dy, dz = px + rx, py + ry, pz + rz
            elif r_w > 1e-5:
                r_eye = axis_angle_to_rotation_matrix((eye_pitch * r_w, 0.0, eye_yaw * r_w))
                px, py, pz = right_eye_pivot
                rx, ry, rz = _mat3_vec(r_eye, (dx - px, dy - py, dz - pz))
                dx, dy, dz = px + rx, py + ry, pz + rz

        # Apply neck rotation (roll around Y, pitch around X, yaw around Z)
        # Pitch (X)
        y1 = dy * cp - dz * sp
        z1 = dy * sp + dz * cp
        x1 = dx
        # Roll (Y)
        x2 = x1 * cr + z1 * sr
        z2 = -x1 * sr + z1 * cr
        y2 = y1
        # Yaw (Z)
        x3 = x2 * cyw - y2 * syw
        y3 = x2 * syw + y2 * cyw
        z3 = z2

        new_verts.append((cx + x3 + tx, cy + y3 + ty, cz + z3 + tz))

    return Mesh(vertices=new_verts, triangles=list(mesh.triangles))


# ---------------------------------------------------------------------------
# 1c. Tikhonov Regularized Least Squares, Linear PCA Basis & Vertex Groups
# ---------------------------------------------------------------------------


def _solve_linear_system(matrix: list[list[float]], rhs: list[list[float]]) -> list[list[float]]:
    """Solve ``matrix @ X = rhs`` via Gaussian elimination with partial pivoting."""
    n = len(matrix)
    k_cols = len(rhs[0]) if rhs else 0
    a = [list(row) for row in matrix]
    b = [list(row) for row in rhs]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(a[r][col]))
        pivot_val = a[pivot_row][col]
        if abs(pivot_val) < 1e-15:
            raise ValueError(f"Singular linear system at column {col} (pivot={pivot_val!r})")
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            b[col], b[pivot_row] = b[pivot_row], b[col]
        inv_pivot = 1.0 / a[col][col]
        for j in range(col, n):
            a[col][j] *= inv_pivot
        for c in range(k_cols):
            b[col][c] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n):
                a[r][j] -= factor * a[col][j]
            for c in range(k_cols):
                b[r][c] -= factor * b[col][c]
    return b


def regularized_least_squares(
    A: Sequence[Sequence[float]],
    b: Sequence[float] | Sequence[Sequence[float]],
    gamma: float = 1e-4,
) -> list[float] | list[list[float]]:
    """Solve Tikhonov-regularized least squares ``(A^T A + gamma I) x = A^T b``.

    Supports 1D right-hand side ``b`` of shape ``(N,)`` (returning ``list[float]``
    of length ``M``) or 2D ``b`` of shape ``(N, K)`` (returning ``list[list[float]]``
    of shape ``(M, K)``).
    """
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma must be finite and non-negative, got {gamma!r}")
    n_rows = len(A)
    if n_rows == 0:
        raise ValueError("Matrix A cannot be empty")
    n_cols = len(A[0])
    if n_cols == 0:
        raise ValueError("Matrix A must have at least one column")
    if any(len(row) != n_cols for row in A):
        raise ValueError("All rows of matrix A must have identical length")
    if len(b) != n_rows:
        raise ValueError(f"RHS length ({len(b)}) does not match A rows ({n_rows})")

    is_2d_rhs = isinstance(b[0], (tuple, list))
    if is_2d_rhs:
        k_cols = len(b[0])  # type: ignore[arg-type]
        if k_cols == 0 or any(len(row) != k_cols for row in b):  # type: ignore[arg-type]
            raise ValueError("2D RHS b must have uniform positive column count")
        b_mat = [[float(v) for v in row] for row in b]  # type: ignore[union-attr]
    else:
        k_cols = 1
        b_mat = [[float(v)] for v in b]  # type: ignore[arg-type]

    a_mat = [[float(v) for v in row] for row in A]
    if any(not math.isfinite(v) for row in a_mat for v in row):
        raise ValueError("Matrix A contains non-finite values")
    if any(not math.isfinite(v) for row in b_mat for v in row):
        raise ValueError("RHS b contains non-finite values")

    gram = [[0.0] * n_cols for _ in range(n_cols)]
    rhs = [[0.0] * k_cols for _ in range(n_cols)]
    for i in range(n_rows):
        row = a_mat[i]
        b_row = b_mat[i]
        for j in range(n_cols):
            aj = row[j]
            if aj == 0.0:
                continue
            for c in range(k_cols):
                rhs[j][c] += aj * b_row[c]
            g_row = gram[j]
            for l in range(j, n_cols):
                g_row[l] += aj * row[l]
    for j in range(n_cols):
        gram[j][j] += float(gamma)
        for l in range(j + 1, n_cols):
            gram[l][j] = gram[j][l]

    sol = _solve_linear_system(gram, rhs)
    if is_2d_rhs:
        return sol
    return [row[0] for row in sol]


def vertex_group_mask(
    groups: Mapping[str, Sequence[bool | int | float]],
    *exprs: str,
    threshold: float = 0.0,
) -> list[bool]:
    """Evaluate GNM-style sequential vertex group boolean algebra.

    Each expression has form ``[op][~]group_name`` where ``op`` is one of:
    - ``|`` (default): union with accumulated mask
    - ``&``: intersection with accumulated mask
    - ``-``: set difference (remove group from accumulated mask)
    and optional ``~`` complements the referenced group before applying ``op``.
    """
    if not groups:
        raise ValueError("groups mapping cannot be empty")
    lengths = {len(v) for v in groups.values()}
    if len(lengths) != 1:
        raise ValueError(f"All vertex groups must share the same vertex count, got {sorted(lengths)}")
    num_vertices = next(iter(lengths))
    result = [False] * num_vertices

    for raw_expr in exprs:
        if not isinstance(raw_expr, str) or not raw_expr:
            raise ValueError(f"Vertex group expression must be a non-empty string, got {raw_expr!r}")
        op = "|"
        expr = raw_expr
        if expr[0] in "|&-":
            op, expr = expr[0], expr[1:]
        negate = False
        if expr.startswith("~"):
            negate, expr = True, expr[1:]
        if expr not in groups:
            raise KeyError(f"Unknown vertex group: {expr!r}")
        g_vals = groups[expr]
        g_mask = [
            (bool(v) if isinstance(v, bool) else float(v) > threshold)
            for v in g_vals
        ]
        if negate:
            g_mask = [not flag for flag in g_mask]
        if op == "|":
            result = [r or g for r, g in zip(result, g_mask)]
        elif op == "&":
            result = [r and g for r, g in zip(result, g_mask)]
        elif op == "-":
            result = [r and (not g) for r, g in zip(result, g_mask)]
    return result


def vertex_group_indices(
    groups: Mapping[str, Sequence[bool | int | float]],
    *exprs: str,
    threshold: float = 0.0,
) -> list[int]:
    """Return sorted vertex indices matching ``vertex_group_mask(groups, *exprs)``."""
    return [i for i, keep in enumerate(vertex_group_mask(groups, *exprs, threshold=threshold)) if keep]


class LinearMorphModel:
    """Linear PCA vertex morph model with template, identity/expression bases, and joint regressor."""

    def __init__(
        self,
        template: Sequence[Vec],
        identity_basis: Sequence[Sequence[Vec]] = (),
        expression_basis: Sequence[Sequence[Vec]] = (),
        *,
        joint_regressor: Sequence[Sequence[float]] | None = None,
        vertex_groups: Mapping[str, Sequence[bool | int | float]] | None = None,
    ) -> None:
        if not template:
            raise ValueError("template vertices cannot be empty")
        self.template: list[Vec] = [(float(v[0]), float(v[1]), float(v[2])) for v in template]
        n_verts = len(self.template)

        def _validate_basis(basis: Sequence[Sequence[Vec]], label: str) -> list[list[Vec]]:
            parsed: list[list[Vec]] = []
            for idx, comp in enumerate(basis):
                if len(comp) != n_verts:
                    raise ValueError(
                        f"{label}[{idx}] has {len(comp)} vertices, expected {n_verts}"
                    )
                parsed.append([(float(v[0]), float(v[1]), float(v[2])) for v in comp])
            return parsed

        self.identity_basis: list[list[Vec]] = _validate_basis(identity_basis, "identity_basis")
        self.expression_basis: list[list[Vec]] = _validate_basis(expression_basis, "expression_basis")

        if joint_regressor is not None:
            parsed_jr: list[list[float]] = []
            for j_idx, row in enumerate(joint_regressor):
                if len(row) != n_verts:
                    raise ValueError(
                        f"joint_regressor[{j_idx}] length ({len(row)}) != num_vertices ({n_verts})"
                    )
                parsed_jr.append([float(w) for w in row])
            self.joint_regressor: list[list[float]] | None = parsed_jr
        else:
            self.joint_regressor = None

        self.vertex_groups: dict[str, list[float]] = {}
        if vertex_groups is not None:
            for name, vals in vertex_groups.items():
                if len(vals) != n_verts:
                    raise ValueError(
                        f"vertex_group {name!r} length ({len(vals)}) != num_vertices ({n_verts})"
                    )
                self.vertex_groups[str(name)] = [float(v) for v in vals]

    @property
    def num_vertices(self) -> int:
        return len(self.template)

    @property
    def identity_dim(self) -> int:
        return len(self.identity_basis)

    @property
    def expression_dim(self) -> int:
        return len(self.expression_basis)

    @property
    def num_joints(self) -> int:
        return len(self.joint_regressor) if self.joint_regressor is not None else 0

    def evaluate(
        self,
        identity: Sequence[float] | None = None,
        expression: Sequence[float] | None = None,
    ) -> list[Vec]:
        """Evaluate linear blendshape model ``template + B_id @ id + B_expr @ expr``."""
        xs = [v[0] for v in self.template]
        ys = [v[1] for v in self.template]
        zs = [v[2] for v in self.template]
        n_verts = len(self.template)

        if identity is not None:
            if len(identity) != self.identity_dim:
                raise ValueError(
                    f"identity length ({len(identity)}) != identity_dim ({self.identity_dim})"
                )
            for c, comp in zip(identity, self.identity_basis):
                cf = float(c)
                if cf == 0.0:
                    continue
                for v_idx in range(n_verts):
                    dx, dy, dz = comp[v_idx]
                    xs[v_idx] += cf * dx
                    ys[v_idx] += cf * dy
                    zs[v_idx] += cf * dz

        if expression is not None:
            if len(expression) != self.expression_dim:
                raise ValueError(
                    f"expression length ({len(expression)}) != expression_dim ({self.expression_dim})"
                )
            for c, comp in zip(expression, self.expression_basis):
                cf = float(c)
                if cf == 0.0:
                    continue
                for v_idx in range(n_verts):
                    dx, dy, dz = comp[v_idx]
                    xs[v_idx] += cf * dx
                    ys[v_idx] += cf * dy
                    zs[v_idx] += cf * dz

        return [(xs[i], ys[i], zs[i]) for i in range(n_verts)]

    def regress_joints(self, vertices: Sequence[Vec]) -> list[Vec]:
        """Regress 3D joint positions ``J @ vertices`` using the optional joint regressor."""
        if self.joint_regressor is None:
            raise ValueError("LinearMorphModel was constructed without a joint_regressor")
        if len(vertices) != self.num_vertices:
            raise ValueError(
                f"vertices length ({len(vertices)}) != num_vertices ({self.num_vertices})"
            )
        joints: list[Vec] = []
        for row in self.joint_regressor:
            jx = jy = jz = 0.0
            for w, (vx, vy, vz) in zip(row, vertices):
                if w != 0.0:
                    jx += w * vx
                    jy += w * vy
                    jz += w * vz
            joints.append((jx, jy, jz))
        return joints

    def project_on_basis(
        self,
        target_vertices: Sequence[Vec],
        gamma: float = 1e-4,
        *,
        basis: str = "both",
        vertex_indices: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Project ``target_vertices`` onto the linear PCA basis via Tikhonov least squares."""
        if len(target_vertices) != self.num_vertices:
            raise ValueError(
                f"target_vertices length ({len(target_vertices)}) != num_vertices ({self.num_vertices})"
            )
        indices = list(range(self.num_vertices)) if vertex_indices is None else [int(i) for i in vertex_indices]
        if not indices:
            raise ValueError("vertex_indices cannot be empty")

        mode = basis.strip().lower()
        if mode == "identity":
            active_comps = list(self.identity_basis)
            n_id, n_expr = len(self.identity_basis), 0
        elif mode == "expression":
            active_comps = list(self.expression_basis)
            n_id, n_expr = 0, len(self.expression_basis)
        elif mode == "both":
            active_comps = list(self.identity_basis) + list(self.expression_basis)
            n_id, n_expr = len(self.identity_basis), len(self.expression_basis)
        else:
            raise ValueError(f"Unsupported basis mode {basis!r}; expected 'identity', 'expression', or 'both'")

        if not active_comps:
            raise ValueError(f"No basis components available for basis={basis!r}")

        n_comp = len(active_comps)
        a_mat: list[list[float]] = []
        b_vec: list[float] = []
        for v_idx in indices:
            tx, ty, tz = self.template[v_idx]
            vx, vy, vz = target_vertices[v_idx]
            b_vec.extend((float(vx) - tx, float(vy) - ty, float(vz) - tz))
            a_mat.append([active_comps[c][v_idx][0] for c in range(n_comp)])
            a_mat.append([active_comps[c][v_idx][1] for c in range(n_comp)])
            a_mat.append([active_comps[c][v_idx][2] for c in range(n_comp)])

        coeffs = regularized_least_squares(a_mat, b_vec, gamma=gamma)
        assert isinstance(coeffs, list) and not isinstance(coeffs[0], list)
        id_coeffs = [float(v) for v in coeffs[:n_id]]
        expr_coeffs = [float(v) for v in coeffs[n_id : n_id + n_expr]]

        recon = self.evaluate(
            identity=id_coeffs if n_id > 0 else None,
            expression=expr_coeffs if n_expr > 0 else None,
        )
        sq_err = 0.0
        for v_idx in indices:
            rx, ry, rz = recon[v_idx]
            vx, vy, vz = target_vertices[v_idx]
            sq_err += (rx - vx) ** 2 + (ry - vy) ** 2 + (rz - vz) ** 2
        rmse = math.sqrt(sq_err / (3.0 * len(indices)))

        result: dict[str, Any] = {
            "coefficients": [float(v) for v in coeffs],
            "identity": id_coeffs,
            "expression": expr_coeffs,
            "reconstruction": recon,
            "rmse": rmse,
        }
        if self.joint_regressor is not None:
            result["joints"] = self.regress_joints(recon)
        return result


def slider_catalog() -> dict[str, Any]:
    """Return full schema of Rattle Head Morph sliders, UDIM tiles, and OpenXR channels."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for spec in IDENTITY_SLIDER_SPECS:
        groups.setdefault(spec.group, []).append(spec.to_dict())
    return {
        "tool": "rattle-head-morph",
        "attribution": UPSTREAM_ATTRIBUTION,
        "identity_slider_count": len(IDENTITY_SLIDER_SPECS),
        "identity_groups": groups,
        "pose_slider_bounds": {k: list(v) for k, v in POSE_SLIDER_BOUNDS.items()},
        "facs_channel_count": len(FACS_52_NAMES),
        "openxr_channel_count": len(OPENXR_68_NAMES),
        "openxr_channels": list(OPENXR_68_NAMES),
        "udim_tiles": {tile.name: {"tile": int(tile), "regions": list(UDIM_TILE_REGIONS[tile])} for tile in UdimTile},
    }


# ---------------------------------------------------------------------------
# 2. Semantic Parameter Sampling (Expression & Identity Samplers)
# ---------------------------------------------------------------------------


class RattleExpressionClass(IntEnum):
    """20 semantic facial expression categories (aligned with GNM semantic taxonomy)."""

    SURPRISE = 0
    DISGUST = 1
    SUCK = 2
    COMPRESS_FACE = 3
    STRETCH_FACE = 4
    HAPPY = 5
    SQUINT = 6
    PLATYSMA = 7
    BLOW = 8
    FUNNELER = 9
    SMILE_WIDE = 10
    CORNERS_DOWN = 11
    PUCKER = 12
    WINK_LEFT = 13
    WINK_RIGHT = 14
    MOUTH_LEFT = 15
    MOUTH_RIGHT = 16
    LIPS_ROLL_IN = 17
    SNARL = 18
    TONGUE_CENTER = 19


class RattlePresentationClass(IntEnum):
    """Broad presentation axes for semantic identity sampling."""

    FEMININE = 0
    MASCULINE = 1
    ANDROGYNOUS = 2


class RattleAncestryPalette(IntEnum):
    """Broad anthropometric/chromophore demographic priors for semantic identity sampling."""

    MIDDLE_EASTERN = 0
    ASIAN = 1
    WHITE = 2
    BLACK = 3
    SOUTH_ASIAN = 4
    LATIN_AMERICAN = 5


_EXPRESSION_PROTOTYPES: dict[RattleExpressionClass, dict[str, float]] = {
    RattleExpressionClass.SURPRISE: {
        "browInnerUp": 0.85, "browOuterUpLeft": 0.78, "browOuterUpRight": 0.78,
        "eyeWideLeft": 0.82, "eyeWideRight": 0.82, "jawOpen": 0.68,
    },
    RattleExpressionClass.DISGUST: {
        "noseSneerLeft": 0.88, "noseSneerRight": 0.88, "browDownLeft": 0.55,
        "browDownRight": 0.55, "mouthUpperUpLeft": 0.58, "mouthUpperUpRight": 0.58,
        "mouthFrownLeft": 0.45, "mouthFrownRight": 0.45,
    },
    RattleExpressionClass.SUCK: {
        "mouthPucker": 0.65, "mouthRollUpper": 0.55, "mouthRollLower": 0.55,
        "mouthClose": 0.50,
    },
    RattleExpressionClass.COMPRESS_FACE: {
        "browDownLeft": 0.75, "browDownRight": 0.75, "eyeSquintLeft": 0.80,
        "eyeSquintRight": 0.80, "mouthPressLeft": 0.72, "mouthPressRight": 0.72,
        "noseSneerLeft": 0.45, "noseSneerRight": 0.45,
    },
    RattleExpressionClass.STRETCH_FACE: {
        "browInnerUp": 0.72, "browOuterUpLeft": 0.65, "browOuterUpRight": 0.65,
        "eyeWideLeft": 0.70, "eyeWideRight": 0.70, "jawOpen": 0.75,
        "mouthStretchLeft": 0.55, "mouthStretchRight": 0.55,
    },
    RattleExpressionClass.HAPPY: {
        "mouthSmileLeft": 0.85, "mouthSmileRight": 0.85, "cheekSquintLeft": 0.58,
        "cheekSquintRight": 0.58, "eyeSquintLeft": 0.35, "eyeSquintRight": 0.35,
    },
    RattleExpressionClass.SQUINT: {
        "eyeSquintLeft": 0.90, "eyeSquintRight": 0.90, "cheekSquintLeft": 0.60,
        "cheekSquintRight": 0.60, "browDownLeft": 0.35, "browDownRight": 0.35,
    },
    RattleExpressionClass.PLATYSMA: {
        "mouthStretchLeft": 0.85, "mouthStretchRight": 0.85, "mouthLowerDownLeft": 0.70,
        "mouthLowerDownRight": 0.70, "jawOpen": 0.32,
    },
    RattleExpressionClass.BLOW: {
        "cheekPuff": 0.92, "mouthPucker": 0.48, "mouthClose": 0.60,
    },
    RattleExpressionClass.FUNNELER: {
        "mouthFunnel": 0.90, "jawOpen": 0.35, "mouthPucker": 0.30,
    },
    RattleExpressionClass.SMILE_WIDE: {
        "mouthSmileLeft": 0.95, "mouthSmileRight": 0.95, "jawOpen": 0.28,
        "cheekSquintLeft": 0.65, "cheekSquintRight": 0.65,
        "mouthUpperUpLeft": 0.35, "mouthUpperUpRight": 0.35,
    },
    RattleExpressionClass.CORNERS_DOWN: {
        "mouthFrownLeft": 0.88, "mouthFrownRight": 0.88, "mouthLowerDownLeft": 0.30,
        "mouthLowerDownRight": 0.30, "browInnerUp": 0.25,
    },
    RattleExpressionClass.PUCKER: {
        "mouthPucker": 0.92, "mouthFunnel": 0.25,
    },
    RattleExpressionClass.WINK_LEFT: {
        "eyeBlinkLeft": 0.95, "cheekSquintLeft": 0.65, "mouthSmileLeft": 0.42,
        "mouthSmileRight": 0.20,
    },
    RattleExpressionClass.WINK_RIGHT: {
        "eyeBlinkRight": 0.95, "cheekSquintRight": 0.65, "mouthSmileRight": 0.42,
        "mouthSmileLeft": 0.20,
    },
    RattleExpressionClass.MOUTH_LEFT: {
        "mouthLeft": 0.88, "jawLeft": 0.45, "mouthDimpleLeft": 0.35,
    },
    RattleExpressionClass.MOUTH_RIGHT: {
        "mouthRight": 0.88, "jawRight": 0.45, "mouthDimpleRight": 0.35,
    },
    RattleExpressionClass.LIPS_ROLL_IN: {
        "mouthRollUpper": 0.88, "mouthRollLower": 0.88, "mouthClose": 0.65,
    },
    RattleExpressionClass.SNARL: {
        "noseSneerLeft": 0.78, "noseSneerRight": 0.78, "mouthUpperUpLeft": 0.82,
        "mouthUpperUpRight": 0.82, "browDownLeft": 0.62, "browDownRight": 0.62,
        "jawOpen": 0.24,
    },
    RattleExpressionClass.TONGUE_CENTER: {
        "tongueOut": 0.92, "jawOpen": 0.42, "mouthFunnel": 0.25,
    },
}

_PRESENTATION_PRIORS: dict[RattlePresentationClass, dict[str, float]] = {
    RattlePresentationClass.FEMININE: {
        "jaw_width": -0.55, "jaw_angle": -0.45, "chin_protrusion": -0.25,
        "cheekbone_height": 0.45, "brow_ridge": -0.60, "brow_arch": 0.55,
        "brow_thickness": -0.35, "eye_size": 0.35, "nose_bridge": -0.25,
        "lip_fullness_upper": 0.35, "lip_fullness_lower": 0.30,
    },
    RattlePresentationClass.MASCULINE: {
        "jaw_width": 0.65, "jaw_angle": 0.55, "chin_protrusion": 0.45,
        "cheekbone_width": 0.25, "brow_ridge": 0.65, "brow_arch": -0.35,
        "brow_thickness": 0.45, "nose_bridge": 0.35, "nose_width": 0.25,
        "lip_fullness_upper": -0.15,
    },
    RattlePresentationClass.ANDROGYNOUS: {
        "cheekbone_height": 0.20, "jaw_width": 0.0, "brow_ridge": 0.0,
        "eye_size": 0.10, "lip_fullness_upper": 0.10,
    },
}

_ANCESTRY_PRIORS: dict[RattleAncestryPalette, dict[str, Any]] = {
    RattleAncestryPalette.MIDDLE_EASTERN: {
        "sliders": {"nose_bridge": 0.45, "brow_thickness": 0.40, "eye_depth": 0.25, "cheekbone_width": 0.15},
        "skin": (0.34, 0.23, 0.14),
        "eye_hex": "#3A2618",
        "hair_hex": "#1B1512",
    },
    RattleAncestryPalette.ASIAN: {
        "sliders": {"cheekbone_width": 0.55, "nose_bridge": -0.35, "eye_tilt": 0.30, "jaw_angle": 0.20},
        "skin": (0.24, 0.20, 0.18),
        "eye_hex": "#2A1C14",
        "hair_hex": "#161312",
    },
    RattleAncestryPalette.WHITE: {
        "sliders": {"nose_width": -0.30, "nose_bridge": 0.30, "lip_fullness_upper": -0.15, "eye_depth": 0.20},
        "skin": (0.14, 0.24, 0.09),
        "eye_hex": "#4B697F",
        "hair_hex": "#543D2B",
    },
    RattleAncestryPalette.BLACK: {
        "sliders": {"nose_width": 0.55, "lip_fullness_upper": 0.60, "lip_fullness_lower": 0.65, "cheekbone_height": 0.35},
        "skin": (0.76, 0.21, 0.10),
        "eye_hex": "#261810",
        "hair_hex": "#141110",
    },
    RattleAncestryPalette.SOUTH_ASIAN: {
        "sliders": {"nose_bridge": 0.25, "eye_size": 0.35, "brow_thickness": 0.35, "lip_fullness_lower": 0.25},
        "skin": (0.48, 0.22, 0.14),
        "eye_hex": "#2A1B12",
        "hair_hex": "#171312",
    },
    RattleAncestryPalette.LATIN_AMERICAN: {
        "sliders": {"cheekbone_width": 0.35, "cheekbone_height": 0.25, "lip_fullness_upper": 0.25, "brow_thickness": 0.20},
        "skin": (0.36, 0.23, 0.15),
        "eye_hex": "#3B281A",
        "hair_hex": "#1D1613",
    },
}


_NPY_MAGIC: bytes = b"\x93NUMPY"
_NPY_INT_FMT: dict[str, tuple[str, int]] = {
    "|i1": ("b", 1),
    "i1": ("b", 1),
    "|u1": ("B", 1),
    "u1": ("B", 1),
    "<i2": ("h", 2),
    "=i2": ("h", 2),
    "<u2": ("H", 2),
    "=u2": ("H", 2),
    "<i4": ("i", 4),
    "=i4": ("i", 4),
    "<u4": ("I", 4),
    "=u4": ("I", 4),
    "<i8": ("q", 8),
    "=i8": ("q", 8),
    "<u8": ("Q", 8),
    "=u8": ("Q", 8),
}
_NPY_FLOAT_FMT: dict[str, tuple[str, int]] = {
    "<f4": ("f", 4),
    "=f4": ("f", 4),
    "<f8": ("d", 8),
    "=f8": ("d", 8),
}


def _read_npy_bytes(raw: bytes) -> tuple[tuple[int, ...], str, Any]:
    """Pure-stdlib reader for NumPy ``.npy`` v1.0/v2.0/v3.0 arrays (float32/float64 LE, int, string)."""
    if len(raw) < 10 or raw[:6] != _NPY_MAGIC:
        raise ValueError("Invalid .npy magic header")
    major, minor = raw[6], raw[7]
    if (major, minor) == (1, 0):
        header_len = struct.unpack_from("<H", raw, 8)[0]
        header_start = 10
        encoding = "latin1"
    elif (major, minor) in ((2, 0), (3, 0)):
        if len(raw) < 12:
            raise ValueError("Truncated .npy v2/v3 header")
        header_len = struct.unpack_from("<I", raw, 8)[0]
        header_start = 12
        encoding = "utf-8" if major == 3 else "latin1"
    else:
        raise ValueError(f"Unsupported .npy format version {major}.{minor}")

    data_start = header_start + header_len
    if data_start > len(raw):
        raise ValueError("Truncated .npy header payload")
    header_text = raw[header_start:data_start].decode(encoding).strip()
    try:
        header = ast.literal_eval(header_text)
    except Exception as exc:
        raise ValueError(f"Malformed .npy header literal: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("Malformed .npy header: expected dict")

    for req_key in ("descr", "fortran_order", "shape"):
        if req_key not in header:
            raise ValueError(f"Malformed .npy header: missing {req_key!r}")

    descr = header["descr"]
    fortran_order = bool(header["fortran_order"])
    shape = header["shape"]
    if not isinstance(descr, str):
        raise ValueError(f"Unsupported structured/non-string .npy descr: {descr!r}")
    if not isinstance(shape, tuple) or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
    ):
        raise ValueError(f"Invalid .npy shape: {shape!r}")

    num_elems = 1
    for dim in shape:
        num_elems *= dim
    payload = raw[data_start:]

    if descr in _NPY_FLOAT_FMT:
        fmt_char, itemsize = _NPY_FLOAT_FMT[descr]
        expected_bytes = num_elems * itemsize
        if len(payload) != expected_bytes:
            raise ValueError(f"Array byte length {len(payload)} != expected {expected_bytes}")
        flat: list[Any] = list(struct.unpack(f"<{num_elems}{fmt_char}", payload)) if num_elems else []
    elif descr in _NPY_INT_FMT:
        fmt_char, itemsize = _NPY_INT_FMT[descr]
        expected_bytes = num_elems * itemsize
        if len(payload) != expected_bytes:
            raise ValueError(f"Array byte length {len(payload)} != expected {expected_bytes}")
        flat = list(struct.unpack(f"<{num_elems}{fmt_char}", payload)) if num_elems else []
    elif descr.startswith(("|S", "S")) and descr.lstrip("|")[1:].isdigit():
        width = int(descr.lstrip("|")[1:])
        if width <= 0:
            raise ValueError(f"Invalid string dtype width: {descr!r}")
        expected_bytes = num_elems * width
        if len(payload) != expected_bytes:
            raise ValueError(f"Array byte length {len(payload)} != expected {expected_bytes}")
        flat = [
            payload[i * width : (i + 1) * width].rstrip(b"\x00").decode("utf-8")
            for i in range(num_elems)
        ]
    elif descr.startswith(("<U", "=U", "|U", "U")) and descr.lstrip("<=|")[1:].isdigit():
        chars = int(descr.lstrip("<=|")[1:])
        if chars <= 0:
            raise ValueError(f"Invalid unicode dtype width: {descr!r}")
        width = chars * 4
        expected_bytes = num_elems * width
        if len(payload) != expected_bytes:
            raise ValueError(f"Array byte length {len(payload)} != expected {expected_bytes}")
        flat = [
            payload[i * width : (i + 1) * width].decode("utf-32-le").rstrip("\x00")
            for i in range(num_elems)
        ]
    else:
        raise ValueError(
            f"Unsupported .npy dtype {descr!r} (expected little-endian float32/float64, int, or string)"
        )

    if len(shape) == 0:
        return shape, descr, flat[0]
    if len(shape) == 1:
        return shape, descr, flat
    if len(shape) == 2:
        rows, cols = shape
        if fortran_order:
            mat = [[flat[r + c * rows] for c in range(cols)] for r in range(rows)]
        else:
            mat = [flat[r * cols : (r + 1) * cols] for r in range(rows)]
        return shape, descr, mat
    if fortran_order:
        raise ValueError("Fortran-order arrays with ndim > 2 are not supported")

    def _reshape(vals: list[Any], dims: tuple[int, ...]) -> Any:
        if len(dims) == 1:
            return vals
        stride = 1
        for d in dims[1:]:
            stride *= d
        return [_reshape(vals[i * stride : (i + 1) * stride], dims[1:]) for i in range(dims[0])]

    return shape, descr, _reshape(flat, shape)


class StdlibMlpDecoder:
    """Pure-stdlib Dense+ReLU/linear MLP decoder loadable from JSON or ``.npz`` weights."""

    def __init__(
        self,
        *,
        latent_dim: int,
        condition_dim: int,
        layers: Sequence[tuple[list[list[float]], list[float], str]],
    ) -> None:
        if latent_dim <= 0 or condition_dim <= 0:
            raise ValueError(f"latent_dim and condition_dim must be positive, got {latent_dim}, {condition_dim}")
        if not layers:
            raise ValueError("Decoder must define at least one layer")
        expected_in = latent_dim + condition_dim
        validated: list[tuple[list[list[float]], list[float], str]] = []
        for idx, (kernel, bias, activation) in enumerate(layers):
            act = str(activation).strip().lower()
            if act not in SUPPORTED_DECODER_ACTIVATIONS:
                raise ValueError(f"Unsupported activation {act!r} at layer {idx}")
            if not kernel or len(kernel) != expected_in:
                raise ValueError(f"Layer {idx} kernel rows ({len(kernel)}) != expected input dim ({expected_in})")
            out_dim = len(bias)
            if out_dim <= 0 or any(len(row) != out_dim for row in kernel):
                raise ValueError(f"Layer {idx} kernel/bias output dimension mismatch")
            clean_k = [[float(v) for v in row] for row in kernel]
            clean_b = [float(v) for v in bias]
            if any(not math.isfinite(v) for row in clean_k for v in row) or any(not math.isfinite(v) for v in clean_b):
                raise ValueError(f"Layer {idx} contains non-finite weights")
            validated.append((clean_k, clean_b, act))
            expected_in = out_dim
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.output_dim = expected_in
        self._layers = validated

    @classmethod
    def from_json_file(cls, path: Path | str) -> "StdlibMlpDecoder":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        layers = [
            (layer["kernel"], layer["bias"], layer.get("activation", "linear"))
            for layer in data.get("layers", [])
        ]
        return cls(
            latent_dim=int(data["latent_dim"]),
            condition_dim=int(data["condition_dim"]),
            layers=layers,
        )

    @classmethod
    def from_npz_file(cls, path: Path | str) -> "StdlibMlpDecoder":
        """Load a Dense+ReLU/linear MLP decoder from a ``.npz`` archive using stdlib only."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Decoder archive does not exist: {p}")
        if not zipfile.is_zipfile(p):
            raise ValueError(f"Expected a .npz zip archive: {p}")

        arrays: dict[str, tuple[tuple[int, ...], str, Any]] = {}
        with zipfile.ZipFile(p, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".npy"):
                    continue
                key = member[:-4]
                arrays[key] = _read_npy_bytes(zf.read(member))

        for req in ("latent_dim", "condition_dim", "activations"):
            if req not in arrays:
                raise ValueError(f"Missing required key {req!r} in .npz archive {p}")

        def _extract_scalar_int(key: str) -> int:
            shape, descr, val = arrays[key]
            if descr not in _NPY_INT_FMT:
                raise ValueError(f"{key} must have integer dtype, got {descr!r}")
            if shape == ():
                return int(val)
            if shape == (1,):
                return int(val[0])
            raise ValueError(f"{key} must be scalar or shape (1,), got {shape}")

        latent_dim = _extract_scalar_int("latent_dim")
        condition_dim = _extract_scalar_int("condition_dim")

        act_shape, _, act_vals = arrays["activations"]
        if len(act_shape) != 1 or act_shape[0] == 0:
            raise ValueError(f"activations must be a non-empty 1D array, got shape {act_shape}")

        layers: list[tuple[list[list[float]], list[float], str]] = []
        for idx, raw_act in enumerate(act_vals):
            act = str(raw_act).strip().lower()
            if act not in SUPPORTED_DECODER_ACTIVATIONS:
                raise ValueError(f"Unsupported activation {act!r} at layer {idx}")
            k_key, b_key = f"kernel_{idx}", f"bias_{idx}"
            if k_key not in arrays or b_key not in arrays:
                raise ValueError(f"Missing {k_key!r} or {b_key!r} in .npz archive {p}")
            k_shape, k_descr, k_val = arrays[k_key]
            b_shape, b_descr, b_val = arrays[b_key]
            if k_descr not in _NPY_FLOAT_FMT:
                raise ValueError(
                    f"{k_key} must be little-endian float32/float64, got {k_descr!r}"
                )
            if b_descr not in _NPY_FLOAT_FMT:
                raise ValueError(
                    f"{b_key} must be little-endian float32/float64, got {b_descr!r}"
                )
            if len(k_shape) != 2:
                raise ValueError(f"{k_key} must be 2D, got shape {k_shape}")
            if len(b_shape) != 1:
                raise ValueError(f"{b_key} must be 1D, got shape {b_shape}")
            layers.append((k_val, b_val, act))

        return cls(
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            layers=layers,
        )

    def predict(self, latent: Sequence[float], condition: Sequence[float]) -> list[float]:
        if len(latent) != self.latent_dim or len(condition) != self.condition_dim:
            raise ValueError("Input vector length mismatch for StdlibMlpDecoder.predict")
        vec = [float(x) for x in latent] + [float(x) for x in condition]
        for kernel, bias, act in self._layers:
            out = list(bias)
            for i, x in enumerate(vec):
                if x == 0.0:
                    continue
                row = kernel[i]
                for j, w in enumerate(row):
                    out[j] += x * w
            if act == "relu":
                out = [v if v > 0.0 else 0.0 for v in out]
            vec = out
        return vec


def _coerce_expression_class(label: RattleExpressionClass | int | str) -> RattleExpressionClass:
    if isinstance(label, RattleExpressionClass):
        return label
    if isinstance(label, int) and not isinstance(label, bool):
        return RattleExpressionClass(label)
    if isinstance(label, str):
        key = label.strip().upper().replace("-", "_").replace(" ", "_")
        if key in RattleExpressionClass.__members__:
            return RattleExpressionClass[key]
    raise ValueError(f"Unknown expression class: {label!r}")


def _coerce_presentation(label: RattlePresentationClass | int | str) -> RattlePresentationClass:
    if isinstance(label, RattlePresentationClass):
        return label
    if isinstance(label, int) and not isinstance(label, bool):
        return RattlePresentationClass(label)
    if isinstance(label, str):
        low = label.strip().lower()
        alias = {"female": "FEMININE", "male": "MASCULINE", "neutral": "ANDROGYNOUS"}
        key = alias.get(low, low.upper())
        if key in RattlePresentationClass.__members__:
            return RattlePresentationClass[key]
    raise ValueError(f"Unknown presentation class: {label!r}")


def _coerce_palette(label: RattleAncestryPalette | int | str) -> RattleAncestryPalette:
    if isinstance(label, RattleAncestryPalette):
        return label
    if isinstance(label, int) and not isinstance(label, bool):
        return RattleAncestryPalette(label)
    if isinstance(label, str):
        key = label.strip().upper().replace("-", "_").replace(" ", "_")
        alias = {"EUROPEAN": "WHITE", "AFRICAN": "BLACK", "EAST_ASIAN": "ASIAN"}
        key = alias.get(key, key)
        if key in RattleAncestryPalette.__members__:
            return RattleAncestryPalette[key]
    raise ValueError(f"Unknown ancestry palette: {label!r}")


class RattleExpressionSampler:
    """Deterministic pure-stdlib semantic expression sampler & blender."""

    def __init__(self, *, decoder: StdlibMlpDecoder | None = None, latent_dim: int = 16) -> None:
        self._decoder = decoder
        self._latent_dim = decoder.latent_dim if decoder is not None else latent_dim

    @classmethod
    def from_custom_file(cls, path: Path | str) -> "RattleExpressionSampler":
        p = Path(path)
        decoder = (
            StdlibMlpDecoder.from_npz_file(p)
            if p.suffix.lower() == ".npz"
            else StdlibMlpDecoder.from_json_file(p)
        )
        return cls(decoder=decoder)

    @property
    def expression_names(self) -> tuple[str, ...]:
        return tuple(member.name.lower() for member in RattleExpressionClass)

    @property
    def expression_label_mapping(self) -> dict[int, str]:
        return {int(member): member.name.lower() for member in RattleExpressionClass}

    def _decode_one(
        self,
        weights_by_class: Mapping[RattleExpressionClass, float],
        rng: random.Random,
        *,
        intensity: float = 1.0,
        latent_scale: float = 0.12,
    ) -> dict[str, float]:
        scale = _clamp(float(intensity), 0.0, 1.5)
        if self._decoder is not None:
            cond = [0.0] * self._decoder.condition_dim
            for cls_id, w in weights_by_class.items():
                if int(cls_id) < len(cond):
                    cond[int(cls_id)] = float(w)
            latent = [rng.gauss(0.0, 1.0) for _ in range(self._latent_dim)]
            raw = self._decoder.predict(latent, cond)
            out: dict[str, float] = {}
            for name, val in zip(FACS_52_NAMES, raw):
                clamped = _clamp(val * scale, 0.0, 1.0)
                if clamped > 1e-5:
                    out[name] = round(clamped, 5)
            return out

        accum: dict[str, float] = {}
        for cls_id, w in weights_by_class.items():
            proto = _EXPRESSION_PROTOTYPES[cls_id]
            for ch, base_val in proto.items():
                accum[ch] = accum.get(ch, 0.0) + base_val * w
        out = {}
        for ch, val in sorted(accum.items()):
            jitter = rng.gauss(0.0, latent_scale * max(0.25, val)) if latent_scale > 0.0 else 0.0
            final_v = _clamp((val + jitter) * scale, 0.0, 1.0)
            if final_v > 1e-5:
                out[ch] = round(final_v, 5)
        return out

    def sample_expression(
        self,
        class_label: RattleExpressionClass | int | str,
        *,
        num_samples: int = 1,
        seed: int = 0,
        intensity: float = 1.0,
        latent_scale: float = 0.10,
    ) -> list[dict[str, float]]:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        cls_id = _coerce_expression_class(class_label)
        rng = random.Random(int(seed) ^ (int(cls_id) * 2654435761))
        return [
            self._decode_one({cls_id: 1.0}, rng, intensity=intensity, latent_scale=latent_scale)
            for _ in range(num_samples)
        ]

    def blend_expressions(
        self,
        class_weights: Mapping[RattleExpressionClass | int | str, float],
        *,
        seed: int = 0,
        intensity: float = 1.0,
        latent_scale: float = 0.08,
    ) -> dict[str, float]:
        if not class_weights:
            raise ValueError("class_weights mapping cannot be empty")
        coerced: dict[RattleExpressionClass, float] = {}
        for raw_k, raw_w in class_weights.items():
            w = float(raw_w)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Expression weight must be finite and non-negative, got {raw_w!r}")
            k = _coerce_expression_class(raw_k)
            coerced[k] = coerced.get(k, 0.0) + w
        total = sum(coerced.values())
        if total <= 1e-12:
            raise ValueError("Sum of class_weights cannot be 0")
        norm = {k: v / total for k, v in coerced.items()}
        rng = random.Random(int(seed) ^ 0x5EED_E001)
        return self._decode_one(norm, rng, intensity=intensity, latent_scale=latent_scale)

    def randomize_expressions(
        self,
        *,
        num_samples: int = 1,
        max_categories: int = 3,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        all_classes = list(RattleExpressionClass)
        cap = max(2, min(int(max_categories), len(all_classes)))
        rng = random.Random(int(seed) ^ 0x5EED_E002)
        results: list[dict[str, float]] = []
        for _ in range(num_samples):
            k = rng.randint(2, cap)
            chosen = rng.sample(all_classes, k)
            raw_w = [rng.random() + 0.05 for _ in range(k)]
            s = sum(raw_w)
            weights = {c: w / s for c, w in zip(chosen, raw_w)}
            results.append(self._decode_one(weights, rng, latent_scale=0.10))
        return results


class RattleIdentitySampler:
    """Deterministic pure-stdlib semantic head identity sampler & blender."""

    def __init__(self, *, decoder: StdlibMlpDecoder | None = None, latent_dim: int = 32) -> None:
        self._decoder = decoder
        self._latent_dim = decoder.latent_dim if decoder is not None else latent_dim

    @classmethod
    def from_custom_file(cls, path: Path | str) -> "RattleIdentitySampler":
        p = Path(path)
        decoder = (
            StdlibMlpDecoder.from_npz_file(p)
            if p.suffix.lower() == ".npz"
            else StdlibMlpDecoder.from_json_file(p)
        )
        return cls(decoder=decoder)

    @staticmethod
    def explain_classes() -> dict[str, dict[int, str]]:
        return {
            "presentation": {int(m): m.name.lower() for m in RattlePresentationClass},
            "palette": {int(m): m.name.lower() for m in RattleAncestryPalette},
        }

    def _decode_identity(
        self,
        pres_weights: Mapping[RattlePresentationClass, float],
        pal_weights: Mapping[RattleAncestryPalette, float],
        rng: random.Random,
        *,
        latent_scale: float = 0.35,
    ) -> tuple[HeadMorphSliders, dict[str, Any]]:
        mel, hem, car = 0.0, 0.0, 0.0
        for a_cls, w in pal_weights.items():
            pm, ph, pc = _ANCESTRY_PRIORS[a_cls]["skin"]
            mel += pm * w
            hem += ph * w
            car += pc * w

        if self._decoder is not None:
            cond = [0.0] * self._decoder.condition_dim
            n_pres = min(len(RattlePresentationClass), self._decoder.condition_dim)
            for p_cls, w in pres_weights.items():
                if int(p_cls) < n_pres:
                    cond[int(p_cls)] = float(w)
            for a_cls, w in pal_weights.items():
                idx = n_pres + int(a_cls)
                if idx < len(cond):
                    cond[idx] = float(w)
            z = (
                [rng.gauss(0.0, 1.0) for _ in range(self._latent_dim)]
                if latent_scale > 0.0
                else [0.0] * self._latent_dim
            )
            raw = self._decoder.predict(z, cond)
            sliders: dict[str, float] = {spec.name: spec.default_value for spec in IDENTITY_SLIDER_SPECS}
            for spec, val in zip(IDENTITY_SLIDER_SPECS, raw):
                if math.isfinite(val):
                    sliders[spec.name] = _clamp(float(val), spec.min_value, spec.max_value)
        else:
            sliders = {spec.name: 0.0 for spec in IDENTITY_SLIDER_SPECS}
            for p_cls, w in pres_weights.items():
                for name, delta in _PRESENTATION_PRIORS[p_cls].items():
                    sliders[name] = sliders.get(name, 0.0) + delta * w
            for a_cls, w in pal_weights.items():
                for name, delta in _ANCESTRY_PRIORS[a_cls]["sliders"].items():
                    sliders[name] = sliders.get(name, 0.0) + delta * w
            if latent_scale > 0.0:
                for spec in IDENTITY_SLIDER_SPECS:
                    sliders[spec.name] = _clamp(
                        sliders[spec.name] + rng.gauss(0.0, latent_scale),
                        spec.min_value,
                        spec.max_value,
                    )

        mel = round(_clamp(mel + rng.gauss(0.0, 0.03 * latent_scale), 0.04, 0.90), 5)
        hem = round(_clamp(hem + rng.gauss(0.0, 0.02 * latent_scale), 0.08, 0.40), 5)
        car = round(_clamp(car + rng.gauss(0.0, 0.015 * latent_scale), 0.02, 0.25), 5)
        skin_hex = srgb_to_hex(*chromophore_skin_rgb(mel, hem, car))
        dom_pres = max(pres_weights.items(), key=lambda kv: kv[1])[0]
        dom_pal = max(pal_weights.items(), key=lambda kv: kv[1])[0]
        dna_patch = {
            "gender_presentation": dom_pres.name.lower(),
            "ethnicity_hint": dom_pal.name.lower(),
            "melanin": mel,
            "hemoglobin": hem,
            "carotenoid": car,
            "skin_hex": skin_hex,
            "eye_hex": _ANCESTRY_PRIORS[dom_pal]["eye_hex"],
            "hair_hex": _ANCESTRY_PRIORS[dom_pal]["hair_hex"],
        }
        return HeadMorphSliders(identity=sliders), dna_patch

    def sample_identity(
        self,
        presentation: RattlePresentationClass | int | str,
        palette: RattleAncestryPalette | int | str,
        *,
        num_samples: int = 1,
        seed: int = 0,
        latent_scale: float = 0.35,
    ) -> list[dict[str, Any]]:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        p = _coerce_presentation(presentation)
        a = _coerce_palette(palette)
        rng = random.Random(int(seed) ^ ((int(p) + 1) * 1000003 + int(a) * 9176))
        out: list[dict[str, Any]] = []
        for _ in range(num_samples):
            morph, patch = self._decode_identity({p: 1.0}, {a: 1.0}, rng, latent_scale=latent_scale)
            out.append({"morph": morph, "dna_patch": patch})
        return out

    def blend_identities(
        self,
        presentation_weights: Mapping[RattlePresentationClass | int | str, float],
        palette_weights: Mapping[RattleAncestryPalette | int | str, float],
        *,
        num_samples: int = 1,
        seed: int = 0,
        latent_scale: float = 0.25,
    ) -> list[dict[str, Any]]:
        if not presentation_weights or not palette_weights:
            raise ValueError("presentation_weights and palette_weights must be non-empty")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        p_norm: dict[RattlePresentationClass, float] = {}
        for k, v in presentation_weights.items():
            w = float(v)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Invalid presentation weight: {v!r}")
            ck = _coerce_presentation(k)
            p_norm[ck] = p_norm.get(ck, 0.0) + w
        a_norm: dict[RattleAncestryPalette, float] = {}
        for k, v in palette_weights.items():
            w = float(v)
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Invalid palette weight: {v!r}")
            ck = _coerce_palette(k)
            a_norm[ck] = a_norm.get(ck, 0.0) + w
        p_sum, a_sum = sum(p_norm.values()), sum(a_norm.values())
        if p_sum <= 1e-12 or a_sum <= 1e-12:
            raise ValueError("Weight sums must be strictly positive")
        p_norm = {k: v / p_sum for k, v in p_norm.items()}
        a_norm = {k: v / a_sum for k, v in a_norm.items()}
        rng = random.Random(int(seed) ^ 0x5EED_1D01)
        out: list[dict[str, Any]] = []
        for _ in range(num_samples):
            morph, patch = self._decode_identity(p_norm, a_norm, rng, latent_scale=latent_scale)
            out.append({"morph": morph, "dna_patch": patch})
        return out

    def randomize_identities(
        self,
        num_samples: int = 1,
        max_categories: int = 3,
        seed: int = 0,
        *,
        latent_scale: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Generate deterministically randomized blended identities across presentation & palette axes."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        if max_categories <= 0:
            raise ValueError(f"max_categories must be positive, got {max_categories}")
        all_pres = list(RattlePresentationClass)
        all_pal = list(RattleAncestryPalette)
        pres_cap = max(1, min(int(max_categories), len(all_pres)))
        pal_cap = max(1, min(int(max_categories), len(all_pal)))
        rng = random.Random(int(seed) ^ 0x5EED_1D02)
        results: list[dict[str, Any]] = []
        for _ in range(num_samples):
            kp = rng.randint(1, pres_cap)
            chosen_p = rng.sample(all_pres, kp)
            raw_pw = [rng.random() + 0.05 for _ in range(kp)]
            sp = sum(raw_pw)
            pres_w = {c: w / sp for c, w in zip(chosen_p, raw_pw)}

            ka = rng.randint(1, pal_cap)
            chosen_a = rng.sample(all_pal, ka)
            raw_aw = [rng.random() + 0.05 for _ in range(ka)]
            sa = sum(raw_aw)
            pal_w = {c: w / sa for c, w in zip(chosen_a, raw_aw)}

            morph, patch = self._decode_identity(pres_w, pal_w, rng, latent_scale=latent_scale)
            results.append({"morph": morph, "dna_patch": patch})
        return results


# ---------------------------------------------------------------------------
# 2b. Barycentric Landmarks, Losses & Video Frame Samplers
# ---------------------------------------------------------------------------


def vertices_and_landmarks(
    vertices: Sequence[Vec],
    barycentric_specs: Sequence[Any],
) -> tuple[list[Vec], list[Vec]]:
    """Extract 3D landmarks via barycentric interpolation over mesh vertices.

    Each entry in ``barycentric_specs`` may be either ``(indices, weights)``
    (two equal-length sequences of vertex indices and barycentric weights) or a
    mapping ``{"indices": ..., "weights": ...}``.
    """
    verts: list[Vec] = [(float(v[0]), float(v[1]), float(v[2])) for v in vertices]
    n_verts = len(verts)
    landmarks: list[Vec] = []
    for lm_idx, spec in enumerate(barycentric_specs):
        if isinstance(spec, Mapping):
            indices = spec["indices"]
            weights = spec["weights"]
        elif isinstance(spec, (tuple, list)) and len(spec) == 2:
            indices, weights = spec
        else:
            raise ValueError(
                f"barycentric_specs[{lm_idx}] must be (indices, weights) or mapping, got {spec!r}"
            )
        if not indices or len(indices) != len(weights):
            raise ValueError(
                f"barycentric_specs[{lm_idx}] indices/weights length mismatch"
            )
        lx = ly = lz = 0.0
        for raw_i, raw_w in zip(indices, weights):
            vi = int(raw_i)
            if vi < 0 or vi >= n_verts:
                raise IndexError(
                    f"Landmark {lm_idx} vertex index {vi} out of range [0, {n_verts})"
                )
            w = float(raw_w)
            if not math.isfinite(w):
                raise ValueError(f"Non-finite barycentric weight at landmark {lm_idx}")
            vx, vy, vz = verts[vi]
            lx += w * vx
            ly += w * vy
            lz += w * vz
        landmarks.append((lx, ly, lz))
    return verts, landmarks


_FLOAT32_TINY: float = 1.1754943508222875e-38


def normalize_landmark_weights(
    sigmas: Sequence[float],
    landmarks_2d: Sequence[tuple[float, float]],
    image_size: tuple[float, float],
    out_of_frame_zero: bool = True,
    target_scale: float = 1.0,
    *,
    power: float = 0.25,
    eps: float = 1e-6,
) -> list[float]:
    """Log-space scale- and detector-invariant landmark weight normalization.

    Converts detector uncertainties ``sigmas`` to inverse-variance precision
    weights ``w_i = 1 / sigma_i^2``, optionally zeroes out landmarks outside
    ``[0, width) x [0, height)``, and computes in overflow-safe log space:

        w_norm_i = target_scale * (w_i / median(w_valid)) ** power / D_bbox^2

    where ``D_bbox`` is the 2D diagonal of the bounding box enclosing valid
    landmarks.
    """
    if not math.isfinite(target_scale) or target_scale <= 0.0:
        raise ValueError(f"target_scale must be finite and positive, got {target_scale!r}")
    if not math.isfinite(power) or power < 0.0:
        raise ValueError(f"power must be finite and non-negative, got {power!r}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps!r}")
    if len(sigmas) != len(landmarks_2d):
        raise ValueError(
            f"sigmas length ({len(sigmas)}) != landmarks_2d length ({len(landmarks_2d)})"
        )
    width, height = float(image_size[0]), float(image_size[1])
    if not (math.isfinite(width) and math.isfinite(height) and width > 0.0 and height > 0.0):
        raise ValueError(f"image_size must be positive finite (width, height), got {image_size!r}")

    n = len(landmarks_2d)
    if n == 0:
        return []

    raw_w: list[float] = [0.0] * n
    valid_indices: list[int] = []
    for i, (raw_s, pt) in enumerate(zip(sigmas, landmarks_2d)):
        px, py = float(pt[0]), float(pt[1])
        s = float(raw_s)
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(s) and s > 0.0):
            continue
        if out_of_frame_zero and not (0.0 <= px < width and 0.0 <= py < height):
            continue
        w = 1.0 / (s * s)
        if math.isfinite(w) and w >= _FLOAT32_TINY:
            raw_w[i] = w
            valid_indices.append(i)

    if not valid_indices:
        return [0.0] * n

    xs = [float(landmarks_2d[i][0]) for i in valid_indices]
    ys = [float(landmarks_2d[i][1]) for i in valid_indices]
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    diag_sq = dx * dx + dy * dy
    if not math.isfinite(diag_sq) or diag_sq <= eps:
        return [0.0] * n

    sorted_w = sorted(raw_w[i] for i in valid_indices)
    m = len(sorted_w)
    lo = sorted_w[(m - 1) // 2]
    hi = sorted_w[m // 2]
    log_median = math.log(hi) + math.log(0.5 * (1.0 + lo / hi))
    log_scale = math.log(target_scale) - math.log(diag_sq)

    out = [0.0] * n
    for i in valid_indices:
        out[i] = math.exp(log_scale + power * (math.log(raw_w[i]) - log_median))
    return out


def _project_pinhole(pt: Vec, focal_px: float, cx: float, cy: float) -> tuple[float, float]:
    z = float(pt[2])
    z_safe = z if z > 1e-6 else 1e-6
    return (focal_px * (float(pt[0]) / z_safe) + cx, focal_px * (float(pt[1]) / z_safe) + cy)


def pixel_reprojection_metric(
    landmarks_3d: Sequence[Vec],
    landmarks_2d: Sequence[tuple[float, float]],
    focal_px: float,
    cx: float,
    cy: float,
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute Euclidean pixel reprojection error statistics (mean, median, max, rmse)."""
    if len(landmarks_3d) != len(landmarks_2d):
        raise ValueError(
            f"landmarks_3d length ({len(landmarks_3d)}) != landmarks_2d length ({len(landmarks_2d)})"
        )
    if weights is not None and len(weights) != len(landmarks_3d):
        raise ValueError(
            f"weights length ({len(weights)}) != landmarks length ({len(landmarks_3d)})"
        )

    dists: list[float] = []
    w_sum = 0.0
    w_dist_sum = 0.0
    sq_sum = 0.0
    for i, (p3, p2) in enumerate(zip(landmarks_3d, landmarks_2d)):
        w = 1.0 if weights is None else float(weights[i])
        if not math.isfinite(w) or w <= 0.0:
            continue
        tx, ty = float(p2[0]), float(p2[1])
        if not (math.isfinite(tx) and math.isfinite(ty)):
            continue
        if any(not math.isfinite(float(c)) for c in p3):
            continue
        pu, pv = _project_pinhole(p3, focal_px, cx, cy)
        d = math.hypot(pu - tx, pv - ty)
        dists.append(d)
        w_sum += w
        w_dist_sum += w * d
        sq_sum += d * d

    if not dists:
        return {
            "mean_px": 0.0,
            "weighted_mean_px": 0.0,
            "median_px": 0.0,
            "max_px": 0.0,
            "rmse_px": 0.0,
            "valid_count": 0.0,
        }
    return {
        "mean_px": sum(dists) / len(dists),
        "weighted_mean_px": w_dist_sum / w_sum if w_sum > 1e-12 else 0.0,
        "median_px": float(statistics.median(dists)),
        "max_px": max(dists),
        "rmse_px": math.sqrt(sq_sum / len(dists)),
        "valid_count": float(len(dists)),
    }


def landmark_reprojection_loss(
    landmarks_3d: Sequence[Vec],
    landmarks_2d: Sequence[tuple[float, float]],
    weights: Sequence[float] | None,
    focal_px: float,
    cx: float,
    cy: float,
    robustifier: str = "l1",
    *,
    normalize_weights: bool = True,
    return_metrics: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """Compute weighted 2D pinhole landmark reprojection loss with ``l1`` or ``l2`` robustifier."""
    rob = str(robustifier).strip().lower()
    if rob not in {"l1", "l2"}:
        raise ValueError(f"Unsupported robustifier {robustifier!r}; expected 'l1' or 'l2'")
    if len(landmarks_3d) != len(landmarks_2d):
        raise ValueError(
            f"landmarks_3d length ({len(landmarks_3d)}) != landmarks_2d length ({len(landmarks_2d)})"
        )
    if weights is not None and len(weights) != len(landmarks_3d):
        raise ValueError(
            f"weights length ({len(weights)}) != landmarks length ({len(landmarks_3d)})"
        )

    total = 0.0
    w_sum = 0.0
    valid_count = 0
    for i, (p3, p2) in enumerate(zip(landmarks_3d, landmarks_2d)):
        w = 1.0 if weights is None else float(weights[i])
        if not math.isfinite(w) or w <= 0.0:
            continue
        tx, ty = float(p2[0]), float(p2[1])
        if not (math.isfinite(tx) and math.isfinite(ty)):
            continue
        if any(not math.isfinite(float(c)) for c in p3):
            continue
        pu, pv = _project_pinhole(p3, focal_px, cx, cy)
        d = math.hypot(pu - tx, pv - ty)
        kernel_val = d if rob == "l1" else (d * d)
        total += w * kernel_val
        w_sum += w
        valid_count += 1

    if valid_count == 0 or (normalize_weights and w_sum <= 1e-12):
        loss = 0.0
    elif normalize_weights:
        loss = total / w_sum
    else:
        loss = total / valid_count

    if return_metrics:
        metrics = pixel_reprojection_metric(
            landmarks_3d, landmarks_2d, focal_px, cx, cy, weights=weights
        )
        return loss, metrics
    return loss


def _flatten_numeric(item: Any) -> list[float]:
    if isinstance(item, (int, float)) and not isinstance(item, bool):
        return [float(item)]
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        out: list[float] = []
        for sub in item:
            out.extend(_flatten_numeric(sub))
        return out
    raise ValueError(f"Unsupported element type in temporal sequence: {type(item).__name__}")


def temporal_smoothness_loss(
    sequence: Sequence[Any],
    order: int = 1,
    fps: float = 30.0,
) -> float:
    """Order-th finite-difference temporal smoothness loss scaled by ``fps ** order``."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
    if not math.isfinite(fps) or fps < 0.0:
        raise ValueError(f"fps must be finite and non-negative, got {fps!r}")
    n_frames = len(sequence)
    if n_frames <= order:
        return 0.0

    rows = [_flatten_numeric(frame) for frame in sequence]
    dim = len(rows[0])
    if dim == 0 or any(len(r) != dim for r in rows):
        raise ValueError("All frames in temporal sequence must have uniform non-empty dimension")

    diffs = rows
    for _ in range(order):
        diffs = [
            [diffs[t + 1][d] - diffs[t][d] for d in range(dim)]
            for t in range(len(diffs) - 1)
        ]

    scale = (float(fps) ** order) if fps > 0.0 else 1.0
    sq_sum = 0.0
    for row in diffs:
        for val in row:
            sv = val * scale
            sq_sum += sv * sv
    return sq_sum / (len(diffs) * dim)


def eyeball_collision_loss(
    eyelid_pts: Sequence[Vec],
    eye_center: Vec,
    sclera_radius: float,
    cornea_apex_dir: Vec,
    cornea_bulge: float = 0.0025,
    *,
    limbus_angle_rad: float = math.pi / 6.0,
    offset: float = 0.001,
    mode: str = "intersection",
) -> float:
    """Eyeball-eyelid surface collision loss accounting for corneal bulge.

    Mirrors GNM's ``eyeball_surface_distance_loss``: models the eyeball as a
    sphere of ``sclera_radius`` plus a cosine-profile ``cornea_bulge`` within
    ``limbus_angle_rad`` of ``cornea_apex_dir``. Supports ``mode`` in
    ``{"intersection", "contact", "thickness"}``.
    """
    if sclera_radius <= 0.0 or not math.isfinite(sclera_radius):
        raise ValueError(f"sclera_radius must be positive and finite, got {sclera_radius!r}")
    if cornea_bulge < 0.0 or not math.isfinite(cornea_bulge):
        raise ValueError(f"cornea_bulge must be non-negative and finite, got {cornea_bulge!r}")
    m = str(mode).strip().lower()
    if m not in {"intersection", "contact", "thickness"}:
        raise ValueError(f"Unsupported eyeball collision mode {mode!r}")
    if not eyelid_pts:
        return 0.0

    ax, ay, az = float(cornea_apex_dir[0]), float(cornea_apex_dir[1]), float(cornea_apex_dir[2])
    a_norm = math.sqrt(ax * ax + ay * ay + az * az)
    if a_norm <= 1e-12:
        raise ValueError("cornea_apex_dir must be non-zero")
    ux, uy, uz = ax / a_norm, ay / a_norm, az / a_norm
    ex, ey, ez = float(eye_center[0]), float(eye_center[1]), float(eye_center[2])
    limbus_cos = math.cos(limbus_angle_rad)

    sq_sum = 0.0
    for pt in eyelid_pts:
        vx = float(pt[0]) - ex
        vy = float(pt[1]) - ey
        vz = float(pt[2]) - ez
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist > 1e-12:
            cos_ang = _clamp((vx * ux + vy * uy + vz * uz) / dist, -1.0, 1.0)
        else:
            cos_ang = 1.0
        surface_r = sclera_radius
        if limbus_angle_rad > 0.0 and cos_ang > limbus_cos:
            ang = math.acos(cos_ang)
            bulge = 0.5 * (1.0 + math.cos((ang / limbus_angle_rad) * math.pi)) * cornea_bulge
            surface_r += bulge
        err = offset + surface_r - dist
        if m == "intersection":
            err = max(err, 0.0)
        elif m == "thickness":
            err = min(err, 0.0)
        sq_sum += err * err
    return sq_sum / len(eyelid_pts)


def uniform_frame_indices(num_frames: int, max_frames: int = 100) -> list[int]:
    """Select up to ``max_frames`` unique equidistant frame indices across ``[0, num_frames - 1]``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames!r}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames!r}")
    if num_frames <= max_frames:
        return list(range(num_frames))
    if max_frames == 1:
        return [0]
    seen: set[int] = set()
    indices: list[int] = []
    span = num_frames - 1
    denom = max_frames - 1
    for i in range(max_frames):
        idx = int((i * span) // denom)
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def iter_chunks(
    num_frames: int,
    chunk_size: int = 65,
    overlap: int = 1,
) -> Iterator[list[int]]:
    """Yield contiguous overlapping frame index chunks covering ``range(num_frames)``."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames!r}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size, got overlap={overlap}, chunk_size={chunk_size}"
        )
    if num_frames <= chunk_size:
        yield list(range(num_frames))
        return
    stride = chunk_size - overlap
    last_start = -1
    for start in range(0, max(num_frames - overlap, 1), stride):
        end = start + chunk_size
        if end >= num_frames:
            chunk_start = max(0, num_frames - chunk_size)
            if chunk_start != last_start:
                yield list(range(chunk_start, num_frames))
            break
        yield list(range(start, end))
        last_start = start


class UniformFrameSampler:
    """Sampler selecting up to ``max_frames`` equidistant unique keyframes."""

    def __init__(self, max_frames: int = 100) -> None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames!r}")
        self.max_frames = int(max_frames)

    def sample(self, num_frames: int) -> list[int]:
        return uniform_frame_indices(num_frames, max_frames=self.max_frames)

    __call__ = sample


class ChunkSampler:
    """Sampler partitioning a video sequence into overlapping contiguous chunks."""

    def __init__(
        self,
        chunk_size: int = 65,
        overlap: int = 1,
        *,
        freeze_overlap: bool = False,
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                f"overlap must satisfy 0 <= overlap < chunk_size, got overlap={overlap}, chunk_size={chunk_size}"
            )
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        self.freeze_overlap = bool(freeze_overlap)

    def chunks(self, num_frames: int) -> list[list[int]]:
        return list(iter_chunks(num_frames, chunk_size=self.chunk_size, overlap=self.overlap))

    def chunks_with_masks(self, num_frames: int) -> list[tuple[list[int], list[bool]]]:
        """Return ``(indices, trainable_mask)`` per chunk (freezing overlap frames when configured)."""
        result: list[tuple[list[int], list[bool]]] = []
        covered: set[int] = set()
        for chunk in self.chunks(num_frames):
            if self.freeze_overlap and covered:
                mask = [idx not in covered for idx in chunk]
            else:
                mask = [True] * len(chunk)
            result.append((chunk, mask))
            covered.update(chunk)
        return result

    __call__ = chunks


_CANONICAL_FACE_LANDMARKS_BASE: tuple[tuple[str, Vec], ...] = (
    ("brow_l", (-0.032, -0.042, -0.088)),
    ("brow_r", (0.032, -0.042, -0.088)),
    ("eye_l", (-0.032, -0.018, -0.086)),
    ("eye_r", (0.032, -0.018, -0.086)),
    ("nose_bridge", (0.0, -0.014, -0.098)),
    ("nose_tip", (0.0, 0.010, -0.116)),
    ("nose_wing_l", (-0.018, 0.014, -0.098)),
    ("nose_wing_r", (0.018, 0.014, -0.098)),
    ("cheek_l", (-0.056, 0.008, -0.072)),
    ("cheek_r", (0.056, 0.008, -0.072)),
    ("mouth_l", (-0.028, 0.042, -0.092)),
    ("mouth_r", (0.028, 0.042, -0.092)),
    ("lip_upper", (0.0, 0.036, -0.098)),
    ("lip_lower", (0.0, 0.048, -0.097)),
    ("jaw_l", (-0.052, 0.056, -0.058)),
    ("chin", (0.0, 0.082, -0.086)),
)


def canonical_face_landmarks_3d(
    morph: HeadMorphSliders,
    count: int = 16,
    *,
    camera_distance: float = 0.65,
) -> list[Vec]:
    """Evaluate camera-space 3D facial landmarks driven by ``HeadMorphSliders``.

    Uses OpenCV pinhole camera coordinates (``+X`` right, ``+Y`` down, ``+Z`` forward
    from camera) with head center at ``(tx, ty, camera_distance + tz)``.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count!r}")
    ident = morph.identity
    expr = morph.expression
    pose = morph.pose

    head_sc = 1.0 + ident["head_scale"] * 0.025
    jaw_w = ident["jaw_width"] * 0.009
    cheek_w = ident["cheekbone_width"] * 0.009
    cheek_h = ident["cheekbone_height"] * 0.006
    chin_l = ident["chin_length"] * 0.008
    chin_p = ident["chin_protrusion"] * 0.007
    forehead_h = ident["forehead_height"] * 0.007
    brow_r = ident["brow_ridge"] * 0.005
    eye_sp = ident["eye_spacing"] * 0.006
    nose_l = ident["nose_length"] * 0.007
    nose_w = ident["nose_width"] * 0.005
    nose_b = ident["nose_bridge"] * 0.005
    lip_u = ident["lip_fullness_upper"] * 0.004
    lip_l = ident["lip_fullness_lower"] * 0.004
    mouth_w = ident["mouth_width"] * 0.007

    brow_up = expr.get("browInnerUp", 0.0)
    brow_dn_l = expr.get("browDownLeft", 0.0)
    brow_dn_r = expr.get("browDownRight", 0.0)
    smile_l = expr.get("mouthSmileLeft", 0.0)
    smile_r = expr.get("mouthSmileRight", 0.0)
    frown_l = expr.get("mouthFrownLeft", 0.0)
    frown_r = expr.get("mouthFrownRight", 0.0)
    pucker = expr.get("mouthPucker", 0.0)
    sneer_l = expr.get("noseSneerLeft", 0.0)
    sneer_r = expr.get("noseSneerRight", 0.0)
    blink_l = expr.get("eyeBlinkLeft", 0.0)
    blink_r = expr.get("eyeBlinkRight", 0.0)
    jaw_open = max(expr.get("jawOpen", 0.0), pose["jaw_open_deg"] / 35.0)
    eye_yaw_shift = math.radians(pose["eye_yaw_deg"]) * 0.012
    eye_pitch_shift = math.radians(pose["eye_pitch_deg"]) * 0.010

    rot = axis_angle_to_rotation_matrix((
        math.radians(pose["neck_pitch_deg"]),
        math.radians(pose["neck_yaw_deg"]),
        math.radians(pose["neck_roll_deg"]),
    ))
    tx, ty, tz = morph.translation

    def _deform_named(tag: str, base_pt: Vec) -> Vec:
        x, y, z = base_pt[0] * head_sc, base_pt[1] * head_sc, base_pt[2] * head_sc
        if tag == "brow_l":
            y -= forehead_h + brow_up * 0.007 - brow_dn_l * 0.006
            z -= brow_r
        elif tag == "brow_r":
            y -= forehead_h + brow_up * 0.007 - brow_dn_r * 0.006
            z -= brow_r
        elif tag == "eye_l":
            x -= eye_sp - eye_yaw_shift
            y += blink_l * 0.004 + eye_pitch_shift
        elif tag == "eye_r":
            x += eye_sp + eye_yaw_shift
            y += blink_r * 0.004 + eye_pitch_shift
        elif tag == "nose_bridge":
            z -= nose_b
        elif tag == "nose_tip":
            y += nose_l
            z -= nose_b * 0.5
        elif tag == "nose_wing_l":
            x -= nose_w
            y -= sneer_l * 0.005
        elif tag == "nose_wing_r":
            x += nose_w
            y -= sneer_r * 0.005
        elif tag == "cheek_l":
            x -= cheek_w
            y -= cheek_h
        elif tag == "cheek_r":
            x += cheek_w
            y -= cheek_h
        elif tag == "mouth_l":
            x -= mouth_w + smile_l * 0.006 - pucker * 0.008
            y += -smile_l * 0.007 + frown_l * 0.006 + jaw_open * 0.006
            z -= pucker * 0.006
        elif tag == "mouth_r":
            x += mouth_w + smile_r * 0.006 - pucker * 0.008
            y += -smile_r * 0.007 + frown_r * 0.006 + jaw_open * 0.006
            z -= pucker * 0.006
        elif tag == "lip_upper":
            y -= lip_u
            z -= lip_u + pucker * 0.005
        elif tag == "lip_lower":
            y += lip_l + jaw_open * 0.016
            z -= lip_l + pucker * 0.005
        elif tag == "jaw_l":
            x -= jaw_w
            y += jaw_open * 0.012
        elif tag == "chin":
            y += chin_l + jaw_open * 0.020
            z -= chin_p
        rx, ry, rz = _mat3_vec(rot, (x, y, z))
        return (rx + tx, ry + ty, camera_distance + rz + tz)

    base_pts = [_deform_named(tag, pt) for tag, pt in _CANONICAL_FACE_LANDMARKS_BASE]
    if count <= len(base_pts):
        return base_pts[:count]

    out = list(base_pts)
    n_base = len(base_pts)
    idx = 0
    while len(out) < count:
        a = base_pts[idx % n_base]
        b = base_pts[(idx + 3) % n_base]
        alpha = 0.25 + 0.5 * ((idx // n_base) % 2)
        out.append((
            a[0] * (1.0 - alpha) + b[0] * alpha,
            a[1] * (1.0 - alpha) + b[1] * alpha,
            a[2] * (1.0 - alpha) + b[2] * alpha,
        ))
        idx += 1
    return out


# ---------------------------------------------------------------------------
# 3. Photo-Fit Interface & Tier-0 Multi-Stage Solver
# ---------------------------------------------------------------------------


class PhotoFitScenario(str, Enum):
    """Canonical fitting scenarios governing identity/expression/pose sharing."""

    SINGLE_PERSON_IMAGE = "single_person_image"
    SINGLE_PERSON_IMAGES = "single_person_images"
    INDEPENDENT_IMAGES = "independent_images"
    SINGLE_PERSON_VIDEO = "single_person_video"


class PhotoFitSharing(str, Enum):
    """Parameter sharing scope across (person, frame) batch axes."""

    SHARED = "shared"
    PER_PERSON = "per_person"
    PER_FRAME = "per_frame"
    PER_PERSON_FRAME = "per_person_frame"


@dataclass(frozen=True)
class PhotoFitStageConfig:
    """Configuration for one optimization stage in a multi-stage photo-fit schedule."""

    name: str
    num_steps: int
    peak_lr: float = 3e-2
    end_lr: float = 6e-4
    trainable_groups: tuple[str, ...] = ("identity", "expression", "pose", "translation")
    disabled_terms: tuple[str, ...] = TEMPORAL_LOSS_TERMS
    early_stopping: bool = True
    patience: int = 4
    min_delta: float = 1e-4
    chunk_size: int = 0
    overlap: int = 0

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError(f"Stage {self.name!r} num_steps must be positive, got {self.num_steps}")
        if self.peak_lr <= 0.0 or self.end_lr <= 0.0:
            raise ValueError("Learning rates must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def warmup_cosine_lr(
    step: int,
    total_steps: int,
    *,
    init_lr: float = 1e-3,
    peak_lr: float = 3e-2,
    end_lr: float = 6e-4,
) -> float:
    """5% linear warmup followed by cosine decay schedule (stdlib pure math)."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    s = max(0, min(int(step), total_steps))
    if total_steps == 1:
        return float(end_lr if s >= 1 else init_lr)
    warmup = max(1, round(total_steps * 0.05))
    if s < warmup:
        return init_lr + (peak_lr - init_lr) * (s / warmup)
    denom = max(1, total_steps - warmup)
    progress = min(1.0, (s - warmup) / denom)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end_lr + (peak_lr - end_lr) * cosine


def presets_for_scenario(scenario: PhotoFitScenario | str) -> tuple[PhotoFitStageConfig, ...]:
    """Return canonical multi-stage optimization presets for a ``PhotoFitScenario``."""
    sc = PhotoFitScenario(scenario) if isinstance(scenario, str) else scenario
    if sc == PhotoFitScenario.SINGLE_PERSON_IMAGE:
        return (
            PhotoFitStageConfig(
                name="coarse_alignment",
                num_steps=8,
                peak_lr=0.05,
                trainable_groups=("pose", "translation", "identity"),
                disabled_terms=TEMPORAL_LOSS_TERMS,
            ),
            PhotoFitStageConfig(
                name="full_fine_tuning",
                num_steps=16,
                peak_lr=0.03,
                trainable_groups=("identity", "expression", "pose", "translation"),
                disabled_terms=TEMPORAL_LOSS_TERMS,
            ),
        )
    if sc == PhotoFitScenario.SINGLE_PERSON_IMAGES:
        return (
            PhotoFitStageConfig(
                name="shared_identity_fit",
                num_steps=16,
                peak_lr=0.03,
                trainable_groups=("identity", "expression", "pose", "translation"),
                disabled_terms=TEMPORAL_LOSS_TERMS,
            ),
        )
    if sc == PhotoFitScenario.INDEPENDENT_IMAGES:
        return (
            PhotoFitStageConfig(
                name="rigid_alignment",
                num_steps=6,
                peak_lr=0.02,
                trainable_groups=("pose", "translation"),
                disabled_terms=TEMPORAL_LOSS_TERMS,
            ),
            PhotoFitStageConfig(
                name="independent_fitting",
                num_steps=14,
                peak_lr=0.03,
                trainable_groups=("identity", "expression", "pose", "translation"),
                disabled_terms=TEMPORAL_LOSS_TERMS,
            ),
        )
    # SINGLE_PERSON_VIDEO: keyframe calibration + chunked temporal fitting
    return (
        PhotoFitStageConfig(
            name="calibration",
            num_steps=12,
            peak_lr=0.03,
            trainable_groups=("identity", "expression", "pose", "translation"),
            disabled_terms=TEMPORAL_LOSS_TERMS,
        ),
        PhotoFitStageConfig(
            name="temporal_fitting",
            num_steps=12,
            peak_lr=0.02,
            trainable_groups=("expression", "pose", "translation"),
            disabled_terms=(),
            chunk_size=65,
            overlap=1,
        ),
    )


@dataclass(frozen=True)
class PhotoFitObservation:
    """One image/frame observation supplied to the photo-fit interface."""

    image_path: Path
    person_id: int = 0
    frame_id: int = 0
    focal_mm: float | None = None
    roi_box: tuple[float, float, float, float] | None = None  # (x0, y0, x1, y1) normalized [0, 1]
    landmarks_2d: tuple[tuple[float, float], ...] = ()
    landmark_sigmas: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": str(self.image_path),
            "person_id": self.person_id,
            "frame_id": self.frame_id,
            "focal_mm": self.focal_mm,
            "roi_box": list(self.roi_box) if self.roi_box is not None else None,
            "landmark_count": len(self.landmarks_2d),
        }


@dataclass
class PhotoFitRequest:
    """Structured request contract for Rattle Photo-Fit."""

    observations: list[PhotoFitObservation]
    scenario: PhotoFitScenario = PhotoFitScenario.SINGLE_PERSON_IMAGE
    base_sentence: str = ""
    initial_morph: HeadMorphSliders | None = None
    stages: tuple[PhotoFitStageConfig, ...] | None = None
    max_iters: int = 12
    signing_key: str = ""

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.observations:
            errors.append("observations must be non-empty")
            return errors
        if self.scenario == PhotoFitScenario.SINGLE_PERSON_IMAGE and len(self.observations) != 1:
            errors.append(
                f"scenario {self.scenario.value} requires exactly 1 observation, got {len(self.observations)}"
            )
        if self.max_iters <= 0:
            errors.append("max_iters must be positive")
        for idx, obs in enumerate(self.observations):
            p = Path(obs.image_path)
            if not p.is_file():
                errors.append(f"observation[{idx}] image_path does not exist: {p}")
            if obs.roi_box is not None:
                x0, y0, x1, y1 = obs.roi_box
                if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
                    errors.append(f"observation[{idx}] roi_box out of [0,1] bounds: {obs.roi_box}")
            if obs.landmark_sigmas and len(obs.landmark_sigmas) != len(obs.landmarks_2d):
                errors.append(f"observation[{idx}] landmark_sigmas length differs from landmarks_2d")
        return errors


@runtime_checkable
class PhotoFitBackend(Protocol):
    """Optional Tier-1 pluggable photo-fit landmark/mesh-regressor backend protocol."""

    name: str

    def predict_initial_morph(self, observation: PhotoFitObservation) -> HeadMorphSliders:
        ...


@dataclass
class PhotoFitStageResult:
    """Per-stage telemetry emitted by ``RattlePhotoFitter``."""

    stage_name: str
    steps_executed: int
    initial_loss: float
    final_loss: float
    converged: bool
    trainable_groups: list[str]
    disabled_terms: list[str]
    final_lr: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_head_morph_receipt(
    payload: dict[str, Any],
    *,
    signing_key: str = "",
) -> dict[str, Any]:
    """Create a canonical Receipt v2.0 for Rattle Head Morph / Photo-Fit."""
    body = {
        "tool": "rattle-head-morph",
        "schema_version": "2.0",
        "attribution": UPSTREAM_ATTRIBUTION,
        **payload,
    }
    raw = canonical_json_bytes(body)
    digest = sha256_bytes(raw)
    receipt = {
        **body,
        "payload_sha256": digest,
        "signature_alg": "hmac-sha256" if signing_key else "sha256",
        "signature": (
            hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
            if signing_key
            else digest
        ),
    }
    return receipt


def verify_head_morph_receipt(
    receipt: Mapping[str, Any],
    *,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a Rattle Head Morph Receipt v2.0 offline using constant-time digests."""
    errors: list[str] = []
    if receipt.get("tool") != "rattle-head-morph":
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


def head_morph_fit_is_win(
    *,
    observations_valid: bool,
    stages_executed: int,
    palette_delta_e: float,
    silhouette_iou: float,
    sliders_in_bounds: bool,
    receipt_verified: bool,
) -> bool:
    """Total verdict predicate mirrored in ``rattle-head-morph-lane/src/lib.rt``."""
    return (
        observations_valid
        and stages_executed >= 1
        and math.isfinite(palette_delta_e)
        and palette_delta_e <= 8.0
        and math.isfinite(silhouette_iou)
        and silhouette_iou >= 0.45
        and sliders_in_bounds
        and receipt_verified
    )


_FIT_IDENTITY_KEYS: tuple[str, ...] = (
    "head_scale",
    "jaw_width",
    "cheekbone_width",
    "cheekbone_height",
    "chin_length",
    "chin_protrusion",
    "forehead_height",
    "brow_ridge",
    "eye_spacing",
    "nose_length",
    "nose_width",
    "nose_bridge",
    "lip_fullness_upper",
    "lip_fullness_lower",
    "mouth_width",
)
_FIT_EXPRESSION_KEYS: tuple[str, ...] = (
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPucker",
    "jawOpen",
    "noseSneerLeft",
    "noseSneerRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
)
_FIT_POSE_KEYS: tuple[str, ...] = (
    "neck_yaw_deg",
    "neck_pitch_deg",
    "neck_roll_deg",
    "jaw_open_deg",
    "eye_yaw_deg",
    "eye_pitch_deg",
)
_REGION_PRIOR_WEIGHTS: dict[str, float] = {
    "craniofacial": 0.004,
    "eyes_brows": 0.005,
    "nose": 0.005,
    "mouth_ears": 0.004,
}


class RattlePhotoFitter:
    """Clean-room pure-stdlib multi-stage photo-fit optimizer with optional Tier-1 backend hook."""

    def __init__(self, *, backend: PhotoFitBackend | None = None) -> None:
        self.backend = backend

    def _fit_with_landmarks(
        self,
        *,
        observations: Sequence[PhotoFitObservation],
        image_sizes: Sequence[tuple[int, int]],
        initial_morph: HeadMorphSliders,
        stages: Sequence[PhotoFitStageConfig],
        scenario: PhotoFitScenario,
        max_iters: int,
    ) -> tuple[list[HeadMorphSliders], list[PhotoFitStageResult], int, dict[str, Any]]:
        """Multi-stage finite-difference Adam optimization minimizing 2D landmark reprojection + priors."""
        n_obs = len(observations)
        share_identity = scenario != PhotoFitScenario.INDEPENDENT_IMAGES

        # Per-observation camera intrinsics and normalized landmark weights
        obs_cams: list[tuple[float, float, float]] = []
        obs_weights: list[list[float]] = []
        for obs, (w, h) in zip(observations, image_sizes):
            focal_mm = float(obs.focal_mm) if obs.focal_mm is not None else 50.0
            focal_px = (focal_mm / 36.0) * float(w)
            cx, cy = float(w) * 0.5, float(h) * 0.5
            obs_cams.append((focal_px, cx, cy))
            if obs.landmarks_2d:
                sigmas = obs.landmark_sigmas if obs.landmark_sigmas else tuple(1.0 for _ in obs.landmarks_2d)
                weights = normalize_landmark_weights(
                    sigmas, obs.landmarks_2d, (float(w), float(h)), out_of_frame_zero=True, target_scale=1.0
                )
            else:
                weights = []
            obs_weights.append(weights)

        # Mutable per-frame state dictionaries
        shared_id = dict(initial_morph.identity)
        frame_ids = [dict(initial_morph.identity) for _ in range(n_obs)]
        frame_exprs = [dict(initial_morph.expression) for _ in range(n_obs)]
        frame_poses = [dict(initial_morph.pose) for _ in range(n_obs)]
        frame_trans = [list(initial_morph.translation) for _ in range(n_obs)]

        def _build_morph(f_idx: int) -> HeadMorphSliders:
            id_dict = shared_id if share_identity else frame_ids[f_idx]
            return HeadMorphSliders(
                identity=id_dict,
                expression=frame_exprs[f_idx],
                pose=frame_poses[f_idx],
                translation=(frame_trans[f_idx][0], frame_trans[f_idx][1], frame_trans[f_idx][2]),
            )

        def _reproj_stats(indices: Sequence[int]) -> tuple[float, float]:
            loss_sum = 0.0
            px_sum = 0.0
            count = 0
            for f_idx in indices:
                obs = observations[f_idx]
                if not obs.landmarks_2d:
                    continue
                focal_px, cx, cy = obs_cams[f_idx]
                m = _build_morph(f_idx)
                lm3d = canonical_face_landmarks_3d(m, count=len(obs.landmarks_2d))
                res = landmark_reprojection_loss(
                    lm3d,
                    obs.landmarks_2d,
                    obs_weights[f_idx],
                    focal_px,
                    cx,
                    cy,
                    robustifier="l2",
                    normalize_weights=True,
                    return_metrics=True,
                )
                assert isinstance(res, tuple)
                l_val, metrics_d = res
                loss_sum += l_val
                px_sum += metrics_d["mean_px"]
                count += 1
            if count == 0:
                return 0.0, 0.0
            return loss_sum / count, px_sum / count

        def _prior_loss(indices: Sequence[int]) -> float:
            id_reg = 0.0
            if share_identity:
                for spec in IDENTITY_SLIDER_SPECS:
                    rw = _REGION_PRIOR_WEIGHTS.get(spec.group, 0.004)
                    v = shared_id[spec.name]
                    id_reg += rw * v * v
            else:
                for f_idx in indices:
                    for spec in IDENTITY_SLIDER_SPECS:
                        rw = _REGION_PRIOR_WEIGHTS.get(spec.group, 0.004)
                        v = frame_ids[f_idx][spec.name]
                        id_reg += rw * v * v
                id_reg /= max(len(indices), 1)
            expr_reg = 0.0
            pose_reg = 0.0
            for f_idx in indices:
                expr_reg += 0.002 * sum(v * v for v in frame_exprs[f_idx].values())
                pose_reg += 0.001 * sum((v / 45.0) ** 2 for v in frame_poses[f_idx].values())
            expr_reg /= max(len(indices), 1)
            pose_reg /= max(len(indices), 1)
            return id_reg + expr_reg + pose_reg

        def _temporal_loss(indices: Sequence[int], disabled_terms: Sequence[str]) -> float:
            if len(indices) <= 1:
                return 0.0
            t_loss = 0.0
            if "expression_temporal" not in disabled_terms:
                e_seq = [[frame_exprs[f].get(k, 0.0) for k in _FIT_EXPRESSION_KEYS] for f in indices]
                t_loss += 1e-6 * temporal_smoothness_loss(e_seq, order=1, fps=30.0)
            if "pose_temporal" not in disabled_terms:
                p_seq = [[frame_poses[f][k] / 45.0 for k in _FIT_POSE_KEYS] for f in indices]
                t_loss += 1e-6 * temporal_smoothness_loss(p_seq, order=1, fps=30.0)
            if "translation_temporal" not in disabled_terms:
                tr_seq = [list(frame_trans[f]) for f in indices]
                t_loss += 1e-5 * temporal_smoothness_loss(tr_seq, order=1, fps=30.0)
            return t_loss

        all_indices = list(range(n_obs))
        init_reproj_loss, init_reproj_px = _reproj_stats(all_indices)

        stage_results: list[PhotoFitStageResult] = []
        total_steps = 0

        for stage in stages:
            # Select frame schedule via UniformFrameSampler / ChunkSampler for video
            if scenario == PhotoFitScenario.SINGLE_PERSON_VIDEO and n_obs > 1:
                if stage.chunk_size > 0:
                    chunks = ChunkSampler(stage.chunk_size, stage.overlap).chunks(n_obs)
                else:
                    chunks = [UniformFrameSampler(max_frames=min(n_obs, 100)).sample(n_obs)]
            else:
                chunks = [all_indices]

            stage_init_loss, _ = _reproj_stats(all_indices)
            stage_init_loss += _prior_loss(all_indices) + _temporal_loss(all_indices, stage.disabled_terms)
            steps_budget = max(4, min(stage.num_steps, max(4, max_iters)))
            steps_run = 0
            converged = False
            last_lr = stage.peak_lr

            for chunk_indices in chunks:
                # Assemble trainable parameter descriptors: (kind, f_idx, key, scale, lo, hi)
                params: list[tuple[str, int, str | int, float, float, float]] = []
                if "translation" in stage.trainable_groups:
                    for f_idx in chunk_indices:
                        for axis in range(3):
                            params.append(("trans", f_idx, axis, 0.10, -0.5, 0.5))
                if "pose" in stage.trainable_groups:
                    for f_idx in chunk_indices:
                        for key in _FIT_POSE_KEYS:
                            lo, hi = POSE_SLIDER_BOUNDS[key]
                            params.append(("pose", f_idx, key, 25.0, lo, hi))
                if "identity" in stage.trainable_groups:
                    if share_identity:
                        for key in _FIT_IDENTITY_KEYS:
                            spec = IDENTITY_SLIDER_MAP[key]
                            params.append(("id_shared", -1, key, 1.0, spec.min_value, spec.max_value))
                    else:
                        for f_idx in chunk_indices:
                            for key in _FIT_IDENTITY_KEYS:
                                spec = IDENTITY_SLIDER_MAP[key]
                                params.append(("id_frame", f_idx, key, 1.0, spec.min_value, spec.max_value))
                if "expression" in stage.trainable_groups:
                    for f_idx in chunk_indices:
                        for key in _FIT_EXPRESSION_KEYS:
                            params.append(("expr", f_idx, key, 0.5, 0.0, 1.0))

                if not params:
                    continue

                def _get_vec() -> list[float]:
                    vals: list[float] = []
                    for kind, f_idx, key, scale, _, _ in params:
                        if kind == "trans":
                            raw_v = frame_trans[f_idx][int(key)]
                        elif kind == "pose":
                            raw_v = frame_poses[f_idx][str(key)]
                        elif kind == "id_shared":
                            raw_v = shared_id[str(key)]
                        elif kind == "id_frame":
                            raw_v = frame_ids[f_idx][str(key)]
                        else:
                            raw_v = frame_exprs[f_idx].get(str(key), 0.0)
                        vals.append(raw_v / scale)
                    return vals

                def _set_vec(u_vec: Sequence[float]) -> None:
                    for (kind, f_idx, key, scale, lo, hi), u in zip(params, u_vec):
                        v = _clamp(float(u) * scale, lo, hi)
                        if kind == "trans":
                            frame_trans[f_idx][int(key)] = v
                        elif kind == "pose":
                            frame_poses[f_idx][str(key)] = v
                        elif kind == "id_shared":
                            shared_id[str(key)] = v
                        elif kind == "id_frame":
                            frame_ids[f_idx][str(key)] = v
                        else:
                            if v > 1e-6:
                                frame_exprs[f_idx][str(key)] = v
                            else:
                                frame_exprs[f_idx].pop(str(key), None)

                def _chunk_obj() -> float:
                    rl, _ = _reproj_stats(chunk_indices)
                    return rl + _prior_loss(chunk_indices) + _temporal_loss(chunk_indices, stage.disabled_terms)

                def _chunk_residuals() -> list[float]:
                    res_vec: list[float] = []
                    for f_idx in chunk_indices:
                        obs = observations[f_idx]
                        if not obs.landmarks_2d:
                            continue
                        focal_px, cx, cy = obs_cams[f_idx]
                        m = _build_morph(f_idx)
                        lm3d = canonical_face_landmarks_3d(m, count=len(obs.landmarks_2d))
                        w_raw = obs_weights[f_idx]
                        w_sum = sum(w_raw) if w_raw else float(len(obs.landmarks_2d))
                        inv_w = 1.0 / max(w_sum, 1e-12)
                        for idx_l, ((lx, ly, lz), (tx, ty)) in enumerate(zip(lm3d, obs.landmarks_2d)):
                            z_safe = lz if abs(lz) > 1e-6 else (1e-6 if lz >= 0 else -1e-6)
                            px = focal_px * (lx / z_safe) + cx
                            py = focal_px * (ly / z_safe) + cy
                            w_i = math.sqrt(max(w_raw[idx_l] if idx_l < len(w_raw) else 1.0, 0.0) * inv_w)
                            res_vec.append((px - tx) * w_i)
                            res_vec.append((py - ty) * w_i)
                    # Light prior residuals keeping unobservable directions well-conditioned
                    for kind, f_idx, key, scale, _, _ in params:
                        if kind == "id_shared":
                            res_vec.append(math.sqrt(_REGION_PRIOR_WEIGHTS.get(IDENTITY_SLIDER_MAP[str(key)].group, 0.004)) * shared_id[str(key)])
                        elif kind == "id_frame":
                            res_vec.append(math.sqrt(_REGION_PRIOR_WEIGHTS.get(IDENTITY_SLIDER_MAP[str(key)].group, 0.004)) * frame_ids[f_idx][str(key)])
                        elif kind == "expr":
                            res_vec.append(math.sqrt(0.002) * frame_exprs[f_idx].get(str(key), 0.0))
                        elif kind == "pose":
                            res_vec.append(math.sqrt(0.001) * (frame_poses[f_idx][str(key)] / 45.0))
                    return res_vec

                u_cur = _get_vec()
                n_p = len(u_cur)
                cur_obj = _chunk_obj()
                best_u = list(u_cur)
                best_obj = cur_obj
                stagnant = 0
                fd_h = 1e-3
                lm_gamma = 1e-2

                for step in range(steps_budget):
                    steps_run += 1
                    total_steps += 1
                    lr_sched = warmup_cosine_lr(
                        step, steps_budget, peak_lr=stage.peak_lr, end_lr=stage.end_lr
                    )
                    last_lr = lr_sched

                    r0 = _chunk_residuals()
                    n_r = len(r0)
                    if n_r == 0:
                        break
                    # Build Jacobian J (n_r x n_p) via central finite differences
                    j_cols: list[list[float]] = []
                    for idx_p in range(n_p):
                        u_orig = u_cur[idx_p]
                        u_cur[idx_p] = u_orig + fd_h
                        _set_vec(u_cur)
                        r_plus = _chunk_residuals()
                        u_cur[idx_p] = u_orig - fd_h
                        _set_vec(u_cur)
                        r_minus = _chunk_residuals()
                        u_cur[idx_p] = u_orig
                        inv_2h = 1.0 / (2.0 * fd_h)
                        j_cols.append([(rp - rm) * inv_2h for rp, rm in zip(r_plus, r_minus)])
                    _set_vec(u_cur)

                    j_mat = [[j_cols[c][r] for c in range(n_p)] for r in range(n_r)]
                    neg_r0 = [-v for v in r0]
                    step_du = regularized_least_squares(j_mat, neg_r0, gamma=lm_gamma)

                    # Backtracking line search picking the best descent step
                    best_trial_obj = cur_obj
                    best_trial_u: list[float] | None = None
                    for alpha in (1.0, 0.5, 0.25, 0.1):
                        trial_u = [u_cur[i] + alpha * step_du[i] for i in range(n_p)]
                        _set_vec(trial_u)
                        trial_obj = _chunk_obj()
                        if trial_obj < best_trial_obj:
                            best_trial_obj = trial_obj
                            best_trial_u = _get_vec()
                    if best_trial_u is not None:
                        u_cur = best_trial_u
                        cur_obj = best_trial_obj
                        _set_vec(u_cur)
                        lm_gamma = max(1e-5, lm_gamma * 0.5)
                    else:
                        _set_vec(u_cur)
                        lm_gamma = min(10.0, lm_gamma * 5.0)

                    if cur_obj + stage.min_delta < best_obj:
                        best_obj = cur_obj
                        best_u = list(u_cur)
                        stagnant = 0
                    else:
                        stagnant += 1
                        if stage.early_stopping and stagnant >= stage.patience:
                            converged = True
                            break

                _set_vec(best_u)

            stage_final_loss, _ = _reproj_stats(all_indices)
            stage_final_loss += _prior_loss(all_indices) + _temporal_loss(all_indices, stage.disabled_terms)
            stage_results.append(
                PhotoFitStageResult(
                    stage_name=stage.name,
                    steps_executed=steps_run,
                    initial_loss=round(stage_init_loss, 6),
                    final_loss=round(stage_final_loss, 6),
                    converged=converged,
                    trainable_groups=list(stage.trainable_groups),
                    disabled_terms=list(stage.disabled_terms),
                    final_lr=round(last_lr, 6),
                )
            )

        final_reproj_loss, final_reproj_px = _reproj_stats(all_indices)
        final_temporal = _temporal_loss(all_indices, ()) if n_obs > 1 else 0.0
        final_morphs = [_build_morph(i) for i in range(n_obs)]
        lm_metrics: dict[str, Any] = {
            "initial_reprojection_px": round(init_reproj_px, 4),
            "final_reprojection_px": round(final_reproj_px, 4),
            "reprojection_loss_initial": round(init_reproj_loss, 6),
            "reprojection_loss_final": round(final_reproj_loss, 6),
            "temporal_loss": round(final_temporal, 6),
        }
        return final_morphs, stage_results, total_steps, lm_metrics

    def fit(self, request: PhotoFitRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        val_errors = request.validate()
        if val_errors:
            return {
                "tool": "rattle-head-morph",
                "verdict": "rejected",
                "scenario": request.scenario.value,
                "errors": val_errors,
                "attribution": UPSTREAM_ATTRIBUTION,
            }

        stages = request.stages or presets_for_scenario(request.scenario)
        image_paths = [Path(obs.image_path).resolve() for obs in request.observations]

        # Validate PNG readability up front (fail closed on corrupt images)
        obs_hashes: dict[str, str] = {}
        image_sizes: list[tuple[int, int]] = []
        for p in image_paths:
            raw = p.read_bytes()
            img_w, img_h, _ = decode_png_rgba(raw)
            image_sizes.append((img_w, img_h))
            obs_hashes[p.name] = sha256_bytes(raw)

        # Stage 1: coarse initialization via optional Tier-1 backend or Tier-0 reference inversion
        matched_dna, match_report = match_reference_images(
            image_paths,
            base_sentence=request.base_sentence,
            max_iters=max(4, min(request.max_iters, 12)),
            vision_backend=self.backend.name if self.backend is not None else "tier0-stdlib",
        )
        if request.initial_morph is not None:
            morph = HeadMorphSliders.from_dict(request.initial_morph.to_dict())
            dna = apply_head_morph_to_dna(matched_dna, morph)
        elif self.backend is not None:
            morph = self.backend.predict_initial_morph(request.observations[0])
            dna = apply_head_morph_to_dna(matched_dna, morph)
        else:
            dna = matched_dna
            morph = head_morph_from_dna(dna)

        ref_skin_hex = str(match_report.get("extracted_skin_hex", dna.skin_hex))
        base_iou = float(match_report.get("silhouette_iou", 0.0))
        base_de = float(match_report.get("palette_delta_e", 0.0))
        cur_iou = base_iou
        cur_de = base_de

        has_landmarks = any(bool(obs.landmarks_2d) for obs in request.observations)
        per_frame_morphs: list[HeadMorphSliders] | None = None
        lm_extra_metrics: dict[str, Any] = {}

        if has_landmarks:
            per_frame_morphs, stage_results, total_steps, lm_extra_metrics = self._fit_with_landmarks(
                observations=request.observations,
                image_sizes=image_sizes,
                initial_morph=morph,
                stages=stages,
                scenario=request.scenario,
                max_iters=request.max_iters,
            )
            morph = per_frame_morphs[0]
        else:
            # Tier-0 fallback: deterministic multi-stage loss refinement over identity/expression sliders
            # using skin Lab delta-E + silhouette IoU + prior regularization.
            def _objective(cand_morph: HeadMorphSliders, iou_val: float, de_val: float) -> float:
                reg = 0.002 * sum(v * v for v in cand_morph.identity.values())
                expr_reg = 0.001 * sum(v * v for v in cand_morph.expression.values())
                return (1.0 - iou_val) + 0.02 * de_val + reg + expr_reg

            cur_loss = _objective(morph, cur_iou, cur_de)
            stage_results = []
            total_steps = 0

            for stage in stages:
                stage_init_loss = cur_loss
                steps_run = 0
                stagnant = 0
                converged = False
                last_lr = stage.peak_lr
                probe_sliders: list[str] = []
                if "identity" in stage.trainable_groups:
                    probe_sliders.extend(["jaw_width", "cheekbone_width", "chin_length", "nose_width"])
                steps_budget = min(stage.num_steps, max(2, request.max_iters))
                for step in range(steps_budget):
                    steps_run += 1
                    total_steps += 1
                    last_lr = warmup_cosine_lr(step, steps_budget, peak_lr=stage.peak_lr, end_lr=stage.end_lr)
                    improved = False
                    if probe_sliders:
                        slider_name = probe_sliders[step % len(probe_sliders)]
                        step_sigma = min(0.35, max(0.05, last_lr * 4.0))
                        cur_v = morph.identity[slider_name]
                        if abs(cur_v) > 0.05:
                            trial_id = dict(morph.identity)
                            trial_id[slider_name] = cur_v - math.copysign(min(abs(cur_v), step_sigma), cur_v)
                            trial_m = HeadMorphSliders(
                                identity=trial_id,
                                expression=morph.expression,
                                pose=morph.pose,
                                translation=morph.translation,
                            )
                            trial_loss = _objective(trial_m, cur_iou, cur_de)
                            if trial_loss + stage.min_delta < cur_loss:
                                morph = trial_m
                                cur_loss = trial_loss
                                improved = True
                    if improved:
                        stagnant = 0
                    else:
                        stagnant += 1
                        if stage.early_stopping and stagnant >= stage.patience:
                            converged = True
                            break
                stage_results.append(
                    PhotoFitStageResult(
                        stage_name=stage.name,
                        steps_executed=steps_run,
                        initial_loss=round(stage_init_loss, 6),
                        final_loss=round(cur_loss, 6),
                        converged=converged,
                        trainable_groups=list(stage.trainable_groups),
                        disabled_terms=list(stage.disabled_terms),
                        final_lr=round(last_lr, 6),
                    )
                )

        fitted_dna = apply_head_morph_to_dna(dna, morph)
        openxr = morph.openxr_weights()
        sliders_ok = all(
            spec.min_value <= morph.identity[spec.name] <= spec.max_value
            for spec in IDENTITY_SLIDER_SPECS
        )

        # Sharing policy per scenario
        sharing = {
            "identity": (
                PhotoFitSharing.PER_PERSON_FRAME.value
                if request.scenario == PhotoFitScenario.INDEPENDENT_IMAGES
                else PhotoFitSharing.PER_PERSON.value
            ),
            "expression": PhotoFitSharing.PER_PERSON_FRAME.value,
            "pose": PhotoFitSharing.PER_PERSON_FRAME.value,
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        receipt_metrics: dict[str, Any] = {
            "palette_delta_e": round(cur_de, 4),
            "silhouette_iou": round(cur_iou, 4),
            "landmark_rmse_iod": match_report.get("landmark_rmse_iod"),
            "total_steps": total_steps,
            "stages_executed": len(stage_results),
            **lm_extra_metrics,
        }
        receipt = build_head_morph_receipt(
            {
                "mode": "photo_fit",
                "scenario": request.scenario.value,
                "backend": self.backend.name if self.backend is not None else "tier0-stdlib-fitter",
                "observation_hashes": obs_hashes,
                "morph_hash": morph.morph_hash,
                "character_id": fitted_dna.character_id,
                "sharing": sharing,
                "metrics": receipt_metrics,
            },
            signing_key=request.signing_key,
        )
        receipt_ok, receipt_errs = verify_head_morph_receipt(receipt, signing_key=request.signing_key)
        win = head_morph_fit_is_win(
            observations_valid=True,
            stages_executed=len(stage_results),
            palette_delta_e=cur_de,
            silhouette_iou=cur_iou,
            sliders_in_bounds=sliders_ok,
            receipt_verified=receipt_ok,
        )
        out: dict[str, Any] = {
            "tool": "rattle-head-morph",
            "mode": "photo_fit",
            "verdict": "win" if win else "rejected",
            "scenario": request.scenario.value,
            "sharing": sharing,
            "backend": self.backend.name if self.backend is not None else "tier0-stdlib-fitter",
            "fitted_morph": morph.to_dict(),
            "fitted_dna": fitted_dna.to_dict(),
            "openxr_weights": openxr,
            "stage_results": [sr.to_dict() for sr in stage_results],
            "metrics": {
                **receipt_metrics,
                "extracted_skin_hex": ref_skin_hex,
                "matched_skin_hex": fitted_dna.skin_hex,
                "elapsed_ms": elapsed_ms,
            },
            "attribution": UPSTREAM_ATTRIBUTION,
            "receipt_verified": receipt_ok,
            "receipt_errors": receipt_errs,
            "receipt": receipt,
        }
        if per_frame_morphs is not None and len(per_frame_morphs) > 1:
            out["per_frame_morphs"] = [m.to_dict() for m in per_frame_morphs]
        return out


# ---------------------------------------------------------------------------
# 4. Contracts, Rattle .rt Mirror & Demo
# ---------------------------------------------------------------------------


def rattle_head_morph_contract_text() -> str:
    """Canonical Rattle contract for Head Morph Sliders, Semantic Sampling & Photo-Fit."""
    return """# Contract: rattle-head-morph parametric head sliders, semantic sampling & photo-fit

## Attribution
- Clean-room Rattle Python 3.11+ stdlib implementation inspired by **GNM: Generative aNthropometric Model** (Google LLC, arXiv:2607.23687, Apache-2.0). Zero third-party dependencies; no upstream source code or weights copied.

## Requires
- effects: none
- Identity sliders remain bounded within `[-3.0, +3.0]` sigma across all 26 named craniofacial/eye/nose/mouth/ear parameters (`IDENTITY_SLIDER_SPECS`).
- Expression weights remain bounded in `[0.0, 1.0]` over the 52 FACS channels (`FACS_52_NAMES`) and map bijectively/consistently to the 68 OpenXR facial blendshape channels (`OPENXR_68_NAMES`).
- Semantic sampling accepts any of the 20 `RattleExpressionClass` labels, 3 `RattlePresentationClass` axes, and 6 `RattleAncestryPalette` priors with positive sample counts and non-negative finite blend weights with strictly positive sum.
- Photo-fit requests supply at least one readable PNG observation matching the requested `PhotoFitScenario` (`single_person_image` requires exactly 1 observation; unordered image scenarios disable temporal loss terms).

## Ensures
- Morph edits preserve mesh triangle topology and outward winding while mapping bidirectionally to `HumanDNA`.
- Mari/OpenUSD UDIM layout assigns disjoint head surface regions onto tiles `1001..1007` (`SKIN`, `LEFT_EYE_INTERIOR`, `LEFT_EYE_EXTERIOR`, `RIGHT_EYE_INTERIOR`, `RIGHT_EYE_EXTERIOR`, `TEETH_AND_GUMS`, `TONGUE`).
- Semantic samplers (`RattleExpressionSampler`, `RattleIdentitySampler`) are 100% deterministic for a given `seed` and validate custom JSON MLP decoders for shape, finiteness, and supported activations (`relu`, `linear`).
- `RattlePhotoFitter.fit` executes the multi-stage schedule with 5% warmup-cosine step decay, enforces scenario sharing rules (`PER_PERSON` identity across same-person multi-image / video runs), and emits a constant-time SHA-256 / HMAC-SHA256 Receipt v2.0.
- The total verdict predicate `head_morph_fit_is_win` is mirrored identically in `rattle-head-morph-lane/src/lib.rt`.

## Failure modes
- Out-of-range slider values or NaN/Inf inputs: clamped or rejected before mesh deformation.
- Empty/negative/zero-sum blend weights or unknown semantic class: raises `ValueError`.
- Corrupt/missing observation PNG or scenario cardinality mismatch: fails closed with `verdict="rejected"`.
- Tampered Receipt v2.0 digest or signature: `verify_head_morph_receipt` returns `(False, errors)`.

## Assumptions
- Tier-0 stdlib photo-fit uses deterministic silhouette + CIE2000 skin chromophore inversion; external Tier-1 dense landmark/mesh regressors can attach via the `PhotoFitBackend` protocol without introducing runtime dependencies.
"""


def rattle_head_morph_rt_text() -> str:
    """Pure-Rattle verdict predicate mirror for rattle-head-morph."""
    return """// Rattle Head Morph Verdict Core (clean-room mirror of head_morph_fit_is_win)
// Attribution: inspired by GNM (Google LLC, arXiv:2607.23687, Apache-2.0)

fn head_morph_fit_is_win(
    observations_valid: bool,
    stages_executed: i64,
    palette_delta_e_x100: i64,
    silhouette_iou_x1000: i64,
    sliders_in_bounds: bool,
    receipt_verified: bool
) -> bool {
    observations_valid
        && stages_executed >= 1
        && palette_delta_e_x100 <= 800
        && silhouette_iou_x1000 >= 450
        && sliders_in_bounds
        && receipt_verified
}
"""


def demo_head_morph(*, out_dir: Path | None = None, seed: int = 7) -> dict[str, Any]:
    """Run an end-to-end Tier-0 demo of head morph sliders, semantic sampling, and photo-fit."""
    t0 = time.perf_counter()
    expr_sampler = RattleExpressionSampler()
    id_sampler = RattleIdentitySampler()

    happy_vec = expr_sampler.sample_expression(RattleExpressionClass.HAPPY, num_samples=1, seed=seed)[0]
    blended_expr = expr_sampler.blend_expressions(
        {RattleExpressionClass.HAPPY: 0.7, RattleExpressionClass.SURPRISE: 0.3},
        seed=seed,
    )
    sampled_id = id_sampler.sample_identity(
        RattlePresentationClass.FEMININE,
        RattleAncestryPalette.ASIAN,
        num_samples=1,
        seed=seed,
    )[0]
    morph = HeadMorphSliders(
        identity=sampled_id["morph"].identity,
        expression=blended_expr,
        pose={"neck_yaw_deg": 8.0, "neck_pitch_deg": -3.0},
    )
    base_dna = compile_sentence_to_dna("30-year-old studio portrait, warm smile")
    for k, v in sampled_id["dna_patch"].items():
        if hasattr(base_dna, k):
            setattr(base_dna, k, v)
    dna = apply_head_morph_to_dna(base_dna, morph)

    # Render a fast 96x96 reference portrait and run RattlePhotoFitter on it
    cleanup_tmp = out_dir is None
    work_dir = Path(out_dir).resolve() if out_dir is not None else Path(tempfile.mkdtemp(prefix="rattle_head_morph_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_png = work_dir / "ref_portrait.png"

    build = build_human_model(dna, subdiv_level=0, bake_textures=False, xpbd_iterations=4)
    cam = make_portrait_camera(
        build.metadata["anchors"]["head_center"],
        float(build.metadata["anchors"]["head_radius"]),
        focal_mm=dna.camera_focal_mm,
        width=96,
        height=96,
    )
    render_parts_to_png(build.parts, build.materials, cam, ref_png, LightRig(preset=dna.lighting_preset), shadows=False)

    fitter = RattlePhotoFitter()
    fit_res = fitter.fit(
        PhotoFitRequest(
            observations=[PhotoFitObservation(image_path=ref_png)],
            scenario=PhotoFitScenario.SINGLE_PERSON_IMAGE,
            max_iters=6,
        )
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    result = {
        "tool": "rattle-head-morph",
        "mode": "demo",
        "verdict": fit_res["verdict"],
        "attribution": UPSTREAM_ATTRIBUTION,
        "sample_happy_channels": len(happy_vec),
        "blended_expression_channels": len(blended_expr),
        "openxr_channel_count": len(morph.openxr_weights()),
        "udim_tile_count": len(UdimTile),
        "identity_slider_count": len(IDENTITY_SLIDER_SPECS),
        "photo_fit": fit_res,
        "elapsed_ms": elapsed_ms,
    }
    if cleanup_tmp:
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)
    return result


# ---------------------------------------------------------------------------
# Fine features wave 2 (GNM G2/G5/G6/G7/G9/G11/G16/G28/G31/G32/G33/G35)
# Clean-room stdlib; Apache-2.0 attribution in module docstring preserved.
# ---------------------------------------------------------------------------

def joint_positions_bind_pose(template_joints, joint_identity_basis, identity):
    """G2: J = T_j + B_jid @ id. Basis is per-component per-joint Vec offsets."""
    joints=[tuple(float(c) for c in j) for j in template_joints]
    if any(len(j)!=3 or not all(math.isfinite(c) for c in j) for j in joints): raise ValueError("template_joints must be finite Vec3")
    if len(joint_identity_basis)!=len(identity): raise ValueError("basis/identity dim mismatch")
    out=[list(j) for j in joints]
    for coeff,comp in zip(identity,joint_identity_basis):
        if len(comp)!=len(joints): raise ValueError("joint basis component length mismatch")
        cf=float(coeff)
        for i,off in enumerate(comp):
            for a in range(3): out[i][a]+=cf*float(off[a])
    return [tuple(j) for j in out]

class JointRotationFrame(str,Enum):
    BONE="bone"; WORLD="world"

def _check_rot3(R,name="rotation"):
    if len(R)!=3 or any(len(r)!=3 for r in R): raise ValueError(f"{name} must be 3x3")
    m=tuple(tuple(float(v) for v in r) for r in R)
    if not all(math.isfinite(v) for r in m for v in r): raise ValueError(f"{name} non-finite")
    for i in range(3):
        for j in range(3):
            d=sum(m[k][i]*m[k][j] for k in range(3))
            if abs(d-(1.0 if i==j else 0.0))>1e-5: raise ValueError(f"{name} not orthonormal")
    det=(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    if abs(det-1.0)>1e-5: raise ValueError(f"{name} det != +1")
    return m

def convert_joint_rotation(rv,bone_frame,*,from_frame,to_frame):
    """G5: bone->world is B @ r_bone (axis-angle vectors); world->bone B^T @ r."""
    src=JointRotationFrame(from_frame); dst=JointRotationFrame(to_frame)
    if len(rv)!=3: raise ValueError("rv must be Vec3")
    v=tuple(float(x) for x in rv)
    if src is dst: return v
    B=_check_rot3(bone_frame,"bone_frame")
    M=B if src is JointRotationFrame.BONE else tuple(tuple(B[j][i] for j in range(3)) for i in range(3))
    return _mat3_vec(M,v)  # type: ignore[arg-type]

def pose_corrective_offsets(joint_rotations,corrective_basis):
    """G6: offsets[v] = basis[v] (3 x 9J) contracted with concat(flatten(Rj-I))."""
    feats=[]
    for R in joint_rotations:
        m=_check_rot3(R)
        feats.extend(m[i][j]-(1.0 if i==j else 0.0) for i in range(3) for j in range(3))
    out=[]
    for v,mat in enumerate(corrective_basis):
        if len(mat)!=3 or any(len(row)!=len(feats) for row in mat): raise ValueError(f"corrective_basis[{v}] must be 3x{len(feats)}")
        out.append(tuple(sum(float(mat[a][k])*feats[k] for k in range(len(feats))) for a in range(3)))
    return out

def apply_pose_correctives(vertices,joint_rotations,corrective_basis):
    offs=pose_corrective_offsets(joint_rotations,corrective_basis)
    if len(vertices)!=len(offs): raise ValueError("vertices/basis length mismatch")
    return [tuple(float(vertices[i][a])+offs[i][a] for a in range(3)) for i in range(len(vertices))]

def _rv_to_quat(rv):
    th=math.sqrt(sum(float(x)**2 for x in rv))
    if th<1e-12: return (1.0,rv[0]/2,rv[1]/2,rv[2]/2)
    s=math.sin(th/2)/th; return (math.cos(th/2),rv[0]*s,rv[1]*s,rv[2]*s)
def _quat_to_rv(q):
    n=math.sqrt(sum(x*x for x in q)); w,x,y,z=(v/n for v in q)
    if w<0: w,x,y,z=-w,-x,-y,-z
    d=math.sqrt(x*x+y*y+z*z)
    if d<1e-12: return (2*x,2*y,2*z)
    s=2*math.atan2(d,w)/d; return (x*s,y*s,z*s)
def _quat_mul(a,b):
    aw,ax,ay,az=a; bw,bx,by,bz=b
    return (aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw)

def swing_twist_decomposition(rv,twist_axis):
    """G7: split rotation into swing (perp. axis) * twist (about axis).

    Taylor guard: when the projected quaternion half-angle h satisfies
    h^2 <= 1e-5 use series for twist angle instead of atan2 division noise.
    Returns (swing_rv, twist_rv, twist_angle_rad); swing*twist recomposes rv.
    """
    if len(rv)!=3 or len(twist_axis)!=3: raise ValueError("rv/axis must be Vec3")
    an=math.sqrt(sum(float(x)**2 for x in twist_axis))
    if an<1e-12: raise ValueError("twist_axis zero")
    axis=tuple(float(x)/an for x in twist_axis)
    q=_rv_to_quat(tuple(float(x) for x in rv))
    proj=sum(q[1+i]*axis[i] for i in range(3)); w=q[0]
    h2=proj*proj  # sin^2(twist/2) along axis (approx. half-angle measure)
    if h2<=1e-5:
        # twist/2 = atan2(proj,w); series in proj/w avoids cancellation near 0
        ratio=proj/w if abs(w)>1e-12 else 0.0
        half=ratio-ratio**3/3.0+ratio**5/5.0
        twist_angle=2.0*half
    else:
        twist_angle=2.0*math.atan2(proj,w)
    twist_rv=tuple(axis[i]*twist_angle for i in range(3))
    tq=_rv_to_quat(twist_rv)
    swing_q=_quat_mul(q,(tq[0],-tq[1],-tq[2],-tq[3]))
    return _quat_to_rv(swing_q),twist_rv,twist_angle

def prune_vertices(vertices,triangles,keep,*,uvs=None,vertex_groups=None):
    """G9: in-place-style pruning with face/UV/group remapping.

    keep: bool mask or iterable of indices. Faces touching pruned verts drop.
    """
    n=len(vertices)
    if keep and isinstance(next(iter(keep)),bool):
        if len(keep)!=n: raise ValueError("keep mask length mismatch")
        kept=[i for i,k in enumerate(keep) if k]
    else:
        kept=sorted({int(i) for i in keep})
        if any(i<0 or i>=n for i in kept): raise ValueError("keep index out of range")
    remap={old:new for new,old in enumerate(kept)}
    tris=[]; dropped=0
    for tri in triangles:
        if len(tri)!=3: raise ValueError("triangle must have 3 indices")
        if all(int(i) in remap for i in tri): tris.append(tuple(remap[int(i)] for i in tri))
        else: dropped+=1
    result={"vertices":[vertices[i] for i in kept],"triangles":tris,"remap":remap,
            "kept_indices":kept,"dropped_faces":dropped}
    if uvs is not None:
        if len(uvs)!=n: raise ValueError("uvs length mismatch")
        result["uvs"]=[uvs[i] for i in kept]
    if vertex_groups is not None:
        result["vertex_groups"]={}
        for name,vals in vertex_groups.items():
            if len(vals)!=n: raise ValueError(f"group {name} length mismatch")
            result["vertex_groups"][name]=[vals[i] for i in kept]
    return result

MORPH_SCHEMA_VERSIONS: dict[str,dict[str,int]]={
    "gnm-2": {"identity_dim":64,"expression_dim":32,"joint_count":12},
    "gnm-3": {"identity_dim":128,"expression_dim":64,"joint_count":16},
}
def validate_morph_schema(payload,*,version=None):
    """G11: validate coefficient payload against a known schema version."""
    errors=[]
    if not isinstance(payload,Mapping): return False,["payload must be a mapping"]
    ver=str(version or payload.get("schema_version",""))
    spec=MORPH_SCHEMA_VERSIONS.get(ver)
    if spec is None: return False,[f"unknown schema_version {ver!r}"]
    for field_name,dim_key in (("identity","identity_dim"),("expression","expression_dim")):
        vals=payload.get(field_name)
        if not isinstance(vals,(list,tuple)): errors.append(f"{field_name} must be a list"); continue
        if len(vals)!=spec[dim_key]: errors.append(f"{field_name} dim {len(vals)} != {spec[dim_key]} for {ver}")
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(float(v)) for v in vals):
            errors.append(f"{field_name} contains non-finite/non-numeric values")
    joints=payload.get("joints")
    if joints is not None and (not isinstance(joints,(list,tuple)) or len(joints)!=spec["joint_count"]):
        errors.append(f"joints count != {spec['joint_count']} for {ver}")
    return not errors,errors

def convert_coefficients(coeffs,*,from_version,to_version,kind="identity",std_scale=1.0):
    """G11: cross-version conversion: zero-pad/truncate + optional std rescale."""
    if kind not in ("identity","expression"): raise ValueError("kind must be identity/expression")
    for v in (from_version,to_version):
        if v not in MORPH_SCHEMA_VERSIONS: raise ValueError(f"unknown schema_version {v!r}")
    src=MORPH_SCHEMA_VERSIONS[from_version][kind+"_dim"]; dst=MORPH_SCHEMA_VERSIONS[to_version][kind+"_dim"]
    if len(coeffs)!=src: raise ValueError(f"coeffs dim {len(coeffs)} != {src}")
    if not math.isfinite(std_scale) or std_scale<=0: raise ValueError("std_scale must be positive")
    vals=[float(c)*std_scale for c in coeffs[:dst]]
    return vals+[0.0]*(dst-len(vals))

REGION_VERTEX_COLORS: dict[str,tuple[int,int,int]]={
    "skin":(232,190,160),"sclera":(245,245,245),"iris":(90,60,35),"cornea":(200,220,235),
    "gums":(200,110,120),"teeth":(250,248,235),"tongue":(190,90,100),"lips":(180,100,105),
    "hair":(60,45,35),"brows":(70,55,40),
}
def region_vertex_color(region):
    key=str(region).strip().lower()
    for name,color in REGION_VERTEX_COLORS.items():
        if name in key: return color
    # fall back via UDIM tile of the part name
    tile=udim_tile_for_part(key)
    return {UdimTile.SKIN:REGION_VERTEX_COLORS["skin"],UdimTile.TEETH_AND_GUMS:REGION_VERTEX_COLORS["teeth"],
            UdimTile.TONGUE:REGION_VERTEX_COLORS["tongue"]}.get(tile,REGION_VERTEX_COLORS["sclera"])
def vertex_colors_for_regions(regions,*,normalize=False):
    cols=[region_vertex_color(r) for r in regions]
    return [tuple(c/255.0 for c in col) for col in cols] if normalize else cols

OPENCV_TO_OPENGL: tuple[tuple[float,float,float,float],...]=(
    (1.0,0.0,0.0,0.0),(0.0,-1.0,0.0,0.0),(0.0,0.0,-1.0,0.0),(0.0,0.0,0.0,1.0))
def _mat4_mul_local(a,b):
    return tuple(tuple(sum(a[r][k]*b[k][c] for k in range(4)) for c in range(4)) for r in range(4))
def opencv_extrinsics_to_opengl(world_to_camera):
    """G28: OpenCV (x right,y down,z fwd) -> OpenGL (x right,y up,z back)."""
    if len(world_to_camera)!=4 or any(len(r)!=4 for r in world_to_camera): raise ValueError("extrinsics must be 4x4")
    return _mat4_mul_local(OPENCV_TO_OPENGL,tuple(tuple(float(v) for v in r) for r in world_to_camera))
def opengl_extrinsics_to_opencv(world_to_camera):
    return opencv_extrinsics_to_opengl(world_to_camera)  # involution
def projection_matrix_from_intrinsics(fx,fy,cx,cy,width,height,near,far):
    """G28: OpenGL clip projection from OpenCV pinhole intrinsics."""
    if min(fx,fy,width,height,near)<=0 or far<=near: raise ValueError("invalid intrinsics/near/far")
    return ((2*fx/width,0.0,1-2*cx/width,0.0),(0.0,2*fy/height,2*cy/height-1,0.0),
            (0.0,0.0,-(far+near)/(far-near),-2*far*near/(far-near)),(0.0,0.0,-1.0,0.0))
def intrinsics_from_projection_matrix(P,width,height):
    if len(P)!=4 or width<=0 or height<=0: raise ValueError("invalid projection/size")
    return {"fx":P[0][0]*width/2,"fy":P[1][1]*height/2,
            "cx":(1-P[0][2])*width/2,"cy":(P[1][2]+1)*height/2,"width":width,"height":height}

@dataclass(frozen=True)
class Rectangle:
    """G31: axis-aligned 2D rectangle (x0,y0 top-left inclusive, x1,y1 exclusive-ish)."""
    x0: float; y0: float; x1: float; y1: float
    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.x0,self.y0,self.x1,self.y1)): raise ValueError("rectangle non-finite")
        if self.x1<=self.x0 or self.y1<=self.y0: raise ValueError("rectangle must have positive area")
    @property
    def width(self): return self.x1-self.x0
    @property
    def height(self): return self.y1-self.y0
    @property
    def area(self): return self.width*self.height
    @property
    def center(self): return ((self.x0+self.x1)/2,(self.y0+self.y1)/2)
    def expand(self,frac,*,image_size=None):
        dx,dy=self.width*frac,self.height*frac
        r=Rectangle(self.x0-dx,self.y0-dy,self.x1+dx,self.y1+dy)
        return r.clamp(image_size) if image_size else r
    def clamp(self,image_size):
        w,h=image_size
        return Rectangle(_clamp(self.x0,0,w-1),_clamp(self.y0,0,h-1),_clamp(self.x1,1,w),_clamp(self.y1,1,h))
    def intersection(self,other):
        x0,y0=max(self.x0,other.x0),max(self.y0,other.y0); x1,y1=min(self.x1,other.x1),min(self.y1,other.y1)
        return Rectangle(x0,y0,x1,y1) if x1>x0 and y1>y0 else None

def roi_from_points(points,*,margin_frac=0.0,image_size=None):
    pts=[(float(p[0]),float(p[1])) for p in points]
    if not pts: raise ValueError("points empty")
    r=Rectangle(min(p[0] for p in pts),min(p[1] for p in pts),max(p[0] for p in pts),max(p[1] for p in pts))
    # degenerate (single point / line): pad to 1px
    if r.width<1 or r.height<1: r=Rectangle(r.x0,r.y0,r.x0+max(r.width,1),r.y0+max(r.height,1))
    return r.expand(margin_frac,image_size=image_size) if margin_frac else (r.clamp(image_size) if image_size else r)

def source_to_roi_transform(roi,output_size):
    """2x3 affine mapping source pixels -> ROI output pixels."""
    ow,oh=output_size
    if ow<=0 or oh<=0: raise ValueError("output_size positive")
    sx,sy=ow/roi.width,oh/roi.height
    return ((sx,0.0,-roi.x0*sx),(0.0,sy,-roi.y0*sy))
def roi_to_source_transform(roi,output_size):
    ow,oh=output_size
    if ow<=0 or oh<=0: raise ValueError("output_size positive")
    sx,sy=roi.width/ow,roi.height/oh
    return ((sx,0.0,roi.x0),(0.0,sy,roi.y0))
def apply_affine_2x3(T,point):
    x,y=float(point[0]),float(point[1])
    return (T[0][0]*x+T[0][1]*y+T[0][2],T[1][0]*x+T[1][1]*y+T[1][2])

@dataclass(frozen=True)
class PinholeIntrinsics:
    """G32: pinhole intrinsics with ROI-crop / resize adjustment."""
    fx: float; fy: float; cx: float; cy: float; width: int; height: int
    def __post_init__(self):
        if min(self.fx,self.fy)<=0 or self.width<=0 or self.height<=0: raise ValueError("invalid intrinsics")
    @classmethod
    def from_focal_mm(cls,focal_mm,sensor_width_mm,width,height):
        if min(focal_mm,sensor_width_mm)<=0: raise ValueError("focal/sensor positive")
        fx=focal_mm/sensor_width_mm*width
        return cls(fx,fx,width/2,height/2,int(width),int(height))
    def to_K(self): return ((self.fx,0.0,self.cx),(0.0,self.fy,self.cy),(0.0,0.0,1.0))
    def crop(self,roi,output_size=None):
        ow,oh=output_size or (int(round(roi.width)),int(round(roi.height)))
        sx,sy=ow/roi.width,oh/roi.height
        return PinholeIntrinsics(self.fx*sx,self.fy*sy,(self.cx-roi.x0)*sx,(self.cy-roi.y0)*sy,int(ow),int(oh))
    def resize(self,width,height):
        sx,sy=width/self.width,height/self.height
        return PinholeIntrinsics(self.fx*sx,self.fy*sy,self.cx*sx,self.cy*sy,int(width),int(height))
    def project(self,point_cam):
        x,y,z=(float(v) for v in point_cam)
        if z<=1e-9: raise ValueError("point behind camera")
        return (self.fx*x/z+self.cx,self.fy*y/z+self.cy)
    def unproject(self,pixel,depth):
        if depth<=0: raise ValueError("depth positive")
        return ((pixel[0]-self.cx)*depth/self.fx,(pixel[1]-self.cy)*depth/self.fy,float(depth))

def box_iou(a,b):
    inter=a.intersection(b)
    if inter is None: return 0.0
    return inter.area/(a.area+b.area-inter.area)
def box_ios(a,b):
    """Intersection over smaller area (containment-sensitive)."""
    inter=a.intersection(b)
    return 0.0 if inter is None else inter.area/min(a.area,b.area)

def sliding_window_rois(image_size,window_size,*,stride=None,scales=(1.0,)):
    """G33: multi-scale sliding windows, clamped so last window hugs edge."""
    w,h=image_size; ww,wh=window_size
    if min(w,h,ww,wh)<=0: raise ValueError("sizes positive")
    out=[]
    for scale in scales:
        if scale<=0: raise ValueError("scale positive")
        win_w,win_h=min(w,ww*scale),min(h,wh*scale)
        stx,sty=stride or (max(1.0,win_w/2),max(1.0,win_h/2))
        xs=[]; x=0.0
        while x+win_w<w: xs.append(x); x+=stx
        xs.append(w-win_w)
        ys=[]; y=0.0
        while y+win_h<h: ys.append(y); y+=sty
        ys.append(h-win_h)
        for yy in sorted(set(ys)):
            for xx in sorted(set(xs)): out.append(Rectangle(xx,yy,xx+win_w,yy+win_h))
    return out

def non_max_suppression(boxes,scores,*,iou_threshold=0.5,metric="iou",max_keep=None):
    """G33: greedy NMS; returns kept indices in descending-score order."""
    if len(boxes)!=len(scores): raise ValueError("boxes/scores mismatch")
    if metric not in ("iou","ios"): raise ValueError("metric iou|ios")
    order=sorted(range(len(boxes)),key=lambda i:-float(scores[i]))
    kept=[]
    for i in order:
        if all((box_iou if metric=="iou" else box_ios)(boxes[i],boxes[k])<=iou_threshold for k in kept):
            kept.append(i)
            if max_keep and len(kept)>=max_keep: break
    return kept

class ConfidenceTracker:
    """G35: sigma-percentile spike filter over landmark uncertainty."""
    def __init__(self,*,window=30,percentile=90.0,spike_factor=2.0):
        if window<3 or not 0<percentile<=100 or spike_factor<=1: raise ValueError("bad tracker params")
        self.window,self.percentile,self.spike_factor=int(window),float(percentile),float(spike_factor)
        self._sigmas: collections.deque[float]=collections.deque(maxlen=self.window)
    def _pct(self):
        s=sorted(self._sigmas); idx=min(len(s)-1,max(0,math.ceil(self.percentile/100*len(s))-1)); return s[idx]
    def update(self,sigma):
        """Return (accepted, threshold). Spikes rejected and not admitted to history."""
        sig=float(sigma)
        if not math.isfinite(sig) or sig<0: return False,0.0
        if len(self._sigmas)<3:
            self._sigmas.append(sig); return True,float("inf")
        thr=self._pct()*self.spike_factor
        if sig>thr: return False,thr
        self._sigmas.append(sig); return True,thr

class TrackTube:
    """G35: tentative->confirmed->lost tube over ROI centres with EMA smoothing."""
    def __init__(self,*,confirm_hits=3,max_misses=5,ema=0.5,max_jump=0.35):
        if confirm_hits<1 or max_misses<0 or not 0<ema<=1: raise ValueError("bad tube params")
        self.confirm_hits,self.max_misses,self.ema,self.max_jump=confirm_hits,max_misses,float(ema),float(max_jump)
        self.state="tentative"; self.hits=0; self.misses=0; self.center=None; self.roi=None
    def update(self,roi):
        """roi=None means missed detection. Returns state string."""
        if self.state=="lost": return self.state
        if roi is None:
            self.misses+=1
            if self.misses>self.max_misses: self.state="lost"
            elif self.hits>=self.confirm_hits: self.state="coasting"
            return self.state
        c=roi.center
        if self.center is not None:
            jump=math.hypot(c[0]-self.center[0],c[1]-self.center[1])
            scale=max(self.roi.width,self.roi.height) if self.roi else 1.0
            if jump>self.max_jump*scale and self.hits>=self.confirm_hits:
                return self.update(None)  # outlier treated as miss
            c=(self.ema*c[0]+(1-self.ema)*self.center[0],self.ema*c[1]+(1-self.ema)*self.center[1])
        self.center=c; self.roi=roi; self.hits+=1; self.misses=0
        self.state="confirmed" if self.hits>=self.confirm_hits else "tentative"
        return self.state

class LandmarkTracker:
    """G35: ConfidenceTracker gate + TrackTube + landmark EMA smoothing."""
    def __init__(self,**kw):
        self.confidence=ConfidenceTracker(); self.tube=TrackTube(**kw); self._smooth=None
    def update(self,landmarks,sigma,*,image_size=None):
        accepted,thr=self.confidence.update(sigma)
        if not accepted or not landmarks:
            state=self.tube.update(None)
            return {"accepted":False,"state":state,"landmarks":self._smooth,"sigma_threshold":thr}
        roi=roi_from_points(landmarks,margin_frac=0.2,image_size=image_size)
        state=self.tube.update(roi)
        pts=[(float(p[0]),float(p[1])) for p in landmarks]
        if self._smooth is not None and len(self._smooth)==len(pts) and state!="lost":
            a=self.tube.ema
            pts=[(a*p[0]+(1-a)*s[0],a*p[1]+(1-a)*s[1]) for p,s in zip(pts,self._smooth)]
        self._smooth=pts
        return {"accepted":True,"state":state,"landmarks":pts,"roi":roi,"sigma_threshold":thr}
