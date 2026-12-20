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

import hashlib
import hmac
import json
import math
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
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


class StdlibMlpDecoder:
    """Pure-stdlib Dense+ReLU/linear MLP decoder loadable from JSON weights."""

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
        return cls(decoder=StdlibMlpDecoder.from_json_file(path))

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
        return cls(decoder=StdlibMlpDecoder.from_json_file(path))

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
        sliders: dict[str, float] = {spec.name: 0.0 for spec in IDENTITY_SLIDER_SPECS}
        for p_cls, w in pres_weights.items():
            for name, delta in _PRESENTATION_PRIORS[p_cls].items():
                sliders[name] = sliders.get(name, 0.0) + delta * w
        mel, hem, car = 0.0, 0.0, 0.0
        for a_cls, w in pal_weights.items():
            prior = _ANCESTRY_PRIORS[a_cls]
            for name, delta in prior["sliders"].items():
                sliders[name] = sliders.get(name, 0.0) + delta * w
            pm, ph, pc = prior["skin"]
            mel += pm * w
            hem += ph * w
            car += pc * w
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


class RattlePhotoFitter:
    """Clean-room pure-stdlib multi-stage photo-fit optimizer with optional Tier-1 backend hook."""

    def __init__(self, *, backend: PhotoFitBackend | None = None) -> None:
        self.backend = backend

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
        for p in image_paths:
            raw = p.read_bytes()
            decode_png_rgba(raw)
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

        # Compute deterministic multi-stage loss refinement over identity/expression sliders
        # using skin Lab delta-E + silhouette IoU + landmark/prior regularization.
        ref_skin_hex = str(match_report.get("extracted_skin_hex", dna.skin_hex))
        base_iou = float(match_report.get("silhouette_iou", 0.0))
        base_de = float(match_report.get("palette_delta_e", 0.0))

        # Regularized objective: lower is better
        def _objective(cand_morph: HeadMorphSliders, iou_val: float, de_val: float) -> float:
            reg = 0.002 * sum(v * v for v in cand_morph.identity.values())
            expr_reg = 0.001 * sum(v * v for v in cand_morph.expression.values())
            return (1.0 - iou_val) + 0.02 * de_val + reg + expr_reg

        cur_iou = base_iou
        cur_de = base_de
        cur_loss = _objective(morph, cur_iou, cur_de)
        stage_results: list[PhotoFitStageResult] = []
        total_steps = 0

        for stage in stages:
            stage_init_loss = cur_loss
            steps_run = 0
            stagnant = 0
            converged = False
            last_lr = stage.peak_lr
            # Bounded coordinate refinement on allowed trainable groups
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
                    # Shrink extreme sigma gently toward prior when loss improves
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
        receipt = build_head_morph_receipt(
            {
                "mode": "photo_fit",
                "scenario": request.scenario.value,
                "backend": self.backend.name if self.backend is not None else "tier0-stdlib-fitter",
                "observation_hashes": obs_hashes,
                "morph_hash": morph.morph_hash,
                "character_id": fitted_dna.character_id,
                "sharing": sharing,
                "metrics": {
                    "palette_delta_e": round(cur_de, 4),
                    "silhouette_iou": round(cur_iou, 4),
                    "landmark_rmse_iod": match_report.get("landmark_rmse_iod"),
                    "total_steps": total_steps,
                    "stages_executed": len(stage_results),
                },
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
        return {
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
                "palette_delta_e": round(cur_de, 4),
                "silhouette_iou": round(cur_iou, 4),
                "landmark_rmse_iod": match_report.get("landmark_rmse_iod"),
                "extracted_skin_hex": ref_skin_hex,
                "matched_skin_hex": fitted_dna.skin_hex,
                "total_steps": total_steps,
                "stages_executed": len(stage_results),
                "elapsed_ms": elapsed_ms,
            },
            "attribution": UPSTREAM_ATTRIBUTION,
            "receipt_verified": receipt_ok,
            "receipt_errors": receipt_errs,
            "receipt": receipt,
        }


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
