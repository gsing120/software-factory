"""HQI-100 human-quality scoring, anatomy knowledge base, and asset catalog.

This module implements the HQI-100 framework from
``skill-scan/human-quality-neon.md`` (section 2): ten weighted dimensions
D1-D10, each with a hard red-line floor, combined with an anti-compensation
rule so strength in one dimension can never mask a failure in another
(helmet hair, dead eyes, plastic skin).

It also provides, as plain build-once data (no I/O, no third-party deps):

* an anatomy knowledge base -- facial bones, FACS action units mapped to
  muscles and ARKit blendshape names, and typical adult joint ranges;
* a reusable asset library catalog (brow styles, hair styles, Fitzpatrick
  skin tones, outfits, expressions) whose ``dna_params`` dicts use only
  real :class:`software_factory.human.HumanDNA` field names, plus a
  deterministic small-delta variant generator;
* :func:`score_human_build`, an honest *proxy* scorer that grades an actual
  ``HumanBuild`` from its real parts (triangle counts, part completeness,
  morph targets, materials, texture resolution, watertightness).

Proxy limits (read before quoting a number)
-------------------------------------------
The proxy scorer inspects structure, not pixels.  It cannot see pore
detail, catchlights, hair silhouette complexity, cloth drape quality, or
whether a face actually looks like a person.  Every dimension is therefore
structurally capped well below its red-line floor unless the build carries
the kind of evidence the real dimension demands (strand/card hair at
groom scale, 4K-class skin maps, tongue/gums/caruncle parts, blind-test
or relighting measurements passed via ``render_stats``).  A 240-triangle
solid hair helmet scores D4 in the teens, not near the floor of 75, by
construction.  Treat proxy scores as a regression ratchet and a
bottleneck finder, never as a photorealism claim: only the canonical
render rig plus blind 2AFC judging (HumanBench) can award real HQI-100.
"""

from __future__ import annotations

import copy
import hashlib
import math
import struct
from typing import Any, Mapping

__all__ = [
    "DIMENSIONS",
    "WEIGHTS",
    "FLOORS",
    "hqi_score",
    "FACIAL_BONES",
    "FACS_ACTION_UNITS",
    "BODY_MOVEMENT_RANGES",
    "ASSET_CATALOG",
    "BROW_STYLES",
    "HAIR_STYLES",
    "SKIN_TONES",
    "OUTFITS",
    "EXPRESSIONS",
    "asset_library",
    "catalog_entry",
    "generate_variants",
    "generate_catalog_variants",
    "dna_params_for",
    "score_human_build",
]

# ---------------------------------------------------------------------------
# 1. HQI-100 composite formula (anti-compensation)
# ---------------------------------------------------------------------------

# (key, name, weight, red-line floor) -- weights sum to 1.0.
_DIMENSION_ROWS: tuple[tuple[str, str, float, float], ...] = (
    ("D1", "Macro & Anthropometric Geometry", 0.12, 75.0),
    ("D2", "Micro-Surface & Biophysical Skin", 0.14, 75.0),
    ("D3", "Ocular & Intraoral Realism", 0.13, 80.0),
    ("D4", "Hair, Groom & Micro-Groom", 0.13, 75.0),
    ("D5", "Garment Tailoring & Cloth Physics", 0.09, 70.0),
    ("D6", "Articulation, FACS & Temporal Motion", 0.10, 75.0),
    ("D7", "Relightability & Optical Physics", 0.10, 75.0),
    ("D8", "Identity Fidelity & Demographic Coverage", 0.08, 70.0),
    ("D9", "Perceptual Photorealism & Anti-Uncanny", 0.07, 75.0),
    ("D10", "Verifiability, Portability & Determinism", 0.04, 85.0),
)

DIMENSIONS: dict[str, dict[str, Any]] = {
    key: {"name": name, "weight": weight, "floor": floor}
    for key, name, weight, floor in _DIMENSION_ROWS
}
WEIGHTS: dict[str, float] = {row[0]: row[2] for row in _DIMENSION_ROWS}
FLOORS: dict[str, float] = {row[0]: row[3] for row in _DIMENSION_ROWS}


def hqi_score(dim_scores: Mapping[str, float]) -> dict[str, Any]:
    """Combine D1-D10 dimension scores (each 0-100) into HQI-100.

    Exactly the framework formula.  Let ``raw = sum(w_i * s_i)`` and
    ``m = min(s_i)``:

    * if any ``s_i`` is below its red-line floor:
      ``final = min(49.9, 0.6 * m + 0.4 * raw)``, verdict ``"REJECT"``;
    * otherwise ``final = raw - 0.15 * max(0, raw - m - 15)`` (a
      weakest-link dispersion penalty), verdict ``"PASS"``.

    ``"PASS"`` only means no red line was crossed; it is not a claim of
    beating any competitor.  Keys are case-insensitive (``"d1"`` works);
    all ten dimensions are required, unknown keys are rejected, and every
    score must be a finite real number in [0, 100] (bools rejected).
    """
    if not isinstance(dim_scores, Mapping):
        raise TypeError(
            f"dim_scores must be a mapping of D1..D10 to scores, "
            f"got {type(dim_scores).__name__}")
    scores: dict[str, float] = {}
    for raw_key, value in dim_scores.items():
        key = str(raw_key).strip().upper()
        if key not in DIMENSIONS:
            raise ValueError(f"unknown HQI dimension {raw_key!r}; "
                             f"expected one of {sorted(DIMENSIONS)}")
        if key in scores:
            raise ValueError(f"duplicate HQI dimension {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{key} score must be a real number, "
                            f"got {type(value).__name__}")
        score = float(value)
        if not math.isfinite(score):
            raise ValueError(f"{key} score must be finite, got {value!r}")
        if not 0.0 <= score <= 100.0:
            raise ValueError(f"{key} score {score} outside [0, 100]")
        scores[key] = score
    missing = [key for key in DIMENSIONS if key not in scores]
    if missing:
        raise ValueError(f"missing HQI dimension scores: {missing}")

    raw = sum(WEIGHTS[key] * scores[key] for key in DIMENSIONS)
    min_key = min(DIMENSIONS, key=lambda k: scores[k])
    minimum = scores[min_key]
    failed = [key for key in DIMENSIONS if scores[key] < FLOORS[key]]
    if failed:
        final = min(49.9, 0.6 * minimum + 0.4 * raw)
        penalty = raw - final
        verdict = "REJECT"
        cap_applied = (0.6 * minimum + 0.4 * raw) > 49.9
    else:
        penalty = 0.15 * max(0.0, raw - minimum - 15.0)
        final = raw - penalty
        verdict = "PASS"
        cap_applied = False
    return {
        "hqi": round(final, 4),
        "raw": round(raw, 4),
        "min_score": round(minimum, 4),
        "min_dimension": min_key,
        "verdict": verdict,
        "redline_passed": not failed,
        "failed_floors": failed,
        "cap_applied": cap_applied,
        "dispersion_penalty": round(penalty, 4),
        "dimension_scores": {key: round(scores[key], 4)
                             for key in DIMENSIONS},
    }


# ---------------------------------------------------------------------------
# 2. Anatomy knowledge base
# ---------------------------------------------------------------------------
# Reference data for builders/gates.  Bone "landmark_influence" names the
# surface landmarks the bone shapes; "dna_fields" names the HumanDNA
# parameters that move that region.  FACS->ARKit mappings are the closest
# ARKit blendshapes (ARKit has no 1:1 AU set; "arkit_exact" flags the few
# that are effectively direct).  Joint ranges are typical healthy-adult
# active range of motion in degrees, for pose sanity checks -- they are
# population-typical values, not clinical norms for any individual.

FACIAL_BONES: dict[str, dict[str, Any]] = {
    "frontal": {
        "count": 1, "region": "cranium", "articulation": "fixed",
        "role": "Forehead and brow ridge; roof of the orbits; sets brow "
                "projection and forehead slope/curvature.",
        "landmark_influence": ["glabella", "supraorbital_ridge",
                               "forehead_plane", "brow_peak"],
        "dna_fields": ["forehead_height", "forehead_slope", "brow_ridge"],
    },
    "zygomatic": {
        "count": 2, "region": "midface", "articulation": "fixed",
        "role": "Cheekbone prominence and lateral orbital wall; anchors "
                "zygomaticus major/minor (smile) and masseter origin.",
        "landmark_influence": ["zygomatic_arch", "cheekbone_peak",
                               "infraorbital_rim_lateral"],
        "dna_fields": ["cheekbone_width", "cheekbone_height",
                       "cheek_fullness"],
    },
    "maxilla": {
        "count": 2, "region": "midface", "articulation": "fixed",
        "role": "Upper jaw and dental arch, infraorbital rim, nasal floor; "
                "sets midface projection, philtrum base and upper-lip "
                "support.",
        "landmark_influence": ["infraorbital_rim", "anterior_nasal_spine",
                               "upper_dental_arch", "canine_fossa"],
        "dna_fields": ["mouth_width", "lip_fullness_upper", "nose_width"],
    },
    "mandible": {
        "count": 1, "region": "lower_face", "articulation": "movable (TMJ)",
        "role": "Lower jaw; the only movable facial bone. Sets jaw width/"
                "angle, chin projection and lower dental arch; drives "
                "jawOpen/jawForward/jawLeft/jawRight.",
        "landmark_influence": ["gonial_angle", "chin_pogonion",
                               "jawline", "lower_dental_arch"],
        "dna_fields": ["jaw_width", "jaw_angle", "chin_length",
                       "chin_protrusion"],
    },
    "nasal": {
        "count": 2, "region": "nose", "articulation": "fixed",
        "role": "Bony nasal bridge (upper third of nose); bridge height "
                "and width, nasion depth between the eyes.",
        "landmark_influence": ["nasion", "nasal_bridge", "rhinion"],
        "dna_fields": ["nose_bridge", "nose_length", "eye_spacing"],
    },
    "lacrimal": {
        "count": 2, "region": "orbit", "articulation": "fixed",
        "role": "Medial orbital wall and tear-duct fossa; inner canthus "
                "position and medial eye spacing.",
        "landmark_influence": ["inner_canthus", "lacrimal_fossa"],
        "dna_fields": ["eye_spacing", "eye_depth"],
    },
    "ethmoid": {
        "count": 1, "region": "orbit/nasal_cavity", "articulation": "fixed",
        "role": "Medial orbital walls, cribriform plate and upper nasal "
                "septum; inter-orbital distance and nasal cavity roof.",
        "landmark_influence": ["interorbital_distance", "nasal_septum_upper"],
        "dna_fields": ["eye_spacing", "nose_bridge"],
    },
    "sphenoid": {
        "count": 1, "region": "cranium/orbit", "articulation": "fixed",
        "role": "Keystone of the skull base; posterior orbit, temples and "
                "pterygoid plates anchoring jaw muscles.",
        "landmark_influence": ["temple", "lateral_orbit_posterior",
                               "skull_base"],
        "dna_fields": ["head_size", "jaw_angle"],
    },
    "temporal": {
        "count": 2, "region": "cranium", "articulation": "fixed",
        "role": "Side of skull, ear canal and mastoid, TMJ socket "
                "(mandibular fossa); ear position and jaw hinge axis.",
        "landmark_influence": ["external_acoustic_meatus", "mastoid",
                               "tmj_condyle_socket", "temple"],
        "dna_fields": ["ear_size", "ear_protrusion", "jaw_angle"],
    },
    "parietal": {
        "count": 2, "region": "cranium", "articulation": "fixed",
        "role": "Cranial vault sides/roof; head width and crown curvature "
                "under the hair volume.",
        "landmark_influence": ["crown", "parietal_eminence", "head_width"],
        "dna_fields": ["head_size"],
    },
    "occipital": {
        "count": 1, "region": "cranium", "articulation": "fixed",
        "role": "Back of skull and foramen magnum; occiput shape and "
                "head-neck junction.",
        "landmark_influence": ["occiput", "inion", "nuchal_line"],
        "dna_fields": ["head_size", "neck_length", "posture_arch"],
    },
    "palatine": {
        "count": 2, "region": "palate/orbit", "articulation": "fixed",
        "role": "Posterior hard palate and orbital floor; mouth roof "
                "depth behind the upper teeth.",
        "landmark_influence": ["hard_palate_posterior", "orbital_floor"],
        "dna_fields": ["mouth_width"],
    },
    "vomer": {
        "count": 1, "region": "nasal_cavity", "articulation": "fixed",
        "role": "Lower posterior nasal septum; midline nasal straightness.",
        "landmark_influence": ["nasal_septum_lower", "nose_midline"],
        "dna_fields": ["nose_width"],
    },
    "inferior_concha": {
        "count": 2, "region": "nasal_cavity", "articulation": "fixed",
        "role": "Inferior nasal turbinates; internal nasal airway volume, "
                "invisible on the surface except via nostril darkness.",
        "landmark_influence": ["nostril_interior", "nasal_airway"],
        "dna_fields": ["nose_width", "nose_tip_tilt"],
    },
}


def _au(name: str, muscles: list[str], region: str, arkit: list[str],
        *, exact: bool = False, laterality: str = "bilateral") -> dict[str, Any]:
    return {"name": name, "muscles": muscles, "region": region,
            "arkit_blendshapes": arkit, "arkit_exact": exact,
            "laterality": laterality}


FACS_ACTION_UNITS: dict[str, dict[str, Any]] = {
    "AU1": _au("Inner Brow Raiser", ["frontalis (medial)"], "brow",
               ["browInnerUp"]),
    "AU2": _au("Outer Brow Raiser", ["frontalis (lateral)"], "brow",
               ["browOuterUpLeft", "browOuterUpRight"]),
    "AU4": _au("Brow Lowerer",
               ["corrugator supercilii", "depressor supercilii",
                "procerus"], "brow",
               ["browDownLeft", "browDownRight"]),
    "AU5": _au("Upper Lid Raiser", ["levator palpebrae superioris"], "eye",
               ["eyeWideLeft", "eyeWideRight"]),
    "AU6": _au("Cheek Raiser", ["orbicularis oculi (orbital part)"], "eye",
               ["cheekSquintLeft", "cheekSquintRight",
                "eyeSquintLeft", "eyeSquintRight"]),
    "AU7": _au("Lid Tightener", ["orbicularis oculi (palpebral part)"],
               "eye", ["eyeSquintLeft", "eyeSquintRight"]),
    "AU9": _au("Nose Wrinkler", ["levator labii superioris alaeque nasi"],
               "nose", ["noseSneerLeft", "noseSneerRight"]),
    "AU10": _au("Upper Lip Raiser", ["levator labii superioris"], "mouth",
                ["mouthUpperUpLeft", "mouthUpperUpRight"]),
    "AU11": _au("Nasolabial Deepener", ["zygomaticus minor"], "mouth",
                ["mouthUpperUpLeft", "mouthUpperUpRight",
                 "noseSneerLeft", "noseSneerRight"]),
    "AU12": _au("Lip Corner Puller", ["zygomaticus major"], "mouth",
                ["mouthSmileLeft", "mouthSmileRight"]),
    "AU14": _au("Dimpler", ["buccinator"], "mouth",
                ["mouthDimpleLeft", "mouthDimpleRight"], exact=True),
    "AU15": _au("Lip Corner Depressor", ["depressor anguli oris"], "mouth",
                ["mouthFrownLeft", "mouthFrownRight"]),
    "AU16": _au("Lower Lip Depressor", ["depressor labii inferioris"],
                "mouth", ["mouthLowerDownLeft", "mouthLowerDownRight"]),
    "AU17": _au("Chin Raiser", ["mentalis"], "chin",
                ["mouthShrugLower", "mouthFrownLeft", "mouthFrownRight"]),
    "AU18": _au("Lip Pucker", ["incisivus labii superioris",
                              "incisivus labii inferioris"], "mouth",
                ["mouthPucker", "mouthFunnel"]),
    "AU20": _au("Lip Stretcher", ["risorius", "platysma"], "mouth",
                ["mouthStretchLeft", "mouthStretchRight"]),
    "AU22": _au("Lip Funneler", ["orbicularis oris"], "mouth",
                ["mouthFunnel"]),
    "AU23": _au("Lip Tightener", ["orbicularis oris"], "mouth",
                ["mouthPressLeft", "mouthPressRight", "mouthClose"]),
    "AU24": _au("Lip Pressor", ["orbicularis oris"], "mouth",
                ["mouthPressLeft", "mouthPressRight"]),
    "AU25": _au("Lips Part", ["depressor labii inferioris",
                              "relaxation of orbicularis oris"], "mouth",
                ["jawOpen", "mouthClose"], laterality="midline"),
    "AU26": _au("Jaw Drop", ["masseter (relaxation)",
                             "temporalis (relaxation)",
                             "lateral pterygoid"], "jaw",
                ["jawOpen"], laterality="midline"),
    "AU27": _au("Mouth Stretch", ["lateral pterygoid", "digastric",
                                  "mylohyoid"], "jaw",
                ["jawOpen", "mouthStretchLeft", "mouthStretchRight"],
                laterality="midline"),
    "AU43": _au("Eyes Closed", ["levator palpebrae superioris (relaxation)",
                                "orbicularis oculi (palpebral part)"],
                "eye", ["eyeBlinkLeft", "eyeBlinkRight"]),
    "AU45": _au("Blink", ["orbicularis oculi (palpebral part)",
                          "levator palpebrae superioris"], "eye",
                ["eyeBlinkLeft", "eyeBlinkRight"], exact=True),
}

# Typical healthy-adult active ROM, degrees, (min, max) from anatomical
# neutral; negative values are motion past neutral in the named direction.
BODY_MOVEMENT_RANGES: dict[str, dict[str, Any]] = {
    "neck": {
        "joint_type": "cervical spine (C1-C7 composite)",
        "movements_deg": {"flexion": (0, 45), "extension": (0, 45),
                          "lateral_flexion": (0, 45),
                          "rotation": (0, 80)},
        "notes": "Head turns past ~80 deg read as broken; couple slight "
                 "eye-lead and shoulder follow.",
    },
    "shoulder": {
        "joint_type": "glenohumeral ball-and-socket (+ scapular motion)",
        "movements_deg": {"flexion": (0, 180), "extension": (0, 60),
                          "abduction": (0, 180), "adduction": (0, 50),
                          "internal_rotation": (0, 70),
                          "external_rotation": (0, 90)},
        "notes": "Full overhead reach needs scapular upward rotation; "
                 "humerus-only poses candy-wrapper above ~120 deg.",
    },
    "elbow": {
        "joint_type": "hinge (humeroulnar) + forearm rotation",
        "movements_deg": {"flexion": (0, 150), "extension": (0, 0),
                          "pronation": (0, 80), "supination": (0, 80)},
        "notes": "Carrying angle ~5-15 deg valgus at rest; hyperextension "
                 "beyond ~10 deg is uncommon.",
    },
    "wrist": {
        "joint_type": "condyloid (radiocarpal + midcarpal)",
        "movements_deg": {"flexion": (0, 80), "extension": (0, 70),
                          "radial_deviation": (0, 20),
                          "ulnar_deviation": (0, 30)},
        "notes": "Grip strength peaks near 20-30 deg extension.",
    },
    "hip": {
        "joint_type": "ball-and-socket (femoroacetabular)",
        "movements_deg": {"flexion": (0, 120), "extension": (0, 30),
                          "abduction": (0, 45), "adduction": (0, 30),
                          "internal_rotation": (0, 45),
                          "external_rotation": (0, 45)},
        "notes": "Flexion to ~120 deg with knee bent, ~90 deg with knee "
                 "straight (hamstring limit).",
    },
    "knee": {
        "joint_type": "modified hinge (tibiofemoral)",
        "movements_deg": {"flexion": (0, 135), "extension": (0, 0),
                          "internal_rotation_flexed": (0, 30),
                          "external_rotation_flexed": (0, 40)},
        "notes": "Rotation only with knee flexed; locked straight knee "
                 "does not twist.",
    },
    "ankle": {
        "joint_type": "hinge (talocrural) + subtalar",
        "movements_deg": {"dorsiflexion": (0, 20), "plantarflexion": (0, 50),
                          "inversion": (0, 35), "eversion": (0, 15)},
        "notes": "Heel strike needs ~10 deg dorsiflexion; pointe work is "
                 "plantarflexion plus midfoot motion.",
    },
    "spine": {
        "joint_type": "thoracolumbar composite",
        "movements_deg": {"flexion": (0, 80), "extension": (0, 30),
                          "lateral_flexion": (0, 35),
                          "rotation": (0, 45)},
        "notes": "Lumbar contributes flexion/extension, thoracic most "
                 "rotation; distribute, never hinge at one vertebra.",
    },
    "jaw": {
        "joint_type": "temporomandibular (hinge + glide)",
        "movements_deg": {"opening_rotation": (0, 25),
                          "protrusion_mm": (0, 8),
                          "lateral_excursion_mm": (0, 10)},
        "notes": "Inter-incisal opening ~40-55 mm; condyle glides forward "
                 "past ~20 mm opening, so jawOpen is not a pure hinge.",
    },
}


# ---------------------------------------------------------------------------
# 3. Asset library catalog (build-once data)
# ---------------------------------------------------------------------------
# Every entry is a dict: id, label, description, dna_params (keys are real
# HumanDNA fields only -- verified by tests against the dataclass), and
# parameters (builder-facing extras that are not DNA fields, e.g. target
# strand counts or FACS weights).  The catalog is built once at import;
# asset_library()/catalog_entry() hand out deep copies so callers can
# mutate freely without poisoning the shared data.

def _entry(entry_id: str, label: str, description: str,
           dna_params: dict[str, Any],
           parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": entry_id, "label": label, "description": description,
            "dna_params": dict(dna_params),
            "parameters": dict(parameters or {})}


BROW_STYLES: list[dict[str, Any]] = [
    _entry("natural_arch", "Natural Arch",
           "Soft peak over the outer third, medium density.",
           {"brow_arch": 0.55, "brow_thickness": 1.0, "brow_ridge": 1.0},
           {"peak_position": 0.68, "taper": 0.45, "strand_direction_deg": 18}),
    _entry("straight", "Straight",
           "Low, near-horizontal brow; youthful, androgynous read.",
           {"brow_arch": 0.18, "brow_thickness": 0.95, "brow_ridge": 0.92},
           {"peak_position": 0.55, "taper": 0.35, "strand_direction_deg": 8}),
    _entry("soft_rounded", "Soft Rounded",
           "Gentle continuous curve, no sharp peak.",
           {"brow_arch": 0.42, "brow_thickness": 0.9, "brow_ridge": 0.95},
           {"peak_position": 0.62, "taper": 0.5, "strand_direction_deg": 14}),
    _entry("high_arch", "High Arch",
           "Pronounced peak and lifted tail; glam/editorial.",
           {"brow_arch": 0.85, "brow_thickness": 0.85, "brow_ridge": 1.05},
           {"peak_position": 0.72, "taper": 0.65, "strand_direction_deg": 26}),
    _entry("thick_straight", "Thick Straight",
           "Dense, low, masculine-leaning brow with strong ridge.",
           {"brow_arch": 0.25, "brow_thickness": 1.22, "brow_ridge": 1.15},
           {"peak_position": 0.58, "taper": 0.3, "strand_direction_deg": 10}),
    _entry("feathered", "Feathered",
           "Brushed-up front strokes, airy tail; needs directional cards.",
           {"brow_arch": 0.5, "brow_thickness": 0.8, "brow_ridge": 0.98},
           {"peak_position": 0.66, "taper": 0.55, "strand_direction_deg": 42,
            "front_stroke_lift": 0.7}),
    _entry("low_flat", "Low Flat",
           "Heavy, close to the eye; intense resting expression.",
           {"brow_arch": 0.12, "brow_thickness": 1.1, "brow_ridge": 1.18},
           {"peak_position": 0.5, "taper": 0.35, "strand_direction_deg": 6,
            "brow_eye_gap_scale": 0.82}),
    _entry("fine_pencil", "Fine Pencil",
           "Thin defined line; senior or styled looks.",
           {"brow_arch": 0.62, "brow_thickness": 0.72, "brow_ridge": 0.9},
           {"peak_position": 0.7, "taper": 0.7, "strand_direction_deg": 20}),
]

# hair_style values are exactly HumanDNA's accepted set.
HAIR_STYLES: list[dict[str, Any]] = [
    _entry("short_crop", "Short Crop", "Tight faded crop, low volume.",
           {"hair_style": "short_crop", "hair_length": 0.18,
            "hair_volume": 0.45, "curl_radius": 0.3,
            "clump_tightness": 0.6, "flyaway_ratio": 0.06,
            "parting": "none", "facial_hair": "none"},
           {"taxonomy": "1B-2A", "guide_curves": 60000,
            "fade": "mid", "card_layers": 3}),
    _entry("textured_bob", "Textured Bob", "Chin-length bob, broken ends.",
           {"hair_style": "textured_bob", "hair_length": 0.45,
            "hair_volume": 0.6, "curl_radius": 0.45,
            "clump_tightness": 0.5, "flyaway_ratio": 0.14,
            "parting": "center", "facial_hair": "none"},
           {"taxonomy": "2A-2B", "guide_curves": 80000, "card_layers": 4}),
    _entry("long_wavy", "Long Wavy", "Past-shoulder loose waves.",
           {"hair_style": "long_wavy", "hair_length": 0.85,
            "hair_volume": 0.7, "curl_radius": 0.55,
            "clump_tightness": 0.45, "flyaway_ratio": 0.16,
            "parting": "center", "facial_hair": "none"},
           {"taxonomy": "2B-2C", "guide_curves": 100000, "card_layers": 5}),
    _entry("tight_coils", "Tight Coils", "Dense 4B-4C coil volume.",
           {"hair_style": "tight_coils", "hair_length": 0.35,
            "hair_volume": 0.85, "curl_radius": 0.12,
            "clump_tightness": 0.8, "flyaway_ratio": 0.1,
            "parting": "none", "facial_hair": "short_beard"},
           {"taxonomy": "4B-4C", "guide_curves": 110000,
            "coil_diameter_mm": 4.0, "card_layers": 5}),
    _entry("slick_back", "Slick Back", "Combed-back, low flyaway, wet sheen.",
           {"hair_style": "slick_back", "hair_length": 0.4,
            "hair_volume": 0.4, "curl_radius": 0.35,
            "clump_tightness": 0.75, "flyaway_ratio": 0.03,
            "parting": "none", "facial_hair": "stubble"},
           {"taxonomy": "1A-2A", "guide_curves": 70000,
            "root_direction": "back", "card_layers": 3}),
    _entry("ponytail", "High Ponytail", "Pulled-back crown, hanging tail.",
           {"hair_style": "ponytail", "hair_length": 0.75,
            "hair_volume": 0.55, "curl_radius": 0.4,
            "clump_tightness": 0.65, "flyaway_ratio": 0.12,
            "parting": "none", "facial_hair": "none"},
           {"taxonomy": "1B-3A", "guide_curves": 90000,
            "tie_height_frac": 0.82, "card_layers": 4}),
    _entry("braids", "Braids", "Cornrow/box-braid scalp parting exposed.",
           {"hair_style": "braids", "hair_length": 0.7,
            "hair_volume": 0.5, "curl_radius": 0.2,
            "clump_tightness": 0.9, "flyaway_ratio": 0.05,
            "parting": "center", "facial_hair": "none"},
           {"taxonomy": "4A-4C", "guide_curves": 60000,
            "braid_count": 24, "scalp_parting": True, "card_layers": 3}),
    _entry("bald_stubble", "Bald / Scalp Stubble",
           "No hair volume; skull and ears fully exposed, follicle stubble.",
           {"hair_style": "bald_stubble", "hair_length": 0.02,
            "hair_volume": 0.08, "curl_radius": 0.3,
            "clump_tightness": 0.5, "flyaway_ratio": 0.0,
            "parting": "none", "facial_hair": "short_beard"},
           {"taxonomy": "n/a", "guide_curves": 0,
            "stubble_density": 0.6, "card_layers": 0}),
    _entry("silver_wavy_senior", "Silver Wavy (Senior)",
           "Thinning silver waves with high graying ratio.",
           {"hair_style": "long_wavy", "hair_hex": "#C9C9C4",
            "hair_length": 0.55, "hair_volume": 0.42,
            "curl_radius": 0.5, "clump_tightness": 0.4,
            "flyaway_ratio": 0.2, "graying_ratio": 0.9,
            "parting": "left", "facial_hair": "stubble"},
           {"taxonomy": "2B", "guide_curves": 55000,
            "scalp_show_through": 0.35, "card_layers": 4}),
    _entry("full_beard_crop", "Crop + Full Beard",
           "Short crop with dense full beard and mustache.",
           {"hair_style": "short_crop", "hair_length": 0.22,
            "hair_volume": 0.5, "curl_radius": 0.3,
            "clump_tightness": 0.6, "flyaway_ratio": 0.08,
            "parting": "none", "facial_hair": "full_beard"},
           {"taxonomy": "2A", "guide_curves": 65000,
            "beard_guide_curves": 30000, "card_layers": 3}),
]

# Fitzpatrick I-VI.  skin_hex is a neutral-lit albedo starting point, not
# a claim about any individual; melanin is HumanDNA's 0.02-0.95 parameter.
SKIN_TONES: list[dict[str, Any]] = [
    _entry("fitzpatrick_i", "Fitzpatrick I",
           "Very fair, always burns, freckles readily.",
           {"skin_hex": "#F6D8BE", "melanin": 0.06, "hemoglobin": 0.3,
            "carotenoid": 0.06, "freckle_density": 0.35,
            "blush_intensity": 0.35, "lip_tint": 0.42,
            "sclera_warmth": 0.18},
           {"fitzpatrick": "I", "uv_response": "always burns, never tans",
            "sss_strength": 0.75}),
    _entry("fitzpatrick_ii", "Fitzpatrick II",
           "Fair, burns easily, tans minimally.",
           {"skin_hex": "#EFC39E", "melanin": 0.14, "hemoglobin": 0.28,
            "carotenoid": 0.08, "freckle_density": 0.2,
            "blush_intensity": 0.3, "lip_tint": 0.4,
            "sclera_warmth": 0.2},
           {"fitzpatrick": "II", "uv_response": "burns easily, tans minimally",
            "sss_strength": 0.7}),
    _entry("fitzpatrick_iii", "Fitzpatrick III",
           "Medium, sometimes burns, tans gradually.",
           {"skin_hex": "#DDA57C", "melanin": 0.28, "hemoglobin": 0.25,
            "carotenoid": 0.12, "freckle_density": 0.1,
            "blush_intensity": 0.25, "lip_tint": 0.38,
            "sclera_warmth": 0.24},
           {"fitzpatrick": "III", "uv_response": "sometimes burns, tans gradually",
            "sss_strength": 0.62}),
    _entry("fitzpatrick_iv", "Fitzpatrick IV",
           "Olive/moderate brown, rarely burns, tans easily.",
           {"skin_hex": "#C07F52", "melanin": 0.45, "hemoglobin": 0.22,
            "carotenoid": 0.16, "freckle_density": 0.05,
            "blush_intensity": 0.2, "lip_tint": 0.36,
            "sclera_warmth": 0.28},
           {"fitzpatrick": "IV", "uv_response": "rarely burns, tans easily",
            "sss_strength": 0.52}),
    _entry("fitzpatrick_v", "Fitzpatrick V",
           "Brown, very rarely burns, tans deeply; specular must stay "
           "warm, never grey.",
           {"skin_hex": "#8D5524", "melanin": 0.65, "hemoglobin": 0.2,
            "carotenoid": 0.14, "freckle_density": 0.03,
            "blush_intensity": 0.16, "lip_tint": 0.34,
            "sclera_warmth": 0.32},
           {"fitzpatrick": "V", "uv_response": "very rarely burns, tans deeply",
            "sss_strength": 0.42}),
    _entry("fitzpatrick_vi", "Fitzpatrick VI",
           "Deep brown, never burns; melanin-rich, rich warm specular.",
           {"skin_hex": "#5C3836", "melanin": 0.85, "hemoglobin": 0.18,
            "carotenoid": 0.1, "freckle_density": 0.02,
            "blush_intensity": 0.12, "lip_tint": 0.32,
            "sclera_warmth": 0.36},
           {"fitzpatrick": "VI", "uv_response": "never burns",
            "sss_strength": 0.34}),
]

OUTFITS: list[dict[str, Any]] = [
    _entry("blazer_turtleneck", "Blazer + Turtleneck",
           "Charcoal wool blazer over rust knit turtleneck.",
           {"primary_outfit_style": "blazer_turtleneck",
            "primary_top_hex": "#383E46", "primary_bottom_hex": "#262B32",
            "primary_shoe_hex": "#1F1D1C", "primary_accent_hex": "#A84A2C",
            "primary_weave": "wool"},
           {"layers": 2, "collar": "turtleneck", "target_garment_tris": 30000}),
    _entry("casual_jacket", "Casual Indigo Jacket",
           "Denim jacket, twill trousers, leather shoes.",
           {"primary_outfit_style": "casual_jacket",
            "primary_top_hex": "#2E4B73", "primary_bottom_hex": "#2A3544",
            "primary_shoe_hex": "#3A2A20", "primary_accent_hex": "#D6C9B8",
            "primary_weave": "denim"},
           {"layers": 2, "collar": "shirt", "target_garment_tris": 26000}),
    _entry("field_parka", "Field Parka",
           "Oiled-canvas parka over flannel, heavy hem drop.",
           {"primary_outfit_style": "field_parka",
            "primary_top_hex": "#4C5B3E", "primary_bottom_hex": "#39352D",
            "primary_shoe_hex": "#33261C", "primary_accent_hex": "#C49A6C",
            "primary_weave": "cotton"},
           {"layers": 3, "collar": "hood", "target_garment_tris": 34000}),
    _entry("studio_knit", "Studio Knit",
           "Black ribbed knit, wool trousers; exposes neck/jaw planes.",
           {"primary_outfit_style": "studio_knit",
            "primary_top_hex": "#252830", "primary_bottom_hex": "#1D1F25",
            "primary_shoe_hex": "#18191D", "primary_accent_hex": "#5A6374",
            "primary_weave": "knit"},
           {"layers": 1, "collar": "crew", "target_garment_tris": 20000}),
    _entry("formal_coat", "Formal Coat",
           "Crimson wool formal coat, long hem.",
           {"primary_outfit_style": "formal_coat",
            "primary_top_hex": "#7A2430", "primary_bottom_hex": "#20222A",
            "primary_shoe_hex": "#1B191C", "primary_accent_hex": "#DFD4C2",
            "primary_weave": "wool"},
           {"layers": 2, "collar": "lapel", "target_garment_tris": 32000}),
    _entry("silk_blouse", "Silk Blouse + Trousers",
           "Ivory draped silk; grazing-angle sheen stress test.",
           {"primary_outfit_style": "studio_knit",
            "primary_top_hex": "#EDE4D3", "primary_bottom_hex": "#4A4038",
            "primary_shoe_hex": "#2A2018", "primary_accent_hex": "#B08D57",
            "primary_weave": "silk"},
           {"layers": 1, "collar": "drape", "target_garment_tris": 24000}),
    _entry("leather_biker", "Leather Biker + Tee",
           "Glossy leather jacket over heavy cotton tee.",
           {"primary_outfit_style": "casual_jacket",
            "primary_top_hex": "#1E1B1A", "primary_bottom_hex": "#23262B",
            "primary_shoe_hex": "#141210", "primary_accent_hex": "#8A8F96",
            "primary_weave": "leather"},
           {"layers": 2, "collar": "asymmetric_zip",
            "target_garment_tris": 28000}),
    _entry("cable_knit", "Cable-Knit Sweater",
           "Heavy cable knit; coarse displacement/weave stress test.",
           {"primary_outfit_style": "studio_knit",
            "primary_top_hex": "#C8BBA6", "primary_bottom_hex": "#5A4632",
            "primary_shoe_hex": "#3A2A1C", "primary_accent_hex": "#7A4A2C",
            "primary_weave": "knit"},
           {"layers": 1, "collar": "crew", "target_garment_tris": 22000}),
]

# expression values are exactly HumanDNA's accepted preset names; the
# FACS weights mirror rigging.EXPRESSION_PRESETS' intent at catalog level.
EXPRESSIONS: list[dict[str, Any]] = [
    _entry("neutral", "Neutral", "Relaxed baseline, zero active AUs.",
           {"expression": "neutral"},
           {"action_units": [], "facs_weights": {}}),
    _entry("warm_smile", "Warm Smile", "Duchenne smile: AU6+AU12.",
           {"expression": "warm_smile"},
           {"action_units": ["AU6", "AU12", "AU25"],
            "facs_weights": {"mouthSmileLeft": 0.65, "mouthSmileRight": 0.65,
                             "cheekSquintLeft": 0.35,
                             "cheekSquintRight": 0.35, "jawOpen": 0.05}}),
    _entry("laughing", "Laughing", "Open-mouth laugh, AU6+AU12+AU26/27.",
           {"expression": "laughing"},
           {"action_units": ["AU6", "AU12", "AU25", "AU26"],
            "facs_weights": {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9,
                             "jawOpen": 0.55, "cheekSquintLeft": 0.7,
                             "cheekSquintRight": 0.7}}),
    _entry("focused", "Focused", "AU4+AU7 concentration, pressed lips.",
           {"expression": "focused"},
           {"action_units": ["AU4", "AU7", "AU23"],
            "facs_weights": {"browDownLeft": 0.45, "browDownRight": 0.45,
                             "eyeSquintLeft": 0.35, "eyeSquintRight": 0.35,
                             "mouthPressLeft": 0.3, "mouthPressRight": 0.3}}),
    _entry("surprised", "Surprised", "AU1+AU2+AU5+AU26 brow/lid raise, jaw drop.",
           {"expression": "surprised"},
           {"action_units": ["AU1", "AU2", "AU5", "AU26"],
            "facs_weights": {"browInnerUp": 0.85, "browOuterUpLeft": 0.8,
                             "browOuterUpRight": 0.8, "eyeWideLeft": 0.85,
                             "eyeWideRight": 0.85, "jawOpen": 0.65}}),
    _entry("skeptical", "Skeptical", "Asymmetric AU2 one side, AU4 other.",
           {"expression": "skeptical"},
           {"action_units": ["AU2", "AU4", "AU14"],
            "facs_weights": {"browOuterUpLeft": 0.75, "browDownRight": 0.55,
                             "mouthSmileLeft": 0.2, "mouthLeft": 0.25}}),
    _entry("determined", "Determined", "AU4+AU23+AU17 set jaw.",
           {"expression": "determined"},
           {"action_units": ["AU4", "AU17", "AU23"],
            "facs_weights": {"browDownLeft": 0.55, "browDownRight": 0.55,
                             "mouthPressLeft": 0.45, "mouthPressRight": 0.45,
                             "jawForward": 0.2}}),
    _entry("sad", "Sad", "AU1+AU4+AU15 oblique brows, downturned mouth.",
           {"expression": "sad"},
           {"action_units": ["AU1", "AU4", "AU15", "AU17"],
            "facs_weights": {"browInnerUp": 0.75, "mouthFrownLeft": 0.65,
                             "mouthFrownRight": 0.65,
                             "eyeLookDownLeft": 0.25, "eyeLookDownRight": 0.25}}),
    _entry("angry", "Angry", "AU4+AU5+AU7+AU9+AU23 glare and sneer.",
           {"expression": "angry"},
           {"action_units": ["AU4", "AU5", "AU7", "AU9", "AU23"],
            "facs_weights": {"browDownLeft": 0.9, "browDownRight": 0.9,
                             "noseSneerLeft": 0.6, "noseSneerRight": 0.6,
                             "mouthFrownLeft": 0.5, "mouthFrownRight": 0.5}}),
    _entry("tired", "Tired", "Heavy lids (partial AU43), mouth droop.",
           {"expression": "tired"},
           {"action_units": ["AU43", "AU15"],
            "facs_weights": {"eyeBlinkLeft": 0.45, "eyeBlinkRight": 0.45,
                             "browInnerUp": 0.25, "jawOpen": 0.15}}),
]

ASSET_CATALOG: dict[str, list[dict[str, Any]]] = {
    "brow_styles": BROW_STYLES,
    "hair_styles": HAIR_STYLES,
    "skin_tones": SKIN_TONES,
    "outfits": OUTFITS,
    "expressions": EXPRESSIONS,
}


def asset_library() -> dict[str, list[dict[str, Any]]]:
    """Return a deep copy of the whole build-once asset catalog."""
    return copy.deepcopy(ASSET_CATALOG)


def catalog_entry(category: str, entry_id: str) -> dict[str, Any]:
    """Return a deep copy of one catalog entry; raise KeyError if absent."""
    if category not in ASSET_CATALOG:
        raise KeyError(f"unknown catalog category {category!r}; "
                       f"expected one of {sorted(ASSET_CATALOG)}")
    for entry in ASSET_CATALOG[category]:
        if entry["id"] == entry_id:
            return copy.deepcopy(entry)
    raise KeyError(f"no entry {entry_id!r} in category {category!r}")


def dna_params_for(**selections: str) -> dict[str, Any]:
    """Merge dna_params for ``category=entry_id`` selections into one dict.

    Example: ``dna_params_for(skin_tones="fitzpatrick_vi",
    hair_styles="tight_coils", expressions="warm_smile")`` returns a dict
    that can be splatted into ``HumanDNA(**params)``.  Later selections
    win on shared fields.
    """
    merged: dict[str, Any] = {}
    for category, entry_id in selections.items():
        merged.update(catalog_entry(category, entry_id)["dna_params"])
    return merged


def _det_unit(*parts: Any) -> float:
    """Deterministic value in [-1, 1] from a SHA-256 of the parts."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return (int.from_bytes(digest[:8], "big") / float(1 << 64)) * 2.0 - 1.0


_HEX_DIGITS = set("0123456789abcdefABCDEF")


def _shift_hex(color: str, delta: float) -> str:
    """Shift each RGB channel of a #RRGGBB color by delta*8, clamped."""
    body = color[1:]
    channels = []
    for i in (0, 2, 4):
        value = int(body[i:i + 2], 16) + round(delta * 8)
        channels.append(max(0, min(255, value)))
    return "#%02X%02X%02X" % tuple(channels)


def _is_hex_color(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 7
            and value[0] == "#" and all(c in _HEX_DIGITS for c in value[1:]))


def _variant_value(value: Any, unit: float) -> Any:
    """Apply one small deterministic delta to a catalog parameter value.

    Unit-interval floats move at most +/-0.03, scale-like floats near 1.0
    at most +/-0.02, larger numbers at most +/-3% relative, hex colors at
    most +/-8 per channel.  Strings/bools/lists/dicts pass through (deep
    copied) so categorical choices like hair_style never mutate.
    """
    if isinstance(value, bool) or value is None:
        return value
    if _is_hex_color(value):
        return _shift_hex(value, unit)
    if isinstance(value, int):
        return value + round(unit * max(1.0, abs(value) * 0.03))
    if isinstance(value, float):
        if 0.0 <= value <= 1.0:
            return round(max(0.0, min(1.0, value + unit * 0.03)), 5)
        if 0.5 <= value <= 1.5:
            return round(value + unit * 0.02, 5)
        return round(value * (1.0 + unit * 0.03), 5)
    return copy.deepcopy(value)


def generate_variants(entry: Mapping[str, Any], *, count: int = 4,
                      seed: int = 0) -> list[dict[str, Any]]:
    """Generate ``count`` deterministic small-delta variants of an entry.

    Same entry + seed + count always yields byte-identical variants (the
    deltas come from SHA-256, never from a global RNG), and different
    seeds yield different variants.  Each variant keeps the entry's
    categorical choices, nudges only numeric/hex parameters (see
    :func:`_variant_value` for bounds), and is tagged with
    ``variant_of``/``variant_index``/``variant_seed``.
    """
    if not isinstance(entry, Mapping) or "id" not in entry:
        raise ValueError("entry must be a catalog entry dict with an 'id'")
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if not 1 <= count <= 256:
        raise ValueError("count must be in [1, 256]")
    variants: list[dict[str, Any]] = []
    for index in range(count):
        variant = copy.deepcopy(dict(entry))
        for section in ("dna_params", "parameters"):
            params = variant.get(section)
            if isinstance(params, dict):
                for field_name in list(params):
                    unit = _det_unit(entry["id"], seed, index, section,
                                     field_name)
                    params[field_name] = _variant_value(params[field_name],
                                                        unit)
        variant["id"] = f"{entry['id']}__v{index}"
        variant["variant_of"] = entry["id"]
        variant["variant_index"] = index
        variant["variant_seed"] = seed
        variants.append(variant)
    return variants


def generate_catalog_variants(category: str, entry_id: str, *,
                              count: int = 4,
                              seed: int = 0) -> list[dict[str, Any]]:
    """Deterministic variants of a named catalog entry."""
    return generate_variants(catalog_entry(category, entry_id),
                             count=count, seed=seed)


# ---------------------------------------------------------------------------
# 4. Honest proxy scoring of an actual build
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _log_pts(value: float, lo: float, hi: float, points: float) -> float:
    """Log-scale points: 0 at/below ``lo``, ``points`` at/above ``hi``.

    Triangle counts and texture resolutions span orders of magnitude, so
    linear credit would let a 240-tri helmet look '1% of the way' in a
    flattering direction or, worse, let raw density buy a passing score.
    Log credit is deliberately stingy at the low end.
    """
    if value <= lo:
        return 0.0
    return points * _clamp01(math.log10(value / lo) / math.log10(hi / lo))


def _png_size(data: Any) -> tuple[int, int] | None:
    if isinstance(data, (bytes, bytearray)) and len(data) >= 24 \
            and bytes(data[:8]) == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", bytes(data[16:24]))
        return int(width), int(height)
    return None


def _part_triangles(part: Any) -> int:
    mesh = _get(part, "mesh")
    triangles = _get(mesh, "triangles", []) or []
    return len(triangles)


def _watertight_fraction(parts: list[Any], total_tris: int) -> float | None:
    """Fraction of parts whose every edge is shared by exactly 2 tris.

    Cheap edge counting; skipped (returns None) above 600k triangles so
    scoring a hero build stays fast -- the caller then awards only half
    the watertight component and says so in the evidence.
    """
    if not parts or total_tris > 600_000:
        return None
    closed = 0
    for part in parts:
        mesh = _get(part, "mesh")
        edges: dict[tuple[int, int], int] = {}
        for tri in _get(mesh, "triangles", []) or []:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            for edge in ((a, b), (b, c), (c, a)):
                key = edge if edge[0] < edge[1] else (edge[1], edge[0])
                edges[key] = edges.get(key, 0) + 1
        if edges and all(count == 2 for count in edges.values()):
            closed += 1
    return closed / len(parts)


def _outward_fraction(parts: list[Any], total_tris: int) -> float | None:
    """Fraction of parts with positive signed volume (outward winding)."""
    if not parts or total_tris > 600_000:
        return None
    outward = 0
    counted = 0
    for part in parts:
        mesh = _get(part, "mesh")
        verts = _get(mesh, "vertices", []) or []
        volume = 0.0
        for tri in _get(mesh, "triangles", []) or []:
            ax, ay, az = verts[int(tri[0])]
            bx, by, bz = verts[int(tri[1])]
            cx, cy, cz = verts[int(tri[2])]
            volume += (ax * (by * cz - bz * cy)
                       - ay * (bx * cz - bz * cx)
                       + az * (bx * cy - by * cx)) / 6.0
        counted += 1
        if volume > 0.0:
            outward += 1
    return outward / counted if counted else None


# Recognized render_stats keys and their valid ranges.  Unknown keys are
# ignored (never trusted), out-of-range values are clamped, and every key
# actually used is reported back in the result.
_RENDER_STAT_RANGES: dict[str, tuple[float, float]] = {
    "identity_cosine": (-1.0, 1.0),
    "blind_win_rate": (0.0, 1.0),
    "lpips": (0.0, 2.0),
    "relight_albedo_delta_e": (0.0, 100.0),
    "samples_per_pixel": (0.0, 100000.0),
    "render_width": (0.0, 65536.0),
    "groom_orientation_coherence": (0.0, 1.0),
    "scalp_coverage": (0.0, 1.0),
}


def _clean_render_stats(render_stats: Any) -> dict[str, float]:
    if render_stats is None:
        return {}
    if not isinstance(render_stats, Mapping):
        raise TypeError("render_stats must be a mapping or None")
    cleaned: dict[str, float] = {}
    for key, (lo, hi) in _RENDER_STAT_RANGES.items():
        if key not in render_stats:
            continue
        value = render_stats[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"render_stats[{key!r}] must be a real number")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"render_stats[{key!r}] must be finite")
        cleaned[key] = max(lo, min(hi, value))
    return cleaned


def score_human_build(build: Any,
                      render_stats: Mapping[str, float] | None = None
                      ) -> dict[str, Any]:
    """Proxy-score a ``HumanBuild`` on D1-D10 and combine via HQI-100.

    Scores are computed from the build's actual parts: per-category
    triangle counts, part completeness (tongue/gums/caruncle/strand hair
    either exist or they do not), morph-target and bone counts, material
    fields, PNG texture resolutions, skinning/UV/normal coverage, and
    watertight/outward-winding edge checks.  ``render_stats`` may supply
    measured evidence the structure cannot show -- ``identity_cosine``,
    ``blind_win_rate``, ``lpips``, ``relight_albedo_delta_e``,
    ``samples_per_pixel``, ``render_width`` -- and only those keys move
    D7/D8/D9, each clamped and reported in ``render_stats_used``.

    Limits: this is a structural proxy, not a render audit.  It cannot
    measure pore PSD, catchlights, drape quality, temporal flicker, or
    uncanniness, so dimensions are capped below their floors without the
    corresponding evidence (see module docstring).  In particular a
    ~240-triangle solid hair volume with 64-triangle brow/lash wedges
    scores D4 well under 40, and the current default build verdict is
    REJECT.  That is the point: the proxy must never award the hygiene
    pass the framework was written to abolish.
    """
    stats = _clean_render_stats(render_stats)
    parts = list(_get(build, "parts", []) or [])
    if not parts:
        raise ValueError("build has no parts to score")
    dna = _get(build, "dna")
    materials = dict(_get(build, "materials", {}) or {})
    textures = dict(_get(build, "textures", {}) or {})
    metadata = dict(_get(build, "metadata", {}) or {})
    clip = dict(_get(build, "cloth_clipping_report", {}) or {})
    skeleton = _get(build, "skeleton")
    bones = list(_get(skeleton, "bones", []) or [])
    bone_names = {str(_get(b, "name", "")).lower() for b in bones}

    names = [str(_get(p, "name", "")).lower() for p in parts]
    categories = [str(_get(p, "category", "")).lower() for p in parts]
    tris = [_part_triangles(p) for p in parts]
    total_tris = sum(tris)

    def tri_where(*needles: str) -> int:
        return sum(t for n, t in zip(names, tris)
                   if any(needle in n for needle in needles))

    def part_where(*needles: str) -> int:
        return sum(1 for n in names
                   if any(needle in n for needle in needles))

    def min_side_tri(needle: str) -> int:
        sides = [t for n, t in zip(names, tris) if needle in n]
        return min(sides) if sides else 0

    body_tris = max([t for n, c, t in zip(names, categories, tris)
                     if n == "body_skin" or c == "body"] or [0])
    hair_volume_tris = tri_where("hair_volume")
    brow_tris = tri_where("eyebrow") // 2  # tube + strand brows, per side
    lash_tris = tri_where("eyelash") // 2  # tube + strand lashes, per side
    eye_tris = tri_where("eye_sclera", "eye_iris", "eye_cornea")
    teeth_tris = tri_where("teeth")
    garment_parts = list(_get(build, "garment_parts", []) or [])
    if garment_parts:
        garment_tris = sum(_part_triangles(p) for p in garment_parts)
        garment_count = len(garment_parts)
    else:
        garment_tris = sum(t for n, c, t in zip(names, categories, tris)
                           if n.startswith("garment")
                           or c.startswith(("garment", "footwear",
                                            "accessory")))
        garment_count = sum(1 for n in names if n.startswith("garment"))

    morph_names: set[str] = set()
    for part in parts:
        morph_names.update((_get(part, "morph_targets", {}) or {}).keys())

    def coverage(attr: str) -> float:
        ok = 0
        for part in parts:
            verts = len(_get(_get(part, "mesh"), "vertices", []) or [])
            values = _get(part, attr, []) or []
            if verts and len(values) >= verts:
                ok += 1
        return ok / len(parts)

    uv_frac = coverage("uvs")
    normal_frac = coverage("normals")
    tangent_frac = coverage("tangents")
    skinned_frac = coverage("joints")
    watertight = _watertight_fraction(parts, total_tris)
    outward = _outward_fraction(parts, total_tris)

    texture_res: dict[str, int] = {}
    for tex_name, data in textures.items():
        size = _png_size(data)
        if size:
            texture_res[str(tex_name).lower()] = min(size)
    max_tex_res = max(texture_res.values(), default=0)
    skin_tex_res = texture_res.get("skin_albedo", 0)

    def mat_field(mat_name: str, field: str, default: Any = None) -> Any:
        return _get(materials.get(mat_name), field, default)

    dna_dict: dict[str, Any] = {}
    if dna is not None:
        to_dict = _get(dna, "to_dict")
        if callable(to_dict):
            dna_dict = dict(to_dict())
        elif isinstance(dna, Mapping):
            dna_dict = dict(dna)
        else:
            dna_dict = dict(vars(dna))

    components: dict[str, dict[str, float]] = {}
    caps: dict[str, float] = {}
    notes: dict[str, list[str]] = {key: [] for key in DIMENSIONS}

    # --- D1 macro geometry -------------------------------------------------
    detail_groups = ("finger", "nail", "tongue", "gum", "nostril")
    detail_present = sum(1 for g in detail_groups if part_where(g))
    head_ratio = metadata.get("head_to_body_ratio")
    symmetry_err = metadata.get("bilateral_symmetry_error_m")
    proportions = 0.0
    if isinstance(head_ratio, (int, float)) and 6.5 <= head_ratio <= 8.5:
        proportions += 2.0
    if isinstance(symmetry_err, (int, float)) and symmetry_err <= 0.002:
        proportions += 2.0
    groups_present = sum([
        body_tris > 0, eye_tris > 0, teeth_tris > 0,
        hair_volume_tris > 0 or part_where("hair") > 0,
        garment_count > 0, part_where("shoe") > 0,
    ])
    components["D1"] = {
        "body_density": _log_pts(body_tris, 500, 80000, 35),
        "part_completeness": groups_present / 6 * 7,
        "watertight": 6 * watertight if watertight is not None else 3.0,
        "proportions": proportions,
        "surface_data": (uv_frac + normal_frac + tangent_frac) / 3 * 3,
        "anatomical_detail_parts": detail_present / len(detail_groups) * 20,
    }
    caps["D1"] = 100.0
    if detail_present == 0:
        notes["D1"].append("no finger/nail/tongue/gum/nostril parts; "
                           "density alone cannot reach the D1 floor")

    # --- D2 skin ------------------------------------------------------------
    skin_maps = sum(1 for m in ("skin_albedo", "skin_normal", "skin_orm",
                                "skin_sss") if m in texture_res)
    wrinkle_maps = sum(1 for n in texture_res
                       if "wrinkle" in n or "bloodflow" in n)
    skin_sss = float(mat_field("skin", "subsurface_weight", 0.0) or 0.0)
    skin_rough = mat_field("skin", "roughness")
    chromo_fields = ("melanin", "hemoglobin", "carotenoid",
                     "freckle_density", "pore_scale", "t_zone_oiliness")
    components["D2"] = {
        "skin_texture_resolution": _log_pts(skin_tex_res, 32, 4096, 30),
        "skin_map_set": skin_maps * 2.0,
        "sss_material": _clamp01(skin_sss) * 6
                        + (2.0 if isinstance(skin_rough, (int, float))
                           and 0.3 <= skin_rough <= 0.6 else 0.0),
        "chromophore_parameters": sum(1 for f in chromo_fields
                                      if f in dna_dict)
                                  / len(chromo_fields) * 4,
        "dynamic_wrinkle_maps": min(wrinkle_maps, 3) * 4.0,
    }
    caps["D2"] = 62.0
    notes["D2"].append("proxy cannot measure pore PSD or skin DeltaE; "
                       "capped at 62 without render evidence")

    # --- D3 ocular / intraoral ---------------------------------------------
    eye_structure = 0.0
    for side in ("_l", "_r"):
        for layer in ("eye_sclera", "eye_iris", "eye_cornea"):
            if f"{layer}{side}" in names:
                eye_structure += 2.0
    eye_tex_pts = (1.5 * sum(1 for m in ("eye_iris", "eye_sclera")
                             if m in texture_res)
                   + _log_pts(max(texture_res.get("eye_iris", 0),
                                  texture_res.get("eye_sclera", 0)),
                              32, 2048, 3))
    intraoral = (8.0 * bool(part_where("tongue"))
                 + 8.0 * bool(part_where("gum"))
                 + 6.0 * bool(part_where("caruncle"))
                 + 6.0 * bool(part_where("tear", "meniscus")))
    components["D3"] = {
        "eye_layer_structure": eye_structure,
        "eye_density": _log_pts(eye_tris / 2, 200, 8000, 10),
        "eye_textures": eye_tex_pts,
        "teeth": (3.0 if part_where("teeth_upper") and part_where("teeth_lower")
                  else 0.0) + _log_pts(teeth_tris, 100, 6000, 7),
        "lash_density": _log_pts(lash_tris, 32, 4000, 6),
        "intraoral_detail": intraoral,
    }
    caps["D3"] = 72.0
    if intraoral == 0:
        notes["D3"].append("no tongue/gums/caruncle/tear-meniscus parts; "
                           "teeth blocks alone cannot approach floor 80")

    # --- D4 hair / groom -----------------------------------------------------
    hair_maps = sum(1 for m in ("hair_albedo", "hair_alpha", "hair_tangent")
                    if m in texture_res)
    hair_alpha_mode = str(mat_field("hair", "alpha_mode", "OPAQUE")).upper()
    hair_map_pts = hair_maps * 2.0
    if hair_alpha_mode == "OPAQUE":
        hair_map_pts *= 0.5
        notes["D4"].append("hair alpha/tangent maps exist but material is "
                           "OPAQUE, so they cannot cut strand silhouette; "
                           "map credit halved")
    strand_parts = part_where("strand", "card", "curve", "clump", "groom")
    bald = dna_dict.get("hair_style") == "bald_stubble"
    if bald and hair_volume_tris == 0:
        hair_density = 12.0
        notes["D4"].append("bald style: scalp-stubble proxy credit instead "
                           "of hair-volume density")
    else:
        hair_density = _log_pts(hair_volume_tris, 100, 25000, 30)
    hair_aniso = float(mat_field("hair", "anisotropy", 0.0) or 0.0)
    hair_sheen = mat_field("hair", "sheen_color", (0.0, 0.0, 0.0)) or (0, 0, 0)
    components["D4"] = {
        "hair_density": hair_density,
        "brow_density": _log_pts(brow_tris, 32, 3000, 10),
        "lash_density": _log_pts(lash_tris, 32, 3000, 10),
        "hair_maps": hair_map_pts,
        "hair_material": _clamp01(hair_aniso) * 4
                         + (2.0 if any(hair_sheen) else 0.0),
        "strand_or_card_parts": _log_pts(strand_parts, 1, 200, 25)
                                if strand_parts else 0.0,
        "facial_hair_part": 4.0 if part_where("facial_hair") else 0.0,
    }
    # Anti-gaming recalibration (Helium/Neon High, Carbon Medium):
    # strand count alone rewarded a porcupine helmet with D4=62.
    # Without measured groom evidence D4 caps at 45; coherence at or
    # above the 0.78 gate restores the 62 cap.
    _coh = stats.get("groom_orientation_coherence")
    if not strand_parts:
        caps["D4"] = 58.0
    elif _coh is not None and _coh >= 0.78:
        caps["D4"] = 62.0
    else:
        caps["D4"] = 45.0
        notes["D4"].append(
            "strand count without measured orientation coherence; "
            "D4 capped at 45 (anti-gaming recalibration)")
    if not strand_parts:
        notes["D4"].append("no strand/card/curve groom parts; a solid hair "
                           "volume is capped at 58 and a ~240-tri helmet "
                           "scores in the teens")

    # --- D5 garment ----------------------------------------------------------
    fabric_maps = sum(1 for m in ("fabric_albedo", "fabric_normal",
                                  "fabric_orm") if m in texture_res)
    protruding = clip.get("protruding_pct")
    clip_pts = (5.0 * (1.0 - _clamp01(float(protruding) / 1.0))
                if isinstance(protruding, (int, float)) else 0.0)
    garment_sheen = any(any(_get(m, "sheen_color", (0, 0, 0)) or (0, 0, 0))
                        for name, m in materials.items()
                        if name.startswith("garment"))
    seam_detail = sum(1 for g in ("collar", "cuff", "lapel", "hem", "seam")
                      if part_where(g))
    components["D5"] = {
        "garment_density": _log_pts(garment_tris, 500, 30000, 20),
        "garment_part_count": min(garment_count, 10) / 10 * 7,
        "poke_through_report": clip_pts,
        "fabric_maps": fabric_maps * 1.0,
        "sheen_and_weave": (2.0 if garment_sheen else 0.0)
                           + (1.0 if dna_dict.get("primary_weave") else 0.0),
        "seam_collar_detail": min(seam_detail, 3) * 1.5,
    }
    caps["D5"] = 65.0
    notes["D5"].append("proxy sees shells and poke-through counts, not "
                       "drape/fold quality; capped at 65")

    # --- D6 articulation / FACS ---------------------------------------------
    coupling = sum(1 for b in ("jaw", "eye_l", "eye_r", "head", "neck_1")
                   if b in bone_names)
    corrective = sum(1 for m in morph_names
                     if "corrective" in m.lower() or "rbf" in m.lower()
                     or "wrinkle" in m.lower())
    components["D6"] = {
        "skeleton": min(len(bones), 65) / 65 * 14,
        "facs_morph_targets": min(len(morph_names), 52) / 52 * 18,
        "skinning_coverage": skinned_frac * 6,
        "jaw_eye_neck_coupling_bones": coupling / 5 * 3,
        "pose_correctives": min(corrective, 20) / 20 * 20,
    }
    caps["D6"] = 55.0 if not corrective else 90.0
    notes["D6"].append("morph/bone counts prove coverage, not deformation "
                       "quality or temporal stability")

    # --- D7 relightability ----------------------------------------------------
    map_types = sum(1 for t in ("albedo", "normal", "orm", "sss", "alpha",
                                "tangent")
                    if any(t in n for n in texture_res))
    roughness_values = {_get(m, "roughness") for m in materials.values()}
    cornea_pts = 3.0 if str(mat_field("eye_cornea", "alpha_mode",
                                      "")).upper() in ("BLEND", "MASK") else 0.0
    components["D7"] = {
        "material_coverage": min(len(materials), 12) / 12 * 10,
        "intrinsic_map_separation": map_types / 6 * 8,
        "optical_materials": (4.0 if skin_sss > 0 else 0.0) + cornea_pts
                             + (3.0 if hair_aniso > 0 else 0.0),
        "roughness_variety": min(len(roughness_values), 6) / 6 * 5,
        "texture_resolution": _log_pts(max_tex_res, 32, 4096, 12),
        "render_evidence": 0.0,
    }
    caps["D7"] = 55.0
    if "relight_albedo_delta_e" in stats:
        delta_e = stats["relight_albedo_delta_e"]
        components["D7"]["render_evidence"] = max(
            0.0, min(35.0, 35.0 - delta_e * 3.0))
        caps["D7"] = 95.0
    if "samples_per_pixel" in stats:
        components["D7"]["render_evidence"] += _log_pts(
            stats["samples_per_pixel"], 1, 1024, 5)
    notes["D7"].append("no relighting measurement supplied; intrinsic-map "
                       "structure alone is capped at 55"
                       if "relight_albedo_delta_e" not in stats else
                       "relight DeltaE supplied and credited")

    # --- D8 identity -----------------------------------------------------------
    body_hash = str(_get(build, "body_geometry_sha256", "") or "")
    components["D8"] = {
        "dna_richness": min(len(dna_dict), 84) / 84 * 10,
        "cross_outfit_body_lock": 6.0 if len(body_hash) >= 16 else 0.0,
        "proportions": proportions,
        "demographic_parameters": sum(
            1 for f in ("skin_hex", "melanin", "hair_style", "age")
            if f in dna_dict) / 4 * 5,
        "identity_evidence": 0.0,
    }
    caps["D8"] = 38.0
    if "identity_cosine" in stats:
        cosine = stats["identity_cosine"]
        components["D8"]["identity_evidence"] = max(
            0.0, min(60.0, (cosine - 0.3) / 0.7 * 60.0))
        caps["D8"] = 95.0
    else:
        notes["D8"].append("no reference identity comparison supplied; "
                           "parameter richness alone is capped at 38")

    scores: dict[str, float] = {}
    for key in ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"):
        scores[key] = round(min(sum(components[key].values()), caps[key]), 4)

    # --- D9 perceptual (derived, weakest-link dominated) ----------------------
    core = [scores[key] for key in ("D1", "D2", "D3", "D4", "D5", "D6",
                                    "D7", "D8")]
    d9 = 0.8 * min(core) + 0.2 * (sum(core) / len(core))
    if min(core) < 30.0:
        d9 *= 0.8
    components["D9"] = {"weakest_link_derivation": d9}
    caps["D9"] = 40.0
    if "blind_win_rate" in stats:
        win = stats["blind_win_rate"]
        d9 = max(d9, max(0.0, min(95.0, 70.0 + (win - 0.5) * 160.0)))
        caps["D9"] = 95.0
        components["D9"]["blind_win_rate"] = d9 - components["D9"][
            "weakest_link_derivation"]
    if "lpips" in stats:
        lpips_score = max(0.0, min(95.0, 95.0 - stats["lpips"] * 300.0))
        if lpips_score > d9:
            components["D9"]["lpips"] = lpips_score - d9
            d9 = lpips_score
        caps["D9"] = max(caps["D9"], 80.0)
    if caps["D9"] == 40.0:
        notes["D9"].append("no blind-test or LPIPS evidence; derived from "
                           "the weakest core dimension and capped at 40")
    scores["D9"] = round(min(d9, caps["D9"]), 4)

    # --- D10 verifiability ------------------------------------------------------
    components["D10"] = {
        "watertight_parts": 18 * watertight if watertight is not None else 9.0,
        "outward_winding": 7 * outward if outward is not None else 3.5,
        "uv_coverage": uv_frac * 12,
        "normal_coverage": normal_frac * 9,
        "tangent_coverage": tangent_frac * 8,
        "skinning_coverage": skinned_frac * 9,
        "rig_and_morphs": (min(len(bones), 65) / 65
                           + min(len(morph_names), 52) / 52) / 2 * 9,
        "deterministic_identity": (8.0 if len(body_hash) >= 16 else 0.0)
                                  + (4.0 if _get(build, "character_id")
                                     else 0.0),
        "material_texture_completeness": (
            (4.0 if len(materials) >= 8 else len(materials) / 2)
            + (4.0 if len(textures) >= 8 else len(textures) / 2)),
    }
    caps["D10"] = 95.0
    notes["D10"].append("export round-trip (glTF/USD/Alembic) not verified "
                        "by this proxy; capped at 95")
    if watertight is None:
        notes["D10"].append("watertight check skipped above 600k tris; "
                            "half credit awarded")
    scores["D10"] = round(min(sum(components["D10"].values()), caps["D10"]), 4)

    ordered_scores = {key: scores[key] for key in DIMENSIONS}
    result = hqi_score(ordered_scores)
    result["proxy"] = True
    result["dimensions"] = {
        key: {
            "name": DIMENSIONS[key]["name"],
            "score": ordered_scores[key],
            "weight": WEIGHTS[key],
            "floor": FLOORS[key],
            "passed_floor": ordered_scores[key] >= FLOORS[key],
            "cap": caps[key],
            "components": {name: round(value, 4)
                           for name, value in components[key].items()},
            "notes": notes[key],
        }
        for key in DIMENSIONS
    }
    result["evidence"] = {
        "part_count": len(parts),
        "total_triangles": total_tris,
        "body_triangles": body_tris,
        "hair_volume_triangles": hair_volume_tris,
        "brow_triangles_per_side": brow_tris,
        "lash_triangles_per_side": lash_tris,
        "eye_triangles_total": eye_tris,
        "teeth_triangles_total": teeth_tris,
        "garment_triangles": garment_tris,
        "garment_part_count": garment_count,
        "morph_target_count": len(morph_names),
        "bone_count": len(bones),
        "material_count": len(materials),
        "texture_count": len(textures),
        "max_texture_resolution": max_tex_res,
        "skin_texture_resolution": skin_tex_res,
        "watertight_fraction": (round(watertight, 4)
                                if watertight is not None else None),
        "outward_winding_fraction": (round(outward, 4)
                                     if outward is not None else None),
        "uv_coverage": round(uv_frac, 4),
        "skinning_coverage": round(skinned_frac, 4),
        "strand_or_card_parts": strand_parts,
    }
    result["render_stats_used"] = sorted(stats)
    result["limitations"] = [
        "Structural proxy only: no pixels were rendered or inspected.",
        "Cannot measure pore PSD, catchlights, hair silhouette, drape "
        "quality, temporal flicker, or uncanniness.",
        "Dimensions are capped below their floors without the matching "
        "evidence (strand groom, intraoral parts, relight/identity/blind "
        "measurements); see per-dimension notes.",
        "A REJECT here is trustworthy (structure is missing); a PASS "
        "would still require HumanBench renders + blind 2AFC to claim.",
    ]
    return result
