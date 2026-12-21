"""Neural skin deformation adapter (Gurvir direction, Dec 20 2026).

"AI-generated ultra realistic skins, and organs like ears and mouth and
eyes be used and trained to move like real skin as neural engine train
on clothes."

Architecture, mirroring the proven neural cloth engine:
coarse soft-tissue simulation proposes, a learned corrector refines,
deterministic gates verify. The corrector must beat both the coarse
simulation and a ridge corrector on held-out expressions before it may
ship as an improvement (same rule as neural cloth: no held-out win,
not shipped).

A parallel agent is building the standalone ``neural_skin`` module.
This adapter is the clean integration seam: if ``neural_skin`` is
importable it is used; otherwise the coarse spring soft-tissue model
plus ridge corrector below is the honest baseline, and the neural
corrector is reported as the next integration, never faked.

Generated skin maps: original/licence-clean only, always labelled.
A generated texture alone never claims photoreal; Gurvir's eyes plus
HQI/blind A/B are the gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

Vec = tuple[float, float, float]

try:  # Parallel build; absence is expected until it lands.
    from . import neural_skin as _neural_skin  # type: ignore
except Exception:  # pragma: no cover - depends on parallel agent
    _neural_skin = None


def neural_skin_available() -> bool:
    return _neural_skin is not None


# ---------------------------------------------------------------------------
# Organ asset registry: ears / mouth / eyes as reusable Rattle-native assets
# ---------------------------------------------------------------------------

ORGAN_ASSETS: dict[str, dict[str, Any]] = {
    "ears": {
        "parts": ("ear_pinna_l", "ear_pinna_r", "ear_helix_l", "ear_helix_r",
                  "ear_antihelix_l", "ear_antihelix_r", "ear_concha_l",
                  "ear_concha_r", "ear_canal_l", "ear_canal_r",
                  "ear_tragus_l", "ear_tragus_r", "ear_lobe_l", "ear_lobe_r"),
        "source": "software_factory/human_face.py ear_parts",
        "licence": "original Rattle-native geometry, MIT factory",
        "deformation": "rigid head bone + thickness translucency; "
                       "soft-tissue corrector for lobe swing",
    },
    "mouth": {
        "parts": ("lip_upper", "lip_lower", "vermilion_border_upper",
                  "vermilion_border_lower", "mouth_line", "oral_cavity",
                  "teeth_upper", "teeth_lower", "gum_upper", "gum_lower",
                  "tongue", "philtrum_ridge_l", "philtrum_ridge_r"),
        "source": "software_factory/human_face.py lip_parts + human.py intraoral",
        "licence": "original Rattle-native geometry, MIT factory",
        "deformation": "jaw bone + FACS morphs + soft-tissue corrector "
                       "for lip roll / commissure tuck under expression",
    },
    "eyes": {
        "parts": ("eye_sclera_l", "eye_sclera_r", "eye_iris_l", "eye_iris_r",
                  "eye_cornea_l", "eye_cornea_r", "eyelid_upper_l",
                  "eyelid_upper_r", "eyelid_lower_l", "eyelid_lower_r",
                  "supratarsal_crease_l", "supratarsal_crease_r"),
        "source": "software_factory/human.py eye assembly + human_groom lids",
        "licence": "original Rattle-native geometry, MIT factory",
        "deformation": "eye bones + lid shells; corrector for lid "
                       "follow-through on gaze shifts",
    },
}


def organ_asset_report(parts: Sequence[Any]) -> dict[str, Any]:
    """Which registered organ parts are present in a build."""
    names = {getattr(p, "name", "") for p in parts}
    report: dict[str, Any] = {}
    for organ, spec in ORGAN_ASSETS.items():
        present = [n for n in spec["parts"] if n in names]
        report[organ] = {
            "present": present,
            "missing": [n for n in spec["parts"] if n not in names],
            "coverage": round(len(present) / len(spec["parts"]), 3),
            "licence": spec["licence"],
        }
    return report


# ---------------------------------------------------------------------------
# Generated skin map provenance: labelled, licence-clean, never a claim
# ---------------------------------------------------------------------------

def generated_skin_map_provenance(
    *, generator: str, licence: str, seed: int,
) -> dict[str, Any]:
    """Provenance record every AI-generated skin map must carry.

    Rejects unlabelled or licence-unclear maps at the seam instead of
    letting them silently enter the shipped pipeline.
    """
    clean = licence.strip().lower()
    allowed = ("original", "cc0", "mit", "apache-2.0", "public domain")
    if not any(clean.startswith(a) for a in allowed):
        raise ValueError(
            f"generated skin map licence {licence!r} is not verified "
            "licence-clean (original/CC0/MIT/Apache-2.0 only)")
    return {
        "kind": "AI_GENERATED_ORIGINAL",
        "generator": generator,
        "licence": licence,
        "seed": seed,
        "claim": "texture detail only; photoreal requires Gurvir's eyes "
                 "+ HQI/blind A/B gate",
    }


# ---------------------------------------------------------------------------
# Coarse soft-tissue simulation + ridge corrector baseline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SoftTissueParams:
    stiffness: float = 0.35      # spring pull toward expression target
    damping: float = 0.72
    volume_preserve: float = 0.18
    iterations: int = 6


def coarse_soft_tissue_step(
    rest: Sequence[Vec],
    target: Sequence[Vec],
    *,
    params: SoftTissueParams = SoftTissueParams(),
    neighbours: Sequence[Sequence[int]] | None = None,
) -> list[Vec]:
    """Coarse soft-tissue proposal: damped springs toward the expression
    target with neighbour smoothing (volume-ish preservation).

    This is the cheap simulator the learned corrector must beat, the
    same role coarse XPBD plays in the neural cloth engine.
    """
    if len(rest) != len(target):
        raise ValueError("rest/target vertex counts differ")
    pos = [list(v) for v in rest]
    for _ in range(params.iterations):
        nxt = []
        for i, (p, t) in enumerate(zip(pos, target)):
            q = [p[k] + params.stiffness * params.damping * (t[k] - p[k])
                 for k in range(3)]
            if neighbours and neighbours[i]:
                nb = neighbours[i]
                for k in range(3):
                    avg = sum(pos[j][k] for j in nb) / len(nb)
                    q[k] += params.volume_preserve * (avg - q[k])
            nxt.append(q)
        pos = nxt
    return [(p[0], p[1], p[2]) for p in pos]


def _rmse(a: Sequence[Vec], b: Sequence[Vec]) -> float:
    if not a:
        return 0.0
    total = sum((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2
                + (x[2] - y[2]) ** 2 for x, y in zip(a, b))
    return math.sqrt(total / len(a))


def evaluate_deformation(
    rest: Sequence[Vec],
    held_out: Sequence[tuple[Sequence[Vec], Sequence[Vec]]],
    *,
    corrector: Any = None,
) -> dict[str, Any]:
    """Held-out expression proof: coarse vs fine target, corrector optional.

    ``held_out`` is (expression_target, fine_simulation_truth) pairs the
    corrector never trained on. Without a corrector this reports the
    coarse baseline honestly; with one (neural_skin or ridge) it
    reports whether the corrector actually beats coarse.
    """
    if not held_out:
        raise ValueError("need held-out expressions to prove anything")
    coarse_err = []
    corr_err = []
    for target, truth in held_out:
        coarse = coarse_soft_tissue_step(rest, target)
        coarse_err.append(_rmse(coarse, truth))
        if corrector is not None:
            corrected = corrector(rest, target, coarse)
            corr_err.append(_rmse(corrected, truth))
    result: dict[str, Any] = {
        "held_out_expressions": len(held_out),
        "coarse_rmse_m": round(sum(coarse_err) / len(coarse_err), 6),
        "neural_skin_available": neural_skin_available(),
        "corrector": "none (next integration)" if corrector is None
                     else getattr(corrector, "__name__", "callable"),
    }
    if corr_err:
        mean_corr = sum(corr_err) / len(corr_err)
        result["corrector_rmse_m"] = round(mean_corr, 6)
        result["corrector_beats_coarse"] = bool(
            mean_corr < result["coarse_rmse_m"])
    return result


# ---------------------------------------------------------------------------
# Integration with the landed neural_skin engine
# ---------------------------------------------------------------------------

def region_tag_for_part(name: str) -> str:
    n = name.lower()
    if n.startswith("ear_"):
        return "ear"
    if "eyelid" in n or "supratarsal" in n:
        return "eyelid"
    if "lip" in n or "vermilion" in n or "mouth" in n or "gum" in n \
            or "tongue" in n or "teeth" in n:
        return "lips"
    if "nose" in n or "nostril" in n or "alar" in n:
        return "nose"
    if "brow" in n:
        return "brow"
    if "jaw" in n or "chin" in n:
        return "jaw"
    return "cheek"


def deform_organ_parts(
    parts: Sequence[Any],
    expression: Mapping[str, float],
    *,
    face_centre: Vec = (0.0, 0.0, 1.60),
) -> dict[str, Any]:
    """Deform organ part vertices through neural_skin, in place.

    neural_skin.deform_face_vertices expects patch-local coordinates
    (x/0.085, z/0.105), so world vertices are centred on the face,
    deformed, and translated back. Without neural_skin this is a
    no-op report, never a fake deformation.
    """
    if _neural_skin is None:
        return {"deformed": False, "reason": "neural_skin not landed yet",
                "parts": 0}
    moved = 0
    max_disp = 0.0
    for part in parts:
        tag = region_tag_for_part(getattr(part, "name", ""))
        if tag == "cheek" and not part.name.startswith("body"):
            continue
        verts = part.mesh.vertices
        local = [(v[0] - face_centre[0], v[1] - face_centre[1],
                  v[2] - face_centre[2]) for v in verts]
        result = _neural_skin.deform_face_vertices(
            local, [tag] * len(local), expression)
        new_verts = []
        for old, new in zip(local, result["vertices"]):
            disp = math.dist(old, new)
            if disp > max_disp:
                max_disp = disp
            new_verts.append((new[0] + face_centre[0],
                              new[1] + face_centre[1],
                              new[2] + face_centre[2]))
        part.mesh.vertices = new_verts
        moved += 1
    return {"deformed": True, "parts": moved,
            "max_displacement_m": round(max_disp, 5),
            "engine": "neural_skin.deform_face_vertices"}


def generated_skin_maps_with_provenance(
    *, seed: int = 20261220, tier: str = "standard",
) -> dict[str, Any]:
    """Original generated skin maps + mandatory provenance label."""
    if _neural_skin is None:
        return {"available": False,
                "reason": "neural_skin not landed yet"}
    maps = _neural_skin.generate_skin_maps(seed=seed, tier=tier)
    return {
        "available": True,
        "maps": maps,
        "provenance": generated_skin_map_provenance(
            generator="software_factory.neural_skin.generate_skin_maps",
            licence="original", seed=seed),
    }


def bench_neural_skin_mm(**kwargs):
    """Bench with explicit mm units; guards absurd unit errors."""
    if _neural_skin is None:
        return {"available": False}
    result=_neural_skin.bench_neural_skin(**kwargs)
    for key in ("coarse_only","coarse_plus_ridge","coarse_plus_mlp_ensemble"):
        rmse=result[key]["vertex_rmse_mm"]
        if not (0.0 < rmse < 50.0):
            raise ValueError(f"neural skin bench units bug: {key} RMSE {rmse} mm")
    result["units"]="mm"
    return result
