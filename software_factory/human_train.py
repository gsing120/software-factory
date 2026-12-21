"""Iterative human training loop: render -> score -> adjust -> repeat.

This is the queued follow-up to the HQI-100 perfection test (proxy HQI
~29.6 REJECT in the calibration registry; the exact registry number is
not reproduced by the current default build -- see docs/HUMAN-TRAIN.md).
It optimizes a 33-parameter vector over parameters that already exist in
the pipeline:

* build knobs (``build_human_model``: subdiv_level, texture_res,
  groom_strands, xpbd_iterations),
* ``HumanDNA`` face / skin / hair / camera fields,
* ``PBRMaterial`` fields (skin roughness / SSS, hair anisotropy),
* ``LightRig`` fields (key / fill / rim / exposure / shadow softness).

Every iteration really builds the figure, really proxy-scores it with
:func:`software_factory.human_hqi.score_human_build`, and really renders
a small portrait (192x240 by default, ~0.5 s) for pixel guardrails.
Nothing is simulated or interpolated: the objective is evaluated from
the pipeline's own scoring functions each iteration.  Full-size renders
are produced only for the baseline and the best candidate, because a
900x1125 render per iteration would dominate the budget without adding
scoring information the proxy + small render do not already carry.

Objective (all terms in HQI points, logged per iteration)::

    objective = HQI
              - cost_penalty        # triangle / texture-memory growth
              - prior_penalty       # identity / anthropometric drift
              - pixel_penalty       # redness / saturation / clipping guardrails
              - overclaim_penalty   # calibration-adjusted confidence gap

The cost penalty exists because the HQI proxy rewards structural
density: without it the "training" degenerates into turning every
density knob to maximum.  The prior penalty exists because several DNA
fields (melanin above all) change *who* the figure is, not how good it
is; the optimizer must not buy score by changing identity.  The pixel
penalty is a guardrail with stated target intervals, not a
photorealism measure.  The overclaim penalty feeds the candidate's HQI
through :class:`software_factory.neural_calibration.CalibrationEngine`
as a claim point (proxy-only evidence, no blind test) and penalizes
the gap between the confidence the HQI number would imply and the
calibrated confidence that evidence actually supports.

Optimizer: diagonal (separable) CMA-ES-lite, stdlib only.  Full CMA-ES
covariance adaptation in 33 dimensions needs far more evaluations than
a ~2 s-per-evaluation objective affords; diagonal adaptation still
learns a per-parameter scale (build knobs move in big steps, identity
parameters barely move) and is deterministic for a fixed seed.
Restarts from the best point with a re-inflated step size when the
search collapses, plateau early-stopping, and a best-params checkpoint
JSON are built in.

Honesty limits: the HQI proxy is structural (see human_hqi module
docstring).  It cannot see whether the face looks like a person, and
several DNA fields (blush, t-zone oiliness, wrinkle depth) are not
wired into materials/textures at all, so they are excluded from the
vector rather than pretended to train.  A higher objective here means
a denser, better-groomed, better-lit figure under the proxy -- never
"human-like" or "photoreal".  The rendered baseline/best images are
the deliverable a human judges; that judgement is the final gate.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .human import HumanDNA, build_human_model
from .human_hqi import score_human_build
from .render import LightRig, make_portrait_camera, render_parts_to_png, render_parts_to_rgba

__all__ = [
    "PARAM_SPECS",
    "ParamSpec",
    "TrainConfig",
    "HumanEvaluator",
    "baseline_params",
    "baseline_vector",
    "decode_vector",
    "encode_params",
    "pixel_metrics",
    "pixel_penalty",
    "sep_cma_optimize",
    "train_human",
    "render_params",
    "save_checkpoint",
    "load_checkpoint",
]

# The perfection-test figure: same DNA as tests/test_human_perfection.py
# and the baseline render, with build_human_model's default build knobs.
BASE_DNA: dict[str, Any] = {
    "age": 26,
    "gender_presentation": "masculine",
    "primary_outfit_style": "crew_tee",
    "lighting_preset": "studio_dark",
}


@dataclass(frozen=True)
class ParamSpec:
    """One trainable parameter, normalized to [0, 1] for the optimizer."""

    name: str
    group: str  # "build" | "dna" | "material" | "light"
    lo: float
    hi: float
    baseline: float
    scale: str = "linear"  # "linear" | "log" | "logint" | "pow2" | "int"
    prior_weight: float = 0.0
    prior_sigma: float = 0.25  # in normalized units

    def to_unit(self, value: float) -> float:
        if self.scale in ("log", "logint"):
            lo, hi, v = math.log(self.lo), math.log(self.hi), math.log(max(value, 1e-9))
        elif self.scale == "pow2":
            lo, hi, v = math.log2(self.lo), math.log2(self.hi), math.log2(max(value, 1e-9))
        else:
            lo, hi, v = self.lo, self.hi, float(value)
        return max(0.0, min(1.0, (v - lo) / (hi - lo)))

    def from_unit(self, unit: float) -> float:
        u = max(0.0, min(1.0, float(unit)))
        if self.scale in ("log", "logint"):
            value = math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        elif self.scale == "pow2":
            value = 2.0 ** round(math.log2(self.lo) + u * (math.log2(self.hi) - math.log2(self.lo)))
        elif self.scale == "int":
            value = round(self.lo + u * (self.hi - self.lo) + 1e-9)
        else:
            value = self.lo + u * (self.hi - self.lo)
        if self.scale in ("int", "pow2", "logint"):
            return int(max(self.lo, min(self.hi, round(value + 1e-9))))
        return round(float(max(self.lo, min(self.hi, value))), 6)


# prior_weight is in HQI points at one prior_sigma of normalized drift.
# Identity-bearing fields (melanin, head/jaw geometry) are held tight;
# build knobs have no prior (the cost penalty governs them instead).
PARAM_SPECS: tuple[ParamSpec, ...] = (
    # build knobs -- these move the structural HQI proxy most
    ParamSpec("subdiv_level", "build", 0, 3, 1, "int"),
    ParamSpec("texture_res", "build", 64, 1024, 128, "pow2"),
    ParamSpec("groom_strands", "build", 200, 6000, 1400, "logint"),
    ParamSpec("xpbd_iterations", "build", 4, 64, 24, "int",
              prior_weight=0.02, prior_sigma=0.3),
    # DNA geometry -- identity, held near baseline
    ParamSpec("head_size", "dna", 0.94, 1.06, 1.0, prior_weight=0.20, prior_sigma=0.2),
    ParamSpec("jaw_width", "dna", 0.88, 1.12, 1.0, prior_weight=0.03, prior_sigma=0.22),
    ParamSpec("cheekbone_width", "dna", 0.90, 1.10, 1.0, prior_weight=0.04, prior_sigma=0.22),
    ParamSpec("brow_thickness", "dna", 0.70, 1.30, 1.0, prior_weight=0.03, prior_sigma=0.25),
    ParamSpec("brow_arch", "dna", 0.20, 0.80, 0.5, prior_weight=0.03, prior_sigma=0.25),
    ParamSpec("eye_size", "dna", 0.86, 1.12, 1.0, prior_weight=0.042, prior_sigma=0.2),
    ParamSpec("eye_spacing", "dna", 0.92, 1.08, 1.0, prior_weight=0.06, prior_sigma=0.2),
    ParamSpec("nose_length", "dna", 0.85, 1.15, 1.0, prior_weight=0.04, prior_sigma=0.22),
    ParamSpec("nose_width", "dna", 0.85, 1.15, 1.0, prior_weight=0.04, prior_sigma=0.22),
    ParamSpec("lip_fullness", "dna", 0.70, 1.30, 1.0, prior_weight=0.04, prior_sigma=0.25),
    ParamSpec("mouth_width", "dna", 0.88, 1.12, 1.0, prior_weight=0.04, prior_sigma=0.22),
    ParamSpec("eyelash_length", "dna", 0.70, 1.40, 1.0, prior_weight=0.02, prior_sigma=0.3),
    # DNA hair / skin -- groom and chromophores actually wired into the build
    ParamSpec("hair_volume", "dna", 0.25, 0.90, 0.55, prior_weight=0.03, prior_sigma=0.3),
    ParamSpec("hair_length", "dna", 0.05, 0.60, 0.25, prior_weight=0.03, prior_sigma=0.3),
    ParamSpec("curl_radius", "dna", 0.10, 0.80, 0.35, prior_weight=0.02, prior_sigma=0.3),
    ParamSpec("melanin", "dna", 0.05, 0.60, 0.25, prior_weight=0.8, prior_sigma=0.12),
    ParamSpec("hemoglobin", "dna", 0.05, 0.40, 0.22, prior_weight=0.10, prior_sigma=0.25),
    ParamSpec("carotenoid", "dna", 0.0, 0.25, 0.12, prior_weight=0.04, prior_sigma=0.3),
    ParamSpec("freckle_density", "dna", 0.0, 0.50, 0.08, prior_weight=0.02, prior_sigma=0.3),
    ParamSpec("pupil_dilation", "dna", 0.20, 0.55, 0.34, prior_weight=0.02, prior_sigma=0.3),
    ParamSpec("camera_focal_mm", "dna", 50.0, 120.0, 85.0, prior_weight=0.04, prior_sigma=0.3),
    # material fields (applied via dataclasses.replace on the built materials)
    ParamSpec("skin_roughness", "material", 0.35, 0.75, 0.554,
              prior_weight=0.03, prior_sigma=0.3),
    ParamSpec("skin_sss", "material", 0.20, 0.95, 0.65, prior_weight=0.03, prior_sigma=0.3),
    ParamSpec("hair_anisotropy", "material", 0.0, 0.95, 0.25,
              prior_weight=0.02, prior_sigma=0.35),
    # light rig fields
    ParamSpec("key_intensity", "light", 1.5, 5.0, 3.2, prior_weight=0.02, prior_sigma=0.35),
    ParamSpec("fill_intensity", "light", 0.2, 2.0, 0.95, prior_weight=0.02, prior_sigma=0.35),
    ParamSpec("rim_intensity", "light", 0.5, 3.5, 1.9, prior_weight=0.02, prior_sigma=0.35),
    ParamSpec("hdri_exposure_ev", "light", -1.0, 1.0, 0.0, prior_weight=0.02, prior_sigma=0.35),
    ParamSpec("shadow_softness", "light", 0.02, 0.60, 0.18, prior_weight=0.01, prior_sigma=0.35),
)

_SPEC_BY_NAME = {spec.name: spec for spec in PARAM_SPECS}


def baseline_params() -> dict[str, dict[str, Any]]:
    """Decoded baseline parameter dict, grouped by pipeline stage."""
    params: dict[str, dict[str, Any]] = {"build": {}, "dna": {}, "material": {}, "light": {}}
    for spec in PARAM_SPECS:
        params[spec.group][spec.name] = spec.from_unit(spec.to_unit(spec.baseline))
    return params


def baseline_vector() -> list[float]:
    return [spec.to_unit(spec.baseline) for spec in PARAM_SPECS]


def decode_vector(vector: Sequence[float]) -> dict[str, dict[str, Any]]:
    if len(vector) != len(PARAM_SPECS):
        raise ValueError(f"vector must have {len(PARAM_SPECS)} entries, got {len(vector)}")
    params: dict[str, dict[str, Any]] = {"build": {}, "dna": {}, "material": {}, "light": {}}
    for spec, unit in zip(PARAM_SPECS, vector):
        params[spec.group][spec.name] = spec.from_unit(float(unit))
    return params


def encode_params(params: Mapping[str, Mapping[str, Any]]) -> list[float]:
    vector = []
    for spec in PARAM_SPECS:
        value = params.get(spec.group, {}).get(spec.name, spec.baseline)
        vector.append(spec.to_unit(float(value)))
    return vector


def _prior_penalty(vector: Sequence[float]) -> float:
    total = 0.0
    for spec, unit in zip(PARAM_SPECS, vector):
        if spec.prior_weight <= 0:
            continue
        drift = (float(unit) - spec.to_unit(spec.baseline)) / spec.prior_sigma
        total += spec.prior_weight * drift * drift
    return min(total, 4.0)


def _cost_penalty(total_triangles: int, texture_res: int) -> float:
    """Density is not free: triangles and texture memory cost render time."""
    tri_cost = 1.0 * max(0.0, math.log10(max(total_triangles, 1) / 60_000.0))
    tex_cost = 0.4 * max(0.0, math.log2(max(texture_res, 1) / 128.0))
    return tri_cost + tex_cost


# ---------------------------------------------------------------------------
# Pixel guardrails from the small per-iteration render
# ---------------------------------------------------------------------------

def pixel_metrics(rgba: bytes, width: int, height: int) -> dict[str, float]:
    """Skin/foreground statistics from an RGBA portrait render.

    Skin pixels are the simple heuristic R>G>B with a red lead -- good
    enough for a redness/saturation guardrail on this figure, and
    labelled as a heuristic wherever the numbers are reported.
    """
    n = width * height
    fg = 0
    fg_luma = 0.0
    clip = 0
    skin = 0
    skin_r = skin_g = skin_b = 0.0
    for i in range(n):
        r = rgba[4 * i]
        g = rgba[4 * i + 1]
        b = rgba[4 * i + 2]
        if r + g + b > 60:
            fg += 1
            fg_luma += (r + g + b) / 3.0
        if r > 248 and g > 248:
            clip += 1
        if 90 < r < 250 and r > g + 12 and g > b + 4:
            skin += 1
            skin_r += r
            skin_g += g
            skin_b += b
    denom = max(skin, 1)
    return {
        "foreground_frac": round(fg / n, 4),
        "foreground_luma": round(fg_luma / max(fg, 1), 2),
        "highlight_clip_frac": round(clip / n, 5),
        "skin_frac": round(skin / n, 4),
        "skin_rgb": [round(skin_r / denom, 1), round(skin_g / denom, 1),
                     round(skin_b / denom, 1)],
        "skin_red_excess": round((skin_r - skin_g) / denom, 2),
        "skin_saturation": round((skin_r - skin_b) / denom, 2),
    }


def _outside(value: float, lo: float, hi: float) -> float:
    return max(0.0, lo - value, value - hi)


def pixel_penalty(metrics: Mapping[str, float]) -> float:
    """Guardrail penalty: zero inside stated target intervals, capped at 3.

    Intervals are for this studio-dark portrait: skin red excess 35-55
    and R-B saturation 60-95 (the baseline render sits above both --
    visibly orange-red), foreground luma 50-115, skin coverage
    0.08-0.22 of frame (framing/identity drift guard), highlight
    clipping under 0.2% of pixels.
    """
    penalty = (
        0.05 * _outside(float(metrics["skin_red_excess"]), 35.0, 55.0)
        + 0.03 * _outside(float(metrics["skin_saturation"]), 60.0, 95.0)
        + 0.02 * _outside(float(metrics["foreground_luma"]), 50.0, 115.0)
        + 4.0 * _outside(float(metrics["skin_frac"]), 0.08, 0.22)
        + 40.0 * max(0.0, float(metrics["highlight_clip_frac"]) - 0.002)
    )
    return min(penalty, 3.0)


# ---------------------------------------------------------------------------
# Candidate evaluation: build -> HQI proxy -> small render -> objective
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    seed: int = 17
    budget: int = 90  # total objective evaluations, baseline included
    population: int = 12
    sigma0: float = 0.11
    patience: int = 4  # generations without best improvement before plateau stop
    max_restarts: int = 2
    render_width: int = 192
    render_height: int = 240
    use_calibration: bool = True
    overclaim_weight: float = 4.0


def _build_candidate(params: Mapping[str, Mapping[str, Any]]):
    """Build (dna, build, materials, light_rig) for decoded parameters."""
    dna_overrides = dict(params["dna"])
    lip = dna_overrides.pop("lip_fullness")
    dna = HumanDNA(
        **BASE_DNA,
        **dna_overrides,
        lip_fullness_upper=lip,
        lip_fullness_lower=lip,
    )
    build = build_human_model(
        dna,
        subdiv_level=int(params["build"]["subdiv_level"]),
        texture_res=int(params["build"]["texture_res"]),
        groom_strands=int(params["build"]["groom_strands"]),
        xpbd_iterations=int(params["build"]["xpbd_iterations"]),
    )
    materials = dict(build.materials)
    materials["skin"] = dataclasses.replace(
        materials["skin"],
        roughness=float(params["material"]["skin_roughness"]),
        subsurface_weight=float(params["material"]["skin_sss"]),
    )
    materials["hair"] = dataclasses.replace(
        materials["hair"],
        anisotropy=float(params["material"]["hair_anisotropy"]),
    )
    light = LightRig(
        preset=str(BASE_DNA["lighting_preset"]),
        key_intensity=float(params["light"]["key_intensity"]),
        fill_intensity=float(params["light"]["fill_intensity"]),
        rim_intensity=float(params["light"]["rim_intensity"]),
        hdri_exposure_ev=float(params["light"]["hdri_exposure_ev"]),
        shadow_softness=float(params["light"]["shadow_softness"]),
    )
    return dna, build, materials, light


class HumanEvaluator:
    """Objective function over the normalized parameter vector.

    Each call builds the figure, proxy-scores it, renders a small
    portrait, and combines HQI with cost / prior / pixel / overclaim
    penalties.  Results are cached on the decoded parameter tuple so
    discrete neighbours the optimizer revisits are not rebuilt.
    """

    def __init__(self, config: TrainConfig | None = None):
        self.config = config or TrainConfig()
        self._cache: dict[tuple, dict[str, Any]] = {}
        self._calibration_engine = None
        if self.config.use_calibration:
            from .neural_calibration import CalibrationEngine

            self._calibration_engine = CalibrationEngine(seed=self.config.seed)
            self._calibration_engine.train()

    def _overclaim(self, hqi: float, floors_passed: int) -> dict[str, Any]:
        # Confidence a reader would take from the HQI number if it were
        # published as progress toward the 75-point red-line floors.
        claimed = max(0.0, min(0.9, 0.85 * hqi / 75.0))
        if self._calibration_engine is None:
            return {"claimed_confidence": round(claimed, 4),
                    "calibrated_confidence": None, "overclaim_gap": 0.0,
                    "overclaim_penalty": 0.0, "calibration_flag": "disabled"}
        from .neural_calibration import ClaimPoint

        point = ClaimPoint(
            id="human-train-candidate",
            product="rattle-human",
            domain="hqi_dimension",
            claim=f"HQI-100 proxy {hqi:.1f} after training loop",
            value=hqi,
            claimed_confidence=claimed,
            real_data=0.5,
            sample_size=1,
            completeness=floors_passed / 10.0,
            proxy_only=1.0,
            extrapolation=0.6,
            source="human_train objective",
        )
        calibrated = self._calibration_engine.calibrate(point)
        gap = max(0.0, claimed - calibrated["calibrated_confidence"])
        return {
            "claimed_confidence": round(claimed, 4),
            "calibrated_confidence": calibrated["calibrated_confidence"],
            "overclaim_gap": round(gap, 4),
            "overclaim_penalty": round(self.config.overclaim_weight * gap, 4),
            "calibration_flag": calibrated["flag"],
        }

    def __call__(self, vector: Sequence[float]) -> dict[str, Any]:
        params = decode_vector(vector)
        key = tuple(
            (group, name, params[group][name])
            for group in ("build", "dna", "material", "light")
            for name in sorted(params[group])
        )
        if key in self._cache:
            cached = dict(self._cache[key])
            cached["cached"] = True
            return cached
        t0 = time.perf_counter()
        dna, build, materials, light = _build_candidate(params)
        # score_human_build reads build.materials; score the overridden set.
        scored_build = dataclasses.replace(build, materials=materials)
        hqi = score_human_build(scored_build)
        anchors = build.metadata["anchors"]
        cam = make_portrait_camera(
            anchors["head_center"], float(anchors["head_radius"]),
            focal_mm=dna.camera_focal_mm,
            width=self.config.render_width, height=self.config.render_height,
        )
        rgba, _mask, _stats = render_parts_to_rgba(
            build.parts, materials, cam, lights=light, shadows=True,
            textures=build.textures,
        )
        metrics = pixel_metrics(rgba, self.config.render_width,
                                self.config.render_height)
        floors_passed = sum(
            1 for dim in hqi["dimensions"].values() if dim["passed_floor"])
        overclaim = self._overclaim(float(hqi["hqi"]), floors_passed)
        penalties = {
            "cost": round(_cost_penalty(
                int(hqi["evidence"]["total_triangles"]),
                int(params["build"]["texture_res"])), 4),
            "prior": round(_prior_penalty(vector), 4),
            "pixel": round(pixel_penalty(metrics), 4),
            "overclaim": overclaim["overclaim_penalty"],
        }
        objective = float(hqi["hqi"]) - sum(penalties.values())
        result = {
            "objective": round(objective, 4),
            "hqi": hqi["hqi"],
            "hqi_raw": hqi["raw"],
            "verdict": hqi["verdict"],
            "min_dimension": hqi["min_dimension"],
            "min_score": hqi["min_score"],
            "dimensions": hqi["dimension_scores"],
            "failed_floors": hqi["failed_floors"],
            "evidence": hqi["evidence"],
            "params": params,
            "penalties": penalties,
            "pixel_metrics": metrics,
            "calibration": overclaim,
            "eval_seconds": round(time.perf_counter() - t0, 3),
            "cached": False,
        }
        self._cache[key] = result
        return dict(result)


# ---------------------------------------------------------------------------
# Diagonal CMA-ES-lite optimizer (generic, deterministic)
# ---------------------------------------------------------------------------

def _reflect01(value: float) -> float:
    """Reflect into [0, 1] so boundary parameters are not clipped flat."""
    while value < 0.0 or value > 1.0:
        value = -value if value < 0.0 else 2.0 - value
    return value


def sep_cma_optimize(
    evaluate: Callable[[list[float]], dict[str, Any]],
    x0: Sequence[float],
    *,
    budget: int = 90,
    seed: int = 17,
    population: int = 12,
    sigma0: float = 0.11,
    patience: int = 4,
    max_restarts: int = 2,
    initial_diag: Sequence[float] | None = None,
    coordinate_probes: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Maximize ``evaluate(x)["objective"]`` over the unit hypercube.

    Diagonal CMA-ES-lite: per-coordinate step scales adapt from
    successful steps, global sigma adapts from the evolution path.
    ``x0`` is evaluated first (iteration 0), so the returned best is
    never worse than the starting point.  Stops on budget, on a
    plateau (no best-objective improvement >= 0.01 for ``patience``
    generations with a collapsed step size), or after ``max_restarts``
    restarts from the best point.
    """
    if budget < 1:
        raise ValueError("budget must be >= 1")
    if population < 4:
        raise ValueError("population must be >= 4")
    rng = random.Random(seed)
    n = len(x0)
    lam = population
    mu = lam // 2
    raw_weights = [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)]
    weight_sum = sum(raw_weights)
    weights = [w / weight_sum for w in raw_weights]
    mu_eff = 1.0 / sum(w * w for w in weights)
    cs = (mu_eff + 2.0) / (n + mu_eff + 5.0)
    ds = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + cs
    cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
    c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
    cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
    expected_norm = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    history: list[dict[str, Any]] = []
    iteration = 0

    def record(vector: list[float], generation: int) -> dict[str, Any]:
        nonlocal iteration
        result = evaluate(list(vector))
        entry = {"iteration": iteration, "generation": generation,
                 "vector": [round(v, 6) for v in vector], **result}
        history.append(entry)
        iteration += 1
        return entry

    mean = [max(0.0, min(1.0, float(v))) for v in x0]
    baseline_entry = record(mean, generation=0)
    best = baseline_entry
    sigma = sigma0
    diag0 = list(initial_diag) if initial_diag is not None else [1.0] * n
    if len(diag0) != n:
        raise ValueError("initial_diag must match x0 length")
    diag = list(diag0)
    p_sigma = [0.0] * n
    p_c = [0.0] * n
    generation = 0
    generations_since_improvement = 0
    restarts = 0
    stop_reason = "budget"

    while iteration < budget:
        generation += 1
        offspring: list[tuple[list[float], dict[str, Any]]] = []
        probe_dims = sorted(coordinate_probes or {})
        for slot in range(min(lam, budget - iteration)):
            if 2 <= slot < 2 + len(probe_dims):
                # Coordinate-ascent probes along discrete axes (build
                # knobs): one step up from the incumbent best, or down
                # when already at the bound.  CMA mean drift alone is
                # slow to cross discrete thresholds like subdiv 1 -> 2.
                dim = probe_dims[slot - 2]
                delta = float((coordinate_probes or {})[dim])
                vector = list(best["vector"])
                vector[dim] = vector[dim] + delta
                if vector[dim] > 1.0:
                    vector[dim] = best["vector"][dim] - delta
                vector[dim] = max(0.0, min(1.0, vector[dim]))
                offspring.append((vector, record(vector, generation)))
                continue
            if slot < 2:
                # Elitist local probes around the incumbent best at half
                # step size: the discrete build knobs (subdiv / texture /
                # groom) reward focused moves CMA's mean drift is slow
                # to make, and these guarantee the search exploits a
                # good basin instead of only exploring around the mean.
                center, step_scale = best["vector"], 0.5
            else:
                center, step_scale = mean, 1.0
            vector = [
                _reflect01(center[i] + step_scale * sigma * diag[i]
                           * rng.gauss(0.0, 1.0))
                for i in range(n)
            ]
            offspring.append((vector, record(vector, generation)))
        offspring.sort(key=lambda item: -float(item[1]["objective"]))
        gen_best = offspring[0][1]
        improvement = float(gen_best["objective"]) - float(best["objective"])
        if improvement > 1e-9:
            best = gen_best
        if improvement >= 0.01:
            generations_since_improvement = 0
        else:
            generations_since_improvement += 1

        # Weighted recombination of the mu best offspring.
        selected = offspring[:mu]
        old_mean = list(mean)
        mean = [
            sum(weights[k] * selected[k][0][i] for k in range(len(selected)))
            / sum(weights[:len(selected)])
            for i in range(n)
        ]
        step = [(mean[i] - old_mean[i]) / sigma for i in range(n)]
        p_sigma = [
            (1.0 - cs) * p_sigma[i]
            + math.sqrt(cs * (2.0 - cs) * mu_eff) * step[i] / diag[i]
            for i in range(n)
        ]
        p_sigma_norm = math.sqrt(sum(v * v for v in p_sigma))
        sigma *= math.exp((cs / ds) * (p_sigma_norm / expected_norm - 1.0))
        sigma = max(1e-4, min(0.5, sigma))
        h_sigma = 1.0 if p_sigma_norm / math.sqrt(1.0 - (1.0 - cs) ** (2 * generation)) \
            < (1.4 + 2.0 / (n + 1.0)) * expected_norm else 0.0
        p_c = [
            (1.0 - cc) * p_c[i]
            + h_sigma * math.sqrt(cc * (2.0 - cc) * mu_eff) * step[i]
            for i in range(n)
        ]
        for i in range(n):
            rank_mu = sum(
                weights[k] * ((selected[k][0][i] - old_mean[i]) / (sigma * diag[i])) ** 2
                for k in range(len(selected))
            )
            exponent = 0.5 * (
                c1 * ((p_c[i] / diag[i]) ** 2 - 1.0)
                + cmu * (rank_mu - 1.0)
            )
            diag[i] = max(0.2, min(3.0, diag[i] * math.exp(max(-0.3, min(0.3, exponent)))))

        collapsed = sigma * max(diag) < 0.02
        plateaued = generations_since_improvement >= patience and sigma < 0.05
        if collapsed or plateaued:
            if restarts < max_restarts and iteration < budget:
                restarts += 1
                mean = list(best["vector"])
                sigma = sigma0
                diag = list(diag0)
                p_sigma = [0.0] * n
                p_c = [0.0] * n
                generations_since_improvement = 0
                continue
            stop_reason = "plateau" if plateaued else "step_collapsed"
            break
    else:
        stop_reason = "budget"

    return {
        "baseline": baseline_entry,
        "best": best,
        "history": history,
        "iterations": iteration,
        "generations": generation,
        "restarts": restarts,
        "stop_reason": stop_reason,
        "final_sigma": round(sigma, 6),
        "improved": float(best["objective"]) > float(baseline_entry["objective"]) + 1e-9,
        "objective_gain": round(
            float(best["objective"]) - float(baseline_entry["objective"]), 4),
    }


# ---------------------------------------------------------------------------
# Training driver, checkpoint, full-size renders
# ---------------------------------------------------------------------------

def train_human(
    config: TrainConfig | None = None,
    *,
    evaluator: Callable[[list[float]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the training loop from the baseline figure.

    Returns a JSON-serializable result: baseline and best evaluations
    (HQI total, per-dimension scores, penalties, calibration, decoded
    params), the full iteration history, and stop/restart bookkeeping.
    The verdict stays whatever the HQI proxy says -- REJECT until the
    structural evidence earns otherwise.
    """
    cfg = config or TrainConfig()
    evaluate = evaluator or HumanEvaluator(cfg)
    # Identity-bearing parameters start with step scales proportional
    # to their prior width, so the search does not spend its budget
    # being penalized for identity drift it never meant to make.
    initial_diag = [
        min(1.0, spec.prior_sigma / 0.3) if spec.prior_weight > 0 else 1.0
        for spec in PARAM_SPECS
    ]
    # One discrete step per build knob, in normalized units.
    probe_deltas = {
        i: {"subdiv_level": 1.0 / 3.0, "texture_res": 0.25,
            "groom_strands": math.log(2.0) / math.log(30.0),
            "xpbd_iterations": 0.2}[spec.name]
        for i, spec in enumerate(PARAM_SPECS) if spec.group == "build"
    }
    result = sep_cma_optimize(
        evaluate,
        baseline_vector(),
        budget=cfg.budget,
        seed=cfg.seed,
        population=cfg.population,
        sigma0=cfg.sigma0,
        patience=cfg.patience,
        max_restarts=cfg.max_restarts,
        initial_diag=initial_diag,
        coordinate_probes=probe_deltas,
    )
    baseline, best = result["baseline"], result["best"]
    weakest = sorted(best["dimensions"].items(), key=lambda kv: kv[1])[:3]
    result["config"] = dataclasses.asdict(cfg)
    result["summary"] = {
        "baseline_hqi": baseline["hqi"],
        "best_hqi": best["hqi"],
        "hqi_gain": round(float(best["hqi"]) - float(baseline["hqi"]), 4),
        "baseline_objective": baseline["objective"],
        "best_objective": best["objective"],
        "objective_gain": result["objective_gain"],
        "verdict": best["verdict"],
        "weakest_dimensions": [
            {"dimension": key, "score": score} for key, score in weakest],
        "binding_dimension": best["min_dimension"],
        "iterations": result["iterations"],
        "stop_reason": result["stop_reason"],
        "restarts": result["restarts"],
    }
    result["limitations"] = [
        "HQI here is the structural proxy from human_hqi.score_human_build; "
        "it cannot see whether the face looks like a person.",
        "Pixel penalties are guardrails with stated intervals, not a "
        "photorealism or identity measure.",
        "Calibrated confidence is triage from the neural calibration "
        "engine's synthetic process, not a verdict on the figure.",
        "Human judgement of the rendered baseline/best images is the "
        "final gate; no human-like claim is made by this loop.",
    ]
    return result


def save_checkpoint(result: Mapping[str, Any], path: Path) -> Path:
    """Write the best-params checkpoint JSON (params, scores, config)."""
    best = result["best"]
    checkpoint = {
        "schema": "human-train-checkpoint-1",
        "config": result.get("config", {}),
        "summary": result.get("summary", {}),
        "best_vector": best["vector"],
        "best_params": best["params"],
        "best_objective": best["objective"],
        "best_hqi": best["hqi"],
        "best_dimensions": best["dimensions"],
        "baseline_params": result["baseline"]["params"],
        "baseline_hqi": result["baseline"]["hqi"],
        "iterations": result["iterations"],
        "stop_reason": result["stop_reason"],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checkpoint, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    return out


def load_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = json.loads(Path(path).read_text(encoding="utf-8"))
    if checkpoint.get("schema") != "human-train-checkpoint-1":
        raise ValueError(f"not a human-train checkpoint: {path}")
    # Round-trip check: decoding the stored vector must reproduce the
    # stored params.  (Comparing re-encoded units would fail discrete
    # parameters, whose canonical encoding is a single point in the
    # interval that decodes to them.)
    decoded = decode_vector(checkpoint["best_vector"])
    for group, values in checkpoint["best_params"].items():
        for name, value in values.items():
            if abs(float(decoded[group][name]) - float(value)) > 1e-3:
                raise ValueError(
                    "checkpoint params do not round-trip to its vector")
    return checkpoint


def render_params(
    params: Mapping[str, Mapping[str, Any]],
    out_path: Path,
    *,
    width: int = 720,
    height: int = 900,
    supersample: int = 2,
) -> dict[str, Any]:
    """Full-size portrait render of decoded parameters (baseline/best).

    Supersampled 2x by default (Gemini round-1 renderer gain); pass
    supersample=1 to reproduce pre-round-1 aliasing exactly."""
    dna, build, materials, light = _build_candidate(params)
    anchors = build.metadata["anchors"]
    cam = make_portrait_camera(
        anchors["head_center"], float(anchors["head_radius"]),
        focal_mm=dna.camera_focal_mm, width=width, height=height,
        name="human_train_portrait",
    )
    rendered = render_parts_to_png(
        build.parts, materials, cam, Path(out_path), lights=light,
        shadows=True, textures=build.textures, supersample=supersample,
    )
    return {
        "png_path": str(rendered.png_path),
        "png_sha256": rendered.png_sha256,
        "width": rendered.width,
        "height": rendered.height,
        "render_seconds": round(rendered.render_seconds, 3),
    }
