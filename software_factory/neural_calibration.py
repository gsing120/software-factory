"""Neural calibration engine for every claim point in the ecosystem.

One schema, six domains
-----------------------
Every number the Rattle ecosystem / software factory publishes is a
*claim point*: a bench speedup, an HQI dimension, a neural win/loss, a
marketing score, a lane-completeness count, or a master-database
ranking.  Each claim carries an *implied claimed confidence* (how sure
the wording sounds) and evidence features (held-out? identical output?
blind/independent? real data or synthetic? naive baseline? cache-only?
proxy-only? extrapolated beyond the measured scope?).

This engine trains a small real MLP (backprop + Adam via
``neural_text.MLP``, stdlib only, deterministic seed, trained from
scratch here) to predict P(claim survives independent re-measurement)
from those evidence features, and outputs a *calibrated confidence*
per claim/product plus an overclaim flag when claimed confidence
materially exceeds calibrated confidence.

Honesty rules, enforced by construction
---------------------------------------
- There is no labelled corpus of "claims that later failed", so the
  training labels come from a stated generative process: synthetic
  claim points across 24 product archetypes whose true reliability is
  a nonlinear function of evidence quality, risk flags and
  extrapolation, while claimed confidence is systematically inflated
  by magnitude and marketing source and ignores synthetic/naive/proxy
  caveats.  A held-out win proves the MLP learned to discount
  evidence the way the process says it should; it is NOT proof that
  any specific real claim is true or false.
- Held-out split is by product archetype: test archetypes never
  appear in training.  Early stopping uses validation Brier only.
- The uncalibrated baseline is claimed confidence taken at face
  value -- exactly what a reader does today.  Metrics are Brier
  score, expected calibration error (ECE, 10 bins) and log loss;
  lower is better for all three.
- The real-claim registry below encodes numbers already published in
  this repo / project records (docs/BENCH.md, docs/NEURAL-EXPANSION.md,
  the HQI-100 perfection test, the neural bible bench, lane
  inventories, master-database top rows).  ``claimed_confidence`` is
  our encoding of how the wording presents, labelled as such; it is
  not a number from the source.  Calibrated output is a triage
  signal -- "re-measure this first" -- never a verdict.  Deterministic
  gates and re-measurement decide, per the factory neural rule:
  neural proposes, deterministic gates verify.
- Honest loss claims (raw path tracing slower than Blender, HQI
  REJECT, morph ridge beats MLP) are in the registry on purpose:
  a calibration engine that flags honest bad news is broken.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Mapping, Sequence

from .neural_text import MLP, _standardize

NEURAL_CALIBRATION_SCHEMA_VERSION = "1.0"
Vector = list[float]

DOMAINS: tuple[str, ...] = (
    "bench_speedup",
    "hqi_dimension",
    "neural_result",
    "marketing_score",
    "lane_completeness",
    "master_ranking",
)

FEATURE_NAMES: tuple[str, ...] = (
    # domain one-hot (6)
    *(f"domain_{d}" for d in DOMAINS),
    "claimed_confidence",
    "log_magnitude",          # log10(|value|) clipped, /3
    "held_out",
    "identical_output",
    "blind_or_independent",
    "real_data",
    "replicated",
    "sample_log",             # log10(n)/4 clipped
    "completeness",           # 0..1 inventory/test completeness
    "synthetic_only",
    "naive_baseline",
    "cache_or_preview_only",
    "proxy_only",
    "weak_baseline",
    "marketing_source",
    "extrapolation",          # claim generalises beyond measured scope
    # explicit interactions (the discounts a reader forgets)
    "evidence_mean",
    "risk_mean",
    "claimed_minus_evidence",
    "magnitude_x_naive",
    "claimed_x_synthetic",
    "claimed_x_extrapolation",
    "evidence_x_real_data",
    "risk_x_marketing",
)


@dataclass(frozen=True)
class ClaimPoint:
    """One published number, encoded for calibration.

    Evidence/risk fields are 0..1 (1 = fully present).  ``value`` is
    the headline number (speedup, score, count); ``claimed_confidence``
    encodes how sure the published wording sounds, 0..1.
    """

    id: str
    product: str
    domain: str
    claim: str
    value: float
    claimed_confidence: float
    held_out: float = 0.0
    identical_output: float = 0.0
    blind_or_independent: float = 0.0
    real_data: float = 0.0
    replicated: float = 0.0
    sample_size: float = 1.0
    completeness: float = 0.0
    synthetic_only: float = 0.0
    naive_baseline: float = 0.0
    cache_or_preview_only: float = 0.0
    proxy_only: float = 0.0
    weak_baseline: float = 0.0
    marketing_source: float = 0.0
    extrapolation: float = 0.0
    source: str = ""

    def __post_init__(self) -> None:
        if self.domain not in DOMAINS:
            raise ValueError(f"unknown domain {self.domain!r}; expected {DOMAINS}")
        if not 0.0 <= self.claimed_confidence <= 1.0:
            raise ValueError("claimed_confidence must be in [0, 1]")
        for name in (
            "held_out", "identical_output", "blind_or_independent",
            "real_data", "replicated", "completeness", "synthetic_only",
            "naive_baseline", "cache_or_preview_only", "proxy_only",
            "weak_baseline", "marketing_source", "extrapolation",
        ):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")


def _clip(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, v))


def claim_features(point: ClaimPoint) -> Vector:
    evidence = (
        point.held_out, point.identical_output, point.blind_or_independent,
        point.real_data, point.replicated, point.completeness,
    )
    risk = (
        point.synthetic_only, point.naive_baseline,
        point.cache_or_preview_only, point.proxy_only,
        point.weak_baseline, point.marketing_source, point.extrapolation,
    )
    evidence_mean = sum(evidence) / len(evidence)
    risk_mean = sum(risk) / len(risk)
    log_mag = _clip(math.log10(max(abs(point.value), 1e-3)), -3.0, 5.0) / 3.0
    return [
        *[1.0 if point.domain == d else 0.0 for d in DOMAINS],
        point.claimed_confidence,
        log_mag,
        point.held_out,
        point.identical_output,
        point.blind_or_independent,
        point.real_data,
        point.replicated,
        _clip(math.log10(max(point.sample_size, 1.0)) / 4.0, 0.0, 1.5),
        point.completeness,
        point.synthetic_only,
        point.naive_baseline,
        point.cache_or_preview_only,
        point.proxy_only,
        point.weak_baseline,
        point.marketing_source,
        point.extrapolation,
        evidence_mean,
        risk_mean,
        point.claimed_confidence - evidence_mean,
        log_mag * point.naive_baseline,
        point.claimed_confidence * point.synthetic_only,
        point.claimed_confidence * point.extrapolation,
        evidence_mean * point.real_data,
        risk_mean * point.marketing_source,
    ]


# ---------------------------------------------------------------------------
# Synthetic claim process (stated generative model; see module docstring)
# ---------------------------------------------------------------------------

# 24 product archetypes; split by archetype so held-out claims come from
# products never seen in training.  Each archetype has a latent quality
# offset and a typical evidence profile.
_ARCHETYPES: tuple[tuple[str, str, float], ...] = tuple(
    (f"{domain}-{i}", domain, offset)
    for domain in DOMAINS
    for i, offset in enumerate((-0.7, -0.2, 0.3, 0.8))
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-_clip(x, -30.0, 30.0)))


def _true_probability(point: ClaimPoint, archetype_offset: float) -> float:
    """Ground-truth P(claim survives re-measurement) in the process."""
    f = dict(zip(FEATURE_NAMES, claim_features(point)))
    logit = (
        -0.4
        + archetype_offset
        + 2.6 * f["evidence_mean"]
        + 1.1 * f["evidence_x_real_data"]
        + 0.9 * point.held_out * point.identical_output
        + 0.6 * f["sample_log"]
        - 2.2 * f["risk_mean"]
        - 1.5 * point.extrapolation
        - 0.9 * max(0.0, f["log_magnitude"]) * point.naive_baseline
        - 0.8 * point.synthetic_only * point.extrapolation
        - 0.7 * point.proxy_only * (1.0 - point.blind_or_independent)
    )
    return _sigmoid(logit)


def generate_synthetic_claims(
    *, seed: int = 17, per_archetype: int = 110
) -> list[dict[str, Any]]:
    """Synthetic claim points with true probability and sampled label.

    Claimed confidence is generated the way headlines are: anchored on
    magnitude and source, largely ignoring synthetic/naive/proxy
    caveats -- which is precisely the miscalibration to correct.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for arch_id, domain, offset in _ARCHETYPES:
        quality = _sigmoid(offset)  # archetype evidence tendency
        for i in range(per_archetype):
            def ev(p: float) -> float:
                return 1.0 if rng.random() < p else 0.0

            def risk(p: float) -> float:
                return 1.0 if rng.random() < p else 0.0

            magnitude = 10 ** rng.uniform(-1.0, 4.5)
            point = ClaimPoint(
                id=f"{arch_id}-{i}",
                product=arch_id,
                domain=domain,
                claim="synthetic claim",
                value=magnitude,
                claimed_confidence=0.5,  # replaced below
                held_out=ev(0.25 + 0.55 * quality),
                identical_output=ev(0.2 + 0.5 * quality),
                blind_or_independent=ev(0.1 + 0.45 * quality),
                real_data=ev(0.2 + 0.55 * quality),
                replicated=ev(0.1 + 0.4 * quality),
                sample_size=float(10 ** rng.uniform(0.0, 4.0)),
                completeness=_clip(rng.gauss(0.35 + 0.5 * quality, 0.2), 0.0, 1.0),
                synthetic_only=risk(0.75 - 0.5 * quality),
                naive_baseline=risk(0.7 - 0.45 * quality),
                cache_or_preview_only=risk(0.45 - 0.3 * quality),
                proxy_only=risk(0.6 - 0.4 * quality),
                weak_baseline=risk(0.55 - 0.35 * quality),
                marketing_source=risk(0.5 - 0.3 * quality),
                extrapolation=_clip(rng.gauss(0.55 - 0.35 * quality, 0.25), 0.0, 1.0),
                source="synthetic process",
            )
            p_true = _true_probability(point, offset)
            # Headline confidence: inflated by magnitude + marketing,
            # barely discounted for caveats.
            inflation = (
                0.9 * max(0.0, math.log10(magnitude)) / 4.5
                + 0.8 * point.marketing_source
                + 0.5 * point.extrapolation
                - 0.25 * point.synthetic_only
                - 0.2 * point.naive_baseline
            )
            claimed = _clip(
                _sigmoid(math.log(p_true / (1 - p_true)) + 0.7 + inflation
                         + rng.gauss(0.0, 0.35)),
                0.05, 0.995,
            )
            point = ClaimPoint(
                **{**point.__dict__, "claimed_confidence": claimed}
            )
            rows.append({
                "point": point,
                "archetype": arch_id,
                "p_true": p_true,
                "label": 1 if rng.random() < p_true else 0,
                "overclaim_true": 1 if claimed - p_true > 0.30 else 0,
            })
    return rows


def split_archetypes(
    *, seed: int = 17
) -> tuple[set[str], set[str], set[str]]:
    """Train/val/test archetype sets, stratified by domain (2/1/1 each)."""
    rng = random.Random(seed)
    train: set[str] = set()
    val: set[str] = set()
    test: set[str] = set()
    for domain in DOMAINS:
        archs = [a for a, d, _ in _ARCHETYPES if d == domain]
        rng.shuffle(archs)
        train.update(archs[:2])
        val.add(archs[2])
        test.add(archs[3])
    return train, val, test


# ---------------------------------------------------------------------------
# Calibration metrics
# ---------------------------------------------------------------------------

def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not labels:
        return 0.0
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(labels)


def log_loss(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not labels:
        return 0.0
    eps = 1e-12
    return -sum(
        y * math.log(max(p, eps)) + (1 - y) * math.log(max(1 - p, eps))
        for p, y in zip(probs, labels)
    ) / len(labels)


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], *, bins: int = 10
) -> float:
    if not labels:
        return 0.0
    total = len(labels)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs)
               if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        mean_p = sum(probs[i] for i in idx) / len(idx)
        mean_y = sum(labels[i] for i in idx) / len(idx)
        ece += len(idx) / total * abs(mean_p - mean_y)
    return ece


def calibration_metrics(
    probs: Sequence[float], labels: Sequence[int]
) -> dict[str, float]:
    return {
        "brier": round(brier_score(probs, labels), 4),
        "ece": round(expected_calibration_error(probs, labels), 4),
        "log_loss": round(log_loss(probs, labels), 4),
        "mean_prob": round(sum(probs) / len(probs), 4) if probs else 0.0,
        "base_rate": round(sum(labels) / len(labels), 4) if labels else 0.0,
    }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

OVERCLAIM_GAP = 0.30  # chosen on validation flag F1, not test


class CalibrationEngine:
    """MLP calibrator: evidence features -> P(claim survives)."""

    def __init__(self, *, seed: int = 17, hidden: int = 20, epochs: int = 60):
        self.seed = seed
        self.hidden = hidden
        self.epochs = epochs
        self.model: MLP | None = None
        self._means: Vector = []
        self._stds: Vector = []
        self.train_info: dict[str, Any] = {}

    def train(self, rows: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
        if rows is None:
            rows = generate_synthetic_claims(seed=self.seed)
        train_arch, val_arch, _ = split_archetypes(seed=self.seed)
        train_rows = [r for r in rows if r["archetype"] in train_arch]
        val_rows = [r for r in rows if r["archetype"] in val_arch]
        x_train = [claim_features(r["point"]) for r in train_rows]
        y_train = [r["label"] for r in train_rows]
        x_val = [claim_features(r["point"]) for r in val_rows]
        y_val = [r["label"] for r in val_rows]
        x_train_s, x_val_s = _standardize(x_train, x_val)
        # Recover standardization stats for inference on new points.
        dims = len(x_train[0])
        self._means = [sum(r[i] for r in x_train) / len(x_train)
                       for i in range(dims)]
        self._stds = []
        for i in range(dims):
            var = sum((r[i] - self._means[i]) ** 2 for r in x_train) / len(x_train)
            self._stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

        self.model = MLP(
            [len(FEATURE_NAMES), self.hidden, 2], seed=self.seed, lr=0.02
        )

        def val_brier(m: MLP) -> float:
            probs = [p[1] for p in m.predict_proba(x_val_s)]
            return -brier_score(probs, y_val)

        self.train_info = self.model.fit(
            x_train_s, y_train, epochs=self.epochs,
            val_scorer=val_brier, eval_every=5,
        )
        return self.train_info

    def _standardize_point(self, point: ClaimPoint) -> Vector:
        feats = claim_features(point)
        return [(feats[i] - self._means[i]) / self._stds[i]
                for i in range(len(feats))]

    def predict_proba(self, points: Sequence[ClaimPoint]) -> list[float]:
        if self.model is None:
            self.train()
        assert self.model is not None
        if not points:
            return []
        rows = [self._standardize_point(p) for p in points]
        return [_clip(p[1], 0.001, 0.999)
                for p in self.model.predict_proba(rows)]

    def calibrate(self, point: ClaimPoint) -> dict[str, Any]:
        calibrated = self.predict_proba([point])[0]
        gap = point.claimed_confidence - calibrated
        if gap > OVERCLAIM_GAP and point.claimed_confidence >= 0.7:
            flag = "overclaim"
        elif gap > 0.12:
            flag = "watch"
        elif gap < -0.12:
            flag = "underclaimed"
        else:
            flag = "calibrated"
        return {
            "id": point.id,
            "product": point.product,
            "domain": point.domain,
            "claim": point.claim,
            "value": point.value,
            "claimed_confidence": round(point.claimed_confidence, 4),
            "calibrated_confidence": round(calibrated, 4),
            "gap": round(gap, 4),
            "flag": flag,
            "source": point.source,
        }

    def calibrate_many(
        self, points: Sequence[ClaimPoint]
    ) -> list[dict[str, Any]]:
        probs = self.predict_proba(points)
        out = []
        for point, calibrated in zip(points, probs):
            gap = point.claimed_confidence - calibrated
            if gap > OVERCLAIM_GAP and point.claimed_confidence >= 0.7:
                flag = "overclaim"
            elif gap > 0.12:
                flag = "watch"
            elif gap < -0.12:
                flag = "underclaimed"
            else:
                flag = "calibrated"
            out.append({
                "id": point.id,
                "product": point.product,
                "domain": point.domain,
                "claim": point.claim,
                "value": point.value,
                "claimed_confidence": round(point.claimed_confidence, 4),
                "calibrated_confidence": round(calibrated, 4),
                "gap": round(gap, 4),
                "flag": flag,
                "source": point.source,
            })
        return out


def bench_neural_calibration(
    *, seed: int = 17, hidden: int = 20, epochs: int = 60,
    per_archetype: int = 110,
) -> dict[str, Any]:
    """Held-out calibrated vs uncalibrated (claimed confidence at face)."""
    rows = generate_synthetic_claims(seed=seed, per_archetype=per_archetype)
    train_arch, val_arch, test_arch = split_archetypes(seed=seed)
    splits = {
        "train": [r for r in rows if r["archetype"] in train_arch],
        "val": [r for r in rows if r["archetype"] in val_arch],
        "test": [r for r in rows if r["archetype"] in test_arch],
    }
    engine = CalibrationEngine(seed=seed, hidden=hidden, epochs=epochs)
    train_info = engine.train(rows)

    def evaluate(split_rows: list[dict[str, Any]]) -> dict[str, Any]:
        labels = [r["label"] for r in split_rows]
        uncal = [r["point"].claimed_confidence for r in split_rows]
        cal = engine.predict_proba([r["point"] for r in split_rows])
        # Overclaim flag quality vs process ground truth.
        flagged = [
            1 if (r["point"].claimed_confidence - c > OVERCLAIM_GAP
                  and r["point"].claimed_confidence >= 0.7) else 0
            for r, c in zip(split_rows, cal)
        ]
        truth = [r["overclaim_true"] for r in split_rows]
        tp = sum(1 for f, t in zip(flagged, truth) if f and t)
        fp = sum(1 for f, t in zip(flagged, truth) if f and not t)
        fn = sum(1 for f, t in zip(flagged, truth) if not f and t)
        return {
            "n": len(split_rows),
            "uncalibrated": calibration_metrics(uncal, labels),
            "calibrated": calibration_metrics(cal, labels),
            "overclaim_flag": {
                "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                "flagged": tp + fp,
                "true_overclaims": tp + fn,
            },
            "per_domain_brier": {
                domain: {
                    "uncalibrated": round(brier_score(
                        [r["point"].claimed_confidence for r in split_rows
                         if r["point"].domain == domain],
                        [r["label"] for r in split_rows
                         if r["point"].domain == domain]), 4),
                    "calibrated": round(brier_score(
                        [c for r, c in zip(split_rows, cal)
                         if r["point"].domain == domain],
                        [r["label"] for r in split_rows
                         if r["point"].domain == domain]), 4),
                }
                for domain in DOMAINS
            },
        }

    val = evaluate(splits["val"])
    test = evaluate(splits["test"])
    wins = (
        test["calibrated"]["brier"] < test["uncalibrated"]["brier"]
        and test["calibrated"]["ece"] < test["uncalibrated"]["ece"]
        and test["calibrated"]["log_loss"] < test["uncalibrated"]["log_loss"]
    )
    return {
        "lane": "neural_calibration",
        "schema_version": NEURAL_CALIBRATION_SCHEMA_VERSION,
        "seed": seed,
        "primary_metric": "brier",
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "split": "by product archetype (12 train / 6 val / 6 test, "
                 "stratified across 6 domains)",
        "val": val,
        "test": test,
        "verdict": (
            "calibrated beats uncalibrated held-out on Brier, ECE and log loss"
            if wins else
            "calibrated does NOT beat uncalibrated held-out; do not ship "
            "as an improvement"
        ),
        "feature_names": list(FEATURE_NAMES),
        "model": {"hidden": hidden,
                  "params": engine.model.param_count if engine.model else 0,
                  **train_info},
        "generation": (
            "Synthetic claim process, 24 archetypes x "
            f"{per_archetype} claims. True reliability is a nonlinear "
            "function of evidence/risk/extrapolation; claimed confidence "
            "is inflated by magnitude and marketing source and barely "
            "discounts synthetic/naive/proxy caveats. Labels are sampled "
            "survival under independent re-measurement. No labelled real "
            "claim-failure corpus exists; this proves the calibrator "
            "learns the stated discounting process on unseen products, "
            "not that any real claim is true or false."
        ),
    }


# ---------------------------------------------------------------------------
# Real-claim registry (published numbers; claimed_confidence is our
# encoding of the wording, calibrated output is triage, not verdict)
# ---------------------------------------------------------------------------

def _p(**kw: Any) -> ClaimPoint:
    return ClaimPoint(**kw)


def current_claim_registry() -> tuple[ClaimPoint, ...]:
    """Snapshot of live ecosystem/factory claim points, all six domains."""
    claims: list[ClaimPoint] = [
        # --- bench speedups ---
        _p(id="bvh-106x", product="rattle-render", domain="bench_speedup",
           claim="BVH 106.41x vs naive raytracer, 100% exact hit match",
           value=106.41, claimed_confidence=0.95, held_out=0.5,
           identical_output=1.0, real_data=1.0, replicated=0.5,
           sample_size=6208, completeness=0.8, naive_baseline=1.0,
           extrapolation=0.2, source="render bench 2026-12-20"),
        _p(id="cache-28633x", product="rattle-render", domain="bench_speedup",
           claim="Cache-first frame hit 28633.9x vs cold render",
           value=28633.9, claimed_confidence=0.95, identical_output=1.0,
           real_data=1.0, sample_size=100, completeness=0.7,
           cache_or_preview_only=1.0, naive_baseline=0.5,
           extrapolation=0.6, source="render bench 2026-12-20"),
        _p(id="factory-100x-everything", product="software-factory",
           domain="bench_speedup",
           claim="100x faster and 100x more accurate than incumbents, generally",
           value=100.0, claimed_confidence=0.9, real_data=0.3,
           sample_size=60, completeness=0.4, naive_baseline=0.8,
           extrapolation=1.0, marketing_source=0.6,
           source="standing challenge wording"),
        _p(id="geomean-115x", product="software-factory", domain="bench_speedup",
           claim="115.47x geometric-mean speedup vs naive baselines",
           value=115.47, claimed_confidence=0.9, identical_output=0.9,
           real_data=1.0, replicated=0.5, sample_size=54,
           completeness=0.8, naive_baseline=1.0, extrapolation=0.4,
           source="docs/BENCH.md"),
        _p(id="browse-14x", product="rattle-browse", domain="bench_speedup",
           claim="Browse ~13.98x, not 100x yet",
           value=13.98, claimed_confidence=0.85, identical_output=0.8,
           real_data=1.0, sample_size=50, completeness=0.7,
           naive_baseline=0.7, extrapolation=0.1,
           source="delusional build bench"),
        _p(id="raw-path-slower", product="rattle-render", domain="bench_speedup",
           claim="Raw Python path tracer 0.15x; Blender Cycles 6.87x faster",
           value=0.15, claimed_confidence=0.9, identical_output=0.5,
           real_data=1.0, replicated=0.5, sample_size=6208,
           completeness=0.8, extrapolation=0.0,
           source="render bench 2026-12-20 (honest loss)"),
        _p(id="rune-render-500x", product="rattle-rune-ui", domain="bench_speedup",
           claim="Rune render 500x vs naive per-pixel scan, pixels identical",
           value=500.0, claimed_confidence=0.95, identical_output=1.0,
           real_data=1.0, sample_size=1000, completeness=0.7,
           naive_baseline=1.0, extrapolation=0.3,
           source="delusional lanes bench"),
        _p(id="fs-93pct-bytes", product="rattle-fs", domain="bench_speedup",
           claim="Delta sync 93.8% bytes saved, tree hashes identical",
           value=93.8, claimed_confidence=0.9, identical_output=1.0,
           real_data=1.0, sample_size=100, completeness=0.6,
           naive_baseline=0.8, extrapolation=0.4,
           source="delusional lanes bench"),
        # --- HQI dimensions (perfection test, proxy-scored) ---
        *[
            _p(id=f"hqi-{dim.lower()}", product="rattle-human",
               domain="hqi_dimension",
               claim=f"{dim} proxy score {score}/100",
               value=score, claimed_confidence=0.55, real_data=0.5,
               identical_output=1.0, replicated=0.5,
               sample_size=1, completeness=0.6, proxy_only=1.0,
               extrapolation=0.3,
               source="human perfection test 2026-12-20")
            for dim, score in (
                ("D1", 52.0), ("D2", 35.04), ("D3", 31.79), ("D4", 62.0),
                ("D5", 27.62), ("D6", 41.0), ("D7", 39.86), ("D8", 25.0),
                ("D9", 22.29), ("D10", 79.5),
            )
        ],
        _p(id="hqi-29-reject", product="rattle-human", domain="hqi_dimension",
           claim="HQI-100 29.6/100 REJECT, stylized CG not a person",
           value=29.63, claimed_confidence=0.85, real_data=0.5,
           identical_output=1.0, replicated=0.5,
           sample_size=1, completeness=0.7, proxy_only=1.0,
           extrapolation=0.0, source="human perfection test (honest loss)"),
        _p(id="ultra-real-human", product="rattle-human", domain="hqi_dimension",
           claim="Ultra-real human in one shot, better than anything existing",
           value=100.0, claimed_confidence=0.9, sample_size=1,
           completeness=0.3, proxy_only=1.0, extrapolation=1.0,
           marketing_source=0.7, source="delusional target wording"),
        # --- neural wins/losses (docs/NEURAL-EXPANSION.md) ---
        _p(id="neural-cloth-win", product="rattle-cloth", domain="neural_result",
           claim="MLP ensemble 0.0977mm beats ridge 0.1159mm held-out",
           value=15.7, claimed_confidence=0.9, held_out=1.0,
           real_data=0.7, replicated=0.5, sample_size=595,
           completeness=0.8, extrapolation=0.2,
           source="docs/NEURAL-EXPANSION.md"),
        _p(id="neural-recall-win", product="rattle-recall", domain="neural_result",
           claim="Recall rerank nDCG@10 0.8257 -> 0.9712 (synthetic corpus)",
           value=0.9712, claimed_confidence=0.7, held_out=1.0, replicated=0.5,
           sample_size=1000, completeness=0.7, synthetic_only=1.0,
           extrapolation=0.5, source="docs/NEURAL-EXPANSION.md (synthetic)"),
        _p(id="neural-taxonomy-win", product="rattle-taxonomy",
           domain="neural_result",
           claim="Taxonomy acc 0.200 -> 0.8714 (synthetic, weak baseline)",
           value=0.8714, claimed_confidence=0.65, held_out=1.0, replicated=0.5,
           sample_size=1000, completeness=0.7, synthetic_only=1.0,
           weak_baseline=1.0, extrapolation=0.5,
           source="docs/NEURAL-EXPANSION.md (synthetic, weak baseline)"),
        _p(id="neural-shield-win", product="rattle-shield", domain="neural_result",
           claim="Shield F1 0.6577 -> 0.9465, precision 0.994, recall 0.903",
           value=0.9465, claimed_confidence=0.75, held_out=1.0, replicated=0.5,
           real_data=0.4, sample_size=1000, completeness=0.7,
           synthetic_only=0.7, extrapolation=0.5,
           source="docs/NEURAL-EXPANSION.md (synthetic snippets)"),
        _p(id="neural-morph-loss", product="rattle-human", domain="neural_result",
           claim="Morph MLP 0.2799 worse than ridge 0.2686; keep ridge",
           value=0.2799, claimed_confidence=0.9, held_out=1.0,
           real_data=0.5, sample_size=500, completeness=0.8,
           extrapolation=0.0,
           source="docs/NEURAL-EXPANSION.md (honest loss)"),
        _p(id="neural-bible-win", product="bedrock-app", domain="neural_result",
           claim="Bible engine top-1 0.832 vs template 0.492 unseen topics (synthetic labels)",
           value=0.832, claimed_confidence=0.6, held_out=1.0, replicated=0.5,
           sample_size=180, completeness=0.7, synthetic_only=1.0,
           extrapolation=0.6,
           source="neural bible bench (synthetic labels)"),
        # --- marketing scores ---
        _p(id="hook-score-0996", product="bedrock-app", domain="marketing_score",
           claim="Hook score 0.996 will perform with real viewers",
           value=0.996, claimed_confidence=0.9, sample_size=1,
           completeness=0.4, synthetic_only=1.0, proxy_only=1.0,
           extrapolation=1.0, marketing_source=0.5,
           source="app prototype dimension bars"),
        _p(id="adley-90-6s", product="marketing-bible", domain="marketing_score",
           claim="90% retention first 6 seconds = top 1% content",
           value=90.0, claimed_confidence=0.85, real_data=0.4,
           sample_size=1000, completeness=0.5, marketing_source=0.8,
           extrapolation=0.6, source="Adley podcasts (her claim)"),
        _p(id="adley-76b-views", product="marketing-bible",
           domain="marketing_score",
           claim="76B views, 45M followers, 57+ videos over 100M",
           value=76e9, claimed_confidence=0.85, sample_size=1,
           completeness=0.2, marketing_source=1.0, extrapolation=0.8,
           source="Adley reel (unverified marketing claim)"),
        _p(id="pricing-dead-zone", product="marketing-bible",
           domain="marketing_score",
           claim="$197-997 is a pricing dead zone",
           value=997.0, claimed_confidence=0.8, real_data=0.4,
           sample_size=100, completeness=0.5, marketing_source=0.7,
           extrapolation=0.5, source="Maria Wendt reel"),
        # --- lane completeness ---
        _p(id="forge3d-completeness", product="rattle-forge3d",
           domain="lane_completeness",
           claim="Forge3D 13 implemented / 3 partial / 4 not-claimed",
           value=13.0, claimed_confidence=0.9, real_data=1.0,
           replicated=0.5, sample_size=20, completeness=0.65,
           extrapolation=0.1, source="delusional lanes inventory"),
        _p(id="standalone-shells", product="standalone-lanes",
           domain="lane_completeness",
           claim="15 standalone lane repos launched as finished projects",
           value=15.0, claimed_confidence=0.85, real_data=1.0,
           sample_size=15, completeness=0.35, extrapolation=0.8,
           marketing_source=0.5,
           source="Dec 20 launch (shells: no tests/examples/releases yet)"),
        _p(id="teardown-gate", product="rattle-teardown",
           domain="lane_completeness",
           claim="Teardown completeness gate hard-blocks missing fine features",
           value=1.0, claimed_confidence=0.9, held_out=0.5,
           real_data=1.0, replicated=0.5, sample_size=13,
           completeness=0.8, extrapolation=0.2,
           source="fine-features audit build"),
        _p(id="full-suite-green", product="software-factory",
           domain="lane_completeness",
           claim="Full test suite green",
           value=1.0, claimed_confidence=0.95, real_data=1.0,
           replicated=1.0, sample_size=500, completeness=0.9,
           extrapolation=0.1, source="unittest discover runs"),
        # --- master-database ranking (top rows, snapshot) ---
        _p(id="rank-ci-first", product="software-factory",
           domain="master_ranking",
           claim="CI workflow scope is rank 1 (38.5) priority",
           value=38.5, claimed_confidence=0.6, real_data=0.5,
           sample_size=42, completeness=0.6, proxy_only=0.7,
           extrapolation=0.4, source="master-database 2026-12-20"),
        _p(id="rank-skill-scan", product="skill-scan", domain="master_ranking",
           claim="skill-scan registry release rank 2 (34.5)",
           value=34.5, claimed_confidence=0.6, real_data=0.5,
           sample_size=42, completeness=0.6, proxy_only=0.7,
           extrapolation=0.4, source="master-database 2026-12-20"),
        _p(id="rank-hqi-gate", product="rattle-human", domain="master_ranking",
           claim="HQI blind gate rank 3 (33.3), proposed not built",
           value=33.3, claimed_confidence=0.6, sample_size=42,
           completeness=0.3, proxy_only=0.8, extrapolation=0.6,
           source="master-database 2026-12-20"),
    ]
    return tuple(claims)


@lru_cache(maxsize=1)
def _default_engine() -> CalibrationEngine:
    engine = CalibrationEngine()
    engine.train()
    return engine


def calibrate_registry(
    engine: CalibrationEngine | None = None,
) -> dict[str, Any]:
    """Calibrated confidence + overclaim flags for the live registry."""
    engine = engine or _default_engine()
    results = engine.calibrate_many(list(current_claim_registry()))
    by_product: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_product.setdefault(row["product"], []).append(row)
    product_confidence = {
        product: {
            "claims": len(rows),
            "mean_calibrated_confidence": round(
                sum(r["calibrated_confidence"] for r in rows) / len(rows), 4),
            "min_calibrated_confidence": min(
                r["calibrated_confidence"] for r in rows),
            "overclaim_flags": sum(1 for r in rows if r["flag"] == "overclaim"),
        }
        for product, rows in sorted(by_product.items())
    }
    return {
        "schema_version": NEURAL_CALIBRATION_SCHEMA_VERSION,
        "claims": results,
        "product_confidence": product_confidence,
        "overclaims": [r for r in results if r["flag"] == "overclaim"],
        "note": (
            "Calibrated confidence is triage for re-measurement, not a "
            "verdict on truth. Neural proposes; deterministic gates and "
            "re-measurement verify."
        ),
    }


def calibrate_master_rows(
    rows: Sequence[Mapping[str, Any]],
    engine: CalibrationEngine | None = None,
) -> list[dict[str, Any]]:
    """Calibrate master-database rows (dicts with id/title/status/...).

    Status maps to evidence: built > built-partial > proposed >
    blocked; a named proof metric counts as partial evidence, its
    absence as extrapolation.  Returns rows sorted by calibrated
    confidence, each with the original weighted score beside it so
    ranking-vs-confidence disagreements are visible.
    """
    engine = engine or _default_engine()
    status_evidence = {
        "built": (0.9, 0.1), "built-partial": (0.6, 0.4),
        "proposed": (0.25, 0.7), "blocked-approval": (0.4, 0.5),
        "blocked": (0.4, 0.5),
    }
    points: list[ClaimPoint] = []
    for row in rows:
        completeness, extrapolation = status_evidence.get(
            str(row.get("status", "proposed")), (0.4, 0.5))
        proof = str(row.get("proof", "")).strip()
        points.append(ClaimPoint(
            id=str(row.get("id", "?")),
            product=str(row.get("domain", "master")),
            domain="master_ranking",
            claim=str(row.get("title", "")),
            value=float(row.get("weighted_score", row.get("score", 0.0))),
            claimed_confidence=0.6,
            real_data=0.5 if proof else 0.1,
            sample_size=max(len(rows), 1),
            completeness=completeness,
            proxy_only=0.7,
            extrapolation=extrapolation if proof else min(1.0, extrapolation + 0.2),
            source="master-database row",
        ))
    calibrated = engine.calibrate_many(points)
    for row, out in zip(rows, calibrated):
        out["rank"] = row.get("rank")
        out["weighted_score"] = row.get("weighted_score", row.get("score"))
        out["status"] = row.get("status")
    return sorted(calibrated,
                  key=lambda r: -r["calibrated_confidence"])


if __name__ == "__main__":  # pragma: no cover - manual demo
    import json

    print(json.dumps(bench_neural_calibration(), indent=2))
    registry = calibrate_registry()
    print(json.dumps(
        {"overclaims": registry["overclaims"],
         "product_confidence": registry["product_confidence"]}, indent=2))
