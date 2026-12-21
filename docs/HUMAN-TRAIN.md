# Human training loop (2026-12-20)

Directive: "trained till human like 3d figure generated". This is the
queued loop: render -> score -> adjust -> repeat, with human eyes as
the final gate. It does **not** claim human-like or photoreal; the
figure remains HQI **REJECT** and the renders are the deliverable to
judge.

Code: `software_factory/human_train.py`, CLI `sf human train --out DIR
[--budget N] [--population N] [--seed N]`. Outputs in `--out`:
`checkpoint.json` (best params), `iterations.jsonl` (per-iteration
log), `baseline.png`, `best.png`.

## Method

- **Parameter vector (33)**: existing pipeline parameters only --
  build knobs (`subdiv_level`, `texture_res`, `groom_strands`,
  `xpbd_iterations`), `HumanDNA` face/skin/hair/camera fields,
  `PBRMaterial` fields (skin roughness/SSS, hair anisotropy),
  `LightRig` fields (key/fill/rim/exposure/shadow softness).
  DNA fields that are not wired into materials or textures (blush,
  t-zone oiliness, wrinkle depth -- verified by varying them and
  measuring identical pixels) are excluded rather than pretended to
  train.
- **Objective** (HQI points, every term logged per iteration):
  `HQI - cost - prior - pixel - overclaim`.
  - HQI is the structural proxy from `human_hqi.score_human_build`,
    evaluated on a freshly built figure every iteration.
  - Cost penalizes triangle/texture growth, because the proxy rewards
    density and unpenalized "training" degenerates into maxing every
    density knob.
  - Prior penalizes identity drift (melanin held tightest): changing
    who the figure is must not buy score.
  - Pixel guardrails come from a real 192x240 render every iteration:
    skin red-excess/saturation, foreground luma, skin coverage,
    highlight clipping, each with a stated target interval. A
    guardrail, not a photorealism measure. Full-size renders are
    baseline/best only; per-iteration full renders would dominate the
    budget (~2-4 s/evaluation as built) without adding scoring signal.
  - Overclaim feeds the candidate HQI through the neural calibration
    engine as a proxy-only claim point and penalizes the gap between
    implied and calibrated confidence.
- **Optimizer**: diagonal (separable) CMA-ES-lite, stdlib only,
  deterministic seed, plus elitist local probes and coordinate-ascent
  probes along the discrete build knobs (CMA mean drift alone is slow
  to cross subdiv/texture thresholds). Full covariance CMA in 33
  dimensions needs far more evaluations than this objective affords.
  Plateau early-stop, restarts from best on step collapse, best-params
  checkpoint JSON with round-trip validation.

## Baseline verification

The calibration registry records "HQI-100 29.6/100 REJECT" for the
perfection test. Under the perfection-test DNA with
`build_human_model` defaults (subdiv 1, texture 128, groom 1400) the
proxy measures **28.07 REJECT** (D9 21.7 binding, then D8 25.0,
D2 26.5); under the perfection test's own build settings (texture 64,
groom 600) it measures 26.40. A subdiv-3/texture-256 candidate in the
loop reached 29.60, so the registry number is in the range this
pipeline produces at higher density, but it is not reproduced at
default settings and should not be quoted as the default figure's
score.

## Run results

97 evaluations (seed 17, population 12, calibration on, 8m19s wall),
stop reason `budget`, no restarts. Best found at iteration 50;
9 evaluations were cache hits on revisited discrete neighbours.
Maximum HQI seen in any iteration: 29.66.

| | Baseline | Best | Change |
|---|---:|---:|---:|
| HQI-100 proxy | 28.07 REJECT | 29.17 REJECT | +1.10 |
| Objective | 26.57 | 27.58 | +1.01 |
| D1 geometry | 36.6 | 55.0 | +18.4 (subdiv 1 -> 3) |
| D9 perceptual (binding) | 21.7 | 22.1 | +0.4 |
| D8 identity | 25.0 | 25.0 | 0 (no parameter moves it) |
| D2 skin | 26.5 | 26.5 | 0 |
| D3 ocular/intraoral | 30.8 | 30.6 | -0.2 |
| D4 hair/groom | 62.0 (cap) | 62.0 (cap) | 0 |
| D5/D6/D7/D10 | 27.6/41.0/36.4/92.0 | same | 0 |
| Triangles | 102,996 | 169,704 | +65% |
| Pixel penalty | 0.35 | 0.04 | skin red-excess 59.9 -> 55.7 |
| Calibrated confidence | 0.090 | 0.092 | claimed 0.318 -> 0.331, gap penalized |

Best parameters moved mostly where the proxy can see: subdiv 3,
groom 1400 -> 1141 strands (D4 was already at its cap), hair
anisotropy 0.25 -> 0.51, hemoglobin 0.22 -> 0.185, fill light
0.95 -> 1.30, key 3.2 -> 2.78. Identity parameters stayed near
baseline under the prior (melanin 0.25 -> 0.246).

Visual assessment (baseline vs best renders, judged by eye): the best
is barely distinguishable -- slightly smoother forehead (less
faceting), slightly less orange-red chin/neck, marginally thicker
brows. It still reads as stylized CG, not a person: bulging cartoon
eyes with visible sclera rings, painted-on brows, a flat under-modelled
nose, tube lips, strand hair with scalp gaps at the hairline over a
helmet silhouette, an oversized smooth forehead/cheek mass, no visible
ears, and a slab shirt collar. The +1.10 HQI is real under the proxy
(mostly D1 density) and nearly invisible to the eye. That gap is the
finding: parameter tuning has hit its ceiling; the remaining distance
to human-like is geometry, detail parts, texture evidence, and
perceptual measurement, listed below.

## Binding constraints (why this cannot reach human-like by tuning)

- **D9 (perceptual, ~22) and D8 (identity, 25)** are the binding
  dimensions and no parameter in the vector moves them: D9 is derived
  from the weakest core dimension and capped at 40 without blind-test
  evidence; D8 is capped at 38 without a reference-identity
  comparison. Parameter tuning cannot manufacture that evidence.
- **D5 garment (~28), D6 articulation (41), D3 ocular/intraoral
  (~31)**: no tongue/gums/caruncle/tear-meniscus parts, no pose
  correctives, garment shells without seam/collar detail parts. These
  need new geometry/systems, not knob values.
- **D2 skin (~26-35)**: proxy credit is mostly texture resolution;
  real pore-level detail needs 4K-class maps and measured skin
  DeltaE, neither of which tuning creates.
- The face itself -- proportions, eye placement, lip/mouth
  construction, hair silhouette -- is only weakly parameterized. The
  prior term deliberately prevents the optimizer from distorting
  identity parameters to chase proxy points, so visual gains here are
  density, groom, texture, material, and lighting only.

## Next mountains

1. Intraoral/ocular detail parts (tongue, gums, caruncle, tear
   meniscus) and finger/nail/nostril detail -- unlocks D1/D3 credit
   that density cannot.
2. Pose correctives / wrinkle morphs for D6; garment seam/collar/cuff
   parts and drape measurement for D5.
3. 4K skin map set with pore PSD + relight DeltaE measurement (D2/D7
   evidence), identity cosine vs a reference (D8), and a blind 2AFC
   HumanBench (D9) -- the only route past the proxy caps.
4. Wire the dead DNA fields (blush, oiliness, wrinkle, pore scale)
   into materials/textures, then add them to the training vector.
5. A perceptual objective (reference-image LPIPS/identity embedding)
   once a reference exists; until then human judgement of the renders
   is the gate, exactly as directed.
