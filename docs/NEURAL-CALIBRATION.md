# Neural calibration engine (2026-12-20)

Question: can one MLP calibrate every claim point in the Rattle
ecosystem / software factory — bench speedups, HQI dimensions, neural
wins/losses, marketing scores, lane completeness, master-database
ranking — outputting calibrated confidence per claim/product and
flagging overclaim?

Code: `software_factory/neural_calibration.py`
(`ClaimPoint`, `CalibrationEngine`, `bench_neural_calibration`,
`current_claim_registry`, `calibrate_registry`,
`calibrate_master_rows`). Stdlib only, MLP trained from scratch
(backprop + Adam via `neural_text.MLP`, deterministic seed).

## Held-out proof vs uncalibrated

Uncalibrated = claimed confidence taken at face value (what a reader
does today). Split by product archetype (12 train / 6 val / 6 test,
stratified across the six domains); early stopping on validation
Brier; overclaim gap threshold chosen on validation flag F1.

| Split | Metric | Uncalibrated | Calibrated |
|---|---|---:|---:|
| test (n=660) | Brier | 0.2101 | **0.1673** |
| test | ECE (10 bins) | 0.1952 | **0.0388** |
| test | log loss | 0.6218 | **0.5099** |
| val (n=660) | Brier | 0.2121 | **0.1645** |
| val | ECE | 0.1837 | **0.0450** |

Overclaim flag (claimed − calibrated > 0.30, claimed ≥ 0.7) vs
process ground truth (claimed − true > 0.30): test precision 0.45,
recall 0.51. Useful triage, not a verdict.

Per-domain test Brier: calibrated wins 5 of 6 domains; bench_speedup
is the honest exception (0.142 calibrated vs 0.112 uncalibrated) —
speedup headlines in the process were already comparatively honest.

## Honesty limits

- No labelled corpus of real claims that later failed exists. Labels
  come from a stated synthetic process: true reliability is a
  nonlinear function of evidence (held-out, identical output,
  blind/independent, real data, replication, completeness) minus
  risk (synthetic-only, naive/weak baseline, cache/preview-only,
  proxy-only, marketing source, extrapolation), while claimed
  confidence is inflated by magnitude and marketing source and barely
  discounts caveats. The win proves the MLP learns that discounting
  on unseen products; it does not prove any real claim true/false.
- Registry `claimed_confidence` is our encoding of how published
  wording presents, not a source number. Calibrated confidence is
  re-measurement triage. Neural proposes; deterministic gates and
  re-measurement verify.
- Real calibration requires logging claims now and scoring them when
  re-measured (blind HQI, real engagement, registry installs, CI).
  Until then, treat every calibrated number as provisional.

## Registry snapshot (triage, not verdict)

Flagged overclaim: cache-first 28633.9x headline (scope it as
cache-hit only), "100x everything" general claim, ultra-real human
one-shot, hook score 0.996 as real performance, Adley 90%/6s and
76B views as facts, pricing dead zone as law, standalone lane repos
as finished projects. Watch: geomean 115x, Rune 500x, FS bytes,
synthetic neural wins, Forge3D completeness, teardown gate, master
ranking top rows. Not flagged: honest losses (raw path tracing
slower than Blender, HQI 29.6 REJECT, morph ridge win), BVH 106x
identical-output, Browse 14x, cloth neural win, full suite green.
