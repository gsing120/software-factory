# Neural expansion audit (2026-12-20)

Question: can small MLPs trained from scratch (stdlib backprop/Adam, no
pretrained weights, no external data) beat the current deterministic
baselines in each factory lane? Measured held-out, hyperparameters chosen
on train/validation only. Synthetic labelled data where noted — wins on
synthetic data prove the mechanism, not real-world accuracy.

## Built and measured

| Lane | Task | Baseline held-out | Neural held-out | Verdict |
|---|---|---|---|---|
| Cloth | centroid correction vs fine XPBD | ridge 0.1159 mm RMSE | bagged MLP ensemble 0.0977 mm (−15.7% vs ridge, −98.0% vs coarse-only 4.97 mm) | **neural wins** |
| Recall | rerank top-50 candidates | nDCG@10 0.8257 | 0.9712 | **neural wins** (synthetic corpus) |
| Decay | keep/evict retention | F1 0.8385, acc 0.8133 | F1 0.9208, acc 0.9178 | **neural wins** (synthetic) |
| Taxonomy | style classification, 14 classes | acc 0.200 | acc 0.8714 | **neural wins** (synthetic; baseline weak) |
| Fastlane | hotspot prediction | F1 0.5085 (loop-count rule) | F1 0.7671 | **neural wins** (synthetic latent-cost labels) |
| Shield | false-positive filter on findings | F1 0.6577 (keep all), precision 0.49 | F1 0.9465, precision 0.994, recall 0.903 | **neural wins** (synthetic snippets, real Shield findings) |
| Render | patch denoising | box blur RMSE 0.0692, PSNR 23.19 dB | MLP RMSE 0.0533, PSNR 25.47 dB (+2.27 dB) | **neural wins** (synthetic patches) |
| Human morph | coefficient fitting from landmarks | ridge RMSE 0.2686 | MLP RMSE 0.2799 (+4.2% worse) | **neural does NOT help** — forward model is near-linear, ridge is the right tool |

Cloth detail: the original MLP lost to ridge (0.296 vs 0.191 mm) because
(1) weight decay 0.08 was ~400x too strong for the batch-scaled gradient,
(2) 54 training samples starved 451 parameters. Fixes: decay 2e-4,
expanded training grid (595 samples, held-out winds still disjoint),
bagged 3-MLP ensemble (single MLP 0.1254 mm still loses to ridge;
ensemble 0.0977 mm wins). Cost honesty: sample collection + training
break-even rose to ~505 scenarios (was ~40); inference speedup vs fine
XPBD 7.40x unchanged.

Code: `software_factory/cloth.py` (`EnsembleCorrector`,
`bench_neural_corrector`), `neural_text.py` (recall/decay/taxonomy),
`neural_code.py` (fastlane/shield), `neural_vision.py` (denoise/morph).
Each bench returns baseline vs neural metrics + mechanical verdict.

## Audited, neural NOT recommended

Deterministic lanes where correctness/security is the product — a learned
model would weaken the guarantee, not strengthen it:

- **Sandbox, Rattle FS, Loops, Anything, Teardown, Combine, gates/bans,
  proof/receipts, spine/router**: contracts, isolation, hashing, merge and
  verdict logic must stay exact and auditable. Neural verdicts would break
  the proof-carrying premise.
- **Mesh/Forge3D geometry, rigging, subdiv**: watertightness/volume are
  exact invariants; learned approximation adds error where none is allowed.
  (Neural *proposal* of parameters, verified by exact gates, is a future
  option — proposal only, never verdict.)
- **Browse**: extraction is structural; injection stripping is a security
  boundary and stays deterministic. A learned relevance ranker over
  extracted links is possible later, low value now.
- **Rune UI layout**: layout is constraint solving, exact. Learned
  aesthetic scoring could advise, not decide.
- **Scene**: generation is template/DSL-driven; taxonomy neural classifier
  already covers the style-judgment part.
- **Trace/doctor/ecosystem**: aggregation and reporting, no prediction
  problem to learn.
- **Human morph fitting**: measured above — ridge wins, keep ridge.
  Neural may help later for nonlinear pose/expression fitting, unproven.

## Rules for neural in the factory

1. Neural proposes/predicts; deterministic gates verify. Never a neural
   verdict on security, contracts, or receipts.
2. Every neural lane ships a held-out bench vs the deterministic baseline
   with a mechanical verdict field. If it doesn't beat baseline, say so
   (morph) and don't ship it as an improvement.
3. Synthetic-data wins are labelled synthetic. Real-data validation is
   required before claiming real-world accuracy (especially shield
   precision/recall tradeoff: recall 1.00 -> 0.90 must be a conscious
   product choice, since dropped findings are missed vulnerabilities).
4. Training cost is reported with break-even, not hidden (cloth).
