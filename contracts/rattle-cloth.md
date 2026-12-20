# Contract: rattle-cloth XPBD cloth and soft-body simulation

## Requires
- effects: none (pure in-process computation; no filesystem, network, or subprocess access)
- Python 3.11+ standard library only with zero third-party runtime dependencies.
- Inspiration only from NeDO (Neural Deformable Optimizer, upstream `zhojyu/nedo`, Apache-2.0): no NeDO code, checkpoints, weights, or training data are copied or bundled, and non-MIT/Apache derivative code is never used.
- Simulation parameters are validated under default deny: positive spacing, mass, radius, and timestep; finite vectors; constraint indices in range; friction within [0, 1]; substeps and iterations at least 1.
- The learned corrector is a real small MLP neural network (tanh hidden layer, Adam backpropagation, pure stdlib) trained from scratch on this simulator's own coarse-vs-fine samples; `is_neural_network` is true, and no pretrained weights or external training data exist. Ridge regression is retained only as a bench baseline.

## Ensures
- XPBD distance constraints (structural, shear, bend, seam, edge) use compliance-scaled Lagrange multiplier updates, so stiffness is timestep-independent in the XPBD sense and pinned particles never move.
- Gravity, wind acceleration with deterministic sinusoidal gusts, sphere and plane collision projection, and contact friction damping are applied every substep; after a step, current collider penetration is zero within floating-point tolerance.
- Closed soft bodies (subdivided box, lat-long sphere) preserve enclosed volume through an XPBD volume constraint whose gradient follows the divergence theorem; volume error stays within the declared budget in the demo drop test.
- Garment pattern pieces assemble into one system joined by seam constraints, stitching mismatched-resolution edges by nearest edge parameter deterministically.
- Drape metrics report mean/max/p95 strain, bend strain, wrinkle angle between adjacent triangle normals, bounding box, sag, contact count, penetration, and volume error for every simulated system.
- Deterministic replay rebuilds a scene from its spec and reproduces the identical SHA-256 positions hash; every report carries a canonical offline-verifiable SHA-256 receipt (optional HMAC-SHA256) checked with constant-time `hmac.compare_digest`, and tampered receipts are rejected.
- The benchmark compares the sparse constraint-list solver against a naive O(n^2) all-pairs constraint-discovery solver running identical XPBD math in identical application order, and requires identical-ish positions (max diff at most 1e-9) plus an energy check before any speedup is reported.
- The neural bench reports held-out-wind centroid RMSE for coarse XPBD only vs coarse+ridge vs coarse+MLP and coarse+MLP vs fine-solver wall time, with sample-collection/training cost and amortized break-even stated; the completeness inventory lists implemented vs missing-by-design features (pretrained weights, GPU execution, self-collision, tearing, mesh colliders) without inflating either side.
- The verdict core is written in Rattle (`rattle-cloth/src/lib.rt`) and mirrored by the Python harness (`cloth_is_win`).

## Failure modes
- Invalid parameters (non-positive spacing or mass, out-of-range constraint index, unknown pin mode, seam referencing an unknown piece, duplicate pattern piece names): raises `ValueError` immediately under default deny.
- Fitting a corrector with no samples, mismatched feature dimensions, or predicting before fitting: raises `ValueError`.
- Receipt payload digest or HMAC signature mismatch: `verify_cloth_receipt` returns `(False, errors)` and rejects the artifact.
- Replay hash mismatch, strain above budget, residual penetration above one milliunit, or volume error above budget: verdict evaluates to `"rejected"`.

## Assumptions
- XPBD with more substeps and one iteration per substep is preferred over many iterations at large timesteps, following the small-steps XPBD formulation.
- Wind is modelled as a uniform acceleration with a deterministic gust, not per-triangle aerodynamic pressure; sphere and plane colliders cover the demo scenes, mesh colliders are out of scope.
- The MLP corrects only the coarse solver's centroid toward the fine solver's; per-particle shape still comes from coarse XPBD, so this is not a claim of full neural cloth simulation quality, and whether it beats the ridge baseline is reported from the held-out bench, not assumed.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
