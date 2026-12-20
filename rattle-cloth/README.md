# rattle-cloth

XPBD cloth and soft-body simulation for the factory, written around a Rattle
contract (`contracts/rattle-cloth.md`, verdict core in `rattle-cloth/src/lib.rt`).

Inspiration only: NeDO (Neural Deformable Optimizer, upstream `zhojyu/nedo`,
Apache-2.0) showed a learned solver deforming cloth and soft bodies
interactively. No NeDO code, checkpoints, weights, or data are copied or
bundled here; this is an independent stdlib-only XPBD implementation.

- Particles with structural/shear/bend/seam distance constraints, gravity,
  wind with deterministic gusts, sphere/plane collision, pinning.
- Soft-body volume preservation (subdivided box, lat-long sphere).
- Garment pattern pieces joined by seams, drape metrics, deterministic
  replay with SHA-256 receipts.
- Learned corrector: a real small MLP neural network (tanh hidden layer,
  Adam backpropagation, pure stdlib) trained from scratch on this
  simulator's own coarse-vs-fine samples. No pretrained weights, no
  external data. `bench_neural_corrector()` proves on held-out winds
  whether it helps vs coarse XPBD alone (and vs a ridge baseline).
- `bench_cloth()` measures the sparse constraint-list solver against a naive
  O(n^2) all-pairs constraint-discovery solver with identical math, checking
  positions and energy match before reporting any speedup.

Python entry point: `software_factory.cloth` (`demo_cloth`, `bench_cloth`,
`make_grid_cloth`, `make_soft_body_box`, `make_two_panel_garment`,
`LearnedCorrector`, `bench_neural_corrector`, `run_replay`,
`completeness_inventory`).
