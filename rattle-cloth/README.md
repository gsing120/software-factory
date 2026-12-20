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
- Learned-correction interface: deterministic ridge regression fitted from
  this simulator's own coarse-vs-fine samples. It is not a neural network
  and has no pretrained weights; reports say so explicitly.
- `bench_cloth()` measures the sparse constraint-list solver against a naive
  O(n^2) all-pairs constraint-discovery solver with identical math, checking
  positions and energy match before reporting any speedup.

Python entry point: `software_factory.cloth` (`demo_cloth`, `bench_cloth`,
`make_grid_cloth`, `make_soft_body_box`, `make_two_panel_garment`,
`LearnedCorrector`, `run_replay`, `completeness_inventory`).
