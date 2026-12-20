# Contract: rattle-multiview capture interface & 4D reconstruction contracts

## Attribution
- Clean-room Rattle Python 3.11+ stdlib implementation inspired by **4DAnyone: Create Anyone in 4D from a Casual Monocular Video** (Ant Research, arXiv:2608.20335, Apache-2.0). Zero third-party dependencies; no upstream source code copied.

## Requires
- effects: fs_read, fs_write
- Multi-view capture plan satisfies `views_per_layer > 0`, unique integer `layer_pitches` in `[-15, 45]` deg, `yaw_span` in `[1, 360]` deg, total views divisible by `VIEWS_PER_GROUP = 6`, and `external_reference_count` in `[0, 4]`.
- Calibrated camera serialization uses `camera_model == "OPENCV"` with unique non-negative camera IDs, positive finite pinhole intrinsics `K`, and proper SE(3) rigid extrinsics (`R^T R = I`, `det(R) = +1`, bottom row `[0, 0, 0, 1]`, `w2c @ c2w = I`).
- Dataset metadata restricts keys to `{"fps", "frames", "source_identity"}`, positive rational `fps`, contiguous ascending numeric frame stems, and 1:1 matching `images/<cam>/<frame>.png` and `fmasks/<cam>/<frame>.png` rasters matching camera `(width, height)`.
- Reconstruction recipes satisfy positive step/scale/voxel/bound constraints (`near < far`, `bounds[0] < bounds[1]`, valid `background_color` and `perceptual_compute_dtype`).

## Ensures
- C1 View & Camera Calibration: `CaptureViewPlan` and every OpenCV camera pass strict SE(3) and pinhole validation with exact sub-pixel equivalence to Rattle's Z-up renderer.
- C2 Dataset Integrity: atomic staging publish guarantees zero partial datasets; `validate_training_dataset` verifies full camera/frame/mask inventory and computes a deterministic SHA-256 dataset fingerprint.
- C3 Recipe & Resume Invariance: resuming an existing reconstruction permits changing only execution-only fields (`loader_workers`, `save_every`, `log_every`, `carve_chunk`, `checkpoint_steps`, `perceptual_weights`) and rejects conflicting algorithm/hyperparameter overrides.
- C4 Visual Hull Feasibility: pure-stdlib all-view visual-hull voxel carving intersects foreground silhouettes across all cameras and confirms at least 4 valid 3D hull points inside the calibrated bounding volume.
- C5 Cryptographic Receipt v2.0: constant-time SHA-256 / HMAC-SHA256 receipt verifies offline with explicit Apache-2.0 attribution.
- The total verdict predicate `multiview_recon_is_win` is mirrored identically in `rattle-multiview-lane/src/lib.rt`.

## Failure modes
- Non-divisible view count, duplicate/out-of-range pitches, or invalid external reference count: raises `MultiviewContractError`.
- Non-orthogonal camera rotation, `det(R) != +1`, mismatched `w2c`/`c2w`, or missing/resized frame masks: C1/C2 fail, verdict is `rejected`.
- Conflicting non-execution parameter override on resume: C3 fails, verdict is `rejected`.
- Empty/degenerate visual hull (`< 4` points): C4 fails, verdict is `rejected`.
- Tampered Receipt v2.0: C5 fails, `verify_multiview_receipt` returns `(False, errors)`.

## Assumptions
- Tier-0 stdlib capture renders calibrated multi-view RGB + foreground mask datasets via Rattle's pure-stdlib rasterizer; external Tier-1 video diffusion / 4DGS trainers can integrate through `MultiViewCaptureBackend` and the identical C1-C5 dataset/recipe contracts.
