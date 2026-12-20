# Contract: rattle-human photoreal human factory

## Requires
- effects: none
- Input is a photoreal human pack containing closed 3D mesh parts (`MeshPart`), a 65-bone humanoid `Skeleton`, 52 ARKit/FACS blendshape morph targets, garment meshes or measured cloth clipping telemetry, rendered visual proof PNGs (portrait and optional turnaround), and viewer/export artifacts.
- Verification runs exclusively on the Python 3.11+ standard library with zero third-party runtime dependencies and zero external network calls.
- Triangle budgets are positive finite integers (`200000` real-time default, `500000` hero ceiling).

## Ensures
- G1 Geometry: every closed mesh part (excluding `hair_card` parts) has zero non-manifold edges, strictly positive exact signed volume (100% outward winding), total triangle count in `(0, triangle_budget]`, and zero NaN, Inf, or zero-length normals or tangents.
- G2 Anatomy: head-to-body ratio lies in `[6.5, 8.5]`, bilateral symmetry error is strictly `< 0.002` m, and minimum ground contact `abs(z_min)` across body and footwear parts is `<= 0.002` m.
- G3 Rig & Cloth: skin weights are normalized (`|sum(w) - 1.0| < 1e-4`) over exact 65 bones with valid joint indices, all 52 `FACS_52_NAMES` morph targets are present with non-zero displacement (`> 1e-5`) and at least 10 expressions, and cloth interpenetration stays below `0.25%` protruding skin vertices with `<= 3.0` mm max poke-through.
- G4 Identity: at least 5 outfit variants match the primary body SHA-256 100% and round-trip serialization is bit-for-bit deterministic.
- G5 Visual Proof: every proof PNG/GLB passes anti-cheat file integrity validation, portrait foreground coverage lies in `[35%, 78%]` with `< 5%` top-row foreground (zero cropped head) and optional turnaround coverage in `[20%, 65%]`, BT.709 exposure keeps black clipping `< 2.0%`, white clipping `< 1.5%`, and RMS luminance contrast `>= 28.0`, both left and right eye boxes exhibit specular catchlights (`max_luma > 210` and local contrast `>= 45`), cheek/skin shading smoothness facet score stays `< 0.12`, and lit skin chromaticity stays within CIE2000 `delta_e <= 6.0` inside physiological human skin gamut.
- G6 Reference Match: when enabled, reference photo matching meets `landmark_rmse_iod <= 0.045` (or Tier-0 `silhouette_iou >= 0.65`) and `palette_delta_e <= 6.0`.
- G7 Security & Crypto: all HTML/SVG/document outputs contain zero external `http://` or `https://` URLs (`offline_safe`), and Receipt v2.0 (`tool="rattle-human-factory"`, `schema_version="2.0"`) verifies via constant-time SHA-256 and optional HMAC-SHA256 digest comparison with on-disk file re-hashing.
- The total verdict predicate is specified in Rattle (`rattle-human-lane/src/lib.rt`) as `human_pack_is_win` and mirrored identically in `software_factory/visual_gates.py`.
- Any failed gate emits a structured Loop Forge `FailurePacket` detailing gate, check, measured value, threshold, remediation, and counterexample.

## Failure modes
- Non-manifold edges, inverted winding (`signed_volume <= 0`), triangle budget overflow, or NaN/zero-length normals/tangents: G1 fails, verdict is `REJECT`.
- Out-of-range human proportions, asymmetry `>= 2` mm, or floating/sunk feet (`abs(z_min) > 2` mm): G2 fails, verdict is `REJECT`.
- Wrong bone count, unnormalized/out-of-range skin weights, missing/dead FACS blendshapes, `< 10` expressions, or cloth poke-through `>= 0.25%` / `> 3.0` mm: G3 fails, verdict is `REJECT`.
- Cross-outfit body hash drift or non-deterministic round-trip export: G4 fails, verdict is `REJECT`.
- Spoofed/corrupt PNG or GLB, cropped head or coverage out of bounds, clipped/flat exposure, missing eye catchlights, flat polygon faceting, or unnatural/off-target skin chromaticity: G5 fails, verdict is `REJECT`.
- Reference landmark/silhouette or palette mismatch when reference mode is enabled: G6 fails, verdict is `REJECT`.
- External CDN/network URL leak or tampered/invalid Receipt v2.0 hash/HMAC/file digest: G7 fails, verdict is `REJECT`.

## Assumptions
- Tier-0 visual proof uses pure Python stdlib PNG/PBR evaluation while Tier-1 offline raytraced renders (e.g., Cycles) are validated through the same quantitative pixel, geometry, and cryptographic gates.
- @assumed(review-by: 2027-01-20) Rattle `.rt` scaffold is not yet compiled by the research-preview toolchain; the Python mirror enforces the identical total predicate at runtime.
