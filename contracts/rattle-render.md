# Contract: rattle-render pure-stdlib BVH path tracer & denoiser

## Requires
- effects: none
- Input is a closed 3D human/mesh scene (`MeshPart` list), optional 3D `HairStrand` curves, physically-based `PBRMaterial` map, calibrated `CameraSpec`, `LightRig`, and `PathTraceConfig`.
- Rendering, BVH construction/traversal, HDRI 2D CDF importance sampling, À-Trous denoising, progressive preview, and content-addressed scene caching run exclusively on the Python 3.11+ standard library with zero third-party runtime dependencies and zero network calls.
- Optional Tier-1 Blender Cycles delegation runs strictly across an isolated subprocess boundary (`render_with_blender_cycles`) and never fabricates timings when Blender is absent.

## Ensures
- R1 BVH Exactness & Speedup: 8-bin SAH `RenderBVH` over triangles and 3D tapered hair curve segments matches the O(N) unaccelerated reference tracer (`trace_closest_naive`) on 100% of test rays (`|t_bvh - t_naive| < 1e-5` and identical primitive ID) while achieving `>= 5.0x` ray-query speedup on multi-thousand-primitive scenes.
- R2 Physically-Based Transport: Monte Carlo path tracer evaluates Next Event Estimation (jittered studio area lights + 2D CDF importance-sampled equirectangular HDRI with MIS), Christensen-Burley wavelength-dependent SSS skin, Marschner/Kajiya-Kay dual-lobe hair BSDF on 3D curve primitives, refractive cornea catchlights, multi-bounce GI with Russian Roulette, and Stephen Hill fitted ACES Filmic tone mapping.
- R3 Feature-Guided Denoising: Joint-bilateral À-Trous wavelet denoiser guided by albedo, world normal, depth, and foreground mask AOVs reduces high-frequency Monte Carlo noise (`snr_gain_db > 0.0`) without bleeding across silhouettes or erasing eye catchlights.
- R4 GPU-Style Tiled Parallel Determinism: Center-out spiral tile scheduling across `workers >= 1` produces bit-for-bit identical RGBA output (`sha256(workers=1) == sha256(workers=N)`).
- R5 Incremental Progressive Preview: Coarse-to-fine progressive rendering emits a fast Pass-0 preview before full-resolution denoised refinement while reusing a single compiled BVH & HDRI.
- R6 Cache-First Scene Graph: Content-addressed SHA-256 `SceneGraph` reuses compiled BVH/HDRI at 0 ms rebuild cost across camera/lighting changes and serves identical frames from cache in sub-millisecond time.
- R7 Receipts & Honest Benchmarks: Every run emits a canonical Receipt v2.0 (`tool="rattle-render"`, `schema_version="2.0"`) verified offline via constant-time SHA-256/HMAC comparison and on-disk PNG anti-cheat validation, governed by `rattle-render/src/lib.rt::rattle_render_is_win`.

## Failure modes
- BVH ray mismatch against naive O(N) tracer or speedup below 5.0x: R1 fails, verdict is `rejected`.
- Non-positive denoiser SNR gain or corrupted AOVs: R3 fails, verdict is `rejected`.
- Worker-count-dependent nondeterminism between 1-core and N-core tiled renders: R4 fails, verdict is `rejected`.
- Broken cache invalidation or missing BVH/frame cache hits: R6 fails, verdict is `rejected`.
- Tampered Receipt v2.0, invalid PNG header, or fabricated Blender measurement: R7 fails, verdict is `rejected`.

## Assumptions
- Pure-Python stdlib cannot beat compiled C++/SIMD/GPU Blender Cycles on raw high-SPP 4K ray throughput; Rattle Render wins on algorithmic BVH speedup vs naive tracers, zero-install instant progressive preview, cache-first scene reuse, and cryptographic receipts.
- @assumed(review-by: 2027-01-20) Rattle `.rt` scaffold is not yet compiled by the research-preview toolchain; `software_factory.rattle_render.rattle_render_is_win` enforces the identical total predicate at runtime.
