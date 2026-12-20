# Contract: rattle-head-morph parametric head sliders, semantic sampling & photo-fit

## Attribution
- Clean-room Rattle Python 3.11+ stdlib implementation inspired by **GNM: Generative aNthropometric Model** (Google LLC, arXiv:2607.23687, Apache-2.0). Zero third-party dependencies; no upstream source code or weights copied.

## Requires
- effects: none
- Identity sliders remain bounded within `[-3.0, +3.0]` sigma across all 26 named craniofacial/eye/nose/mouth/ear parameters (`IDENTITY_SLIDER_SPECS`).
- Expression weights remain bounded in `[0.0, 1.0]` over the 52 FACS channels (`FACS_52_NAMES`) and map bijectively/consistently to the 68 OpenXR facial blendshape channels (`OPENXR_68_NAMES`).
- Semantic sampling accepts any of the 20 `RattleExpressionClass` labels, 3 `RattlePresentationClass` axes, and 6 `RattleAncestryPalette` priors with positive sample counts and non-negative finite blend weights with strictly positive sum.
- Photo-fit requests supply at least one readable PNG observation matching the requested `PhotoFitScenario` (`single_person_image` requires exactly 1 observation; unordered image scenarios disable temporal loss terms).

## Ensures
- Morph edits preserve mesh triangle topology and outward winding while mapping bidirectionally to `HumanDNA`.
- Mari/OpenUSD UDIM layout assigns disjoint head surface regions onto tiles `1001..1007` (`SKIN`, `LEFT_EYE_INTERIOR`, `LEFT_EYE_EXTERIOR`, `RIGHT_EYE_INTERIOR`, `RIGHT_EYE_EXTERIOR`, `TEETH_AND_GUMS`, `TONGUE`).
- Semantic samplers (`RattleExpressionSampler`, `RattleIdentitySampler`) are 100% deterministic for a given `seed` and validate custom JSON MLP decoders for shape, finiteness, and supported activations (`relu`, `linear`).
- `RattlePhotoFitter.fit` executes the multi-stage schedule with 5% warmup-cosine step decay, enforces scenario sharing rules (`PER_PERSON` identity across same-person multi-image / video runs), and emits a constant-time SHA-256 / HMAC-SHA256 Receipt v2.0.
- The total verdict predicate `head_morph_fit_is_win` is mirrored identically in `rattle-head-morph-lane/src/lib.rt`.

## Failure modes
- Out-of-range slider values or NaN/Inf inputs: clamped or rejected before mesh deformation.
- Empty/negative/zero-sum blend weights or unknown semantic class: raises `ValueError`.
- Corrupt/missing observation PNG or scenario cardinality mismatch: fails closed with `verdict="rejected"`.
- Tampered Receipt v2.0 digest or signature: `verify_head_morph_receipt` returns `(False, errors)`.

## Assumptions
- Tier-0 stdlib photo-fit uses deterministic silhouette + CIE2000 skin chromophore inversion; external Tier-1 dense landmark/mesh regressors can attach via the `PhotoFitBackend` protocol without introducing runtime dependencies.
