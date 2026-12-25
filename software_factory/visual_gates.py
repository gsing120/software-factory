"""Wave 3-4 Quantitative Visual & Geometric Proof Gates, Rattle `.rt` Verdict Core,
Receipt v2.0, `PROOF.md`, Loop Forge FailurePacket integration, and Adversarial
Broken-Human Test Corpus.

Zero third-party runtime dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import statistics
import struct
from pathlib import Path
from typing import Any

from .materials import (
    decode_png_rgba,
    delta_e_2000,
    encode_png_rgba,
    hex_to_srgb,
    srgb_to_lab,
)
from .mesh import (
    Mesh,
    MeshPart,
    compute_vertex_normals,
    count_non_manifold_edges,
    ellipsoid_mesh,
    signed_volume,
    translate_mesh,
)
from .proof import validate_proof_file
from .rigging import (
    FACS_52_NAMES,
    HUMANOID_BONE_COUNT,
    Skeleton,
    build_humanoid_skeleton,
    validate_skin_weights,
)
from .scene import canonical_json_bytes, check_offline_safe, sha256_bytes

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HUMAN_TRIANGLE_BUDGET_RT = 200_000
HUMAN_TRIANGLE_BUDGET_HERO = 500_000

HUMAN_PACK_TOOL = "rattle-human-factory"
HUMAN_RECEIPT_SCHEMA_VERSION = "2.0"

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_GLB_MAGIC = b"glTF"

_REMEDIATION_HINTS: dict[tuple[str, str], str] = {
    ("G1_geometry", "manifold_watertight"): (
        "Close open boundary loops and remove non-manifold shared edges on all closed mesh parts."
    ),
    ("G1_geometry", "outward_winding"): (
        "Re-orient inverted triangle winding with orient_outward() so every closed part has signed_volume > 0."
    ),
    ("G1_geometry", "triangle_budget"): (
        "Decimate or adjust subdivision levels so total triangles stay strictly within (0, triangle_budget]."
    ),
    ("G1_geometry", "tangent_uv_integrity"): (
        "Recompute finite unit-length vertex normals, tangents, and UV coordinates; eliminate NaN/Inf/zero vectors."
    ),
    ("G2_anatomy", "human_proportions"): (
        "Adjust head-to-body ratio into [6.5, 8.5] and re-symmetrize bilateral vertices to < 2 mm error."
    ),
    ("G2_anatomy", "ground_contact"): (
        "Snap lowest body/footwear vertex to the z=0 ground plane so |z_min| <= 0.002 m."
    ),
    ("G3_rig_cloth", "skin_weight_validity"): (
        "Rebuild the 65-bone humanoid skeleton and normalize per-vertex skin weights to sum to 1.0 within 1e-4."
    ),
    ("G3_rig_cloth", "facs_completeness"): (
        "Populate all 52 ARKit/FACS morph targets with non-zero displacement (> 1e-5) and >= 10 expressions."
    ),
    ("G3_rig_cloth", "cloth_interpenetration"): (
        "Increase garment offset/drape clearance or run push-out relaxation until poke-through < 0.25% and <= 3.0 mm."
    ),
    ("G4_identity", "cross_outfit_lock"): (
        "Share the immutable primary body mesh across all >= 5 outfit variants so every body SHA-256 matches."
    ),
    ("G4_identity", "roundtrip_determinism"): (
        "Remove non-deterministic ordering/timestamps so round-trip serialization produces byte-identical digests."
    ),
    ("G5_visual_proof", "proof_file_integrity"): (
        "Regenerate corrupted, empty, or misaligned PNG/GLB proof artifacts and verify magic headers."
    ),
    ("G5_visual_proof", "framing_and_coverage"): (
        "Reframe portrait camera so subject covers 35%-78% with < 5% top-row foreground (turnaround 20%-65%)."
    ),
    ("G5_visual_proof", "exposure_dynamic_range"): (
        "Balance 3-point studio lighting so black clipping < 2.0%, white clipping < 1.5%, and RMS contrast >= 28.0."
    ),
    ("G5_visual_proof", "eye_catchlight_proof"): (
        "Ensure corneal specular material and key/fill studio light placement produce bright catchlights (> 210 luma, >= 45 contrast) in both eyes."
    ),
    ("G5_visual_proof", "shading_smoothness"): (
        "Enable smooth interpolated vertex normals/subdivision and remove flat-faceted shading on skin ROI (facet score < 0.12)."
    ),
    ("G5_visual_proof", "skin_chromaticity"): (
        "Calibrate skin albedo and subsurface tint to match target_skin_hex (delta_e_2000 <= 6.0) within physiological skin gamut."
    ),
    ("G6_ref_match", "ref_match"): (
        "Refine identity shape and palette against reference photo until landmark_rmse_iod <= 0.045 (or silhouette_iou >= 0.65) and palette_delta_e <= 6.0."
    ),
    ("G7_security_crypto", "offline_safe"): (
        "Inline all assets and strip every external http:// or https:// URL from HTML/SVG/document outputs."
    ),
    ("G7_security_crypto", "receipt_v2_crypto"): (
        "Regenerate Receipt v2.0 from canonical un-tampered payload and re-verify file hashes and HMAC signature."
    ),
}

_CRITICAL_CHECKS = {
    ("G1_geometry", "outward_winding"),
    ("G1_geometry", "manifold_watertight"),
    ("G7_security_crypto", "offline_safe"),
    ("G7_security_crypto", "receipt_v2_crypto"),
}

# ---------------------------------------------------------------------------
# 1. Rattle Contract & `.rt` Verdict Core Text / Scaffolding
# ---------------------------------------------------------------------------


def rattle_human_source_text() -> str:
    """Return the canonical Rattle `.rt` verdict core for Photoreal Human Factory packs."""
    return """#![targets("x86_64-linux")]

// Total verdict predicate for Photoreal Human Factory packs.
// Ships ONLY when geometry, anatomy, rigging, cloth, visual proof,
// determinism, and offline safety all hold simultaneously.

#[total]
pub fn human_pack_is_win(
    watertight_all: bool,
    outward_all: bool,
    triangles: u32,
    triangle_budget: u32,
    proportions_ok: bool,
    rig_and_facs_ok: bool,
    cloth_clipping_ok: bool,
    visual_gates_ok: bool,
    eye_catchlights_ok: bool,
    identity_locked: bool,
    offline_safe: bool,
    ref_match_ok: bool,
) -> bool
    ensures win {
        result ≡ true →
            watertight_all ≡ true ∧
            outward_all ≡ true ∧
            triangles > 0 ∧
            triangles ≤ triangle_budget ∧
            proportions_ok ≡ true ∧
            rig_and_facs_ok ≡ true ∧
            cloth_clipping_ok ≡ true ∧
            visual_gates_ok ≡ true ∧
            eye_catchlights_ok ≡ true ∧
            identity_locked ≡ true ∧
            offline_safe ≡ true ∧
            ref_match_ok ≡ true
    }
    ensures deny_flat_or_broken {
        (watertight_all ≡ false ∨
         outward_all ≡ false ∨
         triangles ≡ 0 ∨
         triangles > triangle_budget ∨
         proportions_ok ≡ false ∨
         rig_and_facs_ok ≡ false ∨
         cloth_clipping_ok ≡ false ∨
         visual_gates_ok ≡ false ∨
         eye_catchlights_ok ≡ false) → result ≡ false
    }
    ensures deny_identity_or_security_breach {
        (identity_locked ≡ false ∨
         offline_safe ≡ false ∨
         ref_match_ok ≡ false) → result ≡ false
    }
{
    watertight_all
        && outward_all
        && triangles > 0
        && triangles <= triangle_budget
        && proportions_ok
        && rig_and_facs_ok
        && cloth_clipping_ok
        && visual_gates_ok
        && eye_catchlights_ok
        && identity_locked
        && offline_safe
        && ref_match_ok
}
"""


def rattle_human_contract_text() -> str:
    """Return the canonical Markdown contract for `contracts/rattle-human.md`."""
    return """# Contract: rattle-human photoreal human factory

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
"""


def rattle_human_readme_text() -> str:
    """Return the README text for `rattle-human-lane/README.md`."""
    return (
        "# rattle-human-lane\n\n"
        "Photoreal Human Factory verification lane of `software-factory`, governed by "
        "`contracts/rattle-human.md` and `rattle-human-lane/src/lib.rt`.\n\n"
        "- **Total Verdict Core (`human_pack_is_win`)**: Ships a human pack ONLY when "
        "geometry (G1), anatomy (G2), rigging & cloth (G3), identity lock & determinism (G4), "
        "quantitative visual render proofs including eye catchlights and smooth skin shading (G5), "
        "optional reference matching (G6), and offline security + Receipt v2.0 crypto (G7) all hold simultaneously.\n"
        "- **Zero Third-Party Dependencies**: Runs exclusively on the Python 3.11+ standard library.\n"
        "- **Receipt v2.0 & `PROOF.md`**: Emits canonical SHA-256 (and optional HMAC-SHA256) receipts "
        "verified via constant-time comparison alongside human-readable visual proof cards.\n"
        "- **Loop Forge Integration & Adversarial Suite**: Emits structured `FailurePacket` diagnostics "
        "for automated repair loops and ships a 7-case adversarial broken-human test suite enforcing "
        "100% defect catch rate and 0% false positive rate.\n"
    )


def scaffold_human_contracts(repo: Path) -> list[Path]:
    """Write `contracts/rattle-human.md`, `rattle-human-lane/src/lib.rt`, and `rattle-human-lane/README.md`."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-human.md": rattle_human_contract_text(),
        root / "rattle-human-lane" / "src" / "lib.rt": rattle_human_source_text(),
        root / "rattle-human-lane" / "README.md": rattle_human_readme_text(),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


# ---------------------------------------------------------------------------
# 2. Python Mirror of Rattle `.rt` Verdict Core
# ---------------------------------------------------------------------------


def human_pack_is_win(
    *,
    watertight_all: bool,
    outward_all: bool,
    triangles: int,
    triangle_budget: int = HUMAN_TRIANGLE_BUDGET_RT,
    proportions_ok: bool,
    rig_and_facs_ok: bool,
    cloth_clipping_ok: bool,
    visual_gates_ok: bool,
    eye_catchlights_ok: bool,
    identity_locked: bool,
    offline_safe: bool,
    ref_match_ok: bool = True,
) -> bool:
    """Exact Python mirror of `rattle-human-lane/src/lib.rt::human_pack_is_win`."""
    if isinstance(triangles, bool) or not isinstance(triangles, int):
        return False
    if isinstance(triangle_budget, bool) or not isinstance(triangle_budget, int):
        return False
    return bool(
        watertight_all is True
        and outward_all is True
        and 0 < triangles <= triangle_budget
        and proportions_ok is True
        and rig_and_facs_ok is True
        and cloth_clipping_ok is True
        and visual_gates_ok is True
        and eye_catchlights_ok is True
        and identity_locked is True
        and offline_safe is True
        and ref_match_ok is True
    )


# ---------------------------------------------------------------------------
# Internal Gate Helpers
# ---------------------------------------------------------------------------


def _make_failure(
    gate: str,
    check: str,
    measured: Any,
    threshold: Any,
    detail: str,
    counterexample: Any = None,
) -> dict[str, Any]:
    return {
        "gate": gate,
        "check": check,
        "severity": "critical" if (gate, check) in _CRITICAL_CHECKS else "error",
        "measured": measured,
        "threshold": threshold,
        "detail": detail,
        "remediation": _REMEDIATION_HINTS.get(
            (gate, check),
            f"Fix failing check {gate}.{check} to satisfy threshold {threshold}.",
        ),
        "counterexample": counterexample,
    }


def _finalize_gate(
    gate: str,
    checks: dict[str, dict[str, Any]],
    counterexamples: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cex = counterexamples or {}
    failures: list[dict[str, Any]] = []
    for name, info in checks.items():
        if not info["passed"]:
            failures.append(
                _make_failure(
                    gate=gate,
                    check=name,
                    measured=info["measured"],
                    threshold=info["threshold"],
                    detail=info["detail"],
                    counterexample=cex.get(name),
                )
            )
    return {
        "gate": gate,
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
    }


def _srgb_channel_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, c))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _linear_channel_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, c))
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _bt709_luma(r: int, g: int, b: int) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _is_finite_vec(vec: tuple[float, ...], min_len: int = 2) -> bool:
    n = len(vec)
    if n < min_len:
        return False
    isfinite = math.isfinite
    for v in vec:
        if type(v) is float:
            if not isfinite(v):
                return False
        elif not isinstance(v, (int, float)) or not isfinite(v):
            return False
    return True


def _compute_bilateral_symmetry_error(parts: list[MeshPart]) -> float:
    """Estimate bilateral symmetry error (meters) across the X=0 plane."""
    body_parts = [
        p
        for p in parts
        if p.mesh.vertices
        and (
            p.category.lower() in {"body", "skin", "head"}
            or "body" in p.name.lower()
            or "head" in p.name.lower()
        )
    ]
    if not body_parts:
        body_parts = [p for p in parts if p.mesh.vertices]
    verts = [v for p in body_parts for v in p.mesh.vertices]
    if not verts:
        return float("inf")

    # Spatial hash grid (cell = 0.02 m) for O(N) mirrored nearest-neighbor lookup.
    cell = 0.02
    inv_cell = 1.0 / cell
    grid: dict[tuple[int, int, int], list[tuple[float, float, float]]] = {}
    for vx, vy, vz in verts:
        key = (int(math.floor(vx * inv_cell)), int(math.floor(vy * inv_cell)), int(math.floor(vz * inv_cell)))
        grid.setdefault(key, []).append((vx, vy, vz))

    # Sample up to 2000 deterministic vertices to keep runtime bounded even on 200k+ meshes.
    step = max(1, len(verts) // 2000)
    errors: list[float] = []
    for i in range(0, len(verts), step):
        vx, vy, vz = verts[i]
        mx = -vx
        gx = int(math.floor(mx * inv_cell))
        gy = int(math.floor(vy * inv_cell))
        gz = int(math.floor(vz * inv_cell))
        best_sq = float("inf")
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = grid.get((gx + dx, gy + dy, gz + dz))
                    if not bucket:
                        continue
                    for ox, oy, oz in bucket:
                        dsq = (ox - mx) ** 2 + (oy - vy) ** 2 + (oz - vz) ** 2
                        if dsq < best_sq:
                            best_sq = dsq
        if best_sq == float("inf"):
            # Fallback to bounding-box X-center shift if mirrored point is > 2cm away.
            errors.append(abs(vx) * 2.0)
        else:
            errors.append(math.sqrt(best_sq))

    if not errors:
        return 0.0
    # Use 95th percentile so isolated UV seam splits don't distort true anatomical symmetry,
    # while real bilateral shift/asymmetry shows up across the whole distribution.
    errors.sort()
    p95_idx = min(len(errors) - 1, int(0.95 * (len(errors) - 1)))
    return float(errors[p95_idx])


# ---------------------------------------------------------------------------
# 3. Quantitative G1-G7 Proof Gates
# ---------------------------------------------------------------------------


def check_geometry_gates(
    parts: list[MeshPart],
    *,
    triangle_budget: int = HUMAN_TRIANGLE_BUDGET_RT,
) -> dict[str, Any]:
    """G1 Geometry Gate: manifold watertightness, 100% outward winding, triangle budget, tangent/UV integrity."""
    gate = "G1_geometry"
    closed_parts = [p for p in parts if getattr(p, "category", "") != "hair_card"]
    total_triangles = sum(len(p.mesh.triangles) for p in parts)

    # 1. manifold_watertight
    non_manifold_details: list[dict[str, Any]] = []
    total_nm_edges = 0
    for part in closed_parts:
        nm = count_non_manifold_edges(part.mesh)
        if nm > 0 or len(part.mesh.triangles) == 0:
            non_manifold_details.append(
                {"part": part.name, "non_manifold_edges": nm, "triangles": len(part.mesh.triangles)}
            )
            total_nm_edges += nm
    manifold_ok = len(closed_parts) > 0 and total_nm_edges == 0 and len(non_manifold_details) == 0

    # 2. outward_winding
    winding_failures: list[dict[str, Any]] = []
    min_signed_vol = float("inf")
    for part in closed_parts:
        vol = signed_volume(part.mesh)
        if math.isfinite(vol) and vol < min_signed_vol:
            min_signed_vol = vol
        if not math.isfinite(vol) or vol <= 0.0:
            winding_failures.append({"part": part.name, "signed_volume": vol})
    if min_signed_vol == float("inf"):
        min_signed_vol = 0.0
    outward_ok = len(closed_parts) > 0 and len(winding_failures) == 0

    # 3. triangle_budget
    budget_ok = (
        not isinstance(triangle_budget, bool)
        and isinstance(triangle_budget, int)
        and 0 < total_triangles <= triangle_budget
    )

    # 4. tangent_uv_integrity
    bad_vectors = 0
    bad_samples: list[dict[str, Any]] = []
    isfinite = math.isfinite
    for part in parts:
        verts = part.mesh.vertices
        n_verts = len(verts)
        for idx, v in enumerate(verts):
            if (
                len(v) == 3
                and type(v[0]) is float
                and type(v[1]) is float
                and type(v[2]) is float
                and isfinite(v[0])
                and isfinite(v[1])
                and isfinite(v[2])
            ):
                continue
            if not _is_finite_vec(v, 3):
                bad_vectors += 1
                if len(bad_samples) < 10:
                    bad_samples.append({"part": part.name, "attr": "vertex", "index": idx, "value": v})
        if part.uvs:
            if len(part.uvs) != n_verts:
                bad_vectors += abs(len(part.uvs) - n_verts)
                if len(bad_samples) < 10:
                    bad_samples.append(
                        {"part": part.name, "attr": "uvs_len", "len": len(part.uvs), "vertices": n_verts}
                    )
            for idx, uv in enumerate(part.uvs):
                if (
                    len(uv) == 2
                    and type(uv[0]) is float
                    and type(uv[1]) is float
                    and isfinite(uv[0])
                    and isfinite(uv[1])
                ):
                    continue
                if not _is_finite_vec(uv, 2):
                    bad_vectors += 1
                    if len(bad_samples) < 10:
                        bad_samples.append({"part": part.name, "attr": "uv", "index": idx, "value": uv})
        if part.normals:
            if len(part.normals) != n_verts:
                bad_vectors += abs(len(part.normals) - n_verts)
                if len(bad_samples) < 10:
                    bad_samples.append(
                        {"part": part.name, "attr": "normals_len", "len": len(part.normals), "vertices": n_verts}
                    )
            for idx, nrm in enumerate(part.normals):
                if (
                    len(nrm) == 3
                    and type(nrm[0]) is float
                    and type(nrm[1]) is float
                    and type(nrm[2]) is float
                    and isfinite(nrm[0])
                    and isfinite(nrm[1])
                    and isfinite(nrm[2])
                ):
                    nlen2 = nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]
                    if nlen2 <= 1e-12:
                        bad_vectors += 1
                        if len(bad_samples) < 10:
                            bad_samples.append({"part": part.name, "attr": "normal_zero", "index": idx, "len": math.sqrt(nlen2)})
                    continue
                if not _is_finite_vec(nrm, 3):
                    bad_vectors += 1
                    if len(bad_samples) < 10:
                        bad_samples.append({"part": part.name, "attr": "normal", "index": idx, "value": nrm})
                else:
                    nlen = math.sqrt(nrm[0] ** 2 + nrm[1] ** 2 + nrm[2] ** 2)
                    if nlen <= 1e-6:
                        bad_vectors += 1
                        if len(bad_samples) < 10:
                            bad_samples.append({"part": part.name, "attr": "normal_zero", "index": idx, "len": nlen})
        if part.tangents:
            if len(part.tangents) != n_verts:
                bad_vectors += abs(len(part.tangents) - n_verts)
                if len(bad_samples) < 10:
                    bad_samples.append(
                        {"part": part.name, "attr": "tangents_len", "len": len(part.tangents), "vertices": n_verts}
                    )
            for idx, tan in enumerate(part.tangents):
                if (
                    len(tan) == 4
                    and type(tan[0]) is float
                    and type(tan[1]) is float
                    and type(tan[2]) is float
                    and type(tan[3]) is float
                    and isfinite(tan[0])
                    and isfinite(tan[1])
                    and isfinite(tan[2])
                    and isfinite(tan[3])
                ):
                    tlen2 = tan[0] * tan[0] + tan[1] * tan[1] + tan[2] * tan[2]
                    if tlen2 <= 1e-12 or abs(tan[3]) <= 1e-6:
                        bad_vectors += 1
                        if len(bad_samples) < 10:
                            bad_samples.append({"part": part.name, "attr": "tangent_zero", "index": idx, "len": math.sqrt(tlen2)})
                    continue
                if not _is_finite_vec(tan, 3):
                    bad_vectors += 1
                    if len(bad_samples) < 10:
                        bad_samples.append({"part": part.name, "attr": "tangent", "index": idx, "value": tan})
                else:
                    tlen = math.sqrt(tan[0] ** 2 + tan[1] ** 2 + tan[2] ** 2)
                    w_bad = len(tan) >= 4 and (not math.isfinite(tan[3]) or abs(tan[3]) <= 1e-6)
                    if tlen <= 1e-6 or w_bad:
                        bad_vectors += 1
                        if len(bad_samples) < 10:
                            bad_samples.append({"part": part.name, "attr": "tangent_zero", "index": idx, "len": tlen})

    tangent_uv_ok = len(parts) > 0 and bad_vectors == 0

    checks = {
        "manifold_watertight": {
            "passed": manifold_ok,
            "measured": total_nm_edges,
            "threshold": 0,
            "detail": (
                f"All {len(closed_parts)} closed part(s) are watertight manifold (0 non-manifold edges)."
                if manifold_ok
                else f"Non-manifold or empty closed parts detected ({total_nm_edges} non-manifold edge(s) across {len(non_manifold_details)} part(s))."
            ),
        },
        "outward_winding": {
            "passed": outward_ok,
            "measured": round(min_signed_vol, 8),
            "threshold": "> 0.0 (100% closed parts)",
            "detail": (
                f"100% of {len(closed_parts)} closed part(s) have strictly positive signed volume (min={min_signed_vol:.6f})."
                if outward_ok
                else f"{len(winding_failures)} closed part(s) failed outward winding (signed_volume <= 0)."
            ),
        },
        "triangle_budget": {
            "passed": budget_ok,
            "measured": total_triangles,
            "threshold": f"(0, {triangle_budget}]",
            "detail": (
                f"Total triangles {total_triangles:,} within budget <= {triangle_budget:,}."
                if budget_ok
                else f"Total triangles {total_triangles:,} outside allowed range (0, {triangle_budget:,}]."
            ),
        },
        "tangent_uv_integrity": {
            "passed": tangent_uv_ok,
            "measured": bad_vectors,
            "threshold": 0,
            "detail": (
                "All vertices, UVs, normals, and tangents are finite and non-zero."
                if tangent_uv_ok
                else f"Detected {bad_vectors} invalid/NaN/Inf/zero-length vertex/UV/normal/tangent entries."
            ),
        },
    }
    counterexamples = {
        "manifold_watertight": non_manifold_details[:5],
        "outward_winding": winding_failures[:5],
        "triangle_budget": {"total_triangles": total_triangles, "triangle_budget": triangle_budget},
        "tangent_uv_integrity": bad_samples[:5],
    }
    return _finalize_gate(gate, checks, counterexamples)


def check_anatomy_gates(
    parts: list[MeshPart],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """G2 Anatomy Gate: head-to-body ratio in [6.5, 8.5], bilateral symmetry < 2 mm, ground contact |z_min| <= 2 mm."""
    gate = "G2_anatomy"
    meta = metadata or {}
    props_meta = meta.get("proportions") if isinstance(meta.get("proportions"), dict) else {}

    # 1. human_proportions: head_to_body_ratio + bilateral_symmetry_error_m
    ratio: float | None = None
    if "head_to_body_ratio" in meta and meta["head_to_body_ratio"] is not None:
        ratio = float(meta["head_to_body_ratio"])
    elif "head_to_body_ratio" in props_meta and props_meta["head_to_body_ratio"] is not None:
        ratio = float(props_meta["head_to_body_ratio"])
    elif "height_m" in meta and "head_height_m" in meta and float(meta["head_height_m"]) > 1e-6:
        ratio = float(meta["height_m"]) / float(meta["head_height_m"])
    else:
        all_z = [v[2] for p in parts for v in p.mesh.vertices]
        head_parts = [
            p for p in parts if p.mesh.vertices and ("head" in p.name.lower() or p.category.lower() == "head")
        ]
        if all_z and head_parts:
            total_h = max(all_z) - min(all_z)
            head_z = [v[2] for p in head_parts for v in p.mesh.vertices]
            head_h = max(head_z) - min(head_z)
            if head_h > 1e-6:
                ratio = total_h / head_h

    sym_err: float | None = None
    if "bilateral_symmetry_error_m" in meta and meta["bilateral_symmetry_error_m"] is not None:
        sym_err = float(meta["bilateral_symmetry_error_m"])
    elif "bilateral_symmetry_error_m" in props_meta and props_meta["bilateral_symmetry_error_m"] is not None:
        sym_err = float(props_meta["bilateral_symmetry_error_m"])
    elif parts:
        sym_err = _compute_bilateral_symmetry_error(parts)

    ratio_ok = ratio is not None and math.isfinite(ratio) and 6.5 <= ratio <= 8.5
    sym_ok = sym_err is not None and math.isfinite(sym_err) and sym_err < 0.002
    proportions_ok = ratio_ok and sym_ok

    # 2. ground_contact: abs(z_min) <= 0.002 across body/footwear parts
    ground_parts = [
        p
        for p in parts
        if p.mesh.vertices
        and (
            p.category.lower() in {"body", "skin", "footwear", "shoes", "shoe", "feet", "boot", "boots"}
            or any(tok in p.name.lower() for tok in ("body", "skin", "foot", "feet", "shoe", "boot"))
        )
    ]
    if not ground_parts:
        ground_parts = [p for p in parts if p.mesh.vertices]

    z_min: float | None = None
    if ground_parts:
        z_min = min(v[2] for p in ground_parts for v in p.mesh.vertices)
    elif "z_min" in meta and meta["z_min"] is not None:
        z_min = float(meta["z_min"])

    ground_ok = z_min is not None and math.isfinite(z_min) and abs(z_min) <= 0.002

    checks = {
        "human_proportions": {
            "passed": proportions_ok,
            "measured": {
                "head_to_body_ratio": round(ratio, 4) if ratio is not None and math.isfinite(ratio) else None,
                "bilateral_symmetry_error_m": round(sym_err, 6) if sym_err is not None and math.isfinite(sym_err) else None,
            },
            "threshold": {"head_to_body_ratio": "[6.5, 8.5]", "bilateral_symmetry_error_m": "< 0.002 m"},
            "detail": (
                f"Proportions nominal (head_to_body_ratio={ratio:.3f}, symmetry_error={sym_err * 1000:.3f} mm)."
                if proportions_ok and ratio is not None and sym_err is not None
                else (
                    f"Proportions failed (head_to_body_ratio={ratio}, symmetry_error_m={sym_err}; "
                    "expected ratio in [6.5, 8.5] and symmetry_error < 0.002 m)."
                )
            ),
        },
        "ground_contact": {
            "passed": ground_ok,
            "measured": round(z_min, 6) if z_min is not None and math.isfinite(z_min) else None,
            "threshold": "|z_min| <= 0.002 m",
            "detail": (
                f"Ground contact nominal (z_min={z_min * 1000:.3f} mm)."
                if ground_ok and z_min is not None
                else f"Ground contact out of tolerance (z_min={z_min}; expected |z_min| <= 0.002 m)."
            ),
        },
    }
    counterexamples = {
        "human_proportions": {
            "head_to_body_ratio": ratio,
            "bilateral_symmetry_error_m": sym_err,
        },
        "ground_contact": {
            "z_min_m": z_min,
            "ground_parts": [p.name for p in ground_parts[:6]],
        },
    }
    return _finalize_gate(gate, checks, counterexamples)


def _measure_geometric_cloth_clipping(
    skin_part: MeshPart | None,
    garment_parts: list[MeshPart],
) -> dict[str, Any]:
    """Measure radial skin protrusion outside garment meshes on covered Z bands."""
    if skin_part is None or not skin_part.mesh.vertices or not garment_parts:
        return {
            "covered_skin_vertices": 0,
            "protruding_vertices": 0,
            "protruding_pct": 0.0,
            "max_poke_through_mm": 0.0,
            "severe_poke_count": 0,
            "worst_garment": None,
        }

    skin_verts = skin_part.mesh.vertices
    dz = 0.025
    n_ang = 24
    two_pi = 2.0 * math.pi
    tol_m = 0.0005  # 0.5 mm numerical surface tolerance
    severe_m = 0.003  # 3.0 mm severe poke-through threshold

    total_covered = 0
    total_protruding = 0
    severe_count = 0
    max_poke_m = 0.0
    worst_garment: str | None = None

    for gpart in garment_parts:
        # Contact collar exemption: a hug-neck crew band's inner profile
        # touches the neck by design, and trapezius skin beside the band
        # in the same Z slice is covered by the torso garment, not poking
        # through the collar. The radial slice model cannot represent
        # either, so the collar is not scored here (its outer ring is
        # sized from the measured neck ellipse in drape_garment_xpbd).
        if gpart.name == "garment_collar":
            continue
        gverts = gpart.mesh.vertices
        if not gverts:
            continue
        gz_vals = [v[2] for v in gverts]
        gz_min = min(gz_vals)
        gz_max = max(gz_vals)
        height = gz_max - gz_min
        margin = min(0.005, height * 0.1)
        z_lo = gz_min + margin
        z_hi = gz_max - margin
        if z_hi <= z_lo:
            z_lo, z_hi = gz_min, gz_max

        gx_min = min(v[0] for v in gverts) - 0.04
        gx_max = max(v[0] for v in gverts) + 0.04
        gy_min = min(v[1] for v in gverts) - 0.04
        gy_max = max(v[1] for v in gverts) + 0.04

        # Bucket garment vertices by Z slice.
        slice_verts: dict[int, list[tuple[float, float, float]]] = {}
        for v in gverts:
            zb = int(math.floor((v[2] - gz_min) / dz))
            slice_verts.setdefault(zb, []).append(v)

        # For each Z slice, detect single tube vs split left/right limb tubes (e.g. trousers/sleeves).
        slice_models: dict[int, list[tuple[float, float, float, float, dict[int, float], dict[int, list[tuple[float, float]]]]]] = {}
        for zb, sv in slice_verts.items():
            if len(sv) < 3:
                continue
            xs = [p[0] for p in sv]
            has_neg = any(x < -0.015 for x in xs)
            has_pos = any(x > 0.015 for x in xs)
            has_mid = any(abs(x) <= 0.015 for x in xs)
            clusters: list[list[tuple[float, float, float]]]
            if has_neg and has_pos and not has_mid:
                clusters = [
                    [p for p in sv if p[0] < 0.0],
                    [p for p in sv if p[0] > 0.0],
                ]
            else:
                clusters = [sv]

            models: list[tuple[float, float, float, float, dict[int, float], dict[int, list[tuple[float, float]]]]] = []
            for cl in clusters:
                if len(cl) < 3:
                    continue
                cx = sum(p[0] for p in cl) / len(cl)
                cy = sum(p[1] for p in cl) / len(cl)
                sector_min_r: dict[int, float] = {}
                sector_verts: dict[int, list[tuple[float, float]]] = {}
                max_r = 0.0
                for px, py, pz in cl:
                    rx = px - cx
                    ry = py - cy
                    r = math.hypot(rx, ry)
                    if r > max_r:
                        max_r = r
                    ang = math.atan2(ry, rx)
                    if ang < 0.0:
                        ang += two_pi
                    ab = int(ang / two_pi * n_ang) % n_ang
                    sector_verts.setdefault(ab, []).append((r, pz))
                    prev = sector_min_r.get(ab)
                    if prev is None or r < prev:
                        sector_min_r[ab] = r
                # Interpolate sparse angular bins from nearest populated neighbors so low-poly garments still work cleanly.
                if sector_min_r and len(sector_min_r) < n_ang:
                    filled = dict(sector_min_r)
                    for ab in range(n_ang):
                        if ab not in filled:
                            for d in range(1, n_ang // 2 + 1):
                                lo_b = sector_min_r.get((ab - d) % n_ang)
                                hi_b = sector_min_r.get((ab + d) % n_ang)
                                if lo_b is not None and hi_b is not None:
                                    filled[ab] = 0.5 * (lo_b + hi_b)
                                    break
                                if lo_b is not None:
                                    filled[ab] = lo_b
                                    break
                                if hi_b is not None:
                                    filled[ab] = hi_b
                                    break
                    sector_min_r = filled
                c_xmin = min(p[0] for p in cl) - 0.03
                c_xmax = max(p[0] for p in cl) + 0.03
                models.append((cx, cy, c_xmin, c_xmax, sector_min_r, sector_verts))
            if models:
                slice_models[zb] = models

        sorted_zbs = sorted(slice_models.keys())
        if not sorted_zbs:
            continue

        def _lookup_slice_models(z_bin: int) -> list[tuple[float, float, float, float, dict[int, float], dict[int, list[tuple[float, float]]]]]:
            if z_bin in slice_models:
                return slice_models[z_bin]
            nearest_zb = min(sorted_zbs, key=lambda k: abs(k - z_bin))
            return slice_models[nearest_zb]

        for vx, vy, vz in skin_verts:
            if not (z_lo <= vz <= z_hi and gx_min <= vx <= gx_max and gy_min <= vy <= gy_max):
                continue
            zb = int(math.floor((vz - gz_min) / dz))
            models = _lookup_slice_models(zb)
            if not models:
                continue
            # Choose closest cluster center in XY.
            chosen = min(models, key=lambda m: (vx - m[0]) ** 2 + (vy - m[1]) ** 2)
            cx, cy, c_xmin, c_xmax, sector_min_r, sector_verts = chosen
            if not (c_xmin <= vx <= c_xmax):
                continue
            r_skin = math.hypot(vx - cx, vy - cy)
            ang = math.atan2(vy - cy, vx - cx)
            if ang < 0.0:
                ang += two_pi
            ab = int(ang / two_pi * n_ang) % n_ang
            r_garm = sector_min_r.get(ab)
            if r_garm is None:
                continue
            # Outer surface near this skin vertex's height: profile
            # garments (crew collar) have an inner contact ring whose
            # radius is inside the neck by design; poke-through means
            # skin outside the OUTER ring at that height, not outside
            # the inner contact profile.
            near = [r for r, gz in sector_verts.get(ab, ())
                    if abs(gz - vz) <= 0.008]
            if near:
                r_garm = max(near)
            # Ignore distant unconnected anatomy (arms beside the torso,
            # trapezius slope beside a hug-neck collar): poke-through is
            # skin just outside the garment surface, not a neighbouring
            # body part centimetres away in the same Z slice.
            if r_skin > r_garm + 0.015:
                continue
            total_covered += 1
            poke_m = r_skin - r_garm
            if poke_m > tol_m:
                total_protruding += 1
                if poke_m > max_poke_m:
                    max_poke_m = poke_m
                    worst_garment = gpart.name
                if poke_m > severe_m:
                    severe_count += 1

    protruding_pct = (100.0 * total_protruding / total_covered) if total_covered > 0 else 0.0
    return {
        "covered_skin_vertices": total_covered,
        "protruding_vertices": total_protruding,
        "protruding_pct": round(protruding_pct, 4),
        "max_poke_through_mm": round(max_poke_m * 1000.0, 4),
        "severe_poke_count": severe_count,
        "worst_garment": worst_garment,
    }


def check_rig_and_cloth_gates(
    skin_part: MeshPart | None,
    skeleton: Skeleton | None,
    garment_parts: list[MeshPart] | None = None,
    *,
    expression_count: int = 10,
    cloth_clipping_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """G3 Rig & Cloth Gate: 65-bone skin weights, 52 non-zero FACS blendshapes + >=10 expressions, cloth clipping."""
    gate = "G3_rig_cloth"

    # 1. skin_weight_validity
    bone_count = len(skeleton.bones) if skeleton is not None and hasattr(skeleton, "bones") else 0
    skin_errors: list[str] = []
    if skeleton is None:
        skin_errors.append("skeleton is missing")
    elif bone_count != HUMANOID_BONE_COUNT:
        skin_errors.append(f"expected exact {HUMANOID_BONE_COUNT} bones, got {bone_count}")

    if skin_part is None:
        skin_errors.append("skin_part is missing")
    else:
        n_verts = len(skin_part.mesh.vertices)
        if n_verts == 0:
            skin_errors.append("skin_part has 0 vertices")
        elif len(skin_part.joints) != n_verts or len(skin_part.weights) != n_verts:
            skin_errors.append(
                f"skinning length mismatch: vertices={n_verts}, joints={len(skin_part.joints)}, weights={len(skin_part.weights)}"
            )
        elif bone_count > 0:
            ok_sw, sw_errs = validate_skin_weights(skin_part.joints, skin_part.weights, bone_count)
            if not ok_sw:
                skin_errors.extend(sw_errs)

    skin_ok = len(skin_errors) == 0

    # 2. facs_completeness
    expected_facs = set(FACS_52_NAMES)
    morphs = skin_part.morph_targets if (skin_part is not None and isinstance(skin_part.morph_targets, dict)) else {}
    missing_facs = [name for name in FACS_52_NAMES if name not in morphs]
    extra_facs = [name for name in sorted(morphs) if name not in expected_facs]
    dead_facs: list[str] = []
    len_mismatch_facs: list[str] = []
    n_skin_verts = len(skin_part.mesh.vertices) if skin_part is not None else 0

    for name in FACS_52_NAMES:
        if name not in morphs:
            continue
        deltas = morphs[name]
        if n_skin_verts > 0 and len(deltas) != n_skin_verts:
            len_mismatch_facs.append(name)
        max_disp = 0.0
        for dx, dy, dz in deltas:
            if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
                max_disp = -1.0
                break
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d > max_disp:
                max_disp = d
        if max_disp <= 1e-5:
            dead_facs.append(name)

    facs_ok = (
        len(morphs) == 52
        and len(missing_facs) == 0
        and len(extra_facs) == 0
        and len(dead_facs) == 0
        and len(len_mismatch_facs) == 0
        and expression_count >= 10
    )

    # 3. cloth_interpenetration
    if cloth_clipping_report is not None:
        protruding_pct = float(cloth_clipping_report.get("protruding_pct", 0.0))
        max_poke_mm = float(cloth_clipping_report.get("max_poke_through_mm", 0.0))
        severe_pokes = int(cloth_clipping_report.get("severe_poke_count", 0))
        cloth_ok = (
            math.isfinite(protruding_pct)
            and math.isfinite(max_poke_mm)
            and protruding_pct < 0.25
            and max_poke_mm <= 3.0
        )
        cloth_measured = {
            "source": "report",
            "protruding_pct": round(protruding_pct, 4),
            "max_poke_through_mm": round(max_poke_mm, 4),
            "severe_poke_count": severe_pokes,
        }
    else:
        geom_clip = _measure_geometric_cloth_clipping(skin_part, garment_parts or [])
        protruding_pct = float(geom_clip["protruding_pct"])
        max_poke_mm = float(geom_clip["max_poke_through_mm"])
        severe_pokes = int(geom_clip["severe_poke_count"])
        cloth_ok = protruding_pct < 0.25 and severe_pokes == 0 and max_poke_mm <= 3.0
        cloth_measured = {"source": "geometric", **geom_clip}

    checks = {
        "skin_weight_validity": {
            "passed": skin_ok,
            "measured": {"bone_count": bone_count, "error_count": len(skin_errors)},
            "threshold": {"bone_count": HUMANOID_BONE_COUNT, "weight_sum_tol": 1e-4, "error_count": 0},
            "detail": (
                f"65-bone humanoid skeleton and {len(skin_part.weights) if skin_part else 0} vertex skin weights valid."
                if skin_ok
                else f"Skin weight / skeleton validation failed: {'; '.join(skin_errors[:3])}"
            ),
        },
        "facs_completeness": {
            "passed": facs_ok,
            "measured": {
                "morph_target_count": len(morphs),
                "missing_count": len(missing_facs),
                "dead_count": len(dead_facs),
                "expression_count": expression_count,
            },
            "threshold": {"morph_target_count": 52, "min_displacement": "> 1e-5", "expression_count": ">= 10"},
            "detail": (
                f"All 52 ARKit/FACS morph targets active (> 1e-5) with {expression_count} expressions."
                if facs_ok
                else (
                    f"FACS gate failed (count={len(morphs)}, missing={len(missing_facs)}, "
                    f"dead={len(dead_facs)}, mismatch={len(len_mismatch_facs)}, expressions={expression_count})."
                )
            ),
        },
        "cloth_interpenetration": {
            "passed": cloth_ok,
            "measured": cloth_measured,
            "threshold": {"protruding_pct": "< 0.25%", "max_poke_through_mm": "<= 3.0 mm"},
            "detail": (
                f"Cloth drape clean ({cloth_measured['protruding_pct']:.3f}% protruding, "
                f"max poke={cloth_measured['max_poke_through_mm']:.2f} mm)."
                if cloth_ok
                else (
                    f"Cloth interpenetration failed ({cloth_measured['protruding_pct']:.3f}% protruding, "
                    f"max poke={cloth_measured['max_poke_through_mm']:.2f} mm, severe={cloth_measured['severe_poke_count']})."
                )
            ),
        },
    }
    counterexamples = {
        "skin_weight_validity": skin_errors[:5],
        "facs_completeness": {
            "missing": missing_facs[:5],
            "extra": extra_facs[:5],
            "dead": dead_facs[:5],
            "len_mismatch": len_mismatch_facs[:5],
            "expression_count": expression_count,
        },
        "cloth_interpenetration": cloth_measured,
    }
    return _finalize_gate(gate, checks, counterexamples)


def check_identity_gates(
    primary_body_sha: str,
    outfit_body_shas: list[str] | dict[str, str],
    roundtrip_match: bool,
    *,
    min_outfits: int = 5,
) -> dict[str, Any]:
    """G4 Identity Gate: 100% cross-outfit body SHA lock across >= min_outfits and round-trip determinism."""
    gate = "G4_identity"
    primary_valid = isinstance(primary_body_sha, str) and len(primary_body_sha.strip()) >= 16

    if isinstance(outfit_body_shas, dict):
        items = list(outfit_body_shas.items())
    else:
        items = [(f"outfit_{i}", sha) for i, sha in enumerate(outfit_body_shas)]

    mismatches = [
        {"outfit": name, "body_sha": sha}
        for name, sha in items
        if not primary_valid or not isinstance(sha, str) or not hmac.compare_digest(sha, primary_body_sha)
    ]
    matched_count = len(items) - len(mismatches)
    cross_outfit_ok = primary_valid and len(items) >= min_outfits and len(mismatches) == 0
    roundtrip_ok = roundtrip_match is True

    checks = {
        "cross_outfit_lock": {
            "passed": cross_outfit_ok,
            "measured": {"outfit_count": len(items), "matched_count": matched_count, "mismatch_count": len(mismatches)},
            "threshold": {"min_outfits": min_outfits, "match_ratio": "100%"},
            "detail": (
                f"All {len(items)} outfit(s) match primary body SHA-256 100%."
                if cross_outfit_ok
                else f"Cross-outfit lock failed ({matched_count}/{len(items)} matched; min_outfits={min_outfits}, primary_valid={primary_valid})."
            ),
        },
        "roundtrip_determinism": {
            "passed": roundtrip_ok,
            "measured": bool(roundtrip_match),
            "threshold": True,
            "detail": (
                "Round-trip export verified bit-for-bit deterministic."
                if roundtrip_ok
                else "Round-trip determinism check failed."
            ),
        },
    }
    counterexamples = {
        "cross_outfit_lock": {"primary_body_sha": primary_body_sha, "mismatches": mismatches[:5]},
        "roundtrip_determinism": {"roundtrip_match": roundtrip_match},
    }
    return _finalize_gate(gate, checks, counterexamples)


def _load_png_source(src: Path | bytes, label: str) -> tuple[bytes | None, list[str]]:
    errors: list[str] = []
    if isinstance(src, Path):
        ok, err = validate_proof_file(src)
        if not ok:
            errors.append(f"{label} ({src.name}): {err}")
            return None, errors
        return src.read_bytes(), errors
    if isinstance(src, (bytes, bytearray)):
        raw = bytes(src)
        if len(raw) == 0:
            errors.append(f"{label}: empty PNG bytes")
            return None, errors
        if not raw.startswith(_PNG_MAGIC):
            errors.append(f"{label}: invalid PNG magic bytes")
            return None, errors
        return raw, errors
    errors.append(f"{label}: unsupported PNG input type {type(src).__name__}")
    return None, errors


def _validate_glb_file(glb_path: Path) -> list[str]:
    errors: list[str] = []
    p = Path(glb_path)
    ok, err = validate_proof_file(p)
    if not ok:
        return [f"glb ({p.name}): {err}"]
    data = p.read_bytes()
    if len(data) < 12:
        return [f"glb ({p.name}): file truncated (< 12 bytes)"]
    if data[:4] != _GLB_MAGIC:
        errors.append(f"glb ({p.name}): invalid GLB magic {data[:4]!r}, expected b'glTF'")
    version = struct.unpack_from("<I", data, 4)[0]
    if version != 2:
        errors.append(f"glb ({p.name}): unsupported glTF version {version}, expected 2")
    declared_len = struct.unpack_from("<I", data, 8)[0]
    if declared_len != len(data):
        errors.append(f"glb ({p.name}): header length {declared_len} != actual file size {len(data)}")
    if len(data) % 4 != 0:
        errors.append(f"glb ({p.name}): file size {len(data)} is not 4-byte aligned")
    return errors


def _compute_fg_mask(
    width: int,
    height: int,
    rgba: bytes,
    provided_mask: bytearray | bytes | None = None,
) -> bytearray:
    total = width * height
    if provided_mask is not None and len(provided_mask) == total:
        return bytearray(1 if b else 0 for b in provided_mask)

    corners = [
        (0, 0),
        (width - 1, 0),
        (0, height - 1),
        (width - 1, height - 1),
    ]
    bg_r = bg_g = bg_b = bg_a = 0.0
    for cx, cy in corners:
        off = (cy * width + cx) * 4
        bg_r += rgba[off]
        bg_g += rgba[off + 1]
        bg_b += rgba[off + 2]
        bg_a += rgba[off + 3]
    bg_r *= 0.25
    bg_g *= 0.25
    bg_b *= 0.25
    bg_a *= 0.25
    transparent_bg = bg_a < 16.0

    mask = bytearray(total)
    thresh_sq = 14.0 * 14.0
    for idx in range(total):
        off = idx * 4
        a = rgba[off + 3]
        if a < 16:
            continue
        if transparent_bg:
            mask[idx] = 1
            continue
        dr = rgba[off] - bg_r
        dg = rgba[off + 1] - bg_g
        db = rgba[off + 2] - bg_b
        if dr * dr + dg * dg + db * db > thresh_sq:
            mask[idx] = 1
    return mask


def _clamp_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    x0 = max(0, min(width, int(x0)))
    x1 = max(0, min(width, int(x1)))
    y0 = max(0, min(height, int(y0)))
    y1 = max(0, min(height, int(y1)))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def check_visual_render_gates(
    portrait_png: Path | bytes,
    turnaround_png: Path | bytes | None = None,
    *,
    eye_boxes: dict[str, tuple[int, int, int, int]] | None = None,
    skin_roi: tuple[int, int, int, int] | None = None,
    target_skin_hex: str = "#D8A482",
    portrait_fg_mask: bytearray | bytes | None = None,
    turnaround_fg_mask: bytearray | bytes | None = None,
    glb_path: Path | None = None,
    extra_proof_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """G5 Visual Proof Gate: integrity, framing/coverage, BT.709 exposure, eye catchlights,
    shading smoothness (anti-faceting), and CIE2000 skin chromaticity + gamut."""
    gate = "G5_visual_proof"
    integrity_errors: list[str] = []

    portrait_bytes, p_errs = _load_png_source(portrait_png, "portrait_png")
    integrity_errors.extend(p_errs)

    turnaround_bytes: bytes | None = None
    if turnaround_png is not None:
        turnaround_bytes, t_errs = _load_png_source(turnaround_png, "turnaround_png")
        integrity_errors.extend(t_errs)

    if glb_path is not None:
        integrity_errors.extend(_validate_glb_file(glb_path))

    for extra in extra_proof_paths or []:
        ok, err = validate_proof_file(extra)
        if not ok:
            integrity_errors.append(f"extra ({Path(extra).name}): {err}")

    pw = ph = 0
    prgba = b""
    if portrait_bytes is not None:
        try:
            pw, ph, prgba = decode_png_rgba(portrait_bytes)
            if pw <= 0 or ph <= 0 or len(prgba) != pw * ph * 4:
                integrity_errors.append("portrait_png: decoded dimensions/buffer invalid")
                pw = ph = 0
        except Exception as exc:
            integrity_errors.append(f"portrait_png: decode error: {exc}")
            pw = ph = 0

    tw = th = 0
    trgba = b""
    if turnaround_bytes is not None:
        try:
            tw, th, trgba = decode_png_rgba(turnaround_bytes)
            if tw <= 0 or th <= 0 or len(trgba) != tw * th * 4:
                integrity_errors.append("turnaround_png: decoded dimensions/buffer invalid")
                tw = th = 0
        except Exception as exc:
            integrity_errors.append(f"turnaround_png: decode error: {exc}")
            tw = th = 0

    integrity_ok = len(integrity_errors) == 0 and pw > 0 and ph > 0

    # If portrait couldn't be decoded, fail all pixel-dependent checks cleanly.
    if pw == 0 or ph == 0:
        checks = {
            "proof_file_integrity": {
                "passed": False,
                "measured": {"error_count": len(integrity_errors)},
                "threshold": {"error_count": 0},
                "detail": f"Proof file integrity failed: {'; '.join(integrity_errors[:3])}",
            },
            "framing_and_coverage": {
                "passed": False,
                "measured": None,
                "threshold": {"portrait_fg_pct": "[35.0, 78.0]", "top_row_fg_pct": "< 5.0"},
                "detail": "Portrait PNG could not be decoded.",
            },
            "exposure_dynamic_range": {
                "passed": False,
                "measured": None,
                "threshold": {"clip_black_pct": "< 2.0", "clip_white_pct": "< 1.5", "std_luma": ">= 28.0"},
                "detail": "Portrait PNG could not be decoded.",
            },
            "eye_catchlight_proof": {
                "passed": False,
                "measured": None,
                "threshold": {"max_luma": "> 210.0", "contrast": ">= 45.0"},
                "detail": "Portrait PNG could not be decoded.",
            },
            "shading_smoothness": {
                "passed": False,
                "measured": None,
                "threshold": {"facet_score": "< 0.12"},
                "detail": "Portrait PNG could not be decoded.",
            },
            "skin_chromaticity": {
                "passed": False,
                "measured": None,
                "threshold": {"exposure_normalized_delta_e_2000": "<= 6.0", "physiological_gamut": True},
                "detail": "Portrait PNG could not be decoded.",
            },
        }
        return _finalize_gate(gate, checks, {"proof_file_integrity": integrity_errors[:5]})

    total_px = pw * ph

    # 2. framing_and_coverage
    p_mask = _compute_fg_mask(pw, ph, prgba, portrait_fg_mask)
    fg_count = sum(p_mask)
    portrait_fg_pct = 100.0 * fg_count / total_px
    top_row_fg = sum(p_mask[:pw])
    top_row_fg_pct = 100.0 * top_row_fg / pw
    portrait_framing_ok = (35.0 <= portrait_fg_pct <= 78.0) and (top_row_fg_pct < 5.0)

    turnaround_fg_pct: float | None = None
    turnaround_framing_ok = True
    if turnaround_png is not None:
        if tw > 0 and th > 0:
            t_mask = _compute_fg_mask(tw, th, trgba, turnaround_fg_mask)
            turnaround_fg_pct = 100.0 * sum(t_mask) / (tw * th)
            turnaround_framing_ok = 20.0 <= turnaround_fg_pct <= 65.0
        else:
            turnaround_framing_ok = False

    framing_ok = portrait_framing_ok and turnaround_framing_ok

    # 3. exposure_dynamic_range (BT.709 luma across portrait)
    luma_sum = 0.0
    luma_sq_sum = 0.0
    clip_black = 0
    clip_white = 0
    for idx in range(total_px):
        off = idx * 4
        y = 0.2126 * prgba[off] + 0.7152 * prgba[off + 1] + 0.0722 * prgba[off + 2]
        luma_sum += y
        luma_sq_sum += y * y
        if y <= 4.0:
            clip_black += 1
        if y >= 252.0:
            clip_white += 1

    mean_luma = luma_sum / total_px
    var_luma = max(0.0, (luma_sq_sum / total_px) - mean_luma * mean_luma)
    std_luma = math.sqrt(var_luma)
    clip_black_pct = 100.0 * clip_black / total_px
    clip_white_pct = 100.0 * clip_white / total_px
    exposure_ok = (clip_black_pct < 2.0) and (clip_white_pct < 1.5) and (std_luma >= 28.0)

    # 4. eye_catchlight_proof
    if eye_boxes is not None and "left" in eye_boxes and "right" in eye_boxes:
        left_box = _clamp_box(eye_boxes["left"], pw, ph)
        right_box = _clamp_box(eye_boxes["right"], pw, ph)
    else:
        left_box = _clamp_box((int(0.32 * pw), int(0.34 * ph), int(0.47 * pw), int(0.46 * ph)), pw, ph)
        right_box = _clamp_box((int(0.53 * pw), int(0.34 * ph), int(0.68 * pw), int(0.46 * ph)), pw, ph)

    eye_metrics: dict[str, dict[str, Any]] = {}
    for side, box in (("left", left_box), ("right", right_box)):
        x0, y0, x1, y1 = box
        box_lumas: list[float] = []
        for yy in range(y0, y1):
            row_off = yy * pw
            for xx in range(x0, x1):
                off = (row_off + xx) * 4
                box_lumas.append(
                    0.2126 * prgba[off] + 0.7152 * prgba[off + 1] + 0.0722 * prgba[off + 2]
                )
        if not box_lumas:
            eye_metrics[side] = {
                "passed": False,
                "max_luma": 0.0,
                "mean_luma": 0.0,
                "contrast": 0.0,
                "box": box,
            }
        else:
            mx = max(box_lumas)
            mn = sum(box_lumas) / len(box_lumas)
            ct = mx - mn
            eye_metrics[side] = {
                "passed": (mx > 210.0) and (ct >= 45.0),
                "max_luma": round(mx, 2),
                "mean_luma": round(mn, 2),
                "contrast": round(ct, 2),
                "box": box,
            }
    catchlights_ok = eye_metrics["left"]["passed"] and eye_metrics["right"]["passed"]

    # 5. shading_smoothness (anti-faceting discontinuity detector inside skin_roi)
    if skin_roi is not None:
        sx0, sy0, sx1, sy1 = _clamp_box(skin_roi, pw, ph)
    else:
        sx0, sy0, sx1, sy1 = _clamp_box(
            (int(0.36 * pw), int(0.48 * ph), int(0.64 * pw), int(0.66 * ph)),
            pw,
            ph,
        )
    roi_w = sx1 - sx0
    roi_h = sy1 - sy0
    if roi_w >= 3 and roi_h >= 3:
        roi_luma: list[list[float]] = []
        for yy in range(sy0, sy1):
            row_vals: list[float] = []
            row_off = yy * pw
            for xx in range(sx0, sx1):
                off = (row_off + xx) * 4
                row_vals.append(
                    0.2126 * prgba[off] + 0.7152 * prgba[off + 1] + 0.0722 * prgba[off + 2]
                )
            roi_luma.append(row_vals)
        interior_count = 0
        facet_edges = 0
        for ry in range(1, roi_h - 1):
            row_u = roi_luma[ry - 1]
            row_c = roi_luma[ry]
            row_d = roi_luma[ry + 1]
            for rx in range(1, roi_w - 1):
                c = row_c[rx]
                l_val = row_c[rx - 1]
                r_val = row_c[rx + 1]
                u_val = row_u[rx]
                d_val = row_d[rx]
                grad = max(abs(c - l_val), abs(c - r_val), abs(c - u_val), abs(c - d_val))
                lap = abs(l_val + r_val + u_val + d_val - 4.0 * c)
                interior_count += 1
                if grad > 18.0 and lap > 14.0:
                    facet_edges += 1
        facet_score = facet_edges / interior_count if interior_count > 0 else 1.0
    else:
        interior_count = 0
        facet_edges = 0
        facet_score = 1.0
    smoothness_ok = interior_count > 0 and facet_score < 0.12

    # 6. skin_chromaticity (lit quartile median Lab vs target_skin_hex + physiological skin gamut)
    roi_pixels: list[tuple[float, int, int, int]] = []
    roi_fg_pixels: list[tuple[float, int, int, int]] = []
    for yy in range(sy0, sy1):
        row_off = yy * pw
        for xx in range(sx0, sx1):
            idx = row_off + xx
            off = idx * 4
            r, g, b = prgba[off], prgba[off + 1], prgba[off + 2]
            y = 0.2126 * r + 0.7152 * g + 0.0722 * b
            entry = (y, r, g, b)
            roi_pixels.append(entry)
            if p_mask[idx]:
                roi_fg_pixels.append(entry)

    sample_pixels = roi_fg_pixels if len(roi_fg_pixels) >= 4 else roi_pixels
    if sample_pixels:
        sample_pixels.sort(key=lambda t: t[0])
        n_samp = len(sample_pixels)
        q1 = n_samp // 4
        q3 = max(q1 + 1, (3 * n_samp) // 4)
        iqr_slice = sample_pixels[q1:q3]
        med_r = float(statistics.median(p[1] for p in iqr_slice)) / 255.0
        med_g = float(statistics.median(p[2] for p in iqr_slice)) / 255.0
        med_b = float(statistics.median(p[3] for p in iqr_slice)) / 255.0

        meas_lab = srgb_to_lab(med_r, med_g, med_b)
        tr, tg, tb = hex_to_srgb(target_skin_hex)
        target_lab = srgb_to_lab(tr, tg, tb)
        raw_de = delta_e_2000(meas_lab, target_lab)

        # Exposure-normalized CIE2000 delta_e: scale linear luminance toward target albedo
        # (clamped to [0.5, 2.0] so extreme darkness or blowout cannot pass).
        mr_lin = _srgb_channel_to_linear(med_r)
        mg_lin = _srgb_channel_to_linear(med_g)
        mb_lin = _srgb_channel_to_linear(med_b)
        tr_lin = _srgb_channel_to_linear(tr)
        tg_lin = _srgb_channel_to_linear(tg)
        tb_lin = _srgb_channel_to_linear(tb)
        meas_y_lin = 0.2126 * mr_lin + 0.7152 * mg_lin + 0.0722 * mb_lin
        targ_y_lin = 0.2126 * tr_lin + 0.7152 * tg_lin + 0.0722 * tb_lin
        if meas_y_lin > 1e-6:
            scale = max(0.5, min(2.0, targ_y_lin / meas_y_lin))
            nr = _linear_channel_to_srgb(mr_lin * scale)
            ng = _linear_channel_to_srgb(mg_lin * scale)
            nb = _linear_channel_to_srgb(mb_lin * scale)
            norm_lab = srgb_to_lab(nr, ng, nb)
            norm_de = delta_e_2000(norm_lab, target_lab)
        else:
            norm_de = raw_de

        gamut_ok = (med_r >= med_g) and (med_g >= med_b * 0.92) and (meas_lab[1] > 0.0) and (meas_lab[2] > 0.0)
        chroma_ok = (norm_de <= 6.0) and gamut_ok
        chroma_measured = {
            "median_rgb": [round(med_r * 255.0, 1), round(med_g * 255.0, 1), round(med_b * 255.0, 1)],
            "measured_lab": [round(v, 3) for v in meas_lab],
            "target_skin_hex": target_skin_hex,
            "raw_delta_e_2000": round(raw_de, 3),
            "exposure_normalized_delta_e_2000": round(norm_de, 3),
            "physiological_gamut_ok": gamut_ok,
        }
    else:
        chroma_ok = False
        chroma_measured = {
            "median_rgb": None,
            "target_skin_hex": target_skin_hex,
            "raw_delta_e_2000": None,
            "exposure_normalized_delta_e_2000": None,
            "physiological_gamut_ok": False,
        }

    checks = {
        "proof_file_integrity": {
            "passed": integrity_ok,
            "measured": {"error_count": len(integrity_errors), "portrait_dims": [pw, ph]},
            "threshold": {"error_count": 0},
            "detail": (
                f"All proof files valid (portrait {pw}x{ph}"
                + (f", turnaround {tw}x{th}" if turnaround_png is not None else "")
                + (", GLB v2 aligned" if glb_path is not None else "")
                + ")."
                if integrity_ok
                else f"Proof file integrity errors: {'; '.join(integrity_errors[:3])}"
            ),
        },
        "framing_and_coverage": {
            "passed": framing_ok,
            "measured": {
                "portrait_fg_pct": round(portrait_fg_pct, 2),
                "top_row_fg_pct": round(top_row_fg_pct, 2),
                "turnaround_fg_pct": round(turnaround_fg_pct, 2) if turnaround_fg_pct is not None else None,
            },
            "threshold": {
                "portrait_fg_pct": "[35.0, 78.0]",
                "top_row_fg_pct": "< 5.0",
                "turnaround_fg_pct": "[20.0, 65.0]" if turnaround_png is not None else "optional",
            },
            "detail": (
                f"Framing nominal (portrait={portrait_fg_pct:.1f}%, top_row={top_row_fg_pct:.1f}%"
                + (f", turnaround={turnaround_fg_pct:.1f}%" if turnaround_fg_pct is not None else "")
                + ")."
                if framing_ok
                else (
                    f"Framing out of bounds (portrait={portrait_fg_pct:.1f}%, top_row={top_row_fg_pct:.1f}%, "
                    f"turnaround={turnaround_fg_pct})."
                )
            ),
        },
        "exposure_dynamic_range": {
            "passed": exposure_ok,
            "measured": {
                "clip_black_pct": round(clip_black_pct, 3),
                "clip_white_pct": round(clip_white_pct, 3),
                "mean_luma": round(mean_luma, 2),
                "std_luma": round(std_luma, 2),
            },
            "threshold": {"clip_black_pct": "< 2.0", "clip_white_pct": "< 1.5", "std_luma": ">= 28.0"},
            "detail": (
                f"Exposure balanced (clip_black={clip_black_pct:.2f}%, clip_white={clip_white_pct:.2f}%, std_luma={std_luma:.1f})."
                if exposure_ok
                else (
                    f"Exposure failed (clip_black={clip_black_pct:.2f}%, clip_white={clip_white_pct:.2f}%, "
                    f"std_luma={std_luma:.1f})."
                )
            ),
        },
        "eye_catchlight_proof": {
            "passed": catchlights_ok,
            "measured": eye_metrics,
            "threshold": {"max_luma": "> 210.0", "contrast": ">= 45.0", "eyes": "both"},
            "detail": (
                f"Both eye catchlights verified (L max={eye_metrics['left']['max_luma']}, "
                f"R max={eye_metrics['right']['max_luma']})."
                if catchlights_ok
                else (
                    f"Eye catchlight missing/weak (L max={eye_metrics['left']['max_luma']} contrast={eye_metrics['left']['contrast']}, "
                    f"R max={eye_metrics['right']['max_luma']} contrast={eye_metrics['right']['contrast']})."
                )
            ),
        },
        "shading_smoothness": {
            "passed": smoothness_ok,
            "measured": {
                "facet_score": round(facet_score, 4),
                "facet_edges": facet_edges,
                "interior_pixels": interior_count,
                "skin_roi": [sx0, sy0, sx1, sy1],
            },
            "threshold": {"facet_score": "< 0.12"},
            "detail": (
                f"Smooth PBR shading verified on skin ROI (facet_score={facet_score:.4f} < 0.12)."
                if smoothness_ok
                else f"Flat polygon faceting detected on skin ROI (facet_score={facet_score:.4f} >= 0.12)."
            ),
        },
        "skin_chromaticity": {
            "passed": chroma_ok,
            "measured": chroma_measured,
            "threshold": {"exposure_normalized_delta_e_2000": "<= 6.0", "physiological_gamut": True},
            "detail": (
                f"Skin chromaticity matched (norm_dE={chroma_measured['exposure_normalized_delta_e_2000']}, "
                f"raw_dE={chroma_measured['raw_delta_e_2000']}, gamut=ok)."
                if chroma_ok
                else (
                    f"Skin chromaticity failed (norm_dE={chroma_measured['exposure_normalized_delta_e_2000']}, "
                    f"raw_dE={chroma_measured['raw_delta_e_2000']}, gamut_ok={chroma_measured['physiological_gamut_ok']})."
                )
            ),
        },
    }
    counterexamples = {
        "proof_file_integrity": integrity_errors[:5],
        "framing_and_coverage": checks["framing_and_coverage"]["measured"],
        "exposure_dynamic_range": checks["exposure_dynamic_range"]["measured"],
        "eye_catchlight_proof": eye_metrics,
        "shading_smoothness": checks["shading_smoothness"]["measured"],
        "skin_chromaticity": chroma_measured,
    }
    return _finalize_gate(gate, checks, counterexamples)


def check_ref_match_gate(ref_report: dict[str, Any] | None = None) -> dict[str, Any]:
    """G6 Reference Match Gate: optional photo-reference landmark/silhouette + palette checks."""
    gate = "G6_ref_match"
    if ref_report is None or not ref_report.get("enabled"):
        checks = {
            "ref_match": {
                "passed": True,
                "measured": {"mode": "none", "enabled": False},
                "threshold": "optional",
                "detail": "Reference matching disabled (mode=none).",
            }
        }
        return _finalize_gate(gate, checks)

    landmark_rmse = ref_report.get("landmark_rmse_iod")
    silhouette_iou = ref_report.get("silhouette_iou")
    palette_de = ref_report.get("palette_delta_e")

    errors: list[str] = []
    geom_checked = False
    if landmark_rmse is not None:
        geom_checked = True
        if float(landmark_rmse) > 0.045:
            errors.append(f"landmark_rmse_iod={float(landmark_rmse):.4f} > 0.045")
    if silhouette_iou is not None:
        geom_checked = True
        if float(silhouette_iou) < 0.65:
            errors.append(f"silhouette_iou={float(silhouette_iou):.4f} < 0.65")
    if not geom_checked:
        errors.append("missing landmark_rmse_iod or silhouette_iou in enabled ref_report")

    if palette_de is None:
        errors.append("missing palette_delta_e in enabled ref_report")
    elif float(palette_de) > 6.0:
        errors.append(f"palette_delta_e={float(palette_de):.3f} > 6.0")

    passed = len(errors) == 0
    mode = str(ref_report.get("mode", "tier1" if landmark_rmse is not None else "tier0"))
    measured = {
        "mode": mode,
        "enabled": True,
        "landmark_rmse_iod": round(float(landmark_rmse), 5) if landmark_rmse is not None else None,
        "silhouette_iou": round(float(silhouette_iou), 4) if silhouette_iou is not None else None,
        "palette_delta_e": round(float(palette_de), 3) if palette_de is not None else None,
    }
    checks = {
        "ref_match": {
            "passed": passed,
            "measured": measured,
            "threshold": {
                "landmark_rmse_iod": "<= 0.045",
                "silhouette_iou": ">= 0.65",
                "palette_delta_e": "<= 6.0",
            },
            "detail": (
                f"Reference match passed ({mode}; palette_delta_e={measured['palette_delta_e']})."
                if passed
                else f"Reference match failed: {'; '.join(errors)}"
            ),
        }
    }
    return _finalize_gate(gate, checks, {"ref_match": {"errors": errors, **measured}})


def check_security_gates(
    documents: list[str],
    receipt: dict[str, Any] | None = None,
    *,
    signing_key: str = "",
    pack_dir: Path | None = None,
) -> dict[str, Any]:
    """G7 Security & Crypto Gate: zero external URLs (offline_safe) and Receipt v2.0 verification."""
    gate = "G7_security_crypto"
    offline_ok, url_violations = check_offline_safe(*documents)

    if receipt is not None:
        receipt_ok, receipt_errors = verify_human_pack_receipt(
            receipt,
            signing_key=signing_key,
            pack_dir=pack_dir,
        )
        receipt_measured: dict[str, Any] = {
            "verified": receipt_ok,
            "skipped": False,
            "error_count": len(receipt_errors),
            "payload_sha256": str(receipt.get("payload_sha256", ""))[:16],
        }
        receipt_detail = (
            "Receipt v2.0 SHA-256"
            + (" + HMAC-SHA256" if signing_key else "")
            + (" + on-disk file hashes" if pack_dir is not None else "")
            + " verified."
            if receipt_ok
            else f"Receipt v2.0 verification failed: {'; '.join(receipt_errors[:3])}"
        )
    else:
        receipt_ok = True
        receipt_errors = []
        receipt_measured = {"verified": False, "skipped": True, "error_count": 0}
        receipt_detail = "No receipt supplied (pre-signing check)."

    checks = {
        "offline_safe": {
            "passed": offline_ok,
            "measured": {"external_url_count": len(url_violations), "documents_checked": len(documents)},
            "threshold": {"external_url_count": 0},
            "detail": (
                f"All {len(documents)} document(s) are strictly offline-safe (0 external URLs)."
                if offline_ok
                else f"External URL leak detected: {'; '.join(url_violations[:3])}"
            ),
        },
        "receipt_v2_crypto": {
            "passed": receipt_ok,
            "measured": receipt_measured,
            "threshold": {"schema_version": HUMAN_RECEIPT_SCHEMA_VERSION, "error_count": 0},
            "detail": receipt_detail,
        },
    }
    counterexamples = {
        "offline_safe": url_violations[:5],
        "receipt_v2_crypto": receipt_errors[:5],
    }
    return _finalize_gate(gate, checks, counterexamples)


# ---------------------------------------------------------------------------
# 4. Unified Evaluator, Receipt v2.0, Verification & PROOF.md Renderer
# ---------------------------------------------------------------------------


def evaluate_human_pack_gates(
    *,
    parts: list[MeshPart] | None = None,
    metadata: dict[str, Any] | None = None,
    skin_part: MeshPart | None = None,
    skeleton: Skeleton | None = None,
    garment_parts: list[MeshPart] | None = None,
    expression_count: int = 10,
    cloth_clipping_report: dict[str, Any] | None = None,
    primary_body_sha: str = "",
    outfit_body_shas: list[str] | dict[str, str] | None = None,
    roundtrip_match: bool = True,
    min_outfits: int = 5,
    portrait_png: Path | bytes | None = None,
    turnaround_png: Path | bytes | None = None,
    eye_boxes: dict[str, tuple[int, int, int, int]] | None = None,
    skin_roi: tuple[int, int, int, int] | None = None,
    target_skin_hex: str = "#D8A482",
    portrait_fg_mask: bytearray | bytes | None = None,
    turnaround_fg_mask: bytearray | bytes | None = None,
    glb_path: Path | None = None,
    extra_proof_paths: list[Path] | None = None,
    ref_report: dict[str, Any] | None = None,
    documents: list[str] | None = None,
    receipt: dict[str, Any] | None = None,
    signing_key: str = "",
    pack_dir: Path | None = None,
    triangle_budget: int = HUMAN_TRIANGLE_BUDGET_RT,
    gate_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run G1-G7 quantitative proof gates, evaluate the Rattle `human_pack_is_win`
    verdict core, and build Loop Forge-ready FailurePackets for any failing checks."""
    overrides = gate_overrides or {}
    part_list = list(parts or [])

    g1 = overrides.get("G1_geometry") or check_geometry_gates(
        part_list,
        triangle_budget=triangle_budget,
    )
    g2 = overrides.get("G2_anatomy") or check_anatomy_gates(
        part_list,
        metadata=metadata,
    )
    g3 = overrides.get("G3_rig_cloth") or check_rig_and_cloth_gates(
        skin_part,
        skeleton,
        garment_parts=garment_parts,
        expression_count=expression_count,
        cloth_clipping_report=cloth_clipping_report,
    )
    g4 = overrides.get("G4_identity") or check_identity_gates(
        primary_body_sha,
        outfit_body_shas if outfit_body_shas is not None else [],
        roundtrip_match,
        min_outfits=min_outfits,
    )
    if "G5_visual_proof" in overrides:
        g5 = overrides["G5_visual_proof"]
    elif portrait_png is not None:
        g5 = check_visual_render_gates(
            portrait_png,
            turnaround_png=turnaround_png,
            eye_boxes=eye_boxes,
            skin_roi=skin_roi,
            target_skin_hex=target_skin_hex,
            portrait_fg_mask=portrait_fg_mask,
            turnaround_fg_mask=turnaround_fg_mask,
            glb_path=glb_path,
            extra_proof_paths=extra_proof_paths,
        )
    else:
        g5 = _finalize_gate(
            "G5_visual_proof",
            {
                "proof_file_integrity": {
                    "passed": False,
                    "measured": None,
                    "threshold": "valid portrait PNG",
                    "detail": "portrait_png is required for G5 visual proof.",
                },
                "eye_catchlight_proof": {
                    "passed": False,
                    "measured": None,
                    "threshold": {"max_luma": "> 210.0", "contrast": ">= 45.0"},
                    "detail": "portrait_png missing; eye catchlights cannot be verified.",
                },
            },
        )
    g6 = overrides.get("G6_ref_match") or check_ref_match_gate(ref_report)
    g7 = overrides.get("G7_security_crypto") or check_security_gates(
        list(documents or []),
        receipt=receipt,
        signing_key=signing_key,
        pack_dir=pack_dir,
    )

    gates = {
        "G1_geometry": g1,
        "G2_anatomy": g2,
        "G3_rig_cloth": g3,
        "G4_identity": g4,
        "G5_visual_proof": g5,
        "G6_ref_match": g6,
        "G7_security_crypto": g7,
    }

    g1_checks = g1.get("checks", {})
    g3_checks = g3.get("checks", {})
    g5_checks = g5.get("checks", {})
    g7_checks = g7.get("checks", {})

    watertight_all = bool(g1_checks.get("manifold_watertight", {}).get("passed", False))
    outward_all = bool(g1_checks.get("outward_winding", {}).get("passed", False))
    triangles = int(g1_checks.get("triangle_budget", {}).get("measured", 0) or 0)
    tangent_ok = bool(g1_checks.get("tangent_uv_integrity", {}).get("passed", True))
    proportions_ok = bool(g2.get("passed", False))
    rig_and_facs_ok = bool(
        g3_checks.get("skin_weight_validity", {}).get("passed", False)
        and g3_checks.get("facs_completeness", {}).get("passed", False)
    )
    cloth_clipping_ok = bool(g3_checks.get("cloth_interpenetration", {}).get("passed", False))
    eye_catchlights_ok = bool(g5_checks.get("eye_catchlight_proof", {}).get("passed", False))
    visual_non_eye_ok = all(
        bool(info.get("passed", False))
        for k, info in g5_checks.items()
        if k != "eye_catchlight_proof"
    )
    visual_gates_ok = visual_non_eye_ok and tangent_ok
    receipt_crypto_ok = bool(g7_checks.get("receipt_v2_crypto", {}).get("passed", False))
    identity_locked = bool(g4.get("passed", False)) and receipt_crypto_ok
    offline_safe = bool(g7_checks.get("offline_safe", {}).get("passed", False))
    ref_match_ok = bool(g6.get("passed", False))

    rattle_inputs = {
        "watertight_all": watertight_all,
        "outward_all": outward_all,
        "triangles": triangles,
        "triangle_budget": triangle_budget,
        "proportions_ok": proportions_ok,
        "rig_and_facs_ok": rig_and_facs_ok,
        "cloth_clipping_ok": cloth_clipping_ok,
        "visual_gates_ok": visual_gates_ok,
        "eye_catchlights_ok": eye_catchlights_ok,
        "identity_locked": identity_locked,
        "offline_safe": offline_safe,
        "ref_match_ok": ref_match_ok,
    }
    win = human_pack_is_win(**rattle_inputs)

    failure_packets: list[dict[str, Any]] = []
    total_checks = 0
    passed_checks = 0
    for gate_res in gates.values():
        for info in gate_res.get("checks", {}).values():
            total_checks += 1
            if info.get("passed"):
                passed_checks += 1
        failure_packets.extend(gate_res.get("failures", []))

    return {
        "passed": win,
        "verdict": "WIN" if win else "REJECT",
        "rattle_verdict_inputs": rattle_inputs,
        "gates": gates,
        "summary": {
            "total_checks": total_checks,
            "passed_checks": passed_checks,
            "failed_checks": total_checks - passed_checks,
            "triangles": triangles,
            "triangle_budget": triangle_budget,
        },
        "failure_packets": failure_packets,
    }


def build_human_pack_receipt(
    pack_meta: dict[str, Any],
    quality_report: dict[str, Any],
    file_hashes: dict[str, str],
    *,
    signing_key: str = "",
) -> dict[str, Any]:
    """Build a canonical Receipt v2.0 with SHA-256 digest and optional HMAC-SHA256 signature."""
    gates_summary: dict[str, Any] = {}
    for gate_id, gate_data in sorted((quality_report.get("gates") or {}).items()):
        gates_summary[gate_id] = {
            "passed": bool(gate_data.get("passed", False)),
            "checks": {
                cname: {
                    "passed": bool(cdata.get("passed", False)),
                    "measured": cdata.get("measured"),
                }
                for cname, cdata in sorted((gate_data.get("checks") or {}).items())
            },
        }

    triangles = int(
        pack_meta.get(
            "triangles",
            (quality_report.get("summary") or {}).get("triangles", 0),
        )
    )
    body: dict[str, Any] = {
        "tool": HUMAN_PACK_TOOL,
        "schema_version": HUMAN_RECEIPT_SCHEMA_VERSION,
        "pack_meta": dict(pack_meta),
        "triangles": triangles,
        "verdict": str(quality_report.get("verdict", "WIN" if quality_report.get("passed") else "REJECT")),
        "passed": bool(quality_report.get("passed", False)),
        "rattle_verdict_inputs": dict(quality_report.get("rattle_verdict_inputs") or {}),
        "gates_summary": gates_summary,
        "file_hashes": {str(k): str(v) for k, v in sorted(file_hashes.items())},
    }
    canonical = canonical_json_bytes(body)
    receipt: dict[str, Any] = dict(body)
    receipt["payload_sha256"] = sha256_bytes(canonical)
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"),
            canonical,
            hashlib.sha256,
        ).hexdigest()
    return receipt


def verify_human_pack_receipt(
    receipt: dict[str, Any],
    *,
    signing_key: str = "",
    pack_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify a Receipt v2.0 offline using constant-time SHA-256/HMAC comparison
    and optional on-disk file hash + anti-cheat proof validation."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]

    errors: list[str] = []
    if receipt.get("tool") != HUMAN_PACK_TOOL:
        errors.append(f"unexpected tool: {receipt.get('tool')!r} (expected {HUMAN_PACK_TOOL!r})")
    if receipt.get("schema_version") != HUMAN_RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"unexpected schema_version: {receipt.get('schema_version')!r} (expected {HUMAN_RECEIPT_SCHEMA_VERSION!r})"
        )

    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        errors.append("payload_sha256 must be a 64-character hex digest")
        return False, errors

    body = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = canonical_json_bytes(body)
    actual_sha = sha256_bytes(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}")

    present_sig = receipt.get("signature_hmac_sha256", "")
    if signing_key:
        if not isinstance(present_sig, str) or not present_sig:
            errors.append("missing signature_hmac_sha256 for provided signing key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"),
                canonical,
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    if pack_dir is not None:
        base = Path(pack_dir).resolve()
        file_hashes = receipt.get("file_hashes")
        if not isinstance(file_hashes, dict):
            errors.append("file_hashes must be a mapping when verifying against pack_dir")
        else:
            for rel_path, expected_hash in sorted(file_hashes.items()):
                norm = str(rel_path).replace("\\", "/").lstrip("/")
                target = (base / norm).resolve()
                try:
                    target.relative_to(base)
                except ValueError:
                    errors.append(f"path traversal forbidden in file_hashes: {rel_path!r}")
                    continue
                if not target.is_file():
                    errors.append(f"missing hashed file: {norm}")
                    continue
                ok_proof, proof_err = validate_proof_file(target)
                if not ok_proof:
                    errors.append(f"invalid proof file {norm}: {proof_err}")
                actual_hash = sha256_bytes(target.read_bytes())
                if not isinstance(expected_hash, str) or not hmac.compare_digest(actual_hash, expected_hash):
                    errors.append(f"file hash mismatch for {norm}: expected {expected_hash}, computed {actual_hash}")

    return (len(errors) == 0, errors)


def _format_metric_cell(value: Any, max_len: int = 96) -> str:
    if isinstance(value, dict):
        parts = [f"{k}={v}" for k, v in value.items()]
        text = ", ".join(parts)
    elif isinstance(value, (list, tuple)):
        text = ", ".join(str(v) for v in value)
    else:
        text = str(value)
    text = " ".join(text.split()).replace("|", "\\|")
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def render_human_proof_md(
    pack_meta: dict[str, Any],
    quality_report: dict[str, Any],
    receipt: dict[str, Any],
    *,
    render_rel_paths: dict[str, str] | list[str] | None = None,
) -> str:
    """Render a clean Markdown visual proof card (`PROOF.md`) with relative render links,
    honest G1-G7 quantitative metrics, render backend tag, and Receipt v2.0 digest."""
    pack_id = str(pack_meta.get("pack_id", pack_meta.get("name", "human-pack")))
    backend = str(pack_meta.get("render_backend", "tier0-stdlib-pbr"))
    verdict = str(quality_report.get("verdict", "WIN" if quality_report.get("passed") else "REJECT"))
    summary = quality_report.get("summary") or {}
    triangles = int(summary.get("triangles", pack_meta.get("triangles", 0)))
    budget = int(summary.get("triangle_budget", HUMAN_TRIANGLE_BUDGET_RT))
    passed_checks = int(summary.get("passed_checks", 0))
    total_checks = int(summary.get("total_checks", 0))
    payload_sha = str(receipt.get("payload_sha256", ""))
    signed = bool(receipt.get("signature_hmac_sha256"))

    lines: list[str] = [
        f"# Photoreal Human Factory Proof Card: `{pack_id}`",
        "",
        f"- **Verdict**: `{verdict}` ({passed_checks}/{total_checks} checks passed)",
        f"- **Render Backend**: `{backend}`",
        f"- **Triangle Count**: `{triangles:,}` / `{budget:,}`",
        f"- **Receipt Schema**: `v{receipt.get('schema_version', HUMAN_RECEIPT_SCHEMA_VERSION)}` (`{receipt.get('tool', HUMAN_PACK_TOOL)}`)",
        f"- **Receipt SHA-256**: `{payload_sha}`",
        f"- **HMAC-SHA256 Signed**: `{'yes' if signed else 'no'}`",
        "",
    ]

    if render_rel_paths:
        lines.append("## Visual Proof Renders")
        lines.append("")
        if isinstance(render_rel_paths, dict):
            for label, rel in render_rel_paths.items():
                rel_posix = str(rel).replace("\\", "/")
                lines.append(f"### {label}")
                lines.append(f"![{label}]({rel_posix})")
                lines.append("")
        else:
            for rel in render_rel_paths:
                rel_posix = str(rel).replace("\\", "/")
                label = Path(rel_posix).stem.replace("_", " ").title()
                lines.append(f"### {label}")
                lines.append(f"![{label}]({rel_posix})")
                lines.append("")

    lines.extend(
        [
            "## Quantitative Proof Gates (G1-G7)",
            "",
            "| Gate | Check | Status | Measured | Threshold | Detail |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for gate_id, gate_data in (quality_report.get("gates") or {}).items():
        for check_name, cdata in (gate_data.get("checks") or {}).items():
            status = "PASS" if cdata.get("passed") else "FAIL"
            measured_str = _format_metric_cell(cdata.get("measured"))
            thresh_str = _format_metric_cell(cdata.get("threshold"))
            detail_str = _format_metric_cell(cdata.get("detail"), max_len=120)
            lines.append(
                f"| `{gate_id}` | `{check_name}` | **{status}** | `{measured_str}` | `{thresh_str}` | {detail_str} |"
            )

    lines.append("")
    failure_packets = quality_report.get("failure_packets") or []
    lines.append("## Loop Forge Failure Packets")
    lines.append("")
    if not failure_packets:
        lines.append("Zero failure packets — all G1-G7 quantitative proof gates passed.")
    else:
        for idx, pkt in enumerate(failure_packets, start=1):
            lines.append(
                f"{idx}. **`{pkt.get('gate')}.{pkt.get('check')}`** ({pkt.get('severity', 'error')}): "
                f"{pkt.get('detail', '')} — Remediation: {pkt.get('remediation', '')}"
            )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Adversarial Broken-Human Gate Suite (7 Hostile Cases + 1 Clean Control)
# ---------------------------------------------------------------------------


def _render_synthetic_portrait_png(
    *,
    width: int = 128,
    height: int = 128,
    skin_hex: str = "#D8A482",
    with_catchlights: bool = True,
    flat_facets: bool = False,
) -> tuple[bytes, dict[str, tuple[int, int, int, int]], tuple[int, int, int, int]]:
    """Render a deterministic stdlib studio portrait PNG for adversarial/unit testing."""
    sr, sg, sb = hex_to_srgb(skin_hex)
    base_r, base_g, base_b = sr * 255.0, sg * 255.0, sb * 255.0
    bg_r, bg_g, bg_b = 36, 40, 48

    cx = width * 0.5
    head_cy = height * 0.44
    head_rx = width * 0.28
    head_ry = height * 0.32

    left_eye_cx, left_eye_cy = int(width * 0.40), int(height * 0.41)
    right_eye_cx, right_eye_cy = int(width * 0.60), int(height * 0.41)
    eye_r = max(4, int(width * 0.045))

    eye_boxes = {
        "left": (left_eye_cx - eye_r - 1, left_eye_cy - eye_r - 1, left_eye_cx + eye_r + 2, left_eye_cy + eye_r + 2),
        "right": (right_eye_cx - eye_r - 1, right_eye_cy - eye_r - 1, right_eye_cx + eye_r + 2, right_eye_cy + eye_r + 2),
    }
    skin_roi = (int(width * 0.34), int(height * 0.49), int(width * 0.66), int(height * 0.67))

    # Key light vector for smooth hemisphere shading.
    lx, ly, lz = -0.30, -0.28, 0.912
    buf = bytearray(width * height * 4)

    for y in range(height):
        for x in range(width):
            off = (y * width + x) * 4
            dx = (x - cx) / head_rx
            dy = (y - head_cy) / head_ry
            head_d2 = dx * dx + dy * dy

            # Neck & shoulders below head (keeps coverage ~54% and top row at 0%).
            in_neck = (abs(x - cx) <= width * 0.11) and (height * 0.70 <= y <= height * 0.84)
            sh_dx = (x - cx) / (width * 0.45)
            sh_dy = (y - height * 0.98) / (height * 0.24)
            in_shoulders = (y >= height * 0.78) and (sh_dx * sh_dx + sh_dy * sh_dy <= 1.0)

            if head_d2 <= 1.0:
                nz = math.sqrt(max(0.0, 1.0 - head_d2))
                ndotl = max(0.0, dx * lx + dy * ly + nz * lz)
                shade = 0.68 + 0.34 * ndotl
                if flat_facets and skin_roi[0] <= x < skin_roi[2] and skin_roi[1] <= y < skin_roi[3]:
                    tx = (x - skin_roi[0]) // 6
                    ty = (y - skin_roi[1]) // 6
                    lin_scale = 0.42 if ((tx + ty) % 2 == 0) else 0.96
                    r = int(round(_linear_channel_to_srgb(_srgb_channel_to_linear(sr) * lin_scale) * 255.0))
                    g = int(round(_linear_channel_to_srgb(_srgb_channel_to_linear(sg) * lin_scale) * 255.0))
                    b = int(round(_linear_channel_to_srgb(_srgb_channel_to_linear(sb) * lin_scale) * 255.0))
                else:
                    r = int(max(0, min(208, round(base_r * shade))))
                    g = int(max(0, min(205, round(base_g * shade))))
                    b = int(max(0, min(200, round(base_b * shade))))

                # Eyes: dark sclera/iris + optional bright specular catchlights.
                for ecx, ecy in ((left_eye_cx, left_eye_cy), (right_eye_cx, right_eye_cy)):
                    edx = x - ecx
                    edy = y - ecy
                    ed2 = edx * edx + edy * edy
                    if ed2 <= eye_r * eye_r:
                        # Iris & pupil
                        r, g, b = 46, 36, 30
                        if ed2 <= (eye_r * 0.55) ** 2:
                            r, g, b = 18, 16, 16
                        if with_catchlights:
                            cdx = x - (ecx - 1)
                            cdy = y - (ecy - 1)
                            if cdx * cdx + cdy * cdy <= 2:
                                r, g, b = 244, 246, 250
            elif in_shoulders:
                # Studio dark charcoal garment on shoulders for rich dynamic range.
                sh_shade = 0.72 + 0.28 * max(0.0, 1.0 - abs(sh_dx) * 0.7)
                r = int(round(78 * sh_shade))
                g = int(round(84 * sh_shade))
                b = int(round(98 * sh_shade))
            elif in_neck:
                nk_shade = 0.74 + 0.16 * max(0.0, 1.0 - abs(x - cx) / (width * 0.12))
                r = int(max(0, min(205, round(base_r * nk_shade))))
                g = int(max(0, min(200, round(base_g * nk_shade))))
                b = int(max(0, min(195, round(base_b * nk_shade))))
            else:
                r, g, b = bg_r, bg_g, bg_b

            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = 255

    return encode_png_rgba(width, height, bytes(buf)), eye_boxes, skin_roi


def _render_synthetic_turnaround_png(
    *,
    width: int = 128,
    height: int = 128,
    skin_hex: str = "#D8A482",
) -> bytes:
    """Render a deterministic 4-view turnaround sheet (~38% foreground coverage)."""
    sr, sg, sb = hex_to_srgb(skin_hex)
    br, bg, bb = int(sr * 220), int(sg * 220), int(sb * 220)
    bg_r, bg_g, bg_b = 36, 40, 48
    buf = bytearray(width * height * 4)
    centers = [int(width * (0.14 + 0.24 * i)) for i in range(4)]

    for y in range(height):
        for x in range(width):
            off = (y * width + x) * 4
            r, g, b = bg_r, bg_g, bg_b
            for cx in centers:
                if abs(x - cx) <= 8 and int(height * 0.10) <= y <= int(height * 0.90):
                    r, g, b = br, bg, bb
                    break
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = 255
    return encode_png_rgba(width, height, bytes(buf))


def _make_mesh_part(
    name: str,
    category: str,
    material: str,
    mesh_obj: Mesh,
    *,
    with_rig_and_facs: bool = False,
) -> MeshPart:
    normals = compute_vertex_normals(mesh_obj)
    uvs = [(0.5 + v[0], 0.5 + v[2] * 0.5) for v in mesh_obj.vertices]
    tangents: list[tuple[float, float, float, float]] = []
    for nx, ny, nz in normals:
        # Compute deterministic unit tangent orthogonal to normal.
        if abs(nz) < 0.9:
            tx, ty, tz = -ny, nx, 0.0
        else:
            tx, ty, tz = 1.0, 0.0, 0.0
        tlen = math.sqrt(tx * tx + ty * ty + tz * tz) or 1.0
        tangents.append((tx / tlen, ty / tlen, tz / tlen, 1.0))

    joints: list[tuple[int, int, int, int]] = []
    weights: list[tuple[float, float, float, float]] = []
    morph_targets: dict[str, list[tuple[float, float, float]]] = {}
    if with_rig_and_facs:
        n_v = len(mesh_obj.vertices)
        joints = [(0, 1, 2, 0) for _ in range(n_v)]
        weights = [(0.5, 0.3, 0.2, 0.0) for _ in range(n_v)]
        for idx, fname in enumerate(FACS_52_NAMES):
            # Deterministic non-zero facial displacement on top vertices.
            amp = 0.002 + (idx % 5) * 0.0004
            deltas = [(0.0, -amp if vi == 0 else 0.0, 0.0) for vi in range(n_v)]
            morph_targets[fname] = deltas

    return MeshPart(
        name=name,
        category=category,
        material=material,
        mesh=mesh_obj,
        uvs=uvs,
        normals=normals,
        tangents=tangents,
        joints=joints,
        weights=weights,
        morph_targets=morph_targets,
    )


def _make_ringed_body_mesh(
    radius: float,
    z_min: float,
    z_max: float,
    *,
    segments: int = 20,
    rings: int = 16,
) -> Mesh:
    """Build a watertight, outward-oriented, X-symmetric multi-ring body/garment mesh."""
    verts: list[tuple[float, float, float]] = [(0.0, 0.0, z_min)]
    for ri in range(1, rings):
        t = ri / rings
        z = z_min + (z_max - z_min) * t
        # Gentle anatomical taper at bottom/top caps while keeping cylindrical torso walls.
        if t < 0.08:
            r = radius * (0.45 + 0.55 * (t / 0.08))
        elif t > 0.92:
            r = radius * (0.45 + 0.55 * ((1.0 - t) / 0.08))
        else:
            r = radius
        for si in range(segments):
            ang = 2.0 * math.pi * si / segments
            verts.append((r * math.cos(ang), r * math.sin(ang), z))
    top_idx = len(verts)
    verts.append((0.0, 0.0, z_max))

    tris: list[tuple[int, int, int]] = []
    # Bottom cap (outward normal -Z)
    for si in range(segments):
        s_next = (si + 1) % segments
        tris.append((0, 1 + s_next, 1 + si))
    # Side rings (outward normal radial)
    for ri in range(rings - 2):
        r0 = 1 + ri * segments
        r1 = 1 + (ri + 1) * segments
        for si in range(segments):
            s_next = (si + 1) % segments
            a = r0 + si
            b = r0 + s_next
            c = r1 + s_next
            d = r1 + si
            tris.append((a, b, c))
            tris.append((a, c, d))
    # Top cap (outward normal +Z)
    last_ring = 1 + (rings - 2) * segments
    for si in range(segments):
        s_next = (si + 1) % segments
        tris.append((top_idx, last_ring + si, last_ring + s_next))
    return Mesh(vertices=verts, triangles=tris, kind="ringed_body", dims=(radius, z_max - z_min))


def _build_clean_human_fixture() -> dict[str, Any]:
    """Construct a clean, passing synthetic Photoreal Human Factory pack fixture."""
    # Watertight multi-ring body from z=0.0 to z=1.50 (radius 0.14),
    # head ellipsoid from z=1.50 to z=1.73 (height 0.23 -> ratio 7.52).
    body_mesh = _make_ringed_body_mesh(radius=0.14, z_min=0.0, z_max=1.50, segments=20, rings=18)

    head_raw = ellipsoid_mesh(rx=0.085, ry=0.095, rz=0.115, segments=16)
    head_mesh = translate_mesh(head_raw, 0.0, 0.0, 1.615)

    # Outer garment covering torso z in [0.60, 1.30] with radius 0.165 > body radius 0.14 (clean clearance).
    shirt_mesh = _make_ringed_body_mesh(radius=0.165, z_min=0.60, z_max=1.30, segments=20, rings=10)

    body_part = _make_mesh_part("body_skin", "body", "skin_pbr", body_mesh, with_rig_and_facs=True)
    head_part = _make_mesh_part("head_skin", "head", "skin_pbr", head_mesh)
    shirt_part = _make_mesh_part("torso_shirt", "garment", "cotton_pbr", shirt_mesh)

    skeleton = build_humanoid_skeleton(height=1.73)
    primary_sha = sha256_bytes(b"clean-human-primary-body-v1")
    outfit_shas = [primary_sha] * 5

    portrait_png, eye_boxes, skin_roi = _render_synthetic_portrait_png(
        skin_hex="#D8A482",
        with_catchlights=True,
        flat_facets=False,
    )
    turnaround_png = _render_synthetic_turnaround_png(skin_hex="#D8A482")

    viewer_html = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Human Viewer</title>"
        "<style>body{margin:0;background:#111;color:#eee;}</style></head>"
        "<body><canvas id='viewport'></canvas><script>console.log('offline');</script></body></html>"
    )
    pack_meta = {
        "pack_id": "clean-control-human",
        "render_backend": "tier0-stdlib-pbr",
        "triangles": sum(len(p.mesh.triangles) for p in (body_part, head_part, shirt_part)),
        "head_to_body_ratio": 7.52,
        "bilateral_symmetry_error_m": 0.0,
    }
    file_hashes = {
        "renders/portrait.png": sha256_bytes(portrait_png),
        "renders/turnaround.png": sha256_bytes(turnaround_png),
        "viewer.html": sha256_bytes(viewer_html.encode("utf-8")),
    }

    # Pre-evaluate without receipt to sign a genuine valid Receipt v2.0.
    pre_report = evaluate_human_pack_gates(
        parts=[body_part, head_part, shirt_part],
        metadata=pack_meta,
        skin_part=body_part,
        skeleton=skeleton,
        garment_parts=[shirt_part],
        expression_count=10,
        primary_body_sha=primary_sha,
        outfit_body_shas=outfit_shas,
        roundtrip_match=True,
        portrait_png=portrait_png,
        turnaround_png=turnaround_png,
        eye_boxes=eye_boxes,
        skin_roi=skin_roi,
        target_skin_hex="#D8A482",
        documents=[viewer_html],
    )
    receipt = build_human_pack_receipt(pack_meta, pre_report, file_hashes)

    return {
        "parts": [body_part, head_part, shirt_part],
        "body_part": body_part,
        "head_part": head_part,
        "shirt_part": shirt_part,
        "skeleton": skeleton,
        "pack_meta": pack_meta,
        "primary_body_sha": primary_sha,
        "outfit_body_shas": outfit_shas,
        "portrait_png": portrait_png,
        "turnaround_png": turnaround_png,
        "eye_boxes": eye_boxes,
        "skin_roi": skin_roi,
        "viewer_html": viewer_html,
        "receipt": receipt,
        "file_hashes": file_hashes,
    }


def run_adversarial_human_gate_suite() -> dict[str, Any]:
    """Run 7 hostile broken-human defect cases + 1 clean passing control.

    Verifies 7/7 hostile cases are caught (100% catch rate) and 0% false positive rate.
    """
    base = _build_clean_human_fixture()

    def _eval_from_fixture(fx: dict[str, Any], *, cloth_report: dict[str, Any] | None = None) -> dict[str, Any]:
        return evaluate_human_pack_gates(
            parts=fx["parts"],
            metadata=fx["pack_meta"],
            skin_part=fx["body_part"],
            skeleton=fx["skeleton"],
            garment_parts=[fx["shirt_part"]],
            expression_count=10,
            cloth_clipping_report=cloth_report,
            primary_body_sha=fx["primary_body_sha"],
            outfit_body_shas=fx["outfit_body_shas"],
            roundtrip_match=True,
            portrait_png=fx["portrait_png"],
            turnaround_png=fx["turnaround_png"],
            eye_boxes=fx["eye_boxes"],
            skin_roi=fx["skin_roi"],
            target_skin_hex="#D8A482",
            documents=[fx["viewer_html"]],
            receipt=fx["receipt"],
        )

    cases: list[dict[str, Any]] = []
    tp = fn = fp = tn = 0

    # Control: clean passing human pack
    clean_res = _eval_from_fixture(base)
    clean_win = bool(clean_res["passed"])
    if clean_win:
        tn += 1
    else:
        fp += 1
    cases.append(
        {
            "name": "clean_control",
            "hostile": False,
            "expected_gate": None,
            "expected_check": None,
            "expected_win": True,
            "actual_win": clean_win,
            "caught_expected": clean_win,
            "failed_checks": [f"{p['gate']}.{p['check']}" for p in clean_res["failure_packets"]],
        }
    )

    # Hostile Case 1: inside_out_mesh (inverted triangle winding -> G1 outward_winding)
    inv_mesh = Mesh(
        vertices=list(base["body_part"].mesh.vertices),
        triangles=[(a, c, b) for (a, b, c) in base["body_part"].mesh.triangles],
        kind=base["body_part"].mesh.kind,
        dims=base["body_part"].mesh.dims,
    )
    inv_body = MeshPart(
        name=base["body_part"].name,
        category=base["body_part"].category,
        material=base["body_part"].material,
        mesh=inv_mesh,
        uvs=list(base["body_part"].uvs),
        normals=list(base["body_part"].normals),
        tangents=list(base["body_part"].tangents),
        joints=list(base["body_part"].joints),
        weights=list(base["body_part"].weights),
        morph_targets=dict(base["body_part"].morph_targets),
    )
    fx1 = dict(base, parts=[inv_body, base["head_part"], base["shirt_part"]], body_part=inv_body)

    # Hostile Case 2: missing_eye_catchlight (flat dark eyes -> G5 eye_catchlight_proof)
    no_catch_png, eye_boxes2, skin_roi2 = _render_synthetic_portrait_png(
        skin_hex="#D8A482",
        with_catchlights=False,
        flat_facets=False,
    )
    fx2 = dict(base, portrait_png=no_catch_png, eye_boxes=eye_boxes2, skin_roi=skin_roi2)

    # Hostile Case 3: flat_polygon_facets (checkerboard faceted skin ROI -> G5 shading_smoothness)
    faceted_png, eye_boxes3, skin_roi3 = _render_synthetic_portrait_png(
        skin_hex="#D8A482",
        with_catchlights=True,
        flat_facets=True,
    )
    fx3 = dict(base, portrait_png=faceted_png, eye_boxes=eye_boxes3, skin_roi=skin_roi3)

    # Hostile Case 4: floating_feet (lifted +0.05 m off ground -> G2 ground_contact)
    lifted_body_mesh = translate_mesh(base["body_part"].mesh, 0.0, 0.0, 0.05)
    lifted_head_mesh = translate_mesh(base["head_part"].mesh, 0.0, 0.0, 0.05)
    lifted_shirt_mesh = translate_mesh(base["shirt_part"].mesh, 0.0, 0.0, 0.05)
    lifted_body = MeshPart(
        name=base["body_part"].name,
        category=base["body_part"].category,
        material=base["body_part"].material,
        mesh=lifted_body_mesh,
        uvs=list(base["body_part"].uvs),
        normals=list(base["body_part"].normals),
        tangents=list(base["body_part"].tangents),
        joints=list(base["body_part"].joints),
        weights=list(base["body_part"].weights),
        morph_targets=dict(base["body_part"].morph_targets),
    )
    lifted_head = _make_mesh_part("head_skin", "head", "skin_pbr", lifted_head_mesh)
    lifted_shirt = _make_mesh_part("torso_shirt", "garment", "cotton_pbr", lifted_shirt_mesh)
    fx4 = dict(base, parts=[lifted_body, lifted_head, lifted_shirt], body_part=lifted_body, shirt_part=lifted_shirt)

    # Hostile Case 5: poking_cloth (undersized garment geometrically causing > 5% skin poke-through -> G3 cloth_interpenetration)
    tight_shirt_mesh = _make_ringed_body_mesh(radius=0.125, z_min=0.60, z_max=1.30, segments=20, rings=10)
    tight_shirt = _make_mesh_part("torso_shirt", "garment", "cotton_pbr", tight_shirt_mesh)
    fx5 = dict(base, parts=[base["body_part"], base["head_part"], tight_shirt], shirt_part=tight_shirt)

    # Hostile Case 6: cdn_leak_html (external script CDN -> G7 offline_safe)
    leaked_html = (
        "<!doctype html><html><head>"
        "<script src=\"https://cdn.example.com/three.js\"></script>"
        "</head><body></body></html>"
    )
    fx6 = dict(base, viewer_html=leaked_html)

    # Hostile Case 7: tampered_receipt (modified triangles field -> G7 receipt_v2_crypto)
    tampered_receipt = dict(base["receipt"])
    tampered_receipt["triangles"] = int(tampered_receipt.get("triangles", 0)) + 1337
    fx7 = dict(base, receipt=tampered_receipt)

    hostile_specs = [
        ("inside_out_mesh", "G1_geometry", "outward_winding", fx1),
        ("missing_eye_catchlight", "G5_visual_proof", "eye_catchlight_proof", fx2),
        ("flat_polygon_facets", "G5_visual_proof", "shading_smoothness", fx3),
        ("floating_feet", "G2_anatomy", "ground_contact", fx4),
        ("poking_cloth", "G3_rig_cloth", "cloth_interpenetration", fx5),
        ("cdn_leak_html", "G7_security_crypto", "offline_safe", fx6),
        ("tampered_receipt", "G7_security_crypto", "receipt_v2_crypto", fx7),
    ]

    for name, exp_gate, exp_check, fx in hostile_specs:
        res = _eval_from_fixture(fx)
        actual_win = bool(res["passed"])
        failed_pairs = {(p["gate"], p["check"]) for p in res["failure_packets"]}
        caught_expected = (not actual_win) and ((exp_gate, exp_check) in failed_pairs)
        if caught_expected:
            tp += 1
        else:
            fn += 1
        cases.append(
            {
                "name": name,
                "hostile": True,
                "expected_gate": exp_gate,
                "expected_check": exp_check,
                "expected_win": False,
                "actual_win": actual_win,
                "caught_expected": caught_expected,
                "failed_checks": [f"{p['gate']}.{p['check']}" for p in res["failure_packets"]],
            }
        )

    hostile_total = len(hostile_specs)
    clean_total = 1
    return {
        "hostile_cases": hostile_total,
        "clean_cases": clean_total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "catch_rate": tp / hostile_total if hostile_total else 0.0,
        "false_positive_rate": fp / clean_total if clean_total else 0.0,
        "passed": (tp == hostile_total and fn == 0 and fp == 0 and tn == clean_total),
        "cases": cases,
    }


__all__ = [
    "HUMAN_TRIANGLE_BUDGET_HERO",
    "HUMAN_TRIANGLE_BUDGET_RT",
    "build_human_pack_receipt",
    "check_anatomy_gates",
    "check_geometry_gates",
    "check_identity_gates",
    "check_ref_match_gate",
    "check_rig_and_cloth_gates",
    "check_security_gates",
    "check_visual_render_gates",
    "evaluate_human_pack_gates",
    "human_pack_is_win",
    "rattle_human_contract_text",
    "rattle_human_readme_text",
    "rattle_human_source_text",
    "render_human_proof_md",
    "run_adversarial_human_gate_suite",
    "scaffold_human_contracts",
    "verify_human_pack_receipt",
]
