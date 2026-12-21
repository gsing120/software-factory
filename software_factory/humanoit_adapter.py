"""Humanoit integration adapter: licence-clean import + neural fine-tune hooks.

Original clean-room code. No Humanoit source copied. Humanoit editor code is
MIT (azakhary/humanoit, LICENSES.md audited 2026-12-20) but its character
models, rig data, textures and DNA are Epic/Unreal publisher terms, SAFE-Hair
is internal-noncommercial, NeDO Blender cloth is GPL-3.0, and artwork is
excluded from the MIT grant. Therefore: import only licence-clean outputs
(user-created GLB/OBJ with declared MIT/CC0/Apache/CC-BY provenance, or our
own CC0 base), quarantine everything else, never ship or train on restricted
assets. Techniques (parametric DNA, strand groom, pattern garment, MCP
viewport) are reimplemented in our factory, not copied.

Pipeline: import -> licence verdict -> convert to our DNA/parts/materials/
groom/garment -> neural dataset spec (Anchor-MoE, neural skin, distillation)
-> held-out gate vs incumbent -> promote or rollback receipt.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

ALLOWED = {"mit", "cc0", "cc0-1.0", "apache-2.0", "cc-by-4.0", "bsd-3-clause"}
RESTRICTED_MARKERS = ("unreal", "epic", "metahuman", "safe-hair",
                      "noncommercial", "non-commercial", "gpl", "proprietary",
                      "pending rights", "publisher terms", "openriglogic")


def licence_verdict(declared: str | None, *, engine: str | None = None,
                    has_dna: bool = False) -> dict[str, Any]:
    """Ship/train only on explicitly allowed licences. Unknown = quarantine."""
    text = (declared or "").strip().lower()
    reasons = []
    if engine and engine.lower() == "epic":
        reasons.append("engine=epic: MetaHuman/DNA publisher terms")
    if has_dna:
        reasons.append("DNA attachment: Epic/OpenRigLogic terms")
    for marker in RESTRICTED_MARKERS:
        if marker in text:
            reasons.append(f"restricted marker: {marker}")
    if text not in ALLOWED:
        reasons.append(f"licence not in allowlist: {declared!r}")
    clean = not reasons
    return {"licence_clean": clean, "declared": declared,
            "ship_allowed": clean, "train_allowed": clean,
            "reasons": reasons or ["allowlisted licence, no restricted markers"]}


@dataclass
class ImportedPart:
    name: str
    region: str
    verts: list[tuple[float, float, float]] = field(default_factory=list)
    tris: list[tuple[int, int, int]] = field(default_factory=list)
    material: dict[str, Any] = field(default_factory=dict)


def classify_region(name: str) -> str:
    n = name.lower()
    for region, keys in (("hair", ("hair", "brow", "lash", "groom")),
                         ("eye", ("eye", "iris", "pupil", "cornea")),
                         ("teeth", ("teeth", "tooth", "gum", "tongue")),
                         ("garment", ("shirt", "cloth", "garment", "skirt",
                                      "sweater", "pants", "dress", "wardrobe")),
                         ("skin", ("body", "head", "face", "skin", "hand",
                                   "foot", "leg", "arm", "torso"))):
        if any(k in n for k in keys):
            return region
    return "skin"


def parse_obj(text: str) -> list[ImportedPart]:
    parts: dict[str, ImportedPart] = {}
    current = "body"
    all_verts: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        bits = line.split()
        if not bits:
            continue
        if bits[0] == "v" and len(bits) >= 4:
            all_verts.append(tuple(float(x) for x in bits[1:4]))
        elif bits[0] in ("o", "g") and len(bits) > 1:
            current = bits[1]
        elif bits[0] == "usemtl" and len(bits) > 1:
            parts.setdefault(current, ImportedPart(
                current, classify_region(current))).material["name"] = bits[1]
        elif bits[0] == "f" and len(bits) >= 4:
            idx = [int(b.split("/")[0]) - 1 for b in bits[1:]]
            part = parts.setdefault(current, ImportedPart(
                current, classify_region(current)))
            base = len(part.verts)
            remap = {}
            for i in idx:
                if i not in remap:
                    remap[i] = base + len(remap)
                    part.verts.append(all_verts[i])
            for k in range(1, len(idx) - 1):
                part.tris.append((remap[idx[0]], remap[idx[k]],
                                  remap[idx[k + 1]]))
    return [p for p in parts.values() if p.tris]


def parse_glb(data: bytes) -> dict[str, Any]:
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    version, _length = struct.unpack_from("<II", data, 4)
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("GLB JSON chunk missing")
    gltf = json.loads(data[20:20 + json_len])
    bin_off = 20 + json_len
    binary = b""
    if bin_off + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
        if bin_type == 0x004E4942:
            binary = data[bin_off + 8:bin_off + 8 + bin_len]

    def accessor_values(index: int) -> list[tuple[float, ...]]:
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        comp = {5126: ("f", 4), 5123: ("H", 2), 5125: ("I", 4)}[acc["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        stride = view.get("byteStride", comp[1] * width)
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return [struct.unpack_from("<" + comp[0] * width, binary,
                                   start + i * stride)
                for i in range(acc["count"])]

    parts = []
    for mesh in gltf.get("meshes", []):
        name = mesh.get("name", "body")
        for prim in mesh.get("primitives", []):
            pos = accessor_values(prim["attributes"]["POSITION"])
            if "indices" in prim:
                flat = [int(v[0]) for v in accessor_values(prim["indices"])]
                tris = [(flat[i], flat[i + 1], flat[i + 2])
                        for i in range(0, len(flat) - 2, 3)]
            else:
                tris = [(i, i + 1, i + 2) for i in range(0, len(pos) - 2, 3)]
            material = {}
            if "material" in prim:
                src = gltf["materials"][prim["material"]]
                pbr = src.get("pbrMetallicRoughness", {})
                material = {"name": src.get("name", ""),
                            "base_color": pbr.get("baseColorFactor"),
                            "roughness": pbr.get("roughnessFactor"),
                            "metallic": pbr.get("metallicFactor")}
            parts.append(ImportedPart(name, classify_region(name),
                                      [tuple(p[:3]) for p in pos], tris,
                                      material))
    return {"version": version, "parts": parts,
            "nodes": [n.get("name", "") for n in gltf.get("nodes", [])],
            "skins": len(gltf.get("skins", [])),
            "animations": len(gltf.get("animations", [])),
            "generator": gltf.get("asset", {}).get("generator", "")}


def parse_humanoit_project(path: str | Path) -> dict[str, Any]:
    """Metadata only. Attachments are inventoried, never extracted/shipped."""
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        if "project.json" not in names:
            raise ValueError("no project.json: not a .humanoit project")
        doc = json.loads(zf.read("project.json"))
        attachments = []
        has_dna = False
        for name in names:
            if name.startswith("assets/"):
                head = zf.read(name)[:4]
                is_dna = head == b"DNA\x00"
                has_dna = has_dna or is_dna
                attachments.append({"id": name[7:], "dna_magic": is_dna,
                                    "bytes": zf.getinfo(name).file_size})
    return {"version": doc.get("version"), "engine": doc.get("engine"),
            "preset": doc.get("preset"), "name": doc.get("name"),
            "files": names, "attachments": attachments, "has_dna": has_dna,
            "keys": sorted(doc.keys())}


def convert_to_our_dna(parts: Sequence[ImportedPart]) -> dict[str, Any]:
    """Proportions/parts/materials/groom/garment in our human DNA terms."""
    verts = [v for p in parts for v in p.verts]
    if not verts:
        raise ValueError("no geometry")
    lo = [min(v[i] for v in verts) for i in range(3)]
    hi = [max(v[i] for v in verts) for i in range(3)]
    size = [hi[i] - lo[i] for i in range(3)]
    height = max(size[1], 1e-9)
    # MakeHuman/Humanoit exports may be decimetres; normalize to metres.
    unit_scale = 0.1 if height > 3.0 else 1.0
    regions: dict[str, dict[str, int]] = {}
    for p in parts:
        r = regions.setdefault(p.region, {"parts": 0, "verts": 0, "tris": 0})
        r["parts"] += 1
        r["verts"] += len(p.verts)
        r["tris"] += len(p.tris)
    return {
        "dna": {"height_m": round(height * unit_scale, 4),
                "unit_scale": unit_scale,
                "width_ratio": round(size[0] / height, 4),
                "depth_ratio": round(size[2] / height, 4),
                "bbox_min": [round(x, 4) for x in lo],
                "bbox_max": [round(x, 4) for x in hi]},
        "regions": regions,
        "parts": [{"name": p.name, "region": p.region,
                   "verts": len(p.verts), "tris": len(p.tris),
                   "material": p.material} for p in parts],
        "groom": {"hair_parts": regions.get("hair", {}).get("parts", 0),
                  "strand_source": "procedural_ours" if "hair" not in regions
                  else "imported_geometry_only"},
        "garment": {"garment_parts": regions.get("garment", {}).get("parts", 0),
                    "cloth": "our_xpbd_neural_cloth"},
        "total_tris": sum(len(p.tris) for p in parts),
    }


def neural_finetune_spec(converted: Mapping[str, Any],
                         verdict: Mapping[str, Any]) -> dict[str, Any]:
    """Dataset + hooks. Refuses restricted data outright."""
    if not verdict.get("train_allowed"):
        return {"train_allowed": False, "reason": verdict.get("reasons"),
                "fallback": "MIT techniques clean-room + our CC0 base teacher"}
    digest = hashlib.sha256(json.dumps(converted, sort_keys=True,
                                       default=str).encode()).hexdigest()
    return {
        "train_allowed": True, "dataset_hash": digest,
        "split": "deterministic hash 80/10/10, held-out expressions disjoint",
        "features": "dna proportions + region + local uv + expression(4)",
        "targets": "region residual fields (hair/eye/nose/lips/ear/skin_collar)",
        "hooks": {
            "anchor_moe": "neural_particles.NeuralParticleEngine, cap 256 active",
            "neural_skin": "neural_skin_adapter.evaluate_deformation, mm RMSE",
            "distillation": "human_v10.distill_student_v10, int8 export",
            "rattle_train": "rattle-train/src/lib.rt contracts, generated executor",
        },
        "gate": "promote only RMSE <=0.90x ridge AND <=0.97x incumbent",
    }


def evaluate_gate(*, verdict: Mapping[str, Any], candidate_hqi: float,
                  incumbent_hqi: float, preview_s: float, final_s: float,
                  blind_win: bool | None) -> dict[str, Any]:
    """Held-out promotion gate. Any failure = rollback receipt."""
    checks = {
        "licence_clean": bool(verdict.get("licence_clean")),
        "hqi_beats_incumbent_by_2": candidate_hqi >= incumbent_hqi + 2.0,
        "preview_within_1_10s": preview_s <= 1.10,
        "final_within_7s": final_s <= 7.0,
        "blind_win": blind_win is True,
    }
    promote = all(checks.values())
    return {"promote": promote, "checks": checks,
            "action": "promote" if promote else "rollback_to_incumbent",
            "candidate_hqi": candidate_hqi, "incumbent_hqi": incumbent_hqi,
            "preview_s": preview_s, "final_s": final_s}


# Measured incumbent (v176, 2026-12-20) vs Humanoit public evidence.
INCUMBENT_V176 = {"hqi_proxy": 21.19, "verdict": "REJECT, not decent",
                  "preview_s": "1.45-1.85", "final_s": 14.07,
                  "base": "CC0 MakeHuman, our renderer/materials/neural"}
HUMANOIT_EVIDENCE = {
    "repo": "azakhary/humanoit", "created": "2026-12-15",
    "stars_at_audit": 5563, "editor": "Three.js realtime viewport (claimed)",
    "published_benchmarks": None,
    "first_character_download_mb": 83,
    "quality_evidence": "README/reel renders only; artwork excluded from MIT, "
                        "character data Epic terms; no blind A/B vs ours",
    "speed_evidence": "no FPS/load/export timings published",
}


def import_asset(path: str | Path, declared_licence: str | None) -> dict[str, Any]:
    """Full import receipt. Restricted assets are quarantined, not converted
    for shipping/training (metadata conversion still shown for evaluation)."""
    path = Path(path)
    suffix = path.suffix.lower()
    engine, has_dna, parts, extra = None, False, [], {}
    if suffix == ".humanoit":
        extra = parse_humanoit_project(path)
        engine, has_dna = extra.get("engine"), extra.get("has_dna", False)
    elif suffix == ".obj":
        parts = parse_obj(path.read_text(errors="replace"))
    elif suffix == ".glb":
        parsed = parse_glb(path.read_bytes())
        parts, extra = parsed["parts"], {k: v for k, v in parsed.items()
                                         if k != "parts"}
    else:
        raise ValueError(f"unsupported import: {suffix}")
    verdict = licence_verdict(declared_licence, engine=engine, has_dna=has_dna)
    converted = convert_to_our_dna(parts) if parts else None
    return {"source": str(path), "format": suffix, "verdict": verdict,
            "converted": converted, "extra": extra,
            "neural": neural_finetune_spec(converted or {}, verdict),
            "quarantined": not verdict["licence_clean"]}
