"""Rattle Scene lane: one-sentence-to-3D interactive scenes for the factory harness.

Independent MIT implementation built exclusively on the Python 3.11+ standard
library (zero third-party runtime dependencies, zero external CDN URLs).
Supports 7 deterministic one-sentence-to-3D skills:

- ``teardown`` (3D): exploded isometric hardware/device teardown with watertight Mesh.
- ``anatomy`` (3D): layered anatomical cross-section with pulsing flow and watertight Mesh.
- ``factory-skill`` (3D): animated autonomous software factory assembly line and watertight Mesh.
- ``machine`` (3D): mechanical cutaway with rotating gears, piston, annotations, and watertight Mesh.
- ``tinycharts`` (2D iso): isometric extruded data chart & sparkline from sentence series.
- ``seecode`` (2D iso): 3D-layered architecture & call-graph diagram with animated data packets.
- ``anima`` (3D): animated bio-demo (DNA helix / mitosis / neural spike) and watertight Mesh.

Every rendered scene produces:
1. Self-contained, animated SVG (``viewBox="0 0 800 480"``, valid XML, Swiss-editorial styling).
2. Self-contained, offline-safe HTML5 interactive viewer (Explode/Layer slider, Pause/Resume,
   mesh stats & SHA-256 receipt panel; strictly zero external ``http://``/``https://`` resources).
3. Watertight 3D ``Mesh`` contract stats via ``software_factory.mesh.check_mesh_contract`` for
   all 3D skills (``None`` for 2D skills).
4. Offline-verifiable SHA-256 (+ optional HMAC-SHA256) scene receipt.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import html
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

from .mesh import (
    MaterialSpec,
    Mesh,
    MeshPart,
    beveled_box_mesh,
    box_mesh,
    check_mesh_contract,
    compute_vertex_normals,
    cone_mesh,
    cyl_mesh,
    export_glb,
    export_stl,
    hex_to_srgb,
    orient_outward,
    signed_volume,
    sphere_mesh,
    srgb_to_hex,
)

SCENE_SCHEMA_VERSION = "1.0"
SCENE_TRIANGLE_BUDGET = 200_000

SCENE_SKILLS: tuple[str, ...] = (
    "teardown",
    "anatomy",
    "factory-skill",
    "machine",
    "tinycharts",
    "seecode",
    "anima",
)

_SKILL_IS_3D: dict[str, bool] = {
    "teardown": True,
    "anatomy": True,
    "factory-skill": True,
    "machine": True,
    "tinycharts": False,
    "seecode": False,
    "anima": True,
}

_SKILL_ALIASES: dict[str, str] = {
    "teardown": "teardown",
    "tear-down": "teardown",
    "tear down": "teardown",
    "anatomy": "anatomy",
    "anatomical": "anatomy",
    "factory-skill": "factory-skill",
    "factory skill": "factory-skill",
    "factory": "factory-skill",
    "software-factory": "factory-skill",
    "software factory": "factory-skill",
    "machine": "machine",
    "mechanical": "machine",
    "mechanism": "machine",
    "tinycharts": "tinycharts",
    "tiny-charts": "tinycharts",
    "tiny charts": "tinycharts",
    "seecode": "seecode",
    "see-code": "seecode",
    "see code": "seecode",
    "anima": "anima",
    "bio-demo": "anima",
    "biodemo": "anima",
}

_SKILL_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "tinycharts": (
        ("tinycharts", 8),
        ("tiny-charts", 8),
        ("tiny charts", 8),
        ("sparkline", 5),
        ("bar chart", 5),
        ("histogram", 5),
        ("chart", 4),
        ("charts", 4),
        ("benchmark", 3),
        ("throughput", 3),
        ("latency", 3),
        ("revenue", 3),
        ("sales", 3),
        ("metrics", 3),
        ("metric", 3),
        ("kpi", 3),
        ("growth", 2),
        ("trend", 2),
        ("series", 2),
        ("plot", 3),
        ("compare", 2),
        ("q1", 2),
        ("q2", 2),
        ("q3", 2),
        ("q4", 2),
    ),
    "seecode": (
        ("seecode", 8),
        ("see-code", 8),
        ("see code", 8),
        ("call graph", 6),
        ("call-graph", 6),
        ("codebase", 5),
        ("architecture", 4),
        ("microservice", 4),
        ("dependency", 3),
        ("modules", 3),
        ("module", 3),
        ("package", 3),
        ("router", 3),
        ("compiler", 3),
        ("ast", 3),
        ("api", 2),
        ("code", 3),
        ("backend", 2),
        ("frontend", 2),
        ("service", 2),
        ("database", 2),
        ("pipeline", 2),
        ("function", 2),
        ("class", 2),
        ("cli", 2),
    ),
    "factory-skill": (
        ("factory-skill", 8),
        ("software factory", 7),
        ("software-factory", 7),
        ("assembly line", 5),
        ("work order", 5),
        ("work-order", 5),
        ("conveyor", 4),
        ("neon", 4),
        ("helium", 4),
        ("carbon", 3),
        ("receipt", 4),
        ("factory", 5),
        ("planner", 3),
        ("station", 3),
        ("stations", 3),
        ("brakes", 3),
        ("gates", 3),
        ("worktree", 3),
        ("harness", 3),
        ("autonomous", 2),
    ),
    "anatomy": (
        ("anatomy", 8),
        ("anatomical", 7),
        ("cross-section", 5),
        ("cross section", 5),
        ("heart", 5),
        ("ventricle", 5),
        ("atrium", 5),
        ("aorta", 5),
        ("aortic", 5),
        ("artery", 4),
        ("arterial", 4),
        ("vein", 4),
        ("vessels", 4),
        ("vessel", 4),
        ("organ", 4),
        ("lung", 4),
        ("brain", 4),
        ("cortex", 4),
        ("retina", 4),
        ("cornea", 4),
        ("eye", 3),
        ("kidney", 4),
        ("liver", 4),
        ("chamber", 3),
        ("chambers", 3),
        ("valve", 3),
        ("skeleton", 3),
        ("muscle", 3),
        ("myocardium", 5),
    ),
    "anima": (
        ("anima", 8),
        ("bio-demo", 7),
        ("double helix", 6),
        ("dna", 6),
        ("helix", 5),
        ("mitosis", 6),
        ("meiosis", 6),
        ("cell division", 6),
        ("nucleotide", 5),
        ("chromosome", 5),
        ("neuron", 5),
        ("neural", 4),
        ("synapse", 5),
        ("action potential", 5),
        ("dopamine", 6),
        ("dopamine receptor", 8),
        ("receptor", 5),
        ("gpcr", 6),
        ("neurotransmitter", 5),
        ("ligand", 4),
        ("spike", 3),
        ("metabolic", 5),
        ("metabolism", 5),
        ("atp", 4),
        ("enzyme", 4),
        ("ribosome", 4),
        ("protein", 4),
        ("rna", 4),
        ("cellular", 4),
        ("photosynthesis", 4),
        ("biology", 4),
        ("bio", 3),
    ),
    "machine": (
        ("machine", 6),
        ("gearbox", 6),
        ("kinematic", 5),
        ("cutaway", 5),
        ("crankshaft", 5),
        ("piston", 5),
        ("gears", 5),
        ("gear", 5),
        ("shaft", 4),
        ("torque", 4),
        ("turbine", 4),
        ("engine", 4),
        ("motor", 4),
        ("bearing", 4),
        ("rotor", 4),
        ("stator", 4),
        ("cam", 3),
        ("flywheel", 4),
        ("transmission", 4),
        ("hydraulic", 4),
        ("pneumatic", 4),
        ("compressor", 4),
        ("pump", 3),
        ("lathe", 4),
        ("mechanical", 4),
        ("planetary", 3),
    ),
    "teardown": (
        ("teardown", 8),
        ("tear-down", 8),
        ("exploded", 5),
        ("chassis", 4),
        ("pcb", 5),
        ("heatsink", 4),
        ("heat-sink", 4),
        ("battery", 4),
        ("optics", 4),
        ("camera", 4),
        ("smartphone", 4),
        ("phone", 3),
        ("laptop", 4),
        ("drone", 4),
        ("headphone", 4),
        ("earbud", 4),
        ("watch", 3),
        ("speaker", 3),
        ("console", 3),
        ("enclosure", 3),
        ("bezel", 3),
        ("hardware", 3),
        ("device", 3),
        ("lens", 3),
        ("sensor", 3),
        ("display", 3),
        ("ssd", 3),
        ("keyboard", 3),
    ),
}

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "to", "for", "with", "from", "by", "at",
    "and", "or", "into", "through", "across", "showing", "show", "render", "draw",
    "animated", "animation", "interactive", "diagram", "scene", "view", "mode",
    "seecode", "tinycharts", "teardown", "anatomy", "machine", "anima", "factory",
    "layered", "architecture", "call", "graph", "flow", "3d", "2d", "iso", "isometric",
    "its", "their", "this", "that", "as", "is", "are", "be", "vs", "over", "under",
})

_URL_RE = re.compile(r"https?://[^\s\"'<>)]+", re.IGNORECASE)
_ALLOWED_XML_URLS = frozenset({"http://www.w3.org/2000/svg"})
_ANIM_TAG_RE = re.compile(r"(<animate(?:Transform|Motion)?\b|@keyframes\b)")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?:\s*(%|ms|s|nm|mm|rpm|ops/sec|gb|mb|k|m|x))?", re.IGNORECASE)
_LABELED_NUM_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_/\-]{0,14})\s*[:=]?\s+(\d+(?:\.\d+)?)(?:\s*(%|ms|s|nm|mm|rpm|ops/sec|gb|mb|k|m|x))?",
    re.IGNORECASE,
)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


_sha256_bytes = sha256_bytes
_canonical_json_bytes = canonical_json_bytes

_REGISTERED_SKILLS: dict[str, dict[str, Any]] = {}
_REGISTERED_ALIASES: dict[str, str] = {}


def register_scene_skill(
    name: str,
    *,
    renderer: Callable[[str], str],
    mesh_builder: Callable[[], Mesh | None] | None = None,
    is_3d: bool = True,
    keywords: tuple[str, ...] | list[str] = (),
    aliases: tuple[str, ...] | list[str] = (),
) -> None:
    """Register a custom scene skill in the dynamic registry without mutating ``SCENE_SKILLS``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("skill name must be a non-empty string")
    canonical = re.sub(r"\s+", "-", name.strip().lower()).replace("_", "-")
    if not callable(renderer):
        raise TypeError("renderer must be callable")
    if mesh_builder is not None and not callable(mesh_builder):
        raise TypeError("mesh_builder must be callable or None")

    weighted_keywords: list[tuple[str, int]] = []
    for item in keywords:
        if isinstance(item, tuple) and len(item) == 2:
            term, weight = str(item[0]).strip().lower(), int(item[1])
            if term:
                weighted_keywords.append((term, weight))
        else:
            term = str(item).strip().lower()
            if term:
                weighted_keywords.append((term, 5))

    norm_aliases: list[str] = [canonical]
    for alias in aliases:
        a_key = re.sub(r"\s+", " ", str(alias).strip().lower())
        if a_key:
            norm_aliases.append(a_key)
            compact = a_key.replace("_", "-")
            if compact != a_key:
                norm_aliases.append(compact)

    _REGISTERED_SKILLS[canonical] = {
        "name": canonical,
        "renderer": renderer,
        "mesh_builder": mesh_builder,
        "is_3d": bool(is_3d),
        "keywords": tuple(weighted_keywords),
        "aliases": tuple(dict.fromkeys(norm_aliases)),
    }
    for alias in norm_aliases:
        _REGISTERED_ALIASES[alias] = canonical


def _all_known_skills() -> tuple[str, ...]:
    extras = tuple(k for k in _REGISTERED_SKILLS if k not in SCENE_SKILLS)
    return SCENE_SKILLS + extras


def _normalize_skill(raw: str) -> str:
    key = re.sub(r"\s+", " ", raw.strip().lower())
    compact = key.replace("_", "-")
    if key in _REGISTERED_ALIASES:
        return _REGISTERED_ALIASES[key]
    if compact in _REGISTERED_ALIASES:
        return _REGISTERED_ALIASES[compact]
    if key in _SKILL_ALIASES:
        return _SKILL_ALIASES[key]
    if compact in _SKILL_ALIASES:
        return _SKILL_ALIASES[compact]
    raise ValueError(f"unknown scene skill {raw!r}; expected one of {_all_known_skills()}")


def route_skill(sentence: str) -> str:
    """Deterministically route a one-sentence description to a built-in or registered scene skill.

    Accepts explicit skill names and aliases (e.g. ``TinyCharts`` -> ``tinycharts``,
    ``SeeCode`` -> ``seecode``, ``factory`` -> ``factory-skill``). Defaults to
    ``"teardown"`` for general hardware or unmatched prompts.
    """
    cleaned = re.sub(r"\s+", " ", (sentence or "").strip().lower())
    if not cleaned:
        return "teardown"
    compact = cleaned.replace("_", "-")
    if cleaned in _REGISTERED_ALIASES:
        return _REGISTERED_ALIASES[cleaned]
    if compact in _REGISTERED_ALIASES:
        return _REGISTERED_ALIASES[compact]
    if cleaned in _SKILL_ALIASES:
        return _SKILL_ALIASES[cleaned]
    if compact in _SKILL_ALIASES:
        return _SKILL_ALIASES[compact]

    all_skills = _all_known_skills()
    tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", cleaned))
    scores: dict[str, int] = {skill: 0 for skill in all_skills}

    for skill, weighted_terms in _SKILL_KEYWORDS.items():
        for term, weight in weighted_terms:
            if " " in term or "-" in term:
                if term in cleaned:
                    scores[skill] += weight
            else:
                if term in tokens:
                    scores[skill] += weight

    for skill, entry in _REGISTERED_SKILLS.items():
        for term, weight in entry["keywords"]:
            if " " in term or "-" in term:
                if term in cleaned:
                    scores[skill] += weight
            else:
                if term in tokens:
                    scores[skill] += weight

    # Numeric data series boost for tinycharts when at least 2 numbers appear
    nums = _NUMBER_RE.findall(cleaned)
    if len(nums) >= 2 and scores["tinycharts"] > 0:
        scores["tinycharts"] += 2
    elif len(nums) >= 3 and max(scores.values()) == 0:
        scores["tinycharts"] += 3

    best_skill = "teardown"
    best_score = 0
    for skill in all_skills:
        if scores[skill] > best_score:
            best_score = scores[skill]
            best_skill = skill
    return best_skill


# ---------------------------------------------------------------------------
# 3D composite builders (reusing software_factory.mesh)
# ---------------------------------------------------------------------------

def _build_skill_mesh(skill: str) -> Mesh | None:
    """Construct a composite watertight 3D Mesh for every 3D scene skill."""
    if skill in _REGISTERED_SKILLS:
        entry = _REGISTERED_SKILLS[skill]
        if not entry["is_3d"]:
            return None
        builder = entry["mesh_builder"]
        return builder() if builder is not None else None

    if not _SKILL_IS_3D.get(skill, False):
        return None

    composite = Mesh(kind=f"scene-{skill}")

    if skill == "teardown":
        # Chassis + battery + heatsink fins + PCB + display bezel + camera optics
        composite.add(orient_outward(beveled_box_mesh(4.2, 2.6, 0.34, 0.08)), (0.0, 0.0, 0.0))
        composite.add(orient_outward(box_mesh(2.3, 1.6, 0.22)), (-0.55, 0.0, 0.45))
        for i in range(3):
            composite.add(orient_outward(box_mesh(0.22, 1.4, 0.18)), (0.95 + i * 0.34, 0.0, 0.45))
        composite.add(orient_outward(box_mesh(3.7, 2.2, 0.12)), (0.0, 0.0, 0.92))
        composite.add(orient_outward(beveled_box_mesh(4.0, 2.4, 0.18, 0.05)), (0.0, 0.0, 1.38))
        composite.add(orient_outward(cyl_mesh(0.32, 0.24, 24)), (-1.25, 0.55, 1.68))
        return composite

    if skill == "anatomy":
        # Organ envelope + inner chambers + arterial/venous conduits + valve cone
        composite.add(orient_outward(sphere_mesh(1.35, 24)), (0.0, 0.0, 0.0))
        composite.add(orient_outward(sphere_mesh(0.55, 18)), (-0.45, 0.15, 0.15))
        composite.add(orient_outward(sphere_mesh(0.62, 18)), (0.48, -0.1, -0.1))
        composite.add(orient_outward(cyl_mesh(0.24, 1.25, 20)), (-0.35, 0.0, 1.45))
        composite.add(orient_outward(cyl_mesh(0.20, 1.10, 20)), (0.42, 0.1, 1.35))
        composite.add(orient_outward(cone_mesh(0.30, 0.45, 20)), (0.0, 0.0, -1.55))
        return composite

    if skill == "factory-skill":
        # Conveyor bed + 5 assembly stations + sealed receipt beacon
        composite.add(orient_outward(beveled_box_mesh(7.2, 1.8, 0.28, 0.06)), (0.0, 0.0, 0.0))
        station_x = (-2.6, -1.3, 0.0, 1.3, 2.6)
        station_h = (0.75, 1.05, 1.25, 0.95, 0.85)
        for sx, sh in zip(station_x, station_h):
            composite.add(orient_outward(beveled_box_mesh(0.92, 1.15, sh, 0.05)), (sx, 0.0, 0.28 + sh / 2))
        composite.add(orient_outward(cyl_mesh(0.18, 0.50, 20)), (2.6, 0.0, 1.48))
        composite.add(orient_outward(cone_mesh(0.24, 0.34, 20)), (2.6, 0.0, 1.92))
        return composite

    if skill == "machine":
        # Cutaway housing + baseplate + drive/driven gears + central shaft + piston
        composite.add(orient_outward(beveled_box_mesh(4.4, 2.8, 0.36, 0.08)), (0.0, 0.0, 0.0))
        composite.add(orient_outward(box_mesh(1.1, 2.2, 1.55)), (-1.55, 0.0, 0.96))
        composite.add(orient_outward(cyl_mesh(0.85, 0.36, 28)), (-0.35, 0.0, 0.95))
        composite.add(orient_outward(cyl_mesh(0.55, 0.36, 24)), (1.12, 0.0, 0.95))
        composite.add(orient_outward(cyl_mesh(0.18, 2.15, 20)), (-0.35, 0.0, 1.10))
        composite.add(orient_outward(cyl_mesh(0.32, 0.72, 20)), (1.12, 0.0, 1.65))
        return composite

    if skill == "anima":
        # Helical backbone beads (sphere_mesh) + paired rungs (cyl_mesh)
        steps = 8
        for i in range(steps):
            angle = i * (math.pi / 3.0)
            z = (i - (steps - 1) / 2.0) * 0.58
            r = 0.85
            x1, y1 = r * math.cos(angle), r * math.sin(angle)
            x2, y2 = -x1, -y1
            composite.add(orient_outward(sphere_mesh(0.20, 16)), (x1, y1, z))
            composite.add(orient_outward(sphere_mesh(0.20, 16)), (x2, y2, z))
            composite.add(orient_outward(cyl_mesh(0.08, 0.42, 14)), (0.0, 0.0, z))
        return composite

    return None


# ---------------------------------------------------------------------------
# Isometric 3D -> 2D SVG projection helpers
# ---------------------------------------------------------------------------

_ISO_COS = math.cos(math.radians(30.0))  # 0.8660254...
_ISO_SIN = math.sin(math.radians(30.0))  # 0.5


def _iso(x: float, y: float, z: float, ox: float = 340.0, oy: float = 290.0, scale: float = 1.0) -> tuple[float, float]:
    sx = ox + (x - y) * _ISO_COS * scale
    sy = oy + (x + y) * _ISO_SIN * scale - z * scale
    return (round(sx, 2), round(sy, 2))


def _pts(coords: list[tuple[float, float]]) -> str:
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in coords)


def _iso_prism(
    cx: float,
    cy: float,
    cz: float,
    dx: float,
    dy: float,
    dz: float,
    *,
    top_fill: str,
    left_fill: str,
    right_fill: str,
    stroke: str = "#16202A",
    stroke_width: float = 1.1,
    ox: float = 340.0,
    oy: float = 290.0,
    scale: float = 1.0,
    opacity: float = 1.0,
) -> str:
    """Render an axis-aligned 3D rectangular prism in isometric projection."""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    # 8 corners: bottom (z0) and top (z1)
    z0, z1 = cz - hz, cz + hz
    p000 = _iso(cx - hx, cy - hy, z0, ox, oy, scale)
    p100 = _iso(cx + hx, cy - hy, z0, ox, oy, scale)
    p110 = _iso(cx + hx, cy + hy, z0, ox, oy, scale)
    p010 = _iso(cx - hx, cy + hy, z0, ox, oy, scale)
    p001 = _iso(cx - hx, cy - hy, z1, ox, oy, scale)
    p101 = _iso(cx + hx, cy - hy, z1, ox, oy, scale)
    p111 = _iso(cx + hx, cy + hy, z1, ox, oy, scale)
    p011 = _iso(cx - hx, cy + hy, z1, ox, oy, scale)

    op = f' opacity="{opacity:.2f}"' if opacity < 1.0 else ""
    # Visible faces in standard isometric (+x right-down, +y left-down, +z up):
    # Top (+z): p001, p101, p111, p011
    # Right (+x): p100, p110, p111, p101
    # Left (+y): p010, p110, p111, p011
    return (
        f'<g{op}>'
        f'<polygon points="{_pts([p010, p110, p111, p011])}" fill="{left_fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        f'<polygon points="{_pts([p100, p110, p111, p101])}" fill="{right_fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        f'<polygon points="{_pts([p001, p101, p111, p011])}" fill="{top_fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        f"</g>"
    )


def _gear_path(cx: float, cy: float, r_outer: float, r_inner: float, teeth: int) -> str:
    """Build a crisp closed SVG path for a spur gear centered at (cx, cy)."""
    pts: list[str] = []
    step = 2.0 * math.pi / (teeth * 2)
    for i in range(teeth * 2):
        r = r_outer if i % 2 == 0 else r_inner
        a0 = i * step - step * 0.22
        a1 = i * step + step * 0.22
        x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        cmd = "M" if i == 0 else "L"
        pts.append(f"{cmd} {x0:.1f} {y0:.1f} L {x1:.1f} {y1:.1f}")
    pts.append("Z")
    return " ".join(pts)


def _short_title(sentence: str, max_len: int = 62) -> str:
    compact = " ".join(sentence.strip().split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _svg_shell(
    *,
    skill: str,
    sentence: str,
    badge: str,
    subtitle: str,
    css_extra: str,
    defs_extra: str,
    body: str,
    footer_right: str,
) -> str:
    """Wrap skill artwork inside a Swiss-editorial 800x480 self-contained SVG."""
    title_text = _esc(_short_title(sentence, 66))
    badge_text = _esc(badge)
    subtitle_text = _esc(subtitle)
    footer_text = _esc(footer_right)

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 480" width="800" height="480" '
        f'role="img" aria-label="{title_text}" data-skill="{_esc(skill)}">\n'
        f"  <title>{title_text}</title>\n"
        "  <defs>\n"
        '    <pattern id="iso-grid" width="32" height="32" patternUnits="userSpaceOnUse">\n'
        '      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#E5E9EF" stroke-width="0.7"/>\n'
        "    </pattern>\n"
        '    <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1">\n'
        '      <stop offset="0%" stop-color="#FAFBFC"/>\n'
        '      <stop offset="100%" stop-color="#F1F4F8"/>\n'
        "    </linearGradient>\n"
        f"{defs_extra}"
        "  </defs>\n"
        "  <style>\n"
        "    .sf-title { font: 700 15px ui-sans-serif, system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif; fill: #0F172A; }\n"
        "    .sf-sub { font: 500 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #475569; }\n"
        "    .sf-label { font: 600 11px ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #1E293B; }\n"
        "    .sf-mono { font: 500 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #334155; }\n"
        "    .sf-badge { font: 700 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; fill: #FFFFFF; letter-spacing: 0.6px; }\n"
        "    .sf-leader { stroke: #64748B; stroke-width: 1; stroke-dasharray: 3 2; fill: none; }\n"
        "    .scene-layer { transition: transform 180ms ease-out; }\n"
        "    svg.paused *, svg.paused { animation-play-state: paused !important; }\n"
        f"{css_extra}\n"
        "  </style>\n"
        '  <rect x="0" y="0" width="800" height="480" fill="url(#bg-grad)"/>\n'
        '  <rect x="16" y="64" width="768" height="378" rx="6" fill="url(#iso-grid)" stroke="#CBD5E1" stroke-width="1"/>\n'
        '  <g id="sf-header">\n'
        '    <rect x="16" y="14" width="768" height="42" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>\n'
        '    <rect x="26" y="24" width="112" height="22" rx="4" fill="#0F172A"/>\n'
        f'    <text x="82" y="39" text-anchor="middle" class="sf-badge">{badge_text}</text>\n'
        f'    <text x="150" y="34" class="sf-title">{title_text}</text>\n'
        f'    <text x="150" y="49" class="sf-sub">{subtitle_text}</text>\n'
        "  </g>\n"
        f'  <g id="scene-root" data-skill="{_esc(skill)}">\n'
        f"{body}\n"
        "  </g>\n"
        '  <g id="sf-footer">\n'
        '    <text x="24" y="464" class="sf-mono">RATTLE-SCENE // OFFLINE-SAFE // ZERO-CDN</text>\n'
        f'    <text x="776" y="464" text-anchor="end" class="sf-mono">{footer_text}</text>\n'
        "  </g>\n"
        "</svg>\n"
    )


# ---------------------------------------------------------------------------
# Skill 1: teardown (3D)
# ---------------------------------------------------------------------------

def _render_teardown_svg(sentence: str) -> str:
    low = sentence.lower()
    if any(k in low for k in ("camera", "lens", "optics")):
        layers = [
            ("04 OPTICS & SENSOR", "24mm f/1.8 multi-element glass", "#38BDF8", "#0284C7", "#0369A1"),
            ("03 MAIN PCB + ISP", "8-layer HDI board, image processor", "#34D399", "#059669", "#047857"),
            ("02 BATTERY + HEATSINK", "Li-Ion pack + copper vapor fin", "#FBBF24", "#D97706", "#B45309"),
            ("01 MAGNESIUM CHASSIS", "CNC unibody frame, IP54 gasket", "#94A3B8", "#64748B", "#475569"),
        ]
    elif any(k in low for k in ("drone", "quadcopter")):
        layers = [
            ("04 CANOPY + GPS", "Carbon shell & GNSS receiver", "#38BDF8", "#0284C7", "#0369A1"),
            ("03 FLIGHT CONTROLLER", "IMU + dual ESC power bus", "#34D399", "#059669", "#047857"),
            ("02 LIPO CELL + SINK", "4S high-discharge pack", "#FBBF24", "#D97706", "#B45309"),
            ("01 AIRFRAME CHASSIS", "Rigid composite frame", "#94A3B8", "#64748B", "#475569"),
        ]
    else:
        layers = [
            ("04 DISPLAY / OPTICS", "Laminated glass & optical stack", "#38BDF8", "#0284C7", "#0369A1"),
            ("03 MAIN PCB + SOC", "Multi-layer logic board & silicon", "#34D399", "#059669", "#047857"),
            ("02 BATTERY + HEATSINK", "Thermal copper array & cell pack", "#FBBF24", "#D97706", "#B45309"),
            ("01 UNIBODY CHASSIS", "Machined aluminum enclosure", "#94A3B8", "#64748B", "#475569"),
        ]

    # Render bottom-to-top so painter's algorithm stacks cleanly
    ox, oy = 295.0, 345.0
    z_levels = (0.0, 52.0, 108.0, 166.0)
    dims = ((165.0, 105.0, 18.0), (140.0, 88.0, 15.0), (150.0, 94.0, 10.0), (160.0, 100.0, 12.0))
    breathe_dy = (0.0, -5.0, -10.0, -16.0)
    parts: list[str] = []

    # Vertical exploded guide rails
    for gx, gy in ((-75.0, -45.0), (75.0, -45.0), (75.0, 45.0), (-75.0, 45.0)):
        b = _iso(gx, gy, -8.0, ox, oy)
        t = _iso(gx, gy, 195.0, ox, oy)
        parts.append(f'<line x1="{b[0]}" y1="{b[1]}" x2="{t[0]}" y2="{t[1]}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4 4"/>')

    # Bottom to top: index 3 -> 0
    for idx in range(4):
        label, desc, c_top, c_left, c_right = layers[3 - idx]
        dx, dy, dz = dims[idx]
        cz = z_levels[idx]
        anim_dy = breathe_dy[idx]
        prism = _iso_prism(0.0, 0.0, cz, dx, dy, dz, top_fill=c_top, left_fill=c_left, right_fill=c_right, ox=ox, oy=oy)

        detail = ""
        if idx == 1:
            # Copper heat-sink fins on battery/heatsink layer
            for f_i in range(4):
                detail += _iso_prism(32.0 + f_i * 12.0, 0.0, cz + 10.0, 7.0, 58.0, 8.0,
                                     top_fill="#F59E0B", left_fill="#B45309", right_fill="#92400E", ox=ox, oy=oy)
        elif idx == 2:
            # SoC silicon die + traces on PCB
            detail += _iso_prism(-8.0, -4.0, cz + 8.0, 40.0, 34.0, 6.0,
                                 top_fill="#1E293B", left_fill="#0F172A", right_fill="#020617", ox=ox, oy=oy)
            p_dot = _iso(-8.0, -4.0, cz + 12.0, ox, oy)
            detail += (
                f'<circle cx="{p_dot[0]}" cy="{p_dot[1]}" r="5" fill="#10B981" class="soc-pulse">'
                '<animate attributeName="r" values="4;7;4" dur="2.2s" repeatCount="indefinite"/>'
                "</circle>"
            )
        elif idx == 3:
            # Optics lens ring on top layer
            lens = _iso(-42.0, -14.0, cz + 8.0, ox, oy)
            detail += (
                f'<ellipse cx="{lens[0]}" cy="{lens[1]}" rx="22" ry="13" fill="#0F172A" stroke="#E0F2FE" stroke-width="2"/>'
                f'<ellipse cx="{lens[0]}" cy="{lens[1]}" rx="12" ry="7" fill="#38BDF8" opacity="0.8"/>'
            )

        anchor = _iso(dx / 2.0, -dy / 4.0, cz + dz / 2.0, ox, oy)
        call_y = 358 - idx * 78
        callout = (
            f'<polyline points="{anchor[0]},{anchor[1]} 505,{call_y} 525,{call_y}" class="sf-leader"/>'
            f'<circle cx="{anchor[0]}" cy="{anchor[1]}" r="3" fill="#0F172A"/>'
            f'<rect x="528" y="{call_y - 20}" width="234" height="40" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>'
            f'<rect x="528" y="{call_y - 20}" width="5" height="40" rx="2" fill="{c_left}"/>'
            f'<text x="542" y="{call_y - 4}" class="sf-label">{_esc(label)}</text>'
            f'<text x="542" y="{call_y + 12}" class="sf-mono">{_esc(desc)}</text>'
        )

        anim = ""
        if anim_dy != 0.0:
            anim = (
                f'<animateTransform attributeName="transform" type="translate" '
                f'values="0 0; 0 {anim_dy:.1f}; 0 0" dur="4.2s" repeatCount="indefinite"/>'
            )

        parts.append(
            f'    <g class="scene-layer" data-depth="{idx}">\n'
            f'      <g class="explode-breathe">{anim}{prism}{detail}</g>\n'
            f"      {callout}\n"
            "    </g>"
        )

    css = (
        "    @keyframes socGlow { 0%, 100% { opacity: 0.65; } 50% { opacity: 1; } }\n"
        "    .soc-pulse { animation: socGlow 2.2s ease-in-out infinite; }"
    )
    return _svg_shell(
        skill="teardown",
        sentence=sentence,
        badge="3D TEARDOWN",
        subtitle="EXPLODED ISOMETRIC HARDWARE ASSEMBLY // WATERTIGHT COMPOSITE MESH",
        css_extra=css,
        defs_extra="",
        body="\n".join(parts),
        footer_right="LAYERS: 4 // PROJECTION: ISO-30 // MODE: 3D",
    )


# ---------------------------------------------------------------------------
# Skill 2: anatomy (3D)
# ---------------------------------------------------------------------------

def _anatomy_callouts(
    chambers: list[tuple[str, str, str]],
    anchors: tuple[tuple[int, int], ...],
) -> str:
    out = ['    <g class="scene-layer" data-depth="3">']
    for i, ((label, desc, color), (ax, ay)) in enumerate(zip(chambers, anchors)):
        cy = 128 + i * 78
        out.append(
            f'      <polyline points="{ax},{ay} 478,{cy} 508,{cy}" class="sf-leader"/>\n'
            f'      <circle cx="{ax}" cy="{ay}" r="3.5" fill="{color}"/>\n'
            f'      <rect x="512" y="{cy - 20}" width="250" height="42" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>\n'
            f'      <rect x="512" y="{cy - 20}" width="5" height="42" rx="2" fill="{color}"/>\n'
            f'      <text x="526" y="{cy - 3}" class="sf-label">{_esc(label)}</text>\n'
            f'      <text x="526" y="{cy + 13}" class="sf-mono">{_esc(desc)}</text>'
        )
    out.append("    </g>")
    return "\n".join(out)


def _render_anatomy_svg(sentence: str) -> str:
    low = sentence.lower()
    if any(k in low for k in ("eye", "retina", "cornea", "ocular")):
        organ = "OCULAR CROSS-SECTION"
        chambers = [
            ("CORNEA DOME", "Refractive anterior surface", "#38BDF8"),
            ("CRYSTALLINE LENS", "Accommodating focal core", "#A78BFA"),
            ("VITREOUS CHAMBER", "Iso-pressure optical cavity", "#FB7185"),
            ("OPTIC RETINA", "Photoreceptor nerve pathway", "#F59E0B"),
        ]
        anchors = ((162, 250), (218, 250), (305, 250), (396, 258))
        body = (
            '    <g class="scene-layer" data-depth="0" data-anatomy-mode="eye">\n'
            '      <!-- Sclera globe & optic nerve stalk -->\n'
            '      <ellipse cx="288" cy="378" rx="140" ry="26" fill="#E2E8F0" opacity="0.7"/>\n'
            '      <path d="M 392 232 L 456 222 L 460 278 L 392 268 Z" fill="#FDE68A" stroke="#B45309" stroke-width="1.8"/>\n'
            '      <circle cx="290" cy="250" r="118" fill="#F8FAFC" stroke="#334155" stroke-width="2.4"/>\n'
            '      <!-- Anterior corneal bulge -->\n'
            '      <path d="M 188 184 C 136 212, 136 288, 188 316" fill="#E0F2FE" stroke="#0284C7" stroke-width="2.4"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            '      <!-- Choroid + Retina inner arcs -->\n'
            '      <path d="M 218 156 A 104 104 0 1 1 218 344" fill="none" stroke="#FB7185" stroke-width="10"/>\n'
            '      <path d="M 224 166 A 94 94 0 1 1 224 334" fill="#FFF1F2" stroke="#F59E0B" stroke-width="5"/>\n'
            '      <!-- Iris flaps & biconvex crystalline lens -->\n'
            '      <path d="M 192 184 L 198 228" stroke="#0369A1" stroke-width="8" stroke-linecap="round"/>\n'
            '      <path d="M 192 316 L 198 272" stroke="#0369A1" stroke-width="8" stroke-linecap="round"/>\n'
            '      <ellipse cx="222" cy="250" rx="18" ry="42" fill="#DDD6FE" stroke="#6D28D9" stroke-width="2">\n'
            '        <animate attributeName="rx" values="17;21;17" dur="2.6s" repeatCount="indefinite"/>\n'
            "      </ellipse>\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <!-- Refracted light rays converging onto fovea -->\n'
            '      <polyline points="82,212 162,216 222,222 384,250" fill="none" stroke="#0EA5E9" stroke-width="2" stroke-dasharray="8 6" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </polyline>\n"
            '      <polyline points="82,250 154,250 222,250 384,250" fill="none" stroke="#38BDF8" stroke-width="2" stroke-dasharray="8 6" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </polyline>\n"
            '      <polyline points="82,288 162,284 222,278 384,250" fill="none" stroke="#0EA5E9" stroke-width="2" stroke-dasharray="8 6" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </polyline>\n"
            '      <circle cx="384" cy="250" r="6" fill="#F59E0B">\n'
            '        <animate attributeName="r" values="4;8;4" dur="1.8s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            "    </g>\n"
            + _anatomy_callouts(chambers, anchors)
        )
        footer = "OPTICS: 59D // SECTION: SAGITTAL // MODE: 3D"
    elif any(k in low for k in ("brain", "cortex", "hippocampus", "cerebr")):
        organ = "CEREBRAL CROSS-SECTION"
        chambers = [
            ("CEREBRAL CORTEX", "Folded neocortical outer shell", "#FB7185"),
            ("CORPUS CALLOSUM", "Interhemispheric white tract", "#38BDF8"),
            ("THALAMUS CORE", "Sensory relay hub", "#A78BFA"),
            ("CEREBELLUM & STEM", "Motor coordination & pons", "#F59E0B"),
        ]
        anchors = ((260, 152), (288, 224), (298, 266), (344, 336))
        body = (
            '    <g class="scene-layer" data-depth="0" data-anatomy-mode="brain">\n'
            '      <ellipse cx="285" cy="386" rx="135" ry="22" fill="#E2E8F0" opacity="0.7"/>\n'
            '      <!-- Gyri/sulci outer cerebral hemisphere -->\n'
            '      <path d="M 142 260 C 122 212, 152 152, 204 136 C 234 114, 298 110, 342 132 '
            'C 396 138, 434 186, 424 244 C 420 286, 386 306, 346 304 C 314 316, 250 314, 208 296 '
            'C 168 298, 148 282, 142 260 Z" fill="#FECDD3" stroke="#9F1239" stroke-width="2.2"/>\n'
            '      <!-- Cerebellum & brainstem -->\n'
            '      <ellipse cx="358" cy="322" rx="46" ry="30" fill="#FDE68A" stroke="#B45309" stroke-width="2"/>\n'
            '      <path d="M 326 318 Q 358 308 390 318 M 326 330 Q 358 320 390 330" fill="none" stroke="#D97706" stroke-width="1.5"/>\n'
            '      <path d="M 284 300 C 282 332, 292 362, 304 388 L 330 384 C 322 356, 318 330, 318 302 Z" '
            'fill="#FED7AA" stroke="#C2410C" stroke-width="1.8"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            '      <!-- Sulci folds -->\n'
            '      <path d="M 184 186 C 216 170, 232 204, 266 184 M 272 142 C 296 168, 326 154, 356 178 '
            'M 166 238 C 194 224, 214 246, 238 232 M 342 208 C 368 222, 388 214, 404 236" '
            'fill="none" stroke="#BE123C" stroke-width="2" stroke-linecap="round"/>\n'
            '      <!-- Corpus callosum arch -->\n'
            '      <path d="M 218 238 C 236 196, 336 194, 360 236 C 334 220, 246 222, 218 238 Z" '
            'fill="#BAE6FD" stroke="#0284C7" stroke-width="2"/>\n'
            '      <!-- Thalamus & hippocampus -->\n'
            '      <ellipse cx="296" cy="264" rx="34" ry="20" fill="#DDD6FE" stroke="#6D28D9" stroke-width="1.8"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <!-- Animated cortical-thalamic neural pathways -->\n'
            '      <path d="M 192 202 Q 254 176 296 264 T 386 218" fill="none" stroke="#0EA5E9" stroke-width="2.6" stroke-dasharray="8 8" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="32" to="0" dur="1.5s" repeatCount="indefinite"/>\n'
            "      </path>\n"
            '      <circle cx="296" cy="264" r="6" fill="#7C3AED">\n'
            '        <animate attributeName="r" values="4.5;8;4.5" dur="1.6s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            '      <circle cx="222" cy="182" r="5" fill="#E11D48">\n'
            '        <animate attributeName="opacity" values="0.35;1;0.35" dur="1.3s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            "    </g>\n"
            + _anatomy_callouts(chambers, anchors)
        )
        footer = "NEURONS: 86B // SECTION: SAGITTAL // MODE: 3D"
    elif any(k in low for k in ("cell", "nucleus", "mitochondria", "organelle")):
        organ = "EUKARYOTIC CELL SECTION"
        chambers = [
            ("PLASMA MEMBRANE", "Phospholipid bilayer envelope", "#38BDF8"),
            ("NUCLEUS CORE", "Chromatin & nuclear pores", "#A78BFA"),
            ("MITOCHONDRIA", "ATP oxidative phosphorylation", "#FB7185"),
            ("GOLGI VESICLES", "Secretory transport tubules", "#F59E0B"),
        ]
        anchors = ((156, 200), (266, 236), (368, 212), (330, 326))
        body = (
            '    <g class="scene-layer" data-depth="0" data-anatomy-mode="cell">\n'
            '      <!-- Outer phospholipid plasma membrane -->\n'
            '      <ellipse cx="286" cy="256" rx="154" ry="122" fill="#E0F2FE" stroke="#0284C7" stroke-width="5"/>\n'
            '      <ellipse cx="286" cy="256" rx="146" ry="114" fill="#F0F9FF" stroke="#38BDF8" stroke-width="1.5" stroke-dasharray="5 3"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            '      <!-- Nucleus + nucleolus + rough ER folds -->\n'
            '      <circle cx="256" cy="242" r="56" fill="#EDE9FE" stroke="#6D28D9" stroke-width="2.4" stroke-dasharray="10 3"/>\n'
            '      <circle cx="250" cy="238" r="20" fill="#A78BFA" stroke="#4C1D95" stroke-width="1.6"/>\n'
            '      <path d="M 192 204 C 174 224, 174 268, 198 294 M 180 212 C 160 234, 162 276, 188 304" '
            'fill="none" stroke="#6366F1" stroke-width="3" stroke-linecap="round"/>\n'
            '      <!-- Mitochondria with cristae -->\n'
            '      <g transform="translate(366, 210) rotate(-25)">\n'
            '        <ellipse cx="0" cy="0" rx="34" ry="16" fill="#FECDD3" stroke="#BE123C" stroke-width="2"/>\n'
            '        <path d="M -24 0 L -16 -8 L -8 8 L 0 -8 L 8 8 L 16 -8 L 24 0" fill="none" stroke="#E11D48" stroke-width="1.8"/>\n'
            "      </g>\n"
            '      <g transform="translate(216, 332) rotate(18)">\n'
            '        <ellipse cx="0" cy="0" rx="28" ry="13" fill="#FECDD3" stroke="#BE123C" stroke-width="2"/>\n'
            '        <path d="M -18 0 L -10 -6 L -2 6 L 6 -6 L 14 6 L 20 0" fill="none" stroke="#E11D48" stroke-width="1.6"/>\n'
            "      </g>\n"
            '      <!-- Golgi apparatus cisternae -->\n'
            '      <path d="M 304 312 Q 344 294 374 316 M 300 326 Q 344 308 378 330 M 308 340 Q 344 324 370 344" '
            'fill="none" stroke="#D97706" stroke-width="4.5" stroke-linecap="round"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <!-- Secretory vesicles budding & migrating to membrane -->\n'
            '      <circle cx="366" cy="310" r="6" fill="#F59E0B" stroke="#92400E" stroke-width="1.2" class="flow-arterial">\n'
            '        <animate attributeName="cx" values="356;410;356" dur="2.6s" repeatCount="indefinite"/>\n'
            '        <animate attributeName="cy" values="316;278;316" dur="2.6s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            '      <circle cx="250" cy="238" r="8" fill="#7C3AED" opacity="0.5">\n'
            '        <animate attributeName="r" values="6;12;6" dur="2.2s" repeatCount="indefinite"/>\n'
            '      </circle>\n'
            "    </g>\n"
            + _anatomy_callouts(chambers, anchors)
        )
        footer = "SCALE: 15 µm // ORGANELLES: 4 // MODE: 3D"
    elif any(k in low for k in (
        "instrument", "spectrometer", "microscope", "oscilloscope", "lidar",
        "telemetry", "sensor", "device", "system", "cad", "satellite", "reactor", "module",
    )):
        organ = "TECHNICAL ISOMETRIC CAD INSTRUMENT"
        chambers = [
            ("OPTICAL / SENSOR CORE", "Precision iso-mounted detector", "#38BDF8"),
            ("MAIN CHASSIS HOUSING", "CNC anodized aluminum shell", "#64748B"),
            ("THERMAL & POWER BUS", "Regulated low-noise rail", "#F59E0B"),
            ("SIGNAL TELEMETRY I/O", "Shielded bus & calibration port", "#10B981"),
        ]
        anchors = ((288, 178), (376, 232), (242, 294), (358, 326))
        ox, oy = 285.0, 315.0
        base_chassis = _iso_prism(0.0, 0.0, 0.0, 170.0, 110.0, 26.0, top_fill="#CBD5E1", left_fill="#64748B", right_fill="#475569", ox=ox, oy=oy)
        mid_bus = _iso_prism(-18.0, 0.0, 36.0, 116.0, 74.0, 30.0, top_fill="#FBBF24", left_fill="#D97706", right_fill="#B45309", ox=ox, oy=oy)
        sensor_head = _iso_prism(22.0, -8.0, 82.0, 72.0, 58.0, 34.0, top_fill="#38BDF8", left_fill="#0284C7", right_fill="#0369A1", ox=ox, oy=oy)
        io_port = _iso_prism(68.0, 22.0, 18.0, 34.0, 30.0, 22.0, top_fill="#34D399", left_fill="#059669", right_fill="#047857", ox=ox, oy=oy)
        p_s = _iso(22.0, -8.0, 102.0, ox, oy)
        p_io = _iso(68.0, 22.0, 32.0, ox, oy)
        body = (
            '    <g class="scene-layer" data-depth="0" data-anatomy-mode="cad-instrument">\n'
            f"      {base_chassis}\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            f"      {mid_bus}\n"
            f"      {io_port}\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            f"      {sensor_head}\n"
            f'      <line x1="{p_s[0]}" y1="{p_s[1]}" x2="{p_io[0]}" y2="{p_io[1]}" '
            'stroke="#10B981" stroke-width="2.6" stroke-dasharray="8 6" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.3s" repeatCount="indefinite"/>\n'
            "      </line>\n"
            f'      <circle cx="{p_s[0]}" cy="{p_s[1]}" r="5.5" fill="#0EA5E9">\n'
            '        <animate attributeName="r" values="4;7.5;4" dur="1.8s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            "    </g>\n"
            + _anatomy_callouts(chambers, anchors)
        )
        footer = "CAD: ISO-30 // TOL: ±0.01mm // MODE: 3D"
    else:
        organ = "CARDIAC CROSS-SECTION"
        chambers = [
            ("AORTIC ARCH", "Oxygenated systemic outflow", "#EF4444"),
            ("RIGHT ATRIUM", "Venous return intake chamber", "#3B82F6"),
            ("LEFT VENTRICLE", "High-pressure myocardial pump", "#E11D48"),
            ("SEPTAL WALL", "Layered muscular partition", "#F59E0B"),
        ]
        anchors = ((342, 110), (244, 222), (336, 298), (292, 344))
        body = (
            '    <g class="scene-layer" data-depth="0" data-anatomy-mode="heart">\n'
            '      <!-- Outer anatomical envelope & isometric section base -->\n'
            '      <ellipse cx="285" cy="366" rx="145" ry="42" fill="#E2E8F0" opacity="0.7"/>\n'
            '      <path d="M 160 250 C 155 155, 250 118, 295 150 C 348 112, 432 162, 420 255 C 408 338, 336 378, 292 388 C 245 376, 166 332, 160 250 Z"\n'
            '            fill="#FECDD3" stroke="#9F1239" stroke-width="2.2">\n'
            '        <animateTransform attributeName="transform" type="scale" additive="sum"\n'
            '                          values="1 1; 1.018 1.018; 1 1" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </path>\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            '      <path d="M 182 248 C 178 178, 252 146, 292 172 C 335 144, 404 182, 396 252 C 386 318, 326 354, 292 362 C 254 352, 188 314, 182 248 Z"\n'
            '            fill="#FDA4AF" stroke="#BE123C" stroke-width="1.6"/>\n'
            '      <ellipse cx="244" cy="222" rx="44" ry="34" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.8"/>\n'
            '      <ellipse cx="336" cy="224" rx="42" ry="32" fill="#FFE4E6" stroke="#BE123C" stroke-width="1.8"/>\n'
            '      <ellipse cx="250" cy="300" rx="42" ry="38" fill="#BFDBFE" stroke="#1E40AF" stroke-width="1.8"/>\n'
            '      <ellipse cx="334" cy="298" rx="48" ry="44" fill="#FECDD3" stroke="#9F1239" stroke-width="1.8"/>\n'
            '      <path d="M 292 172 L 292 360" stroke="#9F1239" stroke-width="5" stroke-linecap="round"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <path d="M 244 190 C 238 124, 268 92, 316 96 C 362 100, 384 134, 372 176"\n'
            '            fill="none" stroke="#EF4444" stroke-width="14" stroke-linecap="round"/>\n'
            '      <path d="M 244 190 C 238 124, 268 92, 316 96 C 362 100, 384 134, 372 176"\n'
            '            fill="none" stroke="#FEF2F2" stroke-width="3" stroke-dasharray="10 10" class="flow-arterial">\n'
            '        <animate attributeName="stroke-dashoffset" from="40" to="0" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </path>\n"
            '      <path d="M 206 112 C 216 146, 224 172, 236 206 C 244 238, 246 266, 250 296"\n'
            '            fill="none" stroke="#2563EB" stroke-width="11" stroke-linecap="round"/>\n'
            '      <path d="M 206 112 C 216 146, 224 172, 236 206 C 244 238, 246 266, 250 296"\n'
            '            fill="none" stroke="#EFF6FF" stroke-width="2.6" stroke-dasharray="8 8" class="flow-venous">\n'
            '        <animate attributeName="stroke-dashoffset" from="32" to="0" dur="1.6s" repeatCount="indefinite"/>\n'
            "      </path>\n"
            '      <circle cx="248" cy="260" r="6" fill="#2563EB">\n'
            '        <animate attributeName="r" values="4.5;7.5;4.5" dur="1.4s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            '      <circle cx="334" cy="260" r="6" fill="#E11D48">\n'
            '        <animate attributeName="r" values="4.5;7.5;4.5" dur="1.4s" begin="0.35s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            "    </g>\n"
            + _anatomy_callouts(chambers, anchors)
        )
        footer = "BPM: 72 // SECTION: CORONAL // MODE: 3D"

    css = (
        "    @keyframes flowDash { to { stroke-dashoffset: -40; } }\n"
        "    .flow-arterial { animation: flowDash 1.4s linear infinite; }\n"
        "    .flow-venous { animation: flowDash 1.6s linear infinite; }"
    )
    return _svg_shell(
        skill="anatomy",
        sentence=sentence,
        badge="3D ANATOMY",
        subtitle=f"{organ} // LAYERED CUTAWAY // WATERTIGHT ENVELOPE",
        css_extra=css,
        defs_extra="",
        body=body,
        footer_right=footer,
    )


# ---------------------------------------------------------------------------
# Skill 3: factory-skill (3D)
# ---------------------------------------------------------------------------

def _render_factory_svg(sentence: str) -> str:
    stations = [
        ("01 INTAKE", "Work Order", "#38BDF8", "#0284C7", "#0369A1", 28.0),
        ("02 NEON", "Planner", "#818CF8", "#4F46E5", "#3730A3", 46.0),
        ("03 HELIUM/CARBON", "Coder Stations", "#34D399", "#059669", "#047857", 54.0),
        ("04 BRAKES", "Gates & Review", "#FBBF24", "#D97706", "#B45309", 40.0),
        ("05 RECEIPT", "Sealed v2.0", "#F472B6", "#DB2777", "#9D174D", 36.0),
    ]

    # Place 5 stations along an isometric conveyor diagonal
    ox, oy = 118.0, 260.0
    parts: list[str] = []

    # Layer 0: Conveyor track bed
    belt_pts = [
        _iso(0.0, -34.0, 0.0, ox, oy),
        _iso(560.0, -34.0, 0.0, ox, oy),
        _iso(560.0, 34.0, 0.0, ox, oy),
        _iso(0.0, 34.0, 0.0, ox, oy),
    ]
    belt_front = [
        _iso(0.0, 34.0, 0.0, ox, oy),
        _iso(560.0, 34.0, 0.0, ox, oy),
        _iso(560.0, 34.0, -14.0, ox, oy),
        _iso(0.0, 34.0, -14.0, ox, oy),
    ]
    p_start = _iso(24.0, 0.0, 6.0, ox, oy)
    p_end = _iso(536.0, 0.0, 6.0, ox, oy)
    parts.append(
        '    <g class="scene-layer" data-depth="0">\n'
        f'      <polygon points="{_pts(belt_front)}" fill="#334155" stroke="#0F172A" stroke-width="1"/>\n'
        f'      <polygon points="{_pts(belt_pts)}" fill="#64748B" stroke="#0F172A" stroke-width="1"/>\n'
        f'      <line x1="{p_start[0]}" y1="{p_start[1]}" x2="{p_end[0]}" y2="{p_end[1]}" '
        'stroke="#E2E8F0" stroke-width="2.5" stroke-dasharray="10 10" class="conveyor-belt">\n'
        '        <animate attributeName="stroke-dashoffset" from="40" to="0" dur="1.6s" repeatCount="indefinite"/>\n'
        "      </line>\n"
        "    </g>"
    )

    # Layer 1: Isometric stations
    st_parts: list[str] = ['    <g class="scene-layer" data-depth="1">']
    for i, (name, role, c_top, c_left, c_right, height) in enumerate(stations):
        sx = 62.0 + i * 110.0
        st_parts.append(
            "      " + _iso_prism(sx, 0.0, height / 2.0 + 2.0, 68.0, 56.0, height,
                                  top_fill=c_top, left_fill=c_left, right_fill=c_right, ox=ox, oy=oy)
        )
        # Status beacon on top
        top_pt = _iso(sx, 0.0, height + 6.0, ox, oy)
        st_parts.append(
            f'      <circle cx="{top_pt[0]}" cy="{top_pt[1]}" r="4.5" fill="#FFFFFF" stroke="{c_right}" stroke-width="1.5">'
            f'<animate attributeName="opacity" values="0.45;1;0.45" dur="1.8s" begin="{i * 0.3:.1f}s" repeatCount="indefinite"/>'
            "</circle>"
        )
        # Overhead label card
        lbl_x = top_pt[0]
        lbl_y = max(92.0, top_pt[1] - 58.0) if i % 2 == 0 else min(414.0, top_pt[1] + 92.0)
        st_parts.append(
            f'      <line x1="{top_pt[0]}" y1="{top_pt[1]}" x2="{lbl_x:.1f}" y2="{lbl_y:.1f}" class="sf-leader"/>'
            f'      <rect x="{lbl_x - 58:.1f}" y="{lbl_y - 16:.1f}" width="116" height="32" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>'
            f'      <text x="{lbl_x:.1f}" y="{lbl_y - 2:.1f}" text-anchor="middle" class="sf-label">{_esc(name)}</text>'
            f'      <text x="{lbl_x:.1f}" y="{lbl_y + 11:.1f}" text-anchor="middle" class="sf-mono">{_esc(role)}</text>'
        )
    st_parts.append("    </g>")
    parts.append("\n".join(st_parts))

    # Layer 2: Moving Work-Order packets gliding along the conveyor
    pkt_parts: list[str] = ['    <g class="scene-layer" data-depth="2">']
    for j, (color, delay) in enumerate((("#0EA5E9", "0s"), ("#10B981", "1.4s"), ("#F59E0B", "2.8s"))):
        pkt_parts.append(
            f'      <g transform="translate({p_start[0]}, {p_start[1]})">'
            f'<rect x="-9" y="-9" width="18" height="14" rx="3" fill="{color}" stroke="#0F172A" stroke-width="1.2"/>'
            f'<animateTransform attributeName="transform" type="translate" '
            f'from="{p_start[0]} {p_start[1]}" to="{p_end[0]} {p_end[1]}" '
            f'dur="4.2s" begin="{delay}" repeatCount="indefinite"/>'
            "</g>"
        )
    pkt_parts.append("    </g>")
    parts.append("\n".join(pkt_parts))

    css = (
        "    @keyframes beltMove { to { stroke-dashoffset: -40; } }\n"
        "    .conveyor-belt { animation: beltMove 1.6s linear infinite; }"
    )
    return _svg_shell(
        skill="factory-skill",
        sentence=sentence,
        badge="FACTORY LINE",
        subtitle="AUTONOMOUS SOFTWARE FACTORY // INTAKE -> NEON -> HELIUM/CARBON -> BRAKES -> RECEIPT",
        css_extra=css,
        defs_extra="",
        body="\n".join(parts),
        footer_right="STATIONS: 5 // RECEIPT: V2.0 // MODE: 3D",
    )


# ---------------------------------------------------------------------------
# Skill 4: machine (3D)
# ---------------------------------------------------------------------------

def _render_machine_svg(sentence: str) -> str:
    # Extract torque/RPM if present in sentence
    torque = "48 N·m"
    rpm = "1200 RPM"
    m_torque = re.search(r"(\d+(?:\.\d+)?)\s*(?:nm|n·m|n-m)", sentence, re.IGNORECASE)
    if m_torque:
        torque = f"{m_torque.group(1)} N·m"
    m_rpm = re.search(r"(\d+(?:\.\d+)?)\s*rpm", sentence, re.IGNORECASE)
    if m_rpm:
        rpm = f"{m_rpm.group(1)} RPM"

    gear1 = _gear_path(255.0, 265.0, 68.0, 54.0, 14)
    gear2 = _gear_path(372.0, 265.0, 48.0, 36.0, 10)

    body = f'''    <g class="scene-layer" data-depth="0">
      <!-- Cutaway machine housing -->
      <path d="M 108 158 L 468 158 L 494 184 L 494 374 L 108 374 Z" fill="#E2E8F0" stroke="#334155" stroke-width="2"/>
      <rect x="128" y="176" width="346" height="178" rx="8" fill="#0F172A" stroke="#475569" stroke-width="1.5"/>
      <!-- Cutaway cross-hatch trim -->
      <line x1="112" y1="168" x2="124" y2="158" stroke="#64748B" stroke-width="1.5"/>
      <line x1="112" y1="184" x2="128" y2="170" stroke="#64748B" stroke-width="1.5"/>
      <line x1="472" y1="374" x2="494" y2="352" stroke="#64748B" stroke-width="1.5"/>
    </g>
    <g class="scene-layer" data-depth="1">
      <!-- Drive gear (clockwise) -->
      <g class="gear-cw">
        <path d="{gear1}" fill="#38BDF8" stroke="#0369A1" stroke-width="1.6"/>
        <circle cx="255" cy="265" r="24" fill="#E0F2FE" stroke="#0369A1" stroke-width="1.5"/>
        <circle cx="255" cy="265" r="9" fill="#0F172A"/>
        <line x1="255" y1="241" x2="255" y2="289" stroke="#0369A1" stroke-width="2"/>
        <line x1="231" y1="265" x2="279" y2="265" stroke="#0369A1" stroke-width="2"/>
        <animateTransform attributeName="transform" type="rotate" from="0 255 265" to="360 255 265" dur="5.6s" repeatCount="indefinite"/>
      </g>
      <!-- Driven gear (counter-clockwise, ratio 14:10) -->
      <g class="gear-ccw">
        <path d="{gear2}" fill="#F59E0B" stroke="#B45309" stroke-width="1.6"/>
        <circle cx="372" cy="265" r="16" fill="#FEF3C7" stroke="#B45309" stroke-width="1.5"/>
        <circle cx="372" cy="265" r="7" fill="#0F172A"/>
        <line x1="372" y1="249" x2="372" y2="281" stroke="#B45309" stroke-width="2"/>
        <animateTransform attributeName="transform" type="rotate" from="360 372 265" to="0 372 265" dur="4.0s" repeatCount="indefinite"/>
      </g>
    </g>
    <g class="scene-layer" data-depth="2">
      <!-- Reciprocating piston & shaft assembly -->
      <rect x="352" y="102" width="40" height="68" rx="4" fill="#CBD5E1" stroke="#334155" stroke-width="1.5"/>
      <g class="piston-stroke">
        <rect x="358" y="114" width="28" height="24" rx="2" fill="#10B981" stroke="#065F46" stroke-width="1.4"/>
        <line x1="372" y1="138" x2="372" y2="232" stroke="#94A3B8" stroke-width="6" stroke-linecap="round"/>
        <circle cx="372" cy="232" r="5" fill="#F8FAFC" stroke="#0F172A" stroke-width="1.4"/>
        <animateTransform attributeName="transform" type="translate" values="0 0; 0 22; 0 0" dur="2.0s" repeatCount="indefinite"/>
      </g>
    </g>
    <g class="scene-layer" data-depth="3">
      <!-- Engineering tolerance & torque annotations -->
      <line x1="108" y1="398" x2="494" y2="398" stroke="#475569" stroke-width="1"/>
      <line x1="108" y1="391" x2="108" y2="405" stroke="#475569" stroke-width="1"/>
      <line x1="494" y1="391" x2="494" y2="405" stroke="#475569" stroke-width="1"/>
      <rect x="255" y="388" width="92" height="18" rx="3" fill="#FAFBFC"/>
      <text x="301" y="401" text-anchor="middle" class="sf-mono">142.0 ±0.02 mm</text>

      <rect x="526" y="128" width="236" height="58" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
      <rect x="526" y="128" width="5" height="58" rx="2" fill="#0284C7"/>
      <text x="540" y="149" class="sf-label">GEAR RATIO 1.40 : 1</text>
      <text x="540" y="166" class="sf-mono">DRIVE Z=14 // DRIVEN Z=10</text>
      <text x="540" y="179" class="sf-mono">BACKLASH TOLERANCE ±0.02 mm</text>

      <rect x="526" y="204" width="236" height="58" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
      <rect x="526" y="204" width="5" height="58" rx="2" fill="#D97706"/>
      <text x="540" y="225" class="sf-label">TORQUE &amp; KINEMATICS</text>
      <text x="540" y="242" class="sf-mono">RATED TORQUE: {_esc(torque)}</text>
      <text x="540" y="255" class="sf-mono">SHAFT SPEED: {_esc(rpm)}</text>

      <rect x="526" y="280" width="236" height="58" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>
      <rect x="526" y="280" width="5" height="58" rx="2" fill="#059669"/>
      <text x="540" y="301" class="sf-label">RECIPROCATING PISTON</text>
      <text x="540" y="318" class="sf-mono">STROKE: 22.0 mm LINEAR</text>
      <text x="540" y="331" class="sf-mono">HOUSING: CUTAWAY WATERTIGHT</text>
    </g>'''

    css = (
        "    @keyframes pistonPulse { 0%, 100% { filter: brightness(1); } 50% { filter: brightness(1.08); } }\n"
        "    .piston-stroke { animation: pistonPulse 2.0s ease-in-out infinite; }"
    )
    return _svg_shell(
        skill="machine",
        sentence=sentence,
        badge="3D MACHINE",
        subtitle="KINEMATIC CUTAWAY // MESHED SPUR GEARS + RECIPROCATING PISTON",
        css_extra=css,
        defs_extra="",
        body=body,
        footer_right=f"TORQUE: {torque} // TOL: ±0.02mm // MODE: 3D",
    )


# ---------------------------------------------------------------------------
# Skill 5: tinycharts (2D isometric)
# ---------------------------------------------------------------------------

def _extract_chart_series(sentence: str) -> tuple[list[tuple[str, float]], str]:
    """Extract (label, value) pairs and optional unit from the sentence, or deterministic fallback."""
    labeled = _LABELED_NUM_RE.findall(sentence)
    series: list[tuple[str, float]] = []
    unit = ""

    if len(labeled) >= 2:
        for lbl, num_s, u in labeled[:7]:
            if lbl.lower() in _STOPWORDS:
                continue
            val = float(num_s)
            if val >= 0:
                series.append((lbl[:10].upper(), val))
                if u and not unit:
                    unit = u

    if len(series) < 2:
        series = []
        raw_nums = _NUMBER_RE.findall(sentence)
        for idx, (num_s, u) in enumerate(raw_nums[:7], start=1):
            val = float(num_s)
            if val >= 0:
                series.append((f"S{idx}", val))
                if u and not unit:
                    unit = u

    if len(series) < 2:
        digest = hashlib.sha256(sentence.encode("utf-8")).digest()
        series = [(f"Q{i + 1}", float(18 + (digest[i] % 78))) for i in range(5)]
        unit = "pts"

    return series, unit


def _render_tinycharts_svg(sentence: str) -> str:
    series, unit = _extract_chart_series(sentence)
    max_val = max(v for _, v in series) or 1.0
    nice_max = max(1.0, math.ceil(max_val / 10.0) * 10.0 if max_val >= 10 else math.ceil(max_val))

    palette = (
        ("#38BDF8", "#0284C7", "#0369A1"),
        ("#34D399", "#059669", "#047857"),
        ("#818CF8", "#4F46E5", "#3730A3"),
        ("#FBBF24", "#D97706", "#B45309"),
        ("#FB7185", "#E11D48", "#9F1239"),
        ("#2DD4BF", "#0D9488", "#115E59"),
        ("#A78BFA", "#7C3AED", "#5B21B6"),
    )

    chart_left, chart_right = 92.0, 738.0
    chart_top, chart_bottom = 112.0, 384.0
    chart_h = chart_bottom - chart_top

    parts: list[str] = ['    <g class="scene-layer" data-depth="0">']
    # Crisp Y-axis gridlines & tick labels
    for step in range(5):
        frac = step / 4.0
        gy = chart_bottom - frac * chart_h
        tick_val = nice_max * frac
        tick_lbl = f"{tick_val:.0f}" if tick_val == int(tick_val) else f"{tick_val:.1f}"
        parts.append(
            f'      <line x1="{chart_left:.1f}" y1="{gy:.1f}" x2="{chart_right:.1f}" y2="{gy:.1f}" '
            'stroke="#E2E8F0" stroke-width="1"/>'
            f'      <text x="{chart_left - 10:.1f}" y="{gy + 4:.1f}" text-anchor="end" class="sf-mono">{_esc(tick_lbl)}</text>'
        )
    parts.append(
        f'      <line x1="{chart_left:.1f}" y1="{chart_top:.1f}" x2="{chart_left:.1f}" y2="{chart_bottom:.1f}" stroke="#334155" stroke-width="1.4"/>'
        f'      <line x1="{chart_left:.1f}" y1="{chart_bottom:.1f}" x2="{chart_right:.1f}" y2="{chart_bottom:.1f}" stroke="#334155" stroke-width="1.4"/>'
        "    </g>"
    )

    n = len(series)
    slot_w = (chart_right - chart_left - 40.0) / max(1, n)
    bar_w = min(56.0, slot_w * 0.56)
    depth_dx, depth_dy = 14.0, -9.0

    spark_pts: list[tuple[float, float]] = []
    bar_layer: list[str] = ['    <g class="scene-layer" data-depth="1">']
    for i, (label, val) in enumerate(series):
        c_top, c_front, c_side = palette[i % len(palette)]
        h = max(6.0, (val / nice_max) * (chart_h - 14.0))
        x = chart_left + 28.0 + i * slot_w + (slot_w - bar_w) / 2.0
        y = chart_bottom - h
        val_txt = f"{val:.0f}" if val == int(val) else f"{val:.1f}"
        if unit:
            val_txt = f"{val_txt}{unit}"

        # Front face, side extrusion face, top diamond face
        front = f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{c_front}" stroke="#0F172A" stroke-width="1"/>'
        side = (
            f'<polygon points="{x + bar_w:.1f},{y:.1f} {x + bar_w + depth_dx:.1f},{y + depth_dy:.1f} '
            f'{x + bar_w + depth_dx:.1f},{chart_bottom + depth_dy:.1f} {x + bar_w:.1f},{chart_bottom:.1f}" '
            f'fill="{c_side}" stroke="#0F172A" stroke-width="1"/>'
        )
        top = (
            f'<polygon points="{x:.1f},{y:.1f} {x + depth_dx:.1f},{y + depth_dy:.1f} '
            f'{x + bar_w + depth_dx:.1f},{y + depth_dy:.1f} {x + bar_w:.1f},{y:.1f}" '
            f'fill="{c_top}" stroke="#0F172A" stroke-width="1"/>'
        )
        spark_pts.append((x + bar_w / 2.0 + depth_dx / 2.0, y + depth_dy - 6.0))
        bar_layer.append(
            f'      <g class="bar-rise" style="animation-delay:{i * 0.08:.2f}s">'
            f"{side}{front}{top}"
            f'<animateTransform attributeName="transform" type="translate" from="0 18" to="0 0" dur="0.7s" begin="{i * 0.08:.2f}s" fill="freeze"/>'
            f'<text x="{x + bar_w / 2.0 + 4:.1f}" y="{y + depth_dy - 10:.1f}" text-anchor="middle" class="sf-label">{_esc(val_txt)}</text>'
            f'<text x="{x + bar_w / 2.0:.1f}" y="{chart_bottom + 20:.1f}" text-anchor="middle" class="sf-mono">{_esc(label)}</text>'
            "</g>"
        )
    bar_layer.append("    </g>")
    parts.append("\n".join(bar_layer))

    # Layer 2: Crisp animated trend sparkline overlay
    spark_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in spark_pts)
    spark_dots = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#FFFFFF" stroke="#0F172A" stroke-width="2"/>'
        for px, py in spark_pts
    )
    parts.append(
        '    <g class="scene-layer" data-depth="2">\n'
        f'      <polyline points="{spark_str}" fill="none" stroke="#0F172A" stroke-width="2" '
        'stroke-dasharray="900" stroke-dashoffset="0" class="spark-draw">\n'
        '        <animate attributeName="stroke-dashoffset" from="900" to="0" dur="1.4s" fill="freeze"/>\n'
        "      </polyline>\n"
        f"      {spark_dots}\n"
        "    </g>"
    )

    css = (
        "    @keyframes barFade { from { opacity: 0.25; } to { opacity: 1; } }\n"
        "    .bar-rise { animation: barFade 0.7s ease-out both; }"
    )
    return _svg_shell(
        skill="tinycharts",
        sentence=sentence,
        badge="TINYCHARTS",
        subtitle=f"ISOMETRIC DATA VISUALIZATION // {n} SERIES POINTS // EXACT LABELS",
        css_extra=css,
        defs_extra="",
        body="\n".join(parts),
        footer_right=f"SERIES: {n} // UNIT: {unit or 'RAW'} // MODE: 2D-ISO",
    )


# ---------------------------------------------------------------------------
# Skill 6: seecode (2D isometric)
# ---------------------------------------------------------------------------

def _extract_code_nodes(sentence: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_.\-]{1,18}", sentence)
    nodes: list[str] = []
    seen: set[str] = set()
    for w in words:
        low = w.lower().strip("._-")
        if not low or low in _STOPWORDS or low in seen or len(low) < 2:
            continue
        seen.add(low)
        nodes.append(low[:14])
        if len(nodes) >= 6:
            break
    defaults = ["cli", "router", "engine", "gates", "ledger", "proof"]
    for d in defaults:
        if len(nodes) >= 6:
            break
        if d not in seen:
            nodes.append(d)
            seen.add(d)
    return nodes[:6]


def _render_seecode_graph_svg(
    sentence: str,
    nodes: list[str],
    edges: list[tuple[int, int]],
    *,
    subtitle: str = "3D-LAYERED CODE ARCHITECTURE & CALL GRAPH // LIVE DATA PACKETS",
) -> str:
    # Partition nodes across 3 isometric layers (up to 4 nodes per layer)
    n_total = len(nodes)
    if n_total == 0:
        nodes = ["module"]
        n_total = 1
    if n_total <= 3:
        layer_buckets = [nodes[0:1], nodes[1:2], nodes[2:3]]
    else:
        c1 = max(1, (n_total + 2) // 3)
        c2 = max(1, (n_total - c1 + 1) // 2)
        layer_buckets = [nodes[:c1], nodes[c1 : c1 + c2], nodes[c1 + c2 :]]

    planes = [
        ("LAYER 01 // ENTRY & ROUTING", 128.0, "#E0F2FE", "#0284C7", layer_buckets[0]),
        ("LAYER 02 // CORE EXECUTION", 242.0, "#ECFDF5", "#059669", layer_buckets[1]),
        ("LAYER 03 // STATE & VERIFY", 356.0, "#FEF3C7", "#D97706", layer_buckets[2]),
    ]

    node_centers: list[tuple[float, float]] = []
    parts: list[str] = []

    for p_idx, (plane_title, py, fill, stroke, plane_nodes) in enumerate(planes):
        slab = f"96,{py - 28:.1f} 676,{py - 28:.1f} 718,{py + 32:.1f} 138,{py + 32:.1f}"
        layer_items = [
            f'    <g class="scene-layer" data-depth="{p_idx}">',
            f'      <polygon points="{slab}" fill="{fill}" stroke="{stroke}" stroke-width="1.4" opacity="0.92"/>',
            f'      <text x="120" y="{py - 12:.1f}" class="sf-mono">{_esc(plane_title)}</text>',
        ]
        k = max(1, len(plane_nodes))
        span = 460.0
        box_w = min(140.0, max(92.0, (span - 20.0 * (k - 1)) / k))
        for n_idx, mod_name in enumerate(plane_nodes):
            if k == 1:
                nx = 400.0 + p_idx * 10.0
            else:
                step_x = (span - box_w) / (k - 1)
                nx = 190.0 + box_w / 2.0 + n_idx * step_x + p_idx * 10.0
            ny = py + 4.0
            node_centers.append((nx, ny))
            layer_items.append(
                f'      <rect x="{nx - box_w / 2.0:.1f}" y="{ny - 18:.1f}" width="{box_w:.1f}" height="36" rx="6" '
                f'fill="#FFFFFF" stroke="{stroke}" stroke-width="1.8"/>'
                f'      <circle cx="{nx - box_w / 2.0 + 14.0:.1f}" cy="{ny:.1f}" r="4.5" fill="{stroke}"/>'
                f'      <text x="{nx + 6:.1f}" y="{ny + 4:.1f}" text-anchor="middle" class="sf-label">{_esc(mod_name[:16])}</text>'
            )
        layer_items.append("    </g>")
        parts.append("\n".join(layer_items))

    valid_edges = [(u, v) for u, v in edges if 0 <= u < len(node_centers) and 0 <= v < len(node_centers) and u != v]
    edge_items: list[str] = ['    <g class="scene-layer" data-depth="3">']
    for e_idx, (u, v) in enumerate(valid_edges):
        x1, y1 = node_centers[u]
        x2, y2 = node_centers[v]
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 10.0
        edge_items.append(
            f'      <path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" '
            'fill="none" stroke="#334155" stroke-width="1.6" stroke-dasharray="6 4" class="packet-edge">'
            f'<animate attributeName="stroke-dashoffset" from="30" to="0" dur="1.5s" repeatCount="indefinite"/>'
            "</path>"
        )
        edge_items.append(
            f'      <circle r="4.2" fill="#0F172A">'
            f'<animate attributeName="cx" values="{x1:.1f};{mx:.1f};{x2:.1f}" dur="2.1s" begin="{e_idx * 0.25:.2f}s" repeatCount="indefinite"/>'
            f'<animate attributeName="cy" values="{y1:.1f};{my:.1f};{y2:.1f}" dur="2.1s" begin="{e_idx * 0.25:.2f}s" repeatCount="indefinite"/>'
            "</circle>"
        )
    edge_items.append("    </g>")
    parts.append("\n".join(edge_items))

    css = (
        "    @keyframes packetFlow { to { stroke-dashoffset: -30; } }\n"
        "    .packet-edge { animation: packetFlow 1.5s linear infinite; }"
    )
    return _svg_shell(
        skill="seecode",
        sentence=sentence,
        badge="SEECODE",
        subtitle=subtitle,
        css_extra=css,
        defs_extra="",
        body="\n".join(parts),
        footer_right=f"MODULES: {len(nodes)} // EDGES: {len(valid_edges)} // MODE: 2D-ISO",
    )


def _render_seecode_svg(sentence: str) -> str:
    nodes = _extract_code_nodes(sentence)
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)]
    return _render_seecode_graph_svg(sentence, nodes, edges)


def _extract_python_ast_graph(source_text: str) -> dict[str, Any]:
    """Parse Python source with ``ast`` to extract classes, functions, imports, and call edges."""
    tree = ast.parse(source_text)
    classes: list[str] = []
    functions: list[str] = []
    imports: list[str] = []
    defined_nodes: list[str] = []
    node_set: set[str] = set()
    func_bodies: dict[str, ast.AST] = {}

    def _add_node(name: str) -> None:
        if name and name not in node_set:
            node_set.add(name)
            defined_nodes.append(name)

    for item in tree.body:
        if isinstance(item, ast.Import):
            for alias in item.names:
                imports.append(alias.asname or alias.name.split(".")[0])
        elif isinstance(item, ast.ImportFrom):
            if item.module:
                imports.append(item.module.split(".")[-1])
        elif isinstance(item, ast.ClassDef):
            classes.append(item.name)
            _add_node(item.name)
            func_bodies[item.name] = item
            for sub in item.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{item.name}.{sub.name}"
                    functions.append(qname)
                    func_bodies[qname] = sub
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(item.name)
            _add_node(item.name)
            func_bodies[item.name] = item

    # If module has only classes with methods, include top methods when <= 12 nodes
    if len(defined_nodes) < 3:
        for fn in functions:
            if len(defined_nodes) >= 9:
                break
            _add_node(fn)
    if len(defined_nodes) < 2:
        for imp in imports:
            if len(defined_nodes) >= 6:
                break
            _add_node(imp)

    capped_nodes = defined_nodes[:12]
    idx_by_name = {n: i for i, n in enumerate(capped_nodes)}
    short_to_full: dict[str, str] = {}
    for n in capped_nodes:
        short_to_full[n] = n
        if "." in n:
            short_to_full.setdefault(n.split(".")[-1], n)

    edge_pairs: list[tuple[str, str]] = []
    edge_indices: list[tuple[int, int]] = []
    seen_edges: set[tuple[int, int]] = set()

    for src_name in capped_nodes:
        body = func_bodies.get(src_name)
        if body is None:
            continue
        u = idx_by_name[src_name]
        for sub in ast.walk(body):
            if not isinstance(sub, ast.Call):
                continue
            callee = ""
            if isinstance(sub.func, ast.Name):
                callee = sub.func.id
            elif isinstance(sub.func, ast.Attribute):
                callee = sub.func.attr
            target_name = short_to_full.get(callee)
            if target_name is not None:
                v = idx_by_name[target_name]
                if u != v and (u, v) not in seen_edges:
                    seen_edges.add((u, v))
                    edge_indices.append((u, v))
                    edge_pairs.append((src_name, target_name))

    return {
        "nodes": capped_nodes,
        "edges": edge_pairs,
        "edge_indices": edge_indices,
        "classes": classes,
        "functions": functions,
        "imports": list(dict.fromkeys(imports)),
    }


def render_seecode_from_source(
    source_text: str,
    title: str = "Code Architecture",
    *,
    out_dir: Path | None = None,
    signing_key: str = "",
) -> dict[str, Any]:
    """Parse Python source with ``ast`` and render a live SeeCode call-graph scene."""
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("source_text must be a non-empty Python source string")
    graph = _extract_python_ast_graph(source_text)
    nodes = graph["nodes"] or ["module"]
    edge_indices = graph["edge_indices"]
    svg = _render_seecode_graph_svg(
        title,
        nodes,
        edge_indices,
        subtitle=f"PYTHON AST CALL GRAPH // {len(nodes)} NODES // {len(edge_indices)} EDGES",
    )

    svg_valid_xml = True
    try:
        ET.fromstring(svg)
    except ET.ParseError:
        svg_valid_xml = False
    animated = bool(_ANIM_TAG_RE.search(svg))
    svg_sha256 = sha256_bytes(svg.encode("utf-8"))
    html_doc = _build_html_viewer(
        skill="seecode",
        sentence=title,
        svg=svg,
        svg_sha256=svg_sha256,
        is_3d=False,
        mesh_contract=None,
        verdict="win" if (svg_valid_xml and animated) else "rejected",
    )
    offline_safe, _ = check_offline_safe(svg, html_doc)
    win = _scene_is_win(
        is_3d=False,
        animated=animated,
        offline_safe=offline_safe,
        svg_valid_xml=svg_valid_xml,
        mesh_watertight=None,
        mesh_volume_positive=False,
        mesh_triangles=None,
    )
    verdict = "win" if win else "rejected"
    html_sha256 = sha256_bytes(html_doc.encode("utf-8"))
    payload: dict[str, Any] = {
        "skill": "seecode",
        "sentence": title,
        "is_3d": False,
        "animated": animated,
        "offline_safe": offline_safe,
        "svg_sha256": svg_sha256,
        "html_sha256": html_sha256,
        "mesh_watertight": None,
        "mesh_triangles": None,
        "verdict": verdict,
    }
    receipt = build_signed_receipt(
        "rattle-scene",
        payload,
        signing_key=signing_key,
        schema_version=SCENE_SCHEMA_VERSION,
    )
    exported_files: dict[str, str] | None = None
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        svg_path = target / "seecode.svg"
        html_path = target / "seecode.html"
        receipt_path = target / "seecode.receipt.json"
        svg_path.write_text(svg, encoding="utf-8")
        html_path.write_text(html_doc, encoding="utf-8")
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        exported_files = {"svg": str(svg_path), "html": str(html_path), "receipt": str(receipt_path)}

    return {
        "skill": "seecode",
        "sentence": title,
        "is_3d": False,
        "animated": animated,
        "offline_safe": offline_safe,
        "verdict": verdict,
        "svg": svg,
        "html": html_doc,
        "mesh_contract": None,
        "nodes": nodes,
        "edges": graph["edges"],
        "classes": graph["classes"],
        "functions": graph["functions"],
        "imports": graph["imports"],
        "receipt": receipt,
        "files": exported_files,
    }


# ---------------------------------------------------------------------------
# Skill 7: anima (3D)
# ---------------------------------------------------------------------------

_ANIMA_CITATIONS: dict[str, list[dict[str, Any]]] = {
    "dna": [
        {
            "authors": "Watson JD, Crick FHC",
            "year": 1953,
            "title": "Molecular Structure of Nucleic Acids: A Structure for Deoxyribose Nucleic Acid",
            "journal": "Nature",
            "doi": "10.1038/171737a0",
            "pmid": "13054692",
        },
        {
            "authors": "Meselson M, Stahl FW",
            "year": 1958,
            "title": "The Replication of DNA in Escherichia coli",
            "journal": "PNAS",
            "doi": "10.1073/pnas.44.7.671",
            "pmid": "16590258",
        },
    ],
    "mitosis": [
        {
            "authors": "Nurse P",
            "year": 1990,
            "title": "Universal control mechanism regulating onset of M-phase",
            "journal": "Nature",
            "doi": "10.1038/344503a0",
            "pmid": "2138713",
        },
        {
            "authors": "Mitchison TJ, Salmon ED",
            "year": 2001,
            "title": "Mitosis: a history of division",
            "journal": "Nature Cell Biology",
            "doi": "10.1038/35050656",
            "pmid": "11146645",
        },
    ],
    "neuron": [
        {
            "authors": "Hodgkin AL, Huxley AF",
            "year": 1952,
            "title": "A quantitative description of membrane current and its application to conduction and excitation in nerve",
            "journal": "Journal of Physiology",
            "doi": "10.1113/jphysiol.1952.sp004764",
            "pmid": "12991237",
        },
        {
            "authors": "Bean BP",
            "year": 2007,
            "title": "The action potential in mammalian central neurons",
            "journal": "Nature Reviews Neuroscience",
            "doi": "10.1038/nrn2148",
            "pmid": "17514198",
        },
    ],
    "dopamine": [
        {
            "authors": "Beaulieu JM, Gainetdinov RR",
            "year": 2011,
            "title": "The Physiology, Signaling, and Pharmacology of Dopamine Receptors",
            "journal": "Pharmacological Reviews",
            "doi": "10.1124/pr.110.002642",
            "pmid": "21303898",
        },
        {
            "authors": "Missale C, Nash SR, Robinson SW, Jaber M, Caron MG",
            "year": 1998,
            "title": "Dopamine receptors: from structure to function",
            "journal": "Physiological Reviews",
            "doi": "10.1152/physrev.1998.78.1.189",
            "pmid": "9457173",
        },
    ],
}


def _anima_topic(sentence: str) -> str:
    low = sentence.lower()
    if any(k in low for k in ("dopamine", "gpcr", "d2 receptor", "d1 receptor", "receptor")):
        return "dopamine"
    if any(k in low for k in ("mitosis", "meiosis", "division", "chromatid", "spindle")):
        return "mitosis"
    if any(k in low for k in ("neuron", "neural", "spike", "synapse", "action potential", "axon")):
        return "neuron"
    return "dna"


def _anima_citations(sentence: str) -> list[dict[str, Any]]:
    topic = _anima_topic(sentence)
    return [dict(c) for c in _ANIMA_CITATIONS[topic]]


def _anima_phase_and_citation_panel(
    phases: tuple[str, ...],
    citations: list[dict[str, Any]],
) -> str:
    pair_colors = ("#0EA5E9", "#10B981", "#F59E0B", "#EC4899")
    cards: list[str] = []
    for p_i, phase in enumerate(phases):
        py = 96 + p_i * 70
        col = pair_colors[p_i % len(pair_colors)]
        cards.append(
            f'      <rect x="576" y="{py}" width="186" height="52" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>'
            f'      <rect x="576" y="{py}" width="5" height="52" rx="2" fill="{col}"/>'
            f'      <circle cx="596" cy="{py + 26}" r="5" fill="{col}" class="phase-dot">'
            f'<animate attributeName="opacity" values="0.3;1;0.3" dur="3.2s" begin="{p_i * 0.8:.1f}s" repeatCount="indefinite"/>'
            "</circle>"
            f'      <text x="610" y="{py + 22}" class="sf-label">{_esc(phase)}</text>'
            f'      <text x="610" y="{py + 38}" class="sf-mono">KEYFRAME STAGE {p_i + 1}/4</text>'
        )
    cite_lines: list[str] = [
        '      <rect x="30" y="388" width="732" height="44" rx="4" fill="#FFFFFF" stroke="#CBD5E1"/>',
        '      <text x="40" y="403" class="sf-label">PEER-REVIEWED CITATIONS</text>',
    ]
    for ci, cite in enumerate(citations[:2]):
        txt = f"[{ci + 1}] {cite['authors']} ({cite['year']}), {cite['journal']} — DOI:{cite['doi']} | PMID:{cite['pmid']}"
        cite_lines.append(
            f'      <text x="40" y="{416 + ci * 12}" class="sf-mono">{_esc(txt[:112])}</text>'
        )
    return "\n".join(cards + cite_lines)


def _render_anima_svg(sentence: str) -> str:
    topic = _anima_topic(sentence)
    citations = _anima_citations(sentence)
    pair_colors = ("#0EA5E9", "#10B981", "#F59E0B", "#EC4899")

    if topic == "mitosis":
        mode_sub = "CELLULAR MITOSIS // SPINDLE & CHROMATID SEPARATION"
        phases = ("01 PROPHASE", "02 METAPHASE", "03 ANAPHASE", "04 TELOPHASE")
        spindle_lines = []
        for dy in (-74, -44, -18, 18, 44, 74):
            spindle_lines.append(
                f'      <path d="M 104 236 Q 294 {236 + dy} 484 236" fill="none" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="5 4"/>'
            )
        chromatids = []
        for idx_c, cy in enumerate((176, 214, 256, 294)):
            col = pair_colors[idx_c % len(pair_colors)]
            chromatids.append(
                f'      <g><path d="M 284 {cy - 12} L 294 {cy} L 284 {cy + 12}" fill="none" stroke="{col}" stroke-width="5" stroke-linecap="round"/>'
                f'<animateTransform attributeName="transform" type="translate" values="0 0; -96 0; 0 0" dur="4.2s" begin="{idx_c * 0.15:.2f}s" repeatCount="indefinite"/></g>'
                f'      <g><path d="M 304 {cy - 12} L 294 {cy} L 304 {cy + 12}" fill="none" stroke="{col}" stroke-width="5" stroke-linecap="round"/>'
                f'<animateTransform attributeName="transform" type="translate" values="0 0; 96 0; 0 0" dur="4.2s" begin="{idx_c * 0.15:.2f}s" repeatCount="indefinite"/></g>'
            )
        body = (
            '    <g class="scene-layer" data-depth="0" data-anima-mode="mitosis">\n'
            '      <!-- Dividing cell envelope with pinching cleavage furrow -->\n'
            '      <path d="M 72 236 C 72 134, 194 114, 294 146 C 394 114, 516 134, 516 236 '
            'C 516 338, 394 358, 294 326 C 194 358, 72 338, 72 236 Z" fill="#F0F9FF" stroke="#0284C7" stroke-width="2.5"/>\n'
            '      <line x1="294" y1="138" x2="294" y2="334" stroke="#CBD5E1" stroke-width="1.5" stroke-dasharray="4 4"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            + "\n".join(spindle_lines) + "\n"
            '      <circle cx="104" cy="236" r="10" fill="#F59E0B" stroke="#92400E" stroke-width="2"/>\n'
            '      <circle cx="484" cy="236" r="10" fill="#F59E0B" stroke="#92400E" stroke-width="2"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            + "\n".join(chromatids) + "\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="3">\n'
            + _anima_phase_and_citation_panel(phases, citations) + "\n"
            "    </g>"
        )
        footer = "PHASES: 4 // MITOSIS: SPINDLE // MODE: 3D"
    elif topic == "neuron":
        mode_sub = "NEURAL ACTION POTENTIAL // AXON DEPOLARIZATION WAVE"
        phases = ("01 RESTING -70mV", "02 DEPOLARIZE +40mV", "03 REPOLARIZE", "04 SYNAPTIC RELEASE")
        myelin_blocks = []
        for mx in (212, 286, 360, 434):
            myelin_blocks.append(
                f'      <rect x="{mx}" y="176" width="54" height="24" rx="10" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.8"/>'
            )
        body = (
            '    <g class="scene-layer" data-depth="0" data-anima-mode="neuron">\n'
            '      <!-- Dendrites, soma, axon core, synaptic terminal -->\n'
            '      <path d="M 88 136 L 136 176 M 74 188 L 128 188 M 92 238 L 136 200 M 112 124 L 146 168" '
            'stroke="#6366F1" stroke-width="3.5" stroke-linecap="round"/>\n'
            '      <circle cx="156" cy="188" r="32" fill="#EDE9FE" stroke="#4F46E5" stroke-width="2.4"/>\n'
            '      <circle cx="156" cy="188" r="12" fill="#818CF8"/>\n'
            '      <line x1="188" y1="188" x2="516" y2="188" stroke="#4F46E5" stroke-width="7" stroke-linecap="round"/>\n'
            '      <path d="M 516 188 L 544 166 M 516 188 L 546 188 M 516 188 L 544 210" stroke="#4F46E5" stroke-width="4" stroke-linecap="round"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            + "\n".join(myelin_blocks) + "\n"
            '      <!-- Saltatory depolarization pulse hopping nodes of Ranvier -->\n'
            '      <circle cx="198" cy="188" r="8" fill="#F59E0B" stroke="#92400E" stroke-width="1.5">\n'
            '        <animate attributeName="cx" values="198;276;350;424;502" dur="2.2s" repeatCount="indefinite"/>\n'
            "      </circle>\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <!-- Action potential voltage trace (-70mV to +40mV) -->\n'
            '      <rect x="64" y="256" width="484" height="118" rx="6" fill="#FFFFFF" stroke="#CBD5E1"/>\n'
            '      <line x1="94" y1="340" x2="530" y2="340" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4 4"/>\n'
            '      <text x="70" y="276" class="sf-mono">+40mV</text>\n'
            '      <text x="70" y="344" class="sf-mono">-70mV</text>\n'
            '      <polyline points="110,340 190,340 220,324 252,268 286,356 330,340 520,340" '
            'fill="none" stroke="#E11D48" stroke-width="2.8" stroke-linejoin="round" stroke-dasharray="500" class="phase-dot">\n'
            '        <animate attributeName="stroke-dashoffset" from="500" to="0" dur="2.2s" repeatCount="indefinite"/>\n'
            "      </polyline>\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="3">\n'
            + _anima_phase_and_citation_panel(phases, citations) + "\n"
            "    </g>"
        )
        footer = "SPIKE: +40mV // AXON: MYELINATED // MODE: 3D"
    elif topic == "dopamine":
        mode_sub = "DOPAMINE RECEPTOR (7TM GPCR) // LIGAND DOCKING & G-PROTEIN CASCADE"
        phases = ("01 DOPAMINE DOCK", "02 TM6 CONFORMATION", "03 G-ALPHA ACTIVATE", "04 cAMP CASCADE")
        helices = []
        for h_i in range(7):
            hx = 128 + h_i * 54
            col = "#0284C7" if h_i % 2 == 0 else "#0EA5E9"
            helices.append(
                f'      <rect x="{hx}" y="154" width="26" height="118" rx="13" fill="{col}" stroke="#0F172A" stroke-width="1.5"/>'
                f'      <text x="{hx + 13}" y="217" text-anchor="middle" class="sf-badge">TM{h_i + 1}</text>'
            )
        loops = [
            '      <path d="M 141 154 C 141 132, 195 132, 195 154 M 249 154 C 249 132, 303 132, 303 154 M 357 154 C 357 132, 411 132, 411 154" fill="none" stroke="#0369A1" stroke-width="3.5"/>',
            '      <path d="M 195 272 C 195 296, 249 296, 249 272 M 303 272 C 303 296, 357 296, 357 272 M 411 272 C 411 296, 465 296, 465 272" fill="none" stroke="#0369A1" stroke-width="3.5"/>',
        ]
        body = (
            '    <g class="scene-layer" data-depth="0" data-anima-mode="dopamine">\n'
            '      <!-- Phospholipid bilayer membrane -->\n'
            '      <rect x="64" y="172" width="484" height="82" rx="8" fill="#FEF3C7" stroke="#D97706" stroke-width="1.8" opacity="0.85"/>\n'
            '      <text x="76" y="164" class="sf-mono">EXTRACELLULAR SYNAPTIC CLEFT</text>\n'
            '      <text x="76" y="272" class="sf-mono">INTRACELLULAR CYTOPLASM</text>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            + "\n".join(loops + helices) + "\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            '      <!-- Animated dopamine ligand docking into orthosteric TM3-TM5 pocket -->\n'
            '      <g>\n'
            '        <polygon points="276,96 290,104 290,120 276,128 262,120 262,104" fill="#EC4899" stroke="#831843" stroke-width="1.6"/>\n'
            '        <text x="276" y="116" text-anchor="middle" class="sf-badge">DA</text>\n'
            '        <animateTransform attributeName="transform" type="translate" values="0 -14; 0 44; 0 -14" dur="3.4s" repeatCount="indefinite"/>\n'
            "      </g>\n"
            '      <!-- Intracellular heterotrimeric G-protein complex (Galpha + Gbetagamma) -->\n'
            '      <ellipse cx="322" cy="330" rx="44" ry="24" fill="#34D399" stroke="#065F46" stroke-width="1.8">\n'
            '        <animate attributeName="cx" values="322;366;322" dur="3.4s" repeatCount="indefinite"/>\n'
            "      </ellipse>\n"
            '      <text x="322" y="334" text-anchor="middle" class="sf-label">Gα / GTP</text>\n'
            '      <ellipse cx="436" cy="336" rx="34" ry="20" fill="#A78BFA" stroke="#4C1D95" stroke-width="1.8"/>\n'
            '      <text x="436" y="340" text-anchor="middle" class="sf-label">Gβγ</text>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="3">\n'
            + _anima_phase_and_citation_panel(phases, citations) + "\n"
            "    </g>"
        )
        footer = "RECEPTOR: 7TM GPCR // LIGAND: DOPAMINE // MODE: 3D"
    else:
        mode_sub = "DNA DOUBLE HELIX // BASE-PAIR UNWINDING & REPLICATION"
        phases = ("01 HELICASE UNWIND", "02 BASE PAIRING A-T/G-C", "03 LEADING STRAND", "04 PROOFREAD")
        steps = 12
        strand_a_pts: list[tuple[float, float]] = []
        strand_b_pts: list[tuple[float, float]] = []
        rungs: list[str] = []
        beads: list[str] = []
        for i in range(steps):
            x = 112.0 + i * 38.0
            angle = i * 0.58
            amp = 56.0
            ya = 232.0 + math.sin(angle) * amp
            yb = 232.0 - math.sin(angle) * amp
            strand_a_pts.append((x, ya))
            strand_b_pts.append((x, yb))
            depth_scale = 0.78 + 0.28 * ((math.cos(angle) + 1.0) / 2.0)
            r_a = round(8.5 * depth_scale, 1)
            r_b = round(8.5 * (1.84 - depth_scale), 1)
            col = pair_colors[i % len(pair_colors)]
            rungs.append(
                f'      <line x1="{x:.1f}" y1="{ya:.1f}" x2="{x:.1f}" y2="{yb:.1f}" '
                f'stroke="{col}" stroke-width="3.2" stroke-linecap="round" opacity="0.85">'
                f'<animate attributeName="opacity" values="0.45;1;0.45" dur="2.6s" begin="{i * 0.16:.2f}s" repeatCount="indefinite"/>'
                "</line>"
            )
            beads.append(
                f'      <circle cx="{x:.1f}" cy="{ya:.1f}" r="{r_a}" fill="#0284C7" stroke="#0F172A" stroke-width="1.2">'
                f'<animate attributeName="cy" values="{ya:.1f};{yb:.1f};{ya:.1f}" dur="4.8s" begin="{i * 0.12:.2f}s" repeatCount="indefinite"/>'
                "</circle>"
                f'      <circle cx="{x:.1f}" cy="{yb:.1f}" r="{r_b}" fill="#E11D48" stroke="#0F172A" stroke-width="1.2">'
                f'<animate attributeName="cy" values="{yb:.1f};{ya:.1f};{yb:.1f}" dur="4.8s" begin="{i * 0.12:.2f}s" repeatCount="indefinite"/>'
                "</circle>"
            )
        body = (
            '    <g class="scene-layer" data-depth="0" data-anima-mode="dna">\n'
            f'      <polyline points="{_pts(strand_a_pts)}" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="6 4"/>\n'
            f'      <polyline points="{_pts(strand_b_pts)}" fill="none" stroke="#94A3B8" stroke-width="2" stroke-dasharray="6 4"/>\n'
            "    </g>\n"
            '    <g class="scene-layer" data-depth="1">\n'
            + "\n".join(rungs) + "\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="2">\n'
            + "\n".join(beads) + "\n"
            "    </g>\n"
            '    <g class="scene-layer" data-depth="3">\n'
            + _anima_phase_and_citation_panel(phases, citations) + "\n"
            "    </g>"
        )
        footer = "PHASES: 4 // HELIX: WATERTIGHT // MODE: 3D"

    css = (
        "    @keyframes phasePulse { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.12); } }\n"
        "    .phase-dot { transform-box: fill-box; transform-origin: center; animation: phasePulse 3.2s ease-in-out infinite; }"
    )
    return _svg_shell(
        skill="anima",
        sentence=sentence,
        badge="3D ANIMA",
        subtitle=mode_sub,
        css_extra=css,
        defs_extra="",
        body=body,
        footer_right=footer,
    )


_SVG_RENDERERS = {
    "teardown": _render_teardown_svg,
    "anatomy": _render_anatomy_svg,
    "factory-skill": _render_factory_svg,
    "machine": _render_machine_svg,
    "tinycharts": _render_tinycharts_svg,
    "seecode": _render_seecode_svg,
    "anima": _render_anima_svg,
}


# ---------------------------------------------------------------------------
# Offline-safety, 3D orthographic SVG projection, HTML5 viewer & receipts
# ---------------------------------------------------------------------------

def check_offline_safe(*documents: str) -> tuple[bool, list[str]]:
    """Reject any external http:// or https:// URLs except the SVG XML namespace."""
    violations: list[str] = []
    for idx, blob in enumerate(documents):
        for match in _URL_RE.finditer(blob):
            url = match.group(0).rstrip(".,;:")
            if url not in _ALLOWED_XML_URLS:
                violations.append(f"external URL forbidden in document[{idx}]: {url}")
    return len(violations) == 0, violations


def _check_offline_safe(svg: str, html_doc: str) -> tuple[bool, list[str]]:
    return check_offline_safe(svg, html_doc)


def _part_material_rgb(materials: dict[str, Any], mat_key: str) -> tuple[float, float, float]:
    mat = materials.get(mat_key)
    if mat is None:
        return (0.58, 0.64, 0.72)
    if hasattr(mat, "srgb_rgb") and callable(mat.srgb_rgb):
        return tuple(mat.srgb_rgb())  # type: ignore[return-value]
    if hasattr(mat, "color_hex") and isinstance(mat.color_hex, str) and mat.color_hex:
        return hex_to_srgb(mat.color_hex)
    if hasattr(mat, "base_color"):
        bc = mat.base_color
        return (float(bc[0]), float(bc[1]), float(bc[2]))
    return (0.58, 0.64, 0.72)


def project_mesh_svg(
    parts: list[MeshPart],
    materials: dict[str, Any],
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    width: int = 320,
    height: int = 480,
    bg_hex: str = "",
) -> str:
    """Orthographically project 3D ``MeshPart`` geometry to SVG with painter's sort and Lambertian shading."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy_a, sy_a = math.cos(yaw), math.sin(yaw)
    cp_a, sp_a = math.cos(pitch), math.sin(pitch)

    def _to_cam(x: float, y: float, z: float) -> tuple[float, float, float]:
        # u = right, v = up, d = toward camera (right-handed basis)
        u = x * cy_a + y * sy_a
        d0 = -x * sy_a + y * cy_a
        v = z * cp_a + d0 * sp_a
        cam_d = z * sp_a - d0 * cp_a
        return (u, v, cam_d)

    # First pass: collect camera-space geometry and compute auto-fit bounds
    prepared: list[tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[int, int, int]], tuple[float, float, float], str]] = []
    min_u, max_u = float("inf"), float("-inf")
    min_v, max_v = float("inf"), float("-inf")

    for part in parts:
        m = orient_outward(part.mesh)
        if not m.vertices or not m.triangles:
            continue
        vnorms = list(part.normals) if len(part.normals) == len(m.vertices) else compute_vertex_normals(m)
        cam_verts = [_to_cam(vx, vy, vz) for vx, vy, vz in m.vertices]
        cam_norms = [_to_cam(nx, ny, nz) for nx, ny, nz in vnorms]
        for u, v, _ in cam_verts:
            if u < min_u:
                min_u = u
            if u > max_u:
                max_u = u
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
        rgb = _part_material_rgb(materials, part.material)
        prepared.append((cam_verts, cam_norms, m.triangles, rgb, part.name))

    bg_rect = (
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{_esc(bg_hex)}"/>\n'
        if bg_hex
        else ""
    )

    if not prepared or min_u > max_u or min_v > max_v:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}">\n'
            f"{bg_rect}"
            "</svg>\n"
        )

    span_u = max(1e-6, max_u - min_u)
    span_v = max(1e-6, max_v - min_v)
    pad = 0.08
    scale = min((width * (1.0 - 2.0 * pad)) / span_u, (height * (1.0 - 2.0 * pad)) / span_v)
    mid_u = (min_u + max_u) * 0.5
    mid_v = (min_v + max_v) * 0.5
    cx = width * 0.5
    cy = height * 0.5

    # Normalized key and fill light directions in camera space
    kl = math.sqrt(0.35 * 0.35 + 0.55 * 0.55 + 0.76 * 0.76)
    kx, ky, kz = -0.35 / kl, 0.55 / kl, 0.76 / kl
    fl = math.sqrt(0.55 * 0.55 + 0.20 * 0.20 + 0.80 * 0.80)
    fx, fy, fz = 0.55 / fl, 0.20 / fl, 0.80 / fl

    draw_list: list[tuple[float, str, str]] = []
    for cam_verts, cam_norms, tris, (br, bg, bb), _part_name in prepared:
        for a, b, c in tris:
            ua, va, da = cam_verts[a]
            ub, vb, db = cam_verts[b]
            uc, vc, dc = cam_verts[c]

            # Geometric face normal in camera space for back-face culling
            e1u, e1v, e1d = ub - ua, vb - va, db - da
            e2u, e2v, e2d = uc - ua, vc - va, dc - da
            fnu = e1v * e2d - e1d * e2v
            fnv = e1d * e2u - e1u * e2d
            fnd = e1u * e2v - e1v * e2u
            flen = math.sqrt(fnu * fnu + fnv * fnv + fnd * fnd)
            if flen <= 1e-12:
                continue
            if (fnd / flen) <= -0.02:
                continue

            # Smooth averaged normal for Lambertian lighting
            na, nb, nc = cam_norms[a], cam_norms[b], cam_norms[c]
            nu = na[0] + nb[0] + nc[0]
            nv = na[1] + nb[1] + nc[1]
            nd = na[2] + nb[2] + nc[2]
            nlen = math.sqrt(nu * nu + nv * nv + nd * nd)
            if nlen > 1e-12:
                nu, nv, nd = nu / nlen, nv / nlen, nd / nlen
            else:
                nu, nv, nd = fnu / flen, fnv / flen, fnd / flen

            ndotl = max(0.0, nu * kx + nv * ky + nd * kz)
            ndotf = max(0.0, nu * fx + nv * fy + nd * fz)
            intensity = 0.22 + 0.68 * ndotl + 0.16 * ndotf
            fill_hex = srgb_to_hex(
                min(1.0, br * intensity),
                min(1.0, bg * intensity),
                min(1.0, bb * intensity),
            )

            sa_x, sa_y = cx + (ua - mid_u) * scale, cy - (va - mid_v) * scale
            sb_x, sb_y = cx + (ub - mid_u) * scale, cy - (vb - mid_v) * scale
            sc_x, sc_y = cx + (uc - mid_u) * scale, cy - (vc - mid_v) * scale
            depth = (da + db + dc) / 3.0
            pts_str = f"{sa_x:.2f},{sa_y:.2f} {sb_x:.2f},{sb_y:.2f} {sc_x:.2f},{sc_y:.2f}"
            draw_list.append((depth, pts_str, fill_hex))

    # Painter's algorithm: furthest (lowest cam_d) to closest (highest cam_d)
    draw_list.sort(key=lambda item: item[0])
    polys = [
        f'    <polygon points="{pts}" fill="{col}" stroke="{col}" stroke-width="0.35" stroke-linejoin="round"/>'
        for _, pts, col in draw_list
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">\n'
        f"{bg_rect}"
        '  <g id="projected-mesh">\n'
        + ("\n".join(polys) + "\n" if polys else "")
        + "  </g>\n"
        "</svg>\n"
    )


def build_signed_receipt(
    tool: str,
    payload: dict[str, Any],
    *,
    signing_key: str = "",
    schema_version: str = "2.0",
) -> dict[str, Any]:
    """Build a canonical SHA-256 (and optional HMAC-SHA256) signed receipt."""
    body: dict[str, Any] = {
        k: v
        for k, v in payload.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    body["tool"] = tool
    body["schema_version"] = schema_version
    canonical = canonical_json_bytes(body)
    receipt: dict[str, Any] = dict(body)
    receipt["payload_sha256"] = sha256_bytes(canonical)
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    return receipt


def verify_signed_receipt(
    receipt: dict[str, Any],
    *,
    expected_tool: str | None = None,
    signing_key: str = "",
) -> tuple[bool, list[str]]:
    """Verify a signed receipt offline using constant-time SHA-256 / HMAC-SHA256 comparison."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]

    errors: list[str] = []
    if expected_tool is not None and receipt.get("tool") != expected_tool:
        errors.append(f"unexpected tool: {receipt.get('tool')!r}")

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
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


def _build_html_viewer(
    *,
    skill: str,
    sentence: str,
    svg: str,
    svg_sha256: str,
    is_3d: bool,
    mesh_contract: dict[str, Any] | None,
    verdict: str,
    citations: list[dict[str, Any]] | None = None,
) -> str:
    safe_title = _esc(_short_title(sentence, 72))
    safe_sentence = _esc(sentence)
    safe_skill = _esc(skill)
    safe_verdict = _esc(verdict.upper())

    if is_3d and mesh_contract is not None:
        st = mesh_contract["stats"]
        mesh_rows = (
            f"<tr><th>Watertight 3D</th><td>{'YES' if st['watertight'] else 'NO'}</td></tr>"
            f"<tr><th>Vertices</th><td>{st['vertices']}</td></tr>"
            f"<tr><th>Triangles</th><td>{st['triangles']}</td></tr>"
            f"<tr><th>Volume</th><td>{st['volume']}</td></tr>"
            f"<tr><th>Bounding Box</th><td>{_esc(str(st['bbox']))}</td></tr>"
        )
    else:
        mesh_rows = "<tr><th>3D Mesh</th><td>N/A (2D isometric skill)</td></tr>"

    citation_html = ""
    if citations:
        items = "".join(
            f"<li><strong>{_esc(str(c['authors']))}</strong> ({_esc(str(c['year']))}). "
            f"{_esc(str(c['title']))}. <em>{_esc(str(c['journal']))}</em>. "
            f"DOI: {_esc(str(c['doi']))} | PMID: {_esc(str(c['pmid']))}</li>"
            for c in citations
        )
        citation_html = f'<div class="citations"><h2>Peer-Reviewed Citations</h2><ol>{items}</ol></div>'

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Rattle Scene // {safe_skill} // {safe_title}</title>
  <style>
    :root {{
      --bg: #f4f6f9;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #0284c7;
      --btn-sec-bg: #e2e8f0;
    }}
    :root[data-theme="dark"] {{
      --bg: #0b1120;
      --card: #111827;
      --ink: #f1f5f9;
      --muted: #94a3b8;
      --border: #334155;
      --accent: #38bdf8;
      --btn-sec-bg: #1e293b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 20px;
      background: var(--bg);
      color: var(--ink);
      font: 14px/1.45 ui-sans-serif, system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
    }}
    .shell {{
      max-width: 1120px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: 1fr 300px;
      gap: 16px;
      align-items: start;
    }}
    @media (max-width: 920px) {{
      .shell {{ grid-template-columns: 1fr; }}
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 14px;
    }}
    .stage svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-top: 12px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }}
    .controls label {{
      font-weight: 600;
      font-size: 12px;
      color: var(--muted);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    button {{
      background: var(--ink);
      color: var(--card);
      border: none;
      border-radius: 5px;
      padding: 7px 12px;
      font: 600 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      cursor: pointer;
    }}
    button.secondary {{
      background: var(--btn-sec-bg);
      color: var(--ink);
    }}
    h2 {{
      margin: 0 0 8px 0;
      font-size: 13px;
      letter-spacing: 0.4px;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .prompt {{
      font-size: 13px;
      margin: 0 0 12px 0;
      word-break: break-word;
    }}
    .citations {{
      margin-top: 14px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      font-size: 11px;
    }}
    .citations ol {{
      margin: 6px 0 0 18px;
      padding: 0;
    }}
    .citations li {{
      margin-bottom: 6px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font: 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    th, td {{
      text-align: left;
      padding: 6px 4px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
      word-break: break-all;
    }}
    th {{ color: var(--muted); width: 42%; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      background: #0f172a;
      color: #ffffff;
      font: 700 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    @media (prefers-reduced-motion: reduce) {{
      *, *::before, *::after {{
        animation-duration: 0.001ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.001ms !important;
      }}
      #stage svg, #stage svg * {{
        animation-play-state: paused !important;
      }}
    }}
    @media print {{
      @page {{
        size: A4 landscape;
        margin: 12mm;
      }}
      body {{
        background: #ffffff !important;
        color: #000000 !important;
        padding: 0;
      }}
      .controls {{
        display: none !important;
      }}
      .shell {{
        display: block;
        max-width: none;
      }}
      .panel {{
        border: 1px solid #cbd5e1;
        break-inside: avoid;
        margin-bottom: 10px;
      }}
    }}
  </style>
</head>
<body>
  <main class="shell">
    <section class="panel">
      <div class="stage" id="stage">{svg}</div>
      <div class="controls">
        <label for="explode-slider">
          Explode / Layer Offset
          <input id="explode-slider" type="range" min="0" max="100" value="0"/>
          <span id="explode-val">0%</span>
        </label>
        <button id="toggle-anim" type="button">Pause Animation</button>
        <button id="toggle-theme" class="secondary" type="button">Dark Theme</button>
        <button id="reset-view" class="secondary" type="button">Reset</button>
      </div>
    </section>
    <aside class="panel">
      <h2>Scene Receipt &amp; Mesh Stats</h2>
      <p class="prompt">{safe_sentence}</p>
      <table>
        <tr><th>Skill</th><td><span class="badge">{safe_skill}</span></td></tr>
        <tr><th>Verdict</th><td>{safe_verdict}</td></tr>
        <tr><th>Offline-Safe</th><td>TRUE (ZERO-CDN)</td></tr>
        {mesh_rows}
        <tr><th>SVG SHA-256</th><td>{_esc(svg_sha256)}</td></tr>
      </table>
      {citation_html}
    </aside>
  </main>
  <script>
    (function () {{
      var root = document.documentElement;
      var svg = document.querySelector("#stage svg");
      var slider = document.getElementById("explode-slider");
      var valLabel = document.getElementById("explode-val");
      var toggleBtn = document.getElementById("toggle-anim");
      var themeBtn = document.getElementById("toggle-theme");
      var resetBtn = document.getElementById("reset-view");
      var paused = false;

      if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {{
        paused = true;
        if (svg) {{
          svg.classList.add("paused");
          if (typeof svg.pauseAnimations === "function") svg.pauseAnimations();
        }}
        toggleBtn.textContent = "Resume Animation";
      }}

      function applyExplode(pct) {{
        valLabel.textContent = pct + "%";
        if (!svg) return;
        var layers = svg.querySelectorAll(".scene-layer");
        for (var i = 0; i < layers.length; i++) {{
          var depth = parseFloat(layers[i].getAttribute("data-depth") || "0");
          var dy = -depth * (pct / 100) * 18;
          layers[i].style.transform = "translateY(" + dy.toFixed(1) + "px)";
        }}
      }}

      slider.addEventListener("input", function () {{
        applyExplode(parseInt(slider.value, 10) || 0);
      }});

      toggleBtn.addEventListener("click", function () {{
        paused = !paused;
        if (svg) {{
          svg.classList.toggle("paused", paused);
          if (paused && typeof svg.pauseAnimations === "function") svg.pauseAnimations();
          if (!paused && typeof svg.unpauseAnimations === "function") svg.unpauseAnimations();
        }}
        toggleBtn.textContent = paused ? "Resume Animation" : "Pause Animation";
      }});

      themeBtn.addEventListener("click", function () {{
        var dark = root.getAttribute("data-theme") === "dark";
        root.setAttribute("data-theme", dark ? "light" : "dark");
        themeBtn.textContent = dark ? "Dark Theme" : "Light Theme";
      }});

      resetBtn.addEventListener("click", function () {{
        slider.value = "0";
        applyExplode(0);
        if (paused) toggleBtn.click();
        root.setAttribute("data-theme", "light");
        themeBtn.textContent = "Dark Theme";
      }});
    }})();
  </script>
</body>
</html>
"""


def _scene_is_win(
    *,
    is_3d: bool,
    animated: bool,
    offline_safe: bool,
    svg_valid_xml: bool,
    mesh_watertight: bool | None,
    mesh_volume_positive: bool,
    mesh_triangles: int | None,
    triangle_budget: int = SCENE_TRIANGLE_BUDGET,
) -> bool:
    """Python mirror of the Rattle verdict core ``scene_is_win`` in rattle-scene/src/lib.rt."""
    if not (animated and offline_safe and svg_valid_xml):
        return False
    if is_3d:
        return bool(
            mesh_watertight is True
            and mesh_volume_positive
            and mesh_triangles is not None
            and 0 < mesh_triangles <= triangle_budget
        )
    return True


def render_scene(
    sentence: str,
    *,
    skill: str = "",
    out_dir: Path | None = None,
    signing_key: str = "",
) -> dict[str, Any]:
    """Render a one-sentence prompt into an animated SVG, offline HTML5 viewer,
    watertight 3D mesh stats (when 3D), and an offline-verifiable SHA-256 receipt.
    """
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("sentence must be a non-empty string")

    resolved_skill = _normalize_skill(skill) if skill.strip() else route_skill(sentence)
    if resolved_skill in _REGISTERED_SKILLS:
        reg_entry = _REGISTERED_SKILLS[resolved_skill]
        is_3d = bool(reg_entry["is_3d"])
        svg = reg_entry["renderer"](sentence)
    else:
        is_3d = _SKILL_IS_3D[resolved_skill]
        svg = _SVG_RENDERERS[resolved_skill](sentence)

    # Verify SVG is valid XML and animated
    svg_valid_xml = True
    try:
        ET.fromstring(svg)
    except ET.ParseError:
        svg_valid_xml = False
    animated = bool(_ANIM_TAG_RE.search(svg))

    # Construct and contract-check watertight 3D mesh for 3D skills
    mesh: Mesh | None = None
    mesh_contract: dict[str, Any] | None = None
    mesh_watertight: bool | None = None
    mesh_triangles: int | None = None
    mesh_volume_positive = False

    if is_3d:
        mesh = _build_skill_mesh(resolved_skill)
        if mesh is not None:
            mesh_contract = check_mesh_contract(mesh, max_triangles=SCENE_TRIANGLE_BUDGET)
            stats = mesh_contract["stats"]
            mesh_watertight = bool(stats["watertight"])
            mesh_triangles = int(stats["triangles"])
            mesh_volume_positive = signed_volume(mesh) > 0.0
        else:
            mesh_watertight = False
            mesh_triangles = 0
            mesh_volume_positive = False

    citations = _anima_citations(sentence) if resolved_skill == "anima" else []
    svg_sha256 = sha256_bytes(svg.encode("utf-8"))

    # Preliminary verdict for display inside HTML viewer, then verify offline safety on final HTML
    prelim_win = _scene_is_win(
        is_3d=is_3d,
        animated=animated,
        offline_safe=True,
        svg_valid_xml=svg_valid_xml,
        mesh_watertight=mesh_watertight,
        mesh_volume_positive=mesh_volume_positive,
        mesh_triangles=mesh_triangles,
    )
    html_doc = _build_html_viewer(
        skill=resolved_skill,
        sentence=sentence,
        svg=svg,
        svg_sha256=svg_sha256,
        is_3d=is_3d,
        mesh_contract=mesh_contract,
        verdict="win" if prelim_win else "rejected",
        citations=citations,
    )
    offline_safe, _ = check_offline_safe(svg, html_doc)

    win = _scene_is_win(
        is_3d=is_3d,
        animated=animated,
        offline_safe=offline_safe,
        svg_valid_xml=svg_valid_xml,
        mesh_watertight=mesh_watertight,
        mesh_volume_positive=mesh_volume_positive,
        mesh_triangles=mesh_triangles,
    )
    verdict = "win" if win else "rejected"
    html_sha256 = sha256_bytes(html_doc.encode("utf-8"))

    payload: dict[str, Any] = {
        "skill": resolved_skill,
        "sentence": sentence,
        "is_3d": is_3d,
        "animated": animated,
        "offline_safe": offline_safe,
        "svg_sha256": svg_sha256,
        "html_sha256": html_sha256,
        "mesh_watertight": mesh_watertight,
        "mesh_triangles": mesh_triangles,
        "verdict": verdict,
    }
    receipt = build_signed_receipt(
        "rattle-scene",
        payload,
        signing_key=signing_key,
        schema_version=SCENE_SCHEMA_VERSION,
    )

    exported_files: dict[str, str] | None = None
    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        svg_path = target / f"{resolved_skill}.svg"
        html_path = target / f"{resolved_skill}.html"
        receipt_path = target / f"{resolved_skill}.receipt.json"
        svg_path.write_text(svg, encoding="utf-8")
        html_path.write_text(html_doc, encoding="utf-8")
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        exported_files = {
            "svg": str(svg_path),
            "html": str(html_path),
            "receipt": str(receipt_path),
        }
        if is_3d and mesh is not None:
            stl_path = target / f"{resolved_skill}.stl"
            glb_path = target / f"{resolved_skill}.glb"
            export_stl(mesh, stl_path)
            mat = MaterialSpec(name=f"{resolved_skill}_mat", color_hex="#38BDF8", roughness=0.45, metallic=0.15)
            export_glb(
                [MeshPart(name=resolved_skill, category="scene", material=mat.name, mesh=mesh)],
                {mat.name: mat},
                glb_path,
            )
            exported_files["stl"] = str(stl_path)
            exported_files["glb"] = str(glb_path)

    return {
        "skill": resolved_skill,
        "sentence": sentence,
        "is_3d": is_3d,
        "animated": animated,
        "offline_safe": offline_safe,
        "verdict": verdict,
        "svg": svg,
        "html": html_doc,
        "mesh_contract": mesh_contract,
        "citations": citations,
        "receipt": receipt,
        "files": exported_files,
    }


def verify_scene_receipt(receipt: dict[str, Any], signing_key: str = "") -> tuple[bool, list[str]]:
    """Verify a Rattle Scene receipt completely offline using constant-time digests."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]

    errors: list[str] = []
    required_keys = (
        "schema_version",
        "tool",
        "skill",
        "sentence",
        "is_3d",
        "animated",
        "offline_safe",
        "svg_sha256",
        "html_sha256",
        "mesh_watertight",
        "mesh_triangles",
        "verdict",
        "payload_sha256",
    )
    for key in required_keys:
        if key not in receipt:
            errors.append(f"missing required field: {key}")
    if errors:
        return False, errors

    if receipt.get("tool") != "rattle-scene":
        errors.append(f"unexpected tool: {receipt.get('tool')!r}")
    if receipt.get("skill") not in SCENE_SKILLS and receipt.get("skill") not in _REGISTERED_SKILLS:
        errors.append(f"unknown skill in receipt: {receipt.get('skill')!r}")
    if receipt.get("verdict") not in ("win", "rejected"):
        errors.append(f"invalid verdict: {receipt.get('verdict')!r}")

    sig_ok, sig_errors = verify_signed_receipt(receipt, signing_key=signing_key)
    if not sig_ok:
        errors.extend(sig_errors)
        if any("64-character hex digest" in e for e in sig_errors):
            return False, errors

    # Enforce contract invariants for 'win' verdicts
    if receipt.get("verdict") == "win":
        if receipt.get("animated") is not True:
            errors.append("win verdict requires animated=True")
        if receipt.get("offline_safe") is not True:
            errors.append("win verdict requires offline_safe=True")
        if receipt.get("is_3d") is True:
            if receipt.get("mesh_watertight") is not True:
                errors.append("3D win verdict requires mesh_watertight=True")
            tris = receipt.get("mesh_triangles")
            if not isinstance(tris, int) or tris <= 0 or tris > SCENE_TRIANGLE_BUDGET:
                errors.append(f"3D win verdict requires 0 < mesh_triangles <= {SCENE_TRIANGLE_BUDGET}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Rattle contract, .rt verdict core, scaffold, and 7-skill demo
# ---------------------------------------------------------------------------

def rattle_scene_contract_text() -> str:
    return """# Contract: rattle-scene one-sentence-to-3D

## Requires
- effects: none
- Input is a non-empty one-sentence prompt and an optional skill name from the 7 supported skills (teardown, anatomy, factory-skill, machine, tinycharts, seecode, anima).
- Rendering runs exclusively on the Python 3.11+ standard library with zero external network or CDN dependencies.

## Ensures
- Routing is deterministic: the same sentence always resolves to the same skill and defaults to teardown when unmatched.
- Generated SVG is well-formed XML with viewBox="0 0 800 480" and contains explicit CSS @keyframes or SMIL animation elements.
- Generated HTML5 viewer embeds the SVG inline with interactive controls and zero external http:// or https:// script, link, or stylesheet URLs; any external URL is rejected under default deny.
- All user-supplied prompt text is HTML/XML escaped prior to embedding so hostile markup cannot inject executable scripts.
- Every 3D skill (teardown, anatomy, factory-skill, machine, anima) constructs a composite Mesh verified watertight with positive volume and triangle count within budget by check_mesh_contract; any non-watertight or zero-volume mesh is rejected.
- Every rendered scene emits an offline-verifiable SHA-256 receipt checked via constant-time digest comparison; tampered receipts are rejected under default deny.
- The verdict core is specified in Rattle (rattle-scene/src/lib.rt) and mirrored by the harness.

## Failure modes
- Empty prompt or unknown explicit skill: reject with ValueError before rendering.
- Non-watertight 3D mesh, zero volume, or triangle budget overflow: verdict rejected, scene cannot ship.
- External CDN URL detected in SVG or HTML: verdict rejected, offline_safe=False.
- Receipt digest or HMAC signature mismatch: verify_scene_receipt returns False with diagnostic errors.

## Assumptions
- Built-in lane renders deterministic isometric animated SVG, interactive HTML5 viewer, and contract-checked watertight composite meshes without WebGL or third-party engines.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
"""


def rattle_scene_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Scene verdict core, written in Rattle (.rt).
// One-sentence-to-3D under contract: a scene ships only when it is animated,
// strictly offline-safe (zero external CDNs), and -- for 3D skills -- backed
// by a watertight positive-volume mesh within the triangle budget.

#[total]
pub fn scene_is_win(
    is_3d: bool,
    animated: bool,
    offline_safe: bool,
    mesh_watertight: bool,
    mesh_volume_positive: bool,
    mesh_triangles: u32,
    triangle_budget: u32,
) -> bool
    ensures win {
        result ≡ true →
            animated ≡ true ∧ offline_safe ≡ true ∧
            (is_3d ≡ false ∨
                (mesh_watertight ≡ true ∧ mesh_volume_positive ≡ true ∧
                 mesh_triangles > 0 ∧ mesh_triangles ≤ triangle_budget))
    }
    ensures deny_external {
        offline_safe ≡ false → result ≡ false
    }
    ensures deny_non_watertight_3d {
        (is_3d ≡ true ∧ mesh_watertight ≡ false) → result ≡ false
    }
{
    animated
        && offline_safe
        && (!is_3d || (mesh_watertight && mesh_volume_positive && mesh_triangles > 0 && mesh_triangles <= triangle_budget))
}
'''


def scaffold_scene(repo: Path) -> list[Path]:
    """Write contracts/rattle-scene.md, rattle-scene/src/lib.rt, and rattle-scene/README.md."""
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-scene.md": rattle_scene_contract_text(),
        root / "rattle-scene" / "src" / "lib.rt": rattle_scene_source_text(),
        root / "rattle-scene" / "README.md": (
            "# rattle-scene\n\n"
            "One-sentence-to-3D interactive scene lane of `software-factory` "
            "(7 skills: `teardown`, `anatomy`, `factory-skill`, `machine`, "
            "`tinycharts`, `seecode`, `anima`), built on the Python 3.11+ standard "
            "library with zero external CDNs, watertight composite 3D mesh stats "
            "via `software_factory.mesh`, and offline-verifiable SHA-256 receipts.\n"
        ),
    }
    written: list[Path] = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


_DEMO_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "teardown",
        "Exploded 3D teardown of a compact mirrorless camera showing optics, main PCB, battery heatsink, and magnesium chassis",
    ),
    (
        "anatomy",
        "Cross-section anatomy of a human heart showing right atrium, left ventricle, aortic arch, and pulsing arterial flow",
    ),
    (
        "factory-skill",
        "Autonomous software factory assembly line from work order intake through Neon planner, Helium and Carbon coder stations, brakes, and sealed receipt",
    ),
    (
        "machine",
        "Cutaway planetary gearbox machine with rotating spur gears, reciprocating piston shaft, and 48 Nm torque housing",
    ),
    (
        "tinycharts",
        "TinyCharts benchmark throughput comparison across Q1 18, Q2 34, Q3 52, Q4 79, and Q5 96 ops/sec",
    ),
    (
        "seecode",
        "SeeCode layered architecture call graph from cli through router, engine, gates, ledger, and proof",
    ),
    (
        "anima",
        "Animated DNA double helix bio-demo showing nucleotide base-pair unwinding and replication phases",
    ),
)


def demo_scene(out_dir: Path | None = None) -> dict[str, Any]:
    """Render all 7 skills from 7 distinct one-sentence prompts and verify every receipt & mesh."""
    scenes: list[dict[str, Any]] = []
    watertight_3d_count = 0
    all_ok = True

    for expected_skill, prompt in _DEMO_PROMPTS:
        routed = route_skill(prompt)
        rendered = render_scene(prompt, out_dir=out_dir)
        verified, verify_errors = verify_scene_receipt(rendered["receipt"])
        is_3d = rendered["is_3d"]
        mesh_ok = bool(rendered["mesh_contract"] and rendered["mesh_contract"]["stats"]["watertight"])
        if is_3d and mesh_ok:
            watertight_3d_count += 1
        if routed != expected_skill or rendered["verdict"] != "win" or not verified:
            all_ok = False
        scenes.append({
            "expected_skill": expected_skill,
            "routed_skill": routed,
            "skill": rendered["skill"],
            "sentence": prompt,
            "is_3d": is_3d,
            "animated": rendered["animated"],
            "offline_safe": rendered["offline_safe"],
            "verdict": rendered["verdict"],
            "receipt_verified": verified,
            "verify_errors": verify_errors,
            "mesh_stats": rendered["mesh_contract"]["stats"] if rendered["mesh_contract"] else None,
            "receipt": rendered["receipt"],
            "files": rendered["files"],
        })

    return {
        "verdict": "win" if (all_ok and len(scenes) == 7 and watertight_3d_count == 5) else "rejected",
        "skills_rendered": len(scenes),
        "watertight_3d_count": watertight_3d_count,
        "scenes": scenes,
    }


# ---------------------------------------------------------------------------
# Fine lanes A: citation validation + export (BibTeX / Markdown / JSON).
# (Citations panel, STL/GLB export, theme + reduced-motion + print CSS
# already exist above -- not duplicated here.)
# ---------------------------------------------------------------------------

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
_PMID_RE = re.compile(r"^\d{1,9}$")


def scene_citations_for(sentence: str) -> list[dict[str, Any]]:
    """Public accessor: peer-reviewed citations for an anima sentence."""
    return _anima_citations(sentence)


def validate_citations(citations: list[dict[str, Any]]) -> dict[str, Any]:
    """Structural check: authors/year/journal present, DOI + PMID well-formed."""
    errors: list[str] = []
    for idx, cite in enumerate(citations or []):
        for field_name in ("authors", "year", "journal", "doi", "pmid"):
            if not cite.get(field_name):
                errors.append(f"citation {idx}: missing {field_name}")
        if cite.get("doi") and not _DOI_RE.match(str(cite["doi"])):
            errors.append(f"citation {idx}: malformed DOI {cite['doi']!r}")
        if cite.get("pmid") and not _PMID_RE.match(str(cite["pmid"])):
            errors.append(f"citation {idx}: malformed PMID {cite['pmid']!r}")
        year = cite.get("year")
        if year and not (isinstance(year, int) and 1800 <= year <= 2100):
            errors.append(f"citation {idx}: implausible year {year!r}")
    return {"ok": not errors, "count": len(citations or []), "errors": errors}


def _citation_key(cite: dict[str, Any], idx: int) -> str:
    first_author = re.sub(r"[^A-Za-z]", "", str(cite.get("authors", "ref")).split(",")[0].split()[0])
    return f"{first_author.lower()}{cite.get('year', '')}_{idx + 1}"


def format_scene_citations(
    source: "list[dict[str, Any]] | dict[str, Any] | str",
    *,
    fmt: str = "markdown",
) -> str:
    """Export citations as ``markdown`` | ``bibtex`` | ``json``.

    ``source`` may be a citation list, a ``render_scene`` result dict, or a
    raw anima sentence. Raises on malformed citations (fail closed) rather
    than exporting a broken reference.
    """
    if isinstance(source, str):
        citations = _anima_citations(source)
    elif isinstance(source, dict):
        citations = list(source.get("citations") or [])
    else:
        citations = list(source or [])
    check = validate_citations(citations)
    if citations and not check["ok"]:
        raise ValueError(f"invalid citations: {check['errors']}")
    fmt = fmt.lower()
    if fmt == "json":
        return json.dumps(citations, indent=2, sort_keys=True) + "\n"
    if fmt == "bibtex":
        entries = []
        for idx, cite in enumerate(citations):
            authors = " and ".join(a.strip() for a in str(cite["authors"]).split(","))
            entries.append(
                f"@article{{{_citation_key(cite, idx)},\n"
                f"  author = {{{authors}}},\n"
                f"  title = {{{cite.get('title', '')}}},\n"
                f"  journal = {{{cite['journal']}}},\n"
                f"  year = {{{cite['year']}}},\n"
                f"  doi = {{{cite['doi']}}},\n"
                f"  pmid = {{{cite['pmid']}}}\n}}")
        return "\n\n".join(entries) + ("\n" if entries else "")
    if fmt == "markdown":
        lines = [
            f"{idx + 1}. {cite['authors']} ({cite['year']}). "
            f"{cite.get('title', '')} *{cite['journal']}*. "
            f"DOI: {cite['doi']} · PMID: {cite['pmid']}"
            for idx, cite in enumerate(citations)
        ]
        return "\n".join(lines) + ("\n" if lines else "")
    raise ValueError(f"unsupported citation format {fmt!r} (markdown|bibtex|json)")


def export_scene_citations(
    source: "list[dict[str, Any]] | dict[str, Any] | str",
    path: Path | str,
    *,
    fmt: str = "",
) -> Path:
    """Write citations to ``path``; format inferred from suffix when omitted."""
    out = Path(path)
    resolved = fmt or {".bib": "bibtex", ".json": "json"}.get(out.suffix.lower(), "markdown")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_scene_citations(source, fmt=resolved), encoding="utf-8")
    return out
