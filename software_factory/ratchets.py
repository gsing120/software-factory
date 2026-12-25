"""Counts that may only get better. Core is the default; lanes are the explicit list."""

from __future__ import annotations

import ast
import io
import re
import tokenize
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import ConfigError, nearest
from .findings import Finding

RATCHETS_FILE = ".factory/ratchets.toml"
RATCHETS_SCHEMA = "sf-ratchets/1"

# Domain lanes and human-figure work: measured and reported, never failed.
LANE_MODULES: frozenset[str] = frozenset("""
    anything assembly blender_human blender_rust browse cloth cloth_tear combine conformal decay dsse
    facial_mocap factory_human_cycles fastlane forge3d gepa glsl_materials gpu head_morph human human_ab
    human_converged human_creative human_cycles human_denoise human_editor human_face human_groom human_groom2
    human_hqi human_jump human_neon_locked human_opus56 human_particles human_round2 human_round3 human_score
    human_skin human_teacher human_train human_v10 human_v3 human_v4 human_v5 human_v6 human_v7 human_v8
    human_v9 human_video humanoit_adapter humanoit_steal lipsync loops materials mesh multiview neon_techniques
    neural_bible neural_calibration neural_code neural_deform neural_particles neural_skin neural_skin_adapter
    neural_text neural_vision oneshot oneshot_recipes rattle_fs rattle_render rattle_train recall reel_editor
    render rigging rune_ui sandbox scene shield showfloor spatial_receipts subdiv taxonomy teardown tone_rhythm
    trace tripo_character tripo_character_v2 tripo_ultra visual_gates
""".split())


def is_lane(rel_path: str) -> bool:
    folder, _, name = rel_path.rpartition("/")
    return folder == "software_factory" and name.removesuffix(".py") in LANE_MODULES


_ID_NAME = re.compile(
    r"(^|_)(id|sha|sha256|hash|digest|key|secret|token|tokens|usd|cost|bps|path|dir|branch|model|seconds|ms|timeout)(_|$)"
)
_SECRET_NAME = re.compile(r"key|secret")
_BARE_WEAK = frozenset({"object", "dict", "list", "set", "tuple", "Dict", "List", "Set", "Tuple", "Callable"})

# Metric name -> which way is better. Metrics marked in OUTSIDE are measured by other checks.
DIRECTIONS: Mapping[str, str] = {
    "core_unannotated_functions": "down",
    "core_weak_params": "down",
    "core_any_nodes": "down",
    "core_silent_except": "down",
    "core_type_ignore": "down",
    "core_raw_id_params": "down",
    "core_raw_secret_params": "down",
    "core_hmac_reveal_sites": "down",
    "memory_prose_only": "down",
    "memory_determinism_bps": "up",
    "full_tests_ran": "up",
}


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    value: int
    direction: str


def _any_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Names that mean ``Any`` here, and module names whose ``.Any`` does."""
    names, modules = {"Any"}, {"typing"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            names.update(a.asname or a.name for a in node.names if a.name == "Any")
        elif isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name in ("typing", "typing_extensions"))
    for node in tree.body:
        value = getattr(node, "value", None)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(value, ast.Name) and value.id in names:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names, modules


def _expand(node: ast.expr) -> ast.expr:
    """A quoted annotation, parsed, so it is judged like an unquoted one."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return node
    return node


def _is_any(node: ast.AST, names: set[str], modules: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names and isinstance(node.ctx, ast.Load)
    return isinstance(node, ast.Attribute) and node.attr == "Any" and (
        isinstance(node.value, ast.Name) and node.value.id in modules
    )


def _annotations(tree: ast.Module) -> list[ast.expr]:
    found: list[ast.expr] = []
    for node in ast.walk(tree):
        note = getattr(node, "annotation", None) if isinstance(node, (ast.arg, ast.AnnAssign)) else None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            note = node.returns
        if note is not None:
            found.append(note)
    return found


def _sites(source: str) -> dict[str, list[int]]:
    """Line numbers of every counted thing in one module."""
    tree = ast.parse(source)
    names, modules = _any_names(tree)
    sites: dict[str, list[int]] = {name: [] for name in DIRECTIONS if name.startswith("core_")}

    quoted = [n for n in _annotations(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    sites["core_any_nodes"] = [n.lineno for n in ast.walk(tree) if _is_any(n, names, modules)] + [
        q.lineno for q in quoted for n in ast.walk(_expand(q)) if _is_any(n, names, modules)
    ]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spec = node.args
            params = [*spec.posonlyargs, *spec.args, *spec.kwonlyargs, spec.vararg, spec.kwarg]
            params = [a for a in params if a is not None and a.arg not in ("self", "cls")]
            if any(a.annotation is None for a in params) or (node.returns is None and node.name != "__init__"):
                sites["core_unannotated_functions"].append(node.lineno)
            for arg in params:
                if arg.annotation is None:
                    continue
                note = _expand(arg.annotation)
                text = ast.unparse(note)
                if text in _BARE_WEAK or text == "object" or any(_is_any(n, names, modules) for n in ast.walk(note)):
                    sites["core_weak_params"].append(arg.lineno)
                scalar = text.removesuffix(" | None")
                if scalar in ("str", "int", "float", "bytes") and _ID_NAME.search(arg.arg):
                    sites["core_raw_id_params"].append(arg.lineno)
                if scalar == "str" and _SECRET_NAME.search(arg.arg):
                    sites["core_raw_secret_params"].append(arg.lineno)
        elif isinstance(node, ast.ExceptHandler):
            silent = all(
                isinstance(stmt, (ast.Pass, ast.Continue))
                or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis)
                for stmt in node.body
            )
            if silent:
                sites["core_silent_except"].append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "reveal":
            sites["core_hmac_reveal_sites"].append(node.lineno)
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and re.match(r"#\s*type:\s*ignore", token.string):
            sites["core_type_ignore"].append(token.start[0])
    return sites


def _modules(repo: Path, lanes: bool) -> list[tuple[str, Path]]:
    found = sorted((Path(repo) / "software_factory").glob("*.py"))
    pairs = [(f"software_factory/{p.name}", p) for p in found]
    return [(rel, p) for rel, p in pairs if is_lane(rel) is lanes]


def _all_sites(repo: Path, lanes: bool = False) -> dict[str, list[tuple[str, int]]]:
    totals: dict[str, list[tuple[str, int]]] = {name: [] for name in DIRECTIONS if name.startswith("core_")}
    for rel, path in _modules(repo, lanes):
        try:
            per_file = _sites(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, tokenize.TokenError):
            # The syntax check reports the unreadable file; nothing here can be counted in it.
            per_file = {}
        for name, lines in per_file.items():
            totals[name].extend((rel, line) for line in lines)
    return totals


def measure(repo: Path, *, lanes: bool = False) -> dict[str, int]:
    """Current counts over core modules, or over the lanes for reporting."""
    return {name: len(sites) for name, sites in _all_sites(repo, lanes).items()}


def locate(repo: Path, metric: str) -> list[tuple[str, int]]:
    return sorted(_all_sites(repo).get(metric, []))


def parse_baselines(text: str) -> dict[str, Metric]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError("ratchets", "ratchets.toml", f"is not valid TOML: {exc}") from exc
    if data.get("schema") != RATCHETS_SCHEMA or set(data) - {"schema", "metrics"}:
        raise ConfigError("ratchets", "schema", f"must be {RATCHETS_SCHEMA!r} with only a [metrics] table beside it")
    baselines: dict[str, Metric] = {}
    for name, entry in data.get("metrics", {}).items():
        if name not in DIRECTIONS:
            raise ConfigError("ratchets", name, f"is not a metric.{nearest(name, DIRECTIONS)}")
        value = entry.get("value") if isinstance(entry, dict) else None
        if not isinstance(value, int) or isinstance(value, bool) or set(entry) != {"direction", "value"}:
            raise ConfigError("ratchets", name, "needs exactly `direction` and a whole-number `value`")
        if entry["direction"] != DIRECTIONS[name]:
            raise ConfigError("ratchets", name, f"direction must be {DIRECTIONS[name]!r}")
        baselines[name] = Metric(name, value, entry["direction"])
    return baselines


def render_baselines(baselines: Mapping[str, Metric]) -> str:
    lines = ["# Counts that may only get better. Lower with: sf check --tighten --allow-policy-change",
             f'schema = "{RATCHETS_SCHEMA}"']
    for metric in baselines.values():
        lines += ["", f"[metrics.{metric.name}]", f'direction = "{metric.direction}"', f"value = {metric.value}"]
    return "\n".join(lines) + "\n"


def _worse(metric: Metric, value: int) -> bool:
    return value > metric.value if metric.direction == "down" else value < metric.value


def compare(
    base: Mapping[str, Metric], head: Mapping[str, int], added: Mapping[str, set[int]], *, repo: Path | None = None
) -> list[Finding]:
    """One finding per counted site on an added line, or one for the metric if none is."""
    findings: list[Finding] = []
    for name, metric in base.items():
        if name not in head or not _worse(metric, head[name]):
            continue
        what = f"{name} went from {metric.value} to {head[name]}"
        sites = locate(repo, name) if repo is not None and name.startswith("core_") else []
        new = [(path, line) for path, line in sites if line in added.get(path, set())]
        verb = "fall" if metric.direction == "down" else "rise"
        for path, line in new or [(RATCHETS_FILE, 1)]:
            findings.append(Finding(
                rule_id="SF-RATCHET",
                path=path,
                line=line,
                what=what,
                why=f"this count may only {verb}; letting it move the other way undoes earlier cleanup",
                fix=f"remove the new case, then run `sf check --only ratchets` to see the count for {name}",
            ))
    return findings


def tighten(repo: Path) -> dict[str, tuple[int, int]]:
    """Move baselines to today's counts, only ever in the good direction."""
    path = Path(repo) / RATCHETS_FILE
    baselines = parse_baselines(path.read_text(encoding="utf-8"))
    head = measure(repo)
    if "memory_prose_only" in baselines or "memory_determinism_bps" in baselines:
        from .memory_audit import audit

        score = audit(Path(repo)).score
        head.update(memory_prose_only=score["prose_only"], memory_determinism_bps=score["determinism_bps"])
    worse = [f"{n} {m.value} -> {head[n]}" for n, m in baselines.items() if n in head and _worse(m, head[n])]
    if worse:
        raise ValueError(f"refusing to move baselines while something is worse: {', '.join(worse)}")
    changed: dict[str, tuple[int, int]] = {}
    for name, metric in baselines.items():
        if name in head and head[name] != metric.value:
            changed[name] = (metric.value, head[name])
            baselines[name] = Metric(name, head[name], metric.direction)
    path.write_text(render_baselines(baselines), encoding="utf-8")
    return changed
