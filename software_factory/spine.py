"""ICM Architect spine fine-tuned for Rattle contract-first software factories.

Implements Interpretable Context Methodology (Van Clief & McDermott, arXiv:2603.16021):
- Concise L0 ``AGENTS.md`` router (<= 60 lines) with one-line vendor pointers
  (``CLAUDE.md`` -> ``@AGENTS.md``, ``GEMINI.md`` -> ``@./AGENTS.md``).
- L1 ``CONTEXT.md`` workspace catalog.
- Numbered stages (``01_contracts`` -> ``02_falsify`` -> ``03_implement`` ->
  ``04_verify`` -> ``05_certify``), each carrying an L2 ``CONTEXT.md`` contract
  with exact Working/Reference inputs, process, outputs, and check-gated
  ``output/check.md`` verdict (first line ``pass`` or ``fail: <why>``).
- L3 factory files (``_shared/``, ``_templates/``, ``_tools/``) strictly separated
  from L4 product artifacts (``output/``).
- Hard <= 8,000-token per-step context budget and automated 7-check Walk Test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import WorkOrder

MAX_STEP_TOKENS = 8_000
MAX_AGENTS_LINES = 60

_STAGE_DIR_RE = re.compile(r"^(\d{2})_([a-z0-9][a-z0-9_-]*)$")
_BACKTICK_PATH_RE = re.compile(r"`([^`\n]+)`")

CHECK_LINKS_SCRIPT = '''#!/usr/bin/env python3
"""Verify that relative backticked Reference paths in stage CONTEXT.md files resolve."""

from __future__ import annotations

import re
import sys
from pathlib import Path

BACKTICK = re.compile(r"`([^`\\n]+)`")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    broken: list[str] = []
    for ctx in sorted(root.glob("[0-9][0-9]_*/CONTEXT.md")):
        in_inputs = False
        for line in ctx.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                in_inputs = stripped.lower().startswith("## inputs")
                continue
            if not in_inputs or "reference" not in stripped.lower():
                continue
            for match in BACKTICK.findall(stripped):
                if match.startswith(("http://", "https://", "/")):
                    continue
                target = (ctx.parent / match).resolve()
                if not target.exists():
                    broken.append(f"{ctx.relative_to(root)} -> {match}")
    if broken:
        print("BROKEN REFERENCE LINKS:")
        for item in broken:
            print(f"  - {item}")
        return 1
    print("OK: all ICM Reference paths resolve.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

RATTLE_BRIEF_MD = """# Rattle Contract-First Brief

Shared factory reference (L3) for every stage in this workspace.

## Core Rules
1. **Plain-English contracts before implementation.** Every trust boundary carries `## Requires`, `## Ensures`, `## Failure modes`, and `## Assumptions`.
2. **Never silently weaken a contract.** Do not delete `ensures` clauses, add `TODO`/`FIXME` placeholders, relax bounds, or delete tests to make gates turn green.
3. **Hostile inputs first.** Try to break naive implementations with boundary values, overflow, malformed encodings, path traversal, and replayed tokens before accepting any code.
4. **Verification ladder (be honest about each rung):**
   - `assumed` — unverified belief; requires `@assumed(review-by: YYYY-MM-DD)`.
   - `tested` — unit/integration tests pass.
   - `fuzzed` — hostile property/fuzz tests ran with zero counterexamples (still NOT a proof).
   - `sealed` — deterministic gates + sealed holdout hashes + SHA-256 receipt verified.
   - `proved` — machine-checked AnTT proof down to x86 bytes (requires Anthropic's Rattle/AnTT research preview).
5. **Honest limits.** Passing heuristic lint, fuzzing, or cold review is strong evidence, not a formal proof and not a production security guarantee.
"""

ROUTING_POLICY_MD = """# Multi-Family Model Routing Policy

Shared factory reference (L3) describing cost-efficient model escalation.

| Role | Antigravity Preset | Hybrid-Claude Preset | Claude Preset |
|---|---|---|---|
| Orchestrator | `gemini-4-neon-high` | `gemini-4-neon-high` | `claude-opus-5-5-medium` |
| Routine Coder | `gemini-helium-medium` | `gemini-helium-medium` | `claude-sonnet-5-5-medium` |
| Retry Coder | `gemini-helium-high` | `claude-sonnet-5-5-medium` | `claude-sonnet-5-5-high` |
| Hard / Rattle / Contract | `gemini-4-carbon-high` | `claude-opus-5-5-high` | `claude-opus-5-5-high` |
| Cold Reviewer (routine) | `gemini-4-neon-high` | `claude-sonnet-5-5-high` | `claude-sonnet-5-5-high` |
| Cold Reviewer (hard) | `gemini-4-carbon-high` | `claude-opus-5-5-high` | `claude-opus-5-5-high` |
| Triage | `gemini-4-hydrogen-low` | `gemini-4-hydrogen-low` | `claude-sonnet-5-5-low` |

## Escalation Triggers
- Orders tagged `rattle`, `contract`, `proof`, `antt`, `formal`, or touching `contracts/` / `*.rt` route directly to the hard tier.
- Security/architecture review findings, sealed-file tampering, or repeated identical failures skip the retry tier and escalate directly to the hard tier.
- Cold reviewers never receive coder reasoning logs, keeping review independent across model families under `hybrid-claude`.
"""

STAGE_CONTEXT_TEMPLATE_MD = """# NN_stage-name - one-line job

One job: describe the single responsibility of this stage.

## Inputs
- Working (this run): `../PREV_stage/output/artifact.md`
- Reference (every run): `../_shared/rattle-brief.md`

Do NOT load: other stages' references, earlier runs, or the entire repository.

## Process
1. Confirm required inputs exist and are non-empty.
2. Perform this stage's single job within <= 8,000 tokens of context.
3. Write artifacts under `output/`.

## Outputs
- `artifact.md` -> `output/`

## Check
Run the deterministic check command and write `output/check.md` with first line `pass` or `fail: <why>`.
"""

RATTLE_CONTRACT_TEMPLATE_MD = """# <Boundary Name>

## Requires
- Input is well-typed, bounded in size, and validated before use.

## Ensures
- Valid inputs return a result satisfying the exact boundary invariant with no partial state mutation on error.
- Invalid or hostile inputs are rejected explicitly with default-deny semantics.

## Failure modes
- Malformed, empty, oversized, or out-of-range input is rejected cleanly without panicking or leaking secrets.

## Assumptions
- Platform runtime and caller enforce transport integrity and trusted clock bounds where applicable.
"""

_ICM_RATTLE_STAGES: tuple[tuple[str, str], ...] = (
    (
        "01_contracts",
        """# 01_contracts - define plain-English security contracts

One job: author explicit `requires` / `ensures` / `failure modes` / `assumptions` contracts for every trust boundary before code is written.

## Inputs
- Reference (every run): `../_shared/rattle-brief.md`
- Reference (every run): `../_templates/rattle-contract.md`
- Reference (every run): `../_shared/routing-policy.md`

Do NOT load: implementation files, old run receipts, or unrelated stages.

## Process
1. Copy `../_templates/rattle-contract.md` for each trust boundary in `contracts/`.
2. State exact preconditions, postconditions, default-deny failure modes, and explicit assumptions (no `TODO` or trivial `ensures`).
3. Lock contracts in `factory.toml` as `sealed_files` once approved.

## Outputs
- Contract specs -> `../contracts/*.md`
- Check verdict -> `output/check.md`

## Check
Verify every contract has all four required sections and zero `TODO` / trivial `ensures` phrases. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "02_falsify",
        """# 02_falsify - try to break contracts with hostile inputs

One job: build hostile property/fuzz checks and minimal counterexample shrinkers to falsify naive implementations before trusting code.

## Inputs
- Working (this run): `../01_contracts/output/check.md`
- Reference (every run): `../_shared/rattle-brief.md`

Do NOT load: unrelated docs, previous receipts, or the entire workspace.

## Process
1. Enumerate boundary values, malformed bytes, overflows, replays, and path-traversal cases for each contract.
2. Shrink any discovered failure to the smallest reproducible counterexample.
3. Record cheat-detection diffs proving silent contract weakening is caught.

## Outputs
- Falsification report -> `output/check.md`

## Check
Confirm hostile inputs trigger failures on naive implementations and are shrunk cleanly. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "03_implement",
        """# 03_implement - write minimal contract-satisfying code

One job: implement code strictly inside assigned `scope_files` without weakening or modifying sealed `contracts/`.

## Inputs
- Working (this run): `../02_falsify/output/check.md`
- Reference (every run): `../_shared/rattle-brief.md`
- Reference (every run): `../_shared/routing-policy.md`

Do NOT load: other stages' references, earlier failed worktrees, or unreferenced modules.

## Process
1. Edit only the files declared in the active work order.
2. Never edit sealed contracts or weaken assertions to force tests green.
3. Keep implementations concise, dependency-free, and directly tied to contract invariants.

## Outputs
- Implementation changes in declared `scope_files`
- Check verdict -> `output/check.md`

## Check
Run the deterministic test gate and Rattle contract guard. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "04_verify",
        """# 04_verify - run deterministic gates and cold review

One job: verify tests, hostile fuzzing, contract lint, sealed-file SHA-256 hashes, and independent cold review.

## Inputs
- Working (this run): `../03_implement/output/check.md`
- Reference (every run): `../_shared/rattle-brief.md`
- Reference (every run): `../_shared/routing-policy.md`

Do NOT load: coder reasoning logs or full unchanged source files.

## Process
1. Run unit tests, fuzz trials, and `rattle_contract_guard` against the diff.
2. Confirm every sealed contract file SHA-256 matches its pre-implementation snapshot.
3. Run cold independent review seeing only spec, diff, gates, and standards.

## Outputs
- Verification summary -> `output/check.md`

## Check
All deterministic gates exit 0, zero sealed-file tampering, and cold review returns `approve`. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "05_certify",
        """# 05_certify - emit offline-verifiable signed receipts

One job: mint canonical SHA-256 (and optional HMAC-SHA256) receipts tying contract hashes, gate results, model route, and review verdict together.

## Inputs
- Working (this run): `../04_verify/output/check.md`
- Reference (every run): `../_shared/rattle-brief.md`

Do NOT load: raw coder transcripts or unrelated worktree artifacts.

## Process
1. Assemble canonical receipt payload with model route, gate digests, sealed file list, and cold review verdict.
2. Compute `payload_sha256` (and HMAC signature when `SF_RECEIPT_KEY` is set).
3. Verify the written receipt offline and confirm tamper detection fails on any 1-byte mutation.

## Outputs
- Signed receipts -> `../.factory/receipts/*.json`
- Final verdict -> `output/check.md`

## Check
Every receipt verifies `VALID` offline and records honest limits (heuristic/fuzzed, not AnTT x86 proof). Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
)

_ICM_GENERIC_STAGES: tuple[tuple[str, str], ...] = (
    (
        "01_spec",
        """# 01_spec - define atomic work spec

One job: turn a request into clear acceptance criteria and scoped file boundaries.

## Inputs
- Reference (every run): `../_shared/routing-policy.md`
- Reference (every run): `../_templates/stage-CONTEXT.md`

Do NOT load: unrelated history or the full repository.

## Process
1. Write crisp acceptance criteria and minimal `scope_files`.
2. Split work into independent atomic tasks.

## Outputs
- Spec verdict -> `output/check.md`

## Check
Confirm every task has a verifiable acceptance command. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "02_build",
        """# 02_build - implement scoped changes

One job: implement the work order cleanly inside its declared `scope_files`.

## Inputs
- Working (this run): `../01_spec/output/check.md`
- Reference (every run): `../_shared/routing-policy.md`

Do NOT load: other stages' references or earlier failed worktrees.

## Process
1. Edit only declared `scope_files`.
2. Keep changes small and testable.

## Outputs
- Build verdict -> `output/check.md`

## Check
Run the configured test command. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
    (
        "03_verify",
        """# 03_verify - verify gates and emit receipt

One job: run deterministic gates, cold review, and emit a verified receipt.

## Inputs
- Working (this run): `../02_build/output/check.md`
- Reference (every run): `../_shared/routing-policy.md`

Do NOT load: coder reasoning logs.

## Process
1. Execute tests and review the unified diff cold.
2. Emit and verify the SHA-256 receipt.

## Outputs
- Verification verdict -> `output/check.md`

## Check
All gates exit 0 and receipt verifies offline. Write `output/check.md` starting with `pass` or `fail: <why>`.
""",
    ),
)


def _approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class StageContract:
    name: str
    stage_dir: str
    context_path: str
    purpose: str
    working_inputs: list[str] = field(default_factory=list)
    reference_inputs: list[str] = field(default_factory=list)
    has_required_sections: bool = False
    broken_links: list[str] = field(default_factory=list)
    estimated_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stage_dir": self.stage_dir,
            "context_path": self.context_path,
            "purpose": self.purpose,
            "working_inputs": list(self.working_inputs),
            "reference_inputs": list(self.reference_inputs),
            "has_required_sections": self.has_required_sections,
            "broken_links": list(self.broken_links),
            "estimated_tokens": self.estimated_tokens,
        }


@dataclass
class SpineCheck:
    name: str
    passed: bool
    points: int
    max_points: int
    detail: str
    fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "points": self.points,
            "max_points": self.max_points,
            "detail": self.detail,
            "fix": self.fix,
        }


@dataclass
class SpineAuditReport:
    repo_root: str
    score: int
    max_score: int
    stages: list[StageContract] = field(default_factory=list)
    checks: list[SpineCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_root": self.repo_root,
            "score": self.score,
            "max_score": self.max_score,
            "stages": [s.to_dict() for s in self.stages],
            "checks": [c.to_dict() for c in self.checks],
        }


def _write_if_needed(path: Path, content: str, force: bool, written: list[str], root: Path) -> None:
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    written.append(path.relative_to(root).as_posix())


def scaffold_spine(
    repo_root: Path,
    preset: str = "icm-rattle",
    project_name: str = "",
    force: bool = False,
) -> list[str]:
    """Scaffold an ICM Architect spine (L0-L4) into ``repo_root``."""
    root = Path(repo_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    name = project_name.strip() or root.name
    kind = preset.strip().lower()
    if kind not in {"icm", "icm-rattle"}:
        raise ValueError(f"Unsupported spine preset {preset!r}; expected 'icm' or 'icm-rattle'")

    stages = _ICM_RATTLE_STAGES if kind == "icm-rattle" else _ICM_GENERIC_STAGES
    written: list[str] = []

    stage_lines = "\n".join(
        f"| `{folder}/` | [CONTEXT.md]({folder}/CONTEXT.md) | `{folder}/output/check.md` |"
        for folder, _ in stages
    )

    agents_md = f"""# AGENTS.md — {name}

ICM Architect spine (`{kind}`): folder structure is the agent architecture.
Load ONLY your stage `CONTEXT.md` and its declared references (<= 8,000 tokens).

## Where Things Live
- `CONTEXT.md` — L1 workspace catalog
- `_shared/` — L3 factory rules (stable across runs)
- `_templates/` — blank templates (instantiate by copying)
- `_tools/check_links.py` — validates all Reference links resolve

## Stages (numbered = order)
| Stage | Contract (L2) | Gate |
|---|---|---|
{stage_lines}

## Commands
- Test: `python3 -m unittest discover -s tests -v`
- Links: `python3 _tools/check_links.py`

## Rules
- Never modify sealed files under `contracts/` during implementation.
- Never silently weaken `ensures` clauses or delete tests.
- Every stage writes `output/check.md` starting with `pass` or `fail: <why>`.
- Keep this file concise (<= 60 lines); payload belongs in `_shared/` or stages.
"""

    root_context_md = f"""# {name} — ICM Workspace Catalog (L1)

Preset: `{kind}` (Interpretable Context Methodology, arXiv:2603.16021).

## Factory (L3, stable across runs)
- `_shared/rattle-brief.md` — contract-first workflow & honest verification ladder
- `_shared/routing-policy.md` — Gemini + Claude multi-family routing & escalation
- `_templates/stage-CONTEXT.md` — blank stage contract template
- `_templates/rattle-contract.md` — blank security contract template
- `_tools/check_links.py` — link integrity checker

## Pipeline (L2 contracts -> L4 `output/` artifacts)
""" + "\n".join(f"- `{folder}/CONTEXT.md`" for folder, _ in stages) + "\n"

    _write_if_needed(root / "AGENTS.md", agents_md, force, written, root)
    _write_if_needed(root / "CLAUDE.md", "@AGENTS.md\n", force, written, root)
    _write_if_needed(root / "GEMINI.md", "@./AGENTS.md\n", force, written, root)
    _write_if_needed(root / "CONTEXT.md", root_context_md, force, written, root)

    if kind == "icm-rattle":
        _write_if_needed(root / "_shared" / "rattle-brief.md", RATTLE_BRIEF_MD, force, written, root)
        _write_if_needed(root / "_templates" / "rattle-contract.md", RATTLE_CONTRACT_TEMPLATE_MD, force, written, root)
    _write_if_needed(root / "_shared" / "routing-policy.md", ROUTING_POLICY_MD, force, written, root)
    _write_if_needed(root / "_templates" / "stage-CONTEXT.md", STAGE_CONTEXT_TEMPLATE_MD, force, written, root)
    _write_if_needed(root / "_tools" / "check_links.py", CHECK_LINKS_SCRIPT, force, written, root)

    for folder, body in stages:
        _write_if_needed(root / folder / "CONTEXT.md", body, force, written, root)
        keep = root / folder / "output" / ".gitkeep"
        if not keep.exists():
            keep.parent.mkdir(parents=True, exist_ok=True)
            keep.write_text("", encoding="utf-8")
            written.append(keep.relative_to(root).as_posix())

    return written


def has_icm_spine(repo_root: Path) -> bool:
    """Return True when ``repo_root`` appears to have an ICM spine."""
    root = Path(repo_root)
    if not (root / "_shared").is_dir():
        return False
    return any(
        p.is_dir() and _STAGE_DIR_RE.match(p.name) and (p / "CONTEXT.md").is_file()
        for p in root.iterdir()
    )


def _list_stage_dirs(repo_root: Path) -> list[Path]:
    root = Path(repo_root)
    if not root.is_dir():
        return []
    found = [p for p in root.iterdir() if p.is_dir() and _STAGE_DIR_RE.match(p.name)]
    return sorted(found, key=lambda p: p.name)


def parse_stage_context(stage_dir: Path, repo_root: Path | None = None) -> StageContract:
    """Parse one stage's ``CONTEXT.md`` and compute its L0+L2+L3 token footprint."""
    sdir = Path(stage_dir).resolve()
    root = Path(repo_root).resolve() if repo_root is not None else sdir.parent
    ctx_path = sdir / "CONTEXT.md"
    if not ctx_path.is_file():
        return StageContract(
            name=sdir.name,
            stage_dir=str(sdir),
            context_path=str(ctx_path),
            purpose="",
            has_required_sections=False,
        )

    text = ctx_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    purpose = lines[0].lstrip("# ").strip() if lines else sdir.name

    sections: set[str] = set()
    working_inputs: list[str] = []
    reference_inputs: list[str] = []
    broken_links: list[str] = []
    current = ""

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            current = stripped[3:].strip().lower()
            sections.add(current)
            continue
        if current == "inputs":
            low = stripped.lower()
            paths = _BACKTICK_PATH_RE.findall(stripped)
            if "reference" in low:
                for p in paths:
                    if p.startswith(("http://", "https://", "/")):
                        continue
                    reference_inputs.append(p)
                    if not (sdir / p).resolve().exists():
                        broken_links.append(p)
            elif "working" in low:
                working_inputs.extend(paths)

    required = {"inputs", "process", "outputs", "check"}
    has_required = required.issubset(sections)

    # Estimate L0 (AGENTS.md) + L2 (stage CONTEXT.md) + declared L3 reference files
    total_tokens = _approx_tokens(text)
    agents_file = root / "AGENTS.md"
    if agents_file.is_file():
        total_tokens += _approx_tokens(agents_file.read_text(encoding="utf-8", errors="ignore"))
    seen_refs: set[Path] = set()
    for ref in reference_inputs:
        target = (sdir / ref).resolve()
        if target.is_file() and target not in seen_refs:
            seen_refs.add(target)
            total_tokens += _approx_tokens(target.read_text(encoding="utf-8", errors="ignore"))

    return StageContract(
        name=sdir.name,
        stage_dir=str(sdir),
        context_path=str(ctx_path),
        purpose=purpose,
        working_inputs=working_inputs,
        reference_inputs=reference_inputs,
        has_required_sections=has_required,
        broken_links=broken_links,
        estimated_tokens=total_tokens,
    )


def detect_stage_for_order(repo_root: Path, order: WorkOrder) -> Path | None:
    """Map a work order's tags or scope files to its matching ICM stage directory."""
    stages = _list_stage_dirs(repo_root)
    if not stages:
        return None

    def _find(keywords: tuple[str, ...]) -> Path | None:
        for sdir in stages:
            low = sdir.name.lower()
            if any(kw in low for kw in keywords):
                return sdir
        return None

    lower_tags = {t.lower().strip() for t in order.tags}
    scopes = [s.replace("\\", "/").lower() for s in order.scope_files]

    if (lower_tags & {"contract", "contracts", "rattle", "spec"}) or any(
        s.startswith("contracts/") for s in scopes
    ):
        found = _find(("contract", "spec"))
        if found:
            return found

    if lower_tags & {"fuzz", "falsify", "adversarial"}:
        found = _find(("falsify", "fuzz"))
        if found:
            return found

    if (lower_tags & {"certify", "receipt", "receipts"}) or any("receipt" in s for s in scopes):
        found = _find(("certify", "verify"))
        if found:
            return found

    if (lower_tags & {"verify", "verification", "review"}) or (
        scopes and all(s.startswith("tests/") for s in scopes)
    ):
        found = _find(("verify",))
        if found:
            return found

    return _find(("implement", "build")) or stages[0]


def load_stage_context_bundle(
    repo_root: Path,
    stage_dir: Path,
    max_tokens: int = MAX_STEP_TOKENS,
) -> tuple[str, int]:
    """Load ONLY the stage's L2 ``CONTEXT.md`` plus declared L3 reference files."""
    cap = min(max_tokens, MAX_STEP_TOKENS)
    sdir = Path(stage_dir).resolve()
    ctx_path = sdir / "CONTEXT.md"
    if not ctx_path.is_file():
        return "", 0

    contract = parse_stage_context(sdir, repo_root=repo_root)
    parts: list[str] = [
        f"### Stage {contract.name} (`{contract.name}/CONTEXT.md`)\n"
        + ctx_path.read_text(encoding="utf-8", errors="ignore").strip()
    ]
    used = _approx_tokens(parts[0])
    seen: set[Path] = set()

    for ref in contract.reference_inputs:
        target = (sdir / ref).resolve()
        if not target.is_file() or target in seen:
            continue
        seen.add(target)
        body = target.read_text(encoding="utf-8", errors="ignore").strip()
        block = f"### Reference `{ref}`\n{body}"
        cost = _approx_tokens(block)
        if used + cost > cap:
            remaining = max(0, cap - used - 20)
            if remaining < 80:
                break
            block = block[: remaining * 4] + "\n...[truncated]"
            cost = _approx_tokens(block)
        parts.append(block)
        used += cost

    bundle = "\n\n".join(parts)
    if _approx_tokens(bundle) > cap:
        bundle = bundle[: max(0, cap * 4 - 16)] + "\n...[truncated]"
    return bundle, _approx_tokens(bundle)


def audit_spine(repo_root: Path) -> SpineAuditReport:
    """Run the 7-check ICM Walk Test (0-100 score)."""
    root = Path(repo_root).resolve()
    checks: list[SpineCheck] = []

    # 1. AGENTS.md exists & <= 60 lines (15 pts)
    agents = root / "AGENTS.md"
    if agents.is_file():
        line_count = len(agents.read_text(encoding="utf-8", errors="ignore").splitlines())
        ok = line_count <= MAX_AGENTS_LINES
        checks.append(
            SpineCheck(
                name="agents_md_concise",
                passed=ok,
                points=15 if ok else 0,
                max_points=15,
                detail=f"AGENTS.md has {line_count} lines (<= {MAX_AGENTS_LINES})"
                if ok
                else f"AGENTS.md bloated ({line_count} lines > {MAX_AGENTS_LINES})",
                fix="" if ok else f"Trim AGENTS.md to <= {MAX_AGENTS_LINES} lines; move details to _shared/.",
            )
        )
    else:
        checks.append(
            SpineCheck(
                name="agents_md_concise",
                passed=False,
                points=0,
                max_points=15,
                detail="AGENTS.md missing",
                fix="Run `sf spine init --preset icm-rattle`.",
            )
        )

    # 2. Vendor pointer files CLAUDE.md & GEMINI.md (10 pts)
    claude_md = root / "CLAUDE.md"
    gemini_md = root / "GEMINI.md"
    c_ok = False
    g_ok = False
    if claude_md.is_file():
        c_text = claude_md.read_text(encoding="utf-8", errors="ignore")
        c_ok = "@AGENTS.md" in c_text and len(c_text.splitlines()) <= 3
    if gemini_md.is_file():
        g_text = gemini_md.read_text(encoding="utf-8", errors="ignore")
        g_ok = "@./AGENTS.md" in g_text and len(g_text.splitlines()) <= 3
    ptr_ok = c_ok and g_ok
    checks.append(
        SpineCheck(
            name="vendor_pointers",
            passed=ptr_ok,
            points=10 if ptr_ok else (5 if (c_ok or g_ok) else 0),
            max_points=10,
            detail="CLAUDE.md and GEMINI.md are concise pointers to AGENTS.md"
            if ptr_ok
            else f"pointer check: CLAUDE.md={'ok' if c_ok else 'missing/invalid'}, GEMINI.md={'ok' if g_ok else 'missing/invalid'}",
            fix="" if ptr_ok else "Set CLAUDE.md to `@AGENTS.md` and GEMINI.md to `@./AGENTS.md`.",
        )
    )

    # 3. At least 3 numbered NN_* stages with CONTEXT.md (15 pts)
    stage_dirs = _list_stage_dirs(root)
    with_ctx = [s for s in stage_dirs if (s / "CONTEXT.md").is_file()]
    stages = [parse_stage_context(s, repo_root=root) for s in stage_dirs]
    ok_num = len(with_ctx) >= 3
    checks.append(
        SpineCheck(
            name="numbered_stages",
            passed=ok_num,
            points=15 if ok_num else 0,
            max_points=15,
            detail=f"found {len(with_ctx)} numbered stage(s) with CONTEXT.md"
            if ok_num
            else f"only {len(with_ctx)} numbered stage(s) with CONTEXT.md (need >= 3)",
            fix="" if ok_num else "Add numbered stage folders (e.g., 01_contracts/CONTEXT.md).",
        )
    )

    # 4. Required sections in every stage CONTEXT.md (15 pts)
    bad_contracts = [s.name for s in stages if not s.has_required_sections]
    ok_contracts = bool(stages) and not bad_contracts
    checks.append(
        SpineCheck(
            name="stage_contracts",
            passed=ok_contracts,
            points=15 if ok_contracts else 0,
            max_points=15,
            detail="all stages have Inputs, Process, Outputs, and Check"
            if ok_contracts
            else (
                "no stages found"
                if not stages
                else f"missing required sections in: {', '.join(bad_contracts)}"
            ),
            fix="" if ok_contracts else "Ensure each stage CONTEXT.md includes ## Inputs, ## Process, ## Outputs, ## Check.",
        )
    )

    # 5. Factory vs product split (15 pts)
    has_shared = (root / "_shared").is_dir()
    has_templates = (root / "_templates").is_dir()
    has_outputs = bool(stage_dirs) and all((s / "output").is_dir() for s in stage_dirs)
    ok_split = has_shared and has_templates and has_outputs
    checks.append(
        SpineCheck(
            name="factory_product_split",
            passed=ok_split,
            points=15 if ok_split else 0,
            max_points=15,
            detail="_shared/ and _templates/ separated from stage output/ directories"
            if ok_split
            else f"split check: _shared={has_shared}, _templates={has_templates}, stage_outputs={has_outputs}",
            fix="" if ok_split else "Create _shared/, _templates/, and output/ inside each numbered stage.",
        )
    )

    # 6. All Reference paths resolve on disk (15 pts)
    all_broken = [f"{s.name}:{lnk}" for s in stages for lnk in s.broken_links]
    ok_links = bool(stages) and not all_broken
    checks.append(
        SpineCheck(
            name="links_resolve",
            passed=ok_links,
            points=15 if ok_links else 0,
            max_points=15,
            detail="all Reference paths in stage CONTEXT.md files resolve on disk"
            if ok_links
            else (
                "no stages found"
                if not stages
                else f"broken Reference links: {', '.join(all_broken[:5])}"
            ),
            fix="" if ok_links else "Fix broken backticked Reference paths in stage CONTEXT.md files.",
        )
    )

    # 7. Step token budget <= 8,000 tokens per stage (15 pts)
    over_budget = [f"{s.name}({s.estimated_tokens})" for s in stages if s.estimated_tokens > MAX_STEP_TOKENS]
    ok_budget = bool(stages) and not over_budget
    max_seen = max((s.estimated_tokens for s in stages), default=0)
    checks.append(
        SpineCheck(
            name="step_token_budget",
            passed=ok_budget,
            points=15 if ok_budget else 0,
            max_points=15,
            detail=f"all stages within <= {MAX_STEP_TOKENS} token budget (max={max_seen})"
            if ok_budget
            else (
                "no stages found"
                if not stages
                else f"stages over {MAX_STEP_TOKENS} tokens: {', '.join(over_budget)}"
            ),
            fix="" if ok_budget else "Tighten stage Inputs or split oversized reference files.",
        )
    )

    score = sum(c.points for c in checks)
    max_score = sum(c.max_points for c in checks)
    return SpineAuditReport(
        repo_root=str(root),
        score=score,
        max_score=max_score,
        stages=stages,
        checks=checks,
    )
