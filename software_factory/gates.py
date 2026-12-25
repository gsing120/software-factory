"""Deterministic gates, sealed holdout integrity hashing, and signed receipts."""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .bans import BanReport, BanRule, check_bans, rules_from_text, self_test_rules
from .config import GateConfig
from .ecosystem import (
    format_unslop_findings,
    format_weakening_findings,
    review_diff_weakening,
    run_unslop_scan,
)
from .ids import GitSha, HmacKey, key_text
from .models import GateResult, ProofArtifact, Receipt, ReviewVerdict, TokenUsage, WorkOrder
from .policy import PolicyError, PolicySnapshot, hardened_git, rules_change_is_append_only
from .proof import verify_proof_artifacts

RECEIPT_SCHEMA_VERSION = "2.0"
MAX_OUTPUT_TAIL_CHARS = 4000

_REQUIRED_CONTRACT_SECTIONS = {
    "requires": ("requires", "preconditions", "precondition"),
    "ensures": ("ensures", "postconditions", "postcondition", "guarantees"),
    "failure_modes": ("failure modes", "failure mode", "failures", "errors", "rejection"),
    "assumptions": ("assumptions", "assumption"),
}
_TRIVIAL_ENSURES_RE = re.compile(
    r"\b(always true|it works|works correctly|returns ok|succeeds|does the right thing|no bugs|handles everything|valid output|todo|tbd|fixme)\b",
    re.IGNORECASE,
)
_TODO_RE = re.compile(r"\b(TODO|FIXME|XXX)\b")
_ASSUMED_TAG_RE = re.compile(r"@assumed(?:\(([^)]*)\))?")
_REVIEW_BY_RE = re.compile(r"review-by:\s*\d{4}-\d{2}-\d{2}")


def _parse_md_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        m = re.match(r"^#{1,3}\s+(.+?)\s*$", line)
        if m:
            current = m.group(1).strip().lower()
            sections.setdefault(current, [])
            continue
        if current:
            sections[current].append(line)
    return sections


def check_diff_weakening(
    worktree_path: Path,
    diff_text: str,
    *,
    allow_reason: str = "",
    force_fallback: bool = False,
) -> GateResult:
    """Delegate diff-weakening audit to rattle-kit review (with internal fallback)."""
    start = time.monotonic()
    root = Path(worktree_path).resolve()
    review = review_diff_weakening(
        diff_text,
        cwd=root,
        allow_reason=allow_reason,
        force_fallback=force_fallback,
    )
    duration = time.monotonic() - start
    source = str(review.get("source", "internal-fallback"))
    formatted = format_weakening_findings(review)
    if not review.get("ok", True):
        msg = (
            f"DIFF WEAKENING BLOCKED ({source}): restore removed tests, assertions, "
            "contracts, or thresholds; never weaken to pass.\n"
            + "\n".join(f"- {line}" for line in formatted)
        )
        tail = msg[-MAX_OUTPUT_TAIL_CHARS:]
        return GateResult(
            name="diff_weakening_guard",
            command=f"ecosystem-review:{source}",
            exit_code=1,
            passed=False,
            duration_s=duration,
            output_tail=tail,
            output_sha256=_sha256_bytes(msg.encode("utf-8")),
        )
    if review.get("allowed") and formatted:
        ok_msg = (
            f"Diff weakening guard allowed ({source}; reason={review.get('allow_reason')}): "
            f"{len(formatted)} finding(s) recorded"
        )
    else:
        ok_msg = f"Diff weakening guard passed ({source}; 0 findings)"
    return GateResult(
        name="diff_weakening_guard",
        command=f"ecosystem-review:{source}",
        exit_code=0,
        passed=True,
        duration_s=duration,
        output_tail=ok_msg,
        output_sha256=_sha256_bytes(ok_msg.encode("utf-8")),
    )


def check_unslop_gate(
    worktree_path: Path,
    diff_text: str = "",
    *,
    min_score: int = 80,
    force_fallback: bool = False,
) -> GateResult:
    """Delegate anti-slop audit to rattle-unslop (optional-first, stdlib fallback)."""
    start = time.monotonic()
    root = Path(worktree_path).resolve()
    report = run_unslop_scan(
        root,
        diff_text=diff_text,
        min_score=min_score,
        force_fallback=force_fallback,
    )
    duration = time.monotonic() - start
    source = str(report.get("source", "internal-fallback"))
    score = int(report.get("score", 0))
    verdict = str(report.get("verdict", "slop"))
    findings_count = int(report.get("findings_count", len(report.get("findings") or [])))
    formatted = format_unslop_findings(report)
    if not report.get("ok", True):
        header = (
            f"UNSLOP GUARD FAILED ({source}): score {score}/100 < {min_score} "
            f"(verdict={verdict}, {findings_count} finding(s))."
        )
        body = "\n".join(f"- {line}" for line in formatted)
        msg = f"{header}\n{body}" if body else header
        tail = msg[-MAX_OUTPUT_TAIL_CHARS:]
        return GateResult(
            name="unslop_guard",
            command=f"ecosystem-unslop:{source}",
            exit_code=1,
            passed=False,
            duration_s=duration,
            output_tail=tail,
            output_sha256=_sha256_bytes(msg.encode("utf-8")),
        )
    ok_msg = (
        f"Unslop guard passed ({source}; score={score}/100 >= {min_score}, "
        f"verdict={verdict}, {findings_count} finding(s))"
    )
    return GateResult(
        name="unslop_guard",
        command=f"ecosystem-unslop:{source}",
        exit_code=0,
        passed=True,
        duration_s=duration,
        output_tail=ok_msg,
        output_sha256=_sha256_bytes(ok_msg.encode("utf-8")),
    )


def check_rattle_contracts(
    worktree_path: Path,
    diff_text: str = "",
    *,
    allow_reason: str = "",
    force_fallback: bool = False,
) -> GateResult:
    """Rattle contract-first guard: lint contracts, block silent weakening, honor check.md."""
    start = time.monotonic()
    root = Path(worktree_path).resolve()
    findings: list[str] = []

    contracts_dir = root / "contracts"
    if contracts_dir.is_dir():
        md_files = sorted(contracts_dir.glob("*.md"))
        for md in md_files:
            rel = md.relative_to(root).as_posix()
            text = md.read_text(encoding="utf-8", errors="ignore")
            sections = _parse_md_sections(text)

            for canonical, aliases in _REQUIRED_CONTRACT_SECTIONS.items():
                matched_key = next((k for k in sections if any(a in k for a in aliases)), None)
                if matched_key is None:
                    findings.append(f"{rel}: missing required section '{canonical}'")
                    continue
                body_lines = [ln.strip() for ln in sections[matched_key] if ln.strip() and not ln.strip().startswith("<!--")]
                if not body_lines:
                    findings.append(f"{rel}: section '{matched_key}' is empty")
                    continue
                if canonical == "ensures":
                    for ln in body_lines:
                        if _TRIVIAL_ENSURES_RE.search(ln):
                            findings.append(f"{rel}: trivial or placeholder ensures clause: {ln[:80]}")

            for line_no, line in enumerate(text.splitlines(), start=1):
                if _TODO_RE.search(line):
                    findings.append(f"{rel}:{line_no}: unresolved TODO/FIXME/XXX in contract")
                for m in _ASSUMED_TAG_RE.finditer(line):
                    meta = m.group(1) or ""
                    if not _REVIEW_BY_RE.search(meta):
                        findings.append(f"{rel}:{line_no}: @assumed missing review-by: YYYY-MM-DD")

    # Check unified diff for silent contract weakening inside contracts/*.md
    if diff_text:
        in_contract = False
        removed_bullets: list[str] = []
        added_bullets: list[str] = []
        current_file = ""
        for line in diff_text.splitlines():
            if line.startswith("diff --git "):
                if in_contract and len(removed_bullets) > len(added_bullets):
                    findings.append(
                        f"{current_file}: possible contract weakening ({len(removed_bullets)} bullet(s) removed vs {len(added_bullets)} added)"
                    )
                removed_bullets = []
                added_bullets = []
                in_contract = False
                current_file = ""
            elif line.startswith("+++ b/"):
                current_file = line[6:].strip()
                in_contract = current_file.startswith("contracts/") and current_file.endswith(".md")
            elif in_contract:
                if line.startswith("-") and not line.startswith("---") and line[1:].lstrip().startswith("- "):
                    removed_bullets.append(line[1:].strip())
                elif line.startswith("+") and not line.startswith("+++") and line[1:].lstrip().startswith("- "):
                    added_bullets.append(line[1:].strip())
                if line.startswith("+") and not line.startswith("+++"):
                    added = line[1:]
                    if _TRIVIAL_ENSURES_RE.search(added):
                        findings.append(f"{current_file}: diff introduces trivial/placeholder clause: {added.strip()[:80]}")
                    for m in _ASSUMED_TAG_RE.finditer(added):
                        if not _REVIEW_BY_RE.search(m.group(1) or ""):
                            findings.append(f"{current_file}: diff introduces undated @assumed marker")
        if in_contract and len(removed_bullets) > len(added_bullets):
            findings.append(
                f"{current_file}: possible contract weakening ({len(removed_bullets)} bullet(s) removed vs {len(added_bullets)} added)"
            )
        eco_review = review_diff_weakening(
            diff_text,
            cwd=root,
            allow_reason=allow_reason,
            force_fallback=force_fallback,
        )
        if not eco_review.get("ok", True):
            for item in format_weakening_findings(eco_review):
                findings.append(f"diff-weakening({eco_review.get('source', 'fallback')}): {item}")

    # Rattle .rt sources: contracts present, no proof-forcing escapes.
    for rt in sorted(root.rglob("*.rt")):
        if ".factory" in rt.parts:
            continue
        rel = rt.relative_to(root).as_posix()
        text = rt.read_text(encoding="utf-8", errors="ignore")
        if "ensures" not in text:
            findings.append(f"{rel}: Rattle source has no ensures contract")
        for bad in ("unproved", "axioms", "proved = False", "proved=False"):
            if bad in text:
                findings.append(f"{rel}: proof-forcing escape '{bad}' is forbidden")
        if _TODO_RE.search(text):
            findings.append(f"{rel}: unresolved TODO/FIXME/XXX in Rattle source")

    # Honor ICM stage check.md verdicts (first non-empty line must start with 'pass')
    for check_md in sorted(root.glob("[0-9][0-9]_*/output/check.md")):
        rel = check_md.relative_to(root).as_posix()
        lines = [ln.strip() for ln in check_md.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        if not lines:
            findings.append(f"{rel}: empty check.md")
        elif not lines[0].lower().startswith("pass"):
            findings.append(f"{rel}: stage check failed ({lines[0][:100]})")

    duration = time.monotonic() - start
    if findings:
        msg = "RATTLE CONTRACT GUARD FAILED:\n" + "\n".join(f"- {f}" for f in findings)
        tail = msg[-MAX_OUTPUT_TAIL_CHARS:]
        return GateResult(
            name="rattle_contract_guard",
            command="rattle-contract-guard",
            exit_code=1,
            passed=False,
            duration_s=duration,
            output_tail=tail,
            output_sha256=_sha256_bytes(msg.encode("utf-8")),
        )
    ok_msg = "Rattle contract guard passed (0 findings)"
    return GateResult(
        name="rattle_contract_guard",
        command="rattle-contract-guard",
        exit_code=0,
        passed=True,
        duration_s=duration,
        output_tail=ok_msg,
        output_sha256=_sha256_bytes(ok_msg.encode("utf-8")),
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def snapshot_files(root: Path, paths: list[str]) -> dict[str, str]:
    """Capture SHA-256 hashes of sealed/holdout files before a coder runs."""
    base = Path(root).resolve()
    hashes: dict[str, str] = {}
    for rel in paths:
        norm = rel.replace("\\", "/").strip()
        if not norm:
            continue
        target = (base / norm).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            continue
        if target.is_file():
            hashes[norm] = _sha256_bytes(target.read_bytes())
        else:
            hashes[norm] = "__MISSING__"
    return hashes


def verify_sealed_integrity(root: Path, before: dict[str, str]) -> list[str]:
    """Return paths of sealed files that were modified, created, or deleted."""
    base = Path(root).resolve()
    tampered: list[str] = []
    for norm, expected in sorted(before.items()):
        target = (base / norm).resolve()
        if not target.is_file():
            if expected != "__MISSING__":
                tampered.append(norm)
            continue
        actual = _sha256_bytes(target.read_bytes())
        if actual != expected:
            tampered.append(norm)
    return tampered


_OWN_ROOT = str(Path(__file__).resolve().parents[1])
_SF_CALL = re.compile(r"(?<![\w./-])python3?(?:\.\d+)? -m software_factory(?![\w.])")
_PLAIN_CHECK = re.compile(r"python3?(?:\.\d+)? -m software_factory check(?: (?!--repo)[\w./=-]+)*")


def trusted_command(command: str, cwd: Path) -> str:
    """Start every ``python -m software_factory`` call from this install, not from the judged tree.

    ``-P`` keeps the working folder off the import path, so a coder's own copy of
    the checker cannot judge the coder. The configured string is what gets recorded.
    """
    if not _SF_CALL.search(command):
        return command
    own = shlex.quote(_OWN_ROOT)
    prefix = f"PYTHONPATH={own}${{PYTHONPATH:+:$PYTHONPATH}} {shlex.quote(sys.executable)} -P -m software_factory"
    judged = f" --repo {shlex.quote(str(cwd))}" if _PLAIN_CHECK.fullmatch(command.strip()) else ""
    return _SF_CALL.sub(lambda _: prefix, command) + judged


def run_gate(
    name: str,
    command: str,
    cwd: Path,
    timeout_s: int = 180,
    env: dict[str, str] | None = None,
) -> GateResult:
    """Execute one deterministic gate command and capture bounded output + hash."""
    start = time.monotonic()
    try:
        proc = subprocess.run(
            trusted_command(command, cwd),
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
        duration = time.monotonic() - start
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        digest = _sha256_bytes(combined.encode("utf-8", errors="replace"))
        tail = combined[-MAX_OUTPUT_TAIL_CHARS:]
        return GateResult(
            name=name,
            command=command,
            exit_code=proc.returncode,
            passed=proc.returncode == 0,
            duration_s=duration,
            output_tail=tail.strip(),
            output_sha256=digest,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - start
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        msg = f"TIMEOUT after {timeout_s}s\n{out}".strip()
        return GateResult(
            name=name,
            command=command,
            exit_code=124,
            passed=False,
            duration_s=duration,
            output_tail=msg[-MAX_OUTPUT_TAIL_CHARS:],
            output_sha256=_sha256_bytes(msg.encode("utf-8", errors="replace")),
        )


def check_teardown_completeness(
    upstream_repo: Path | str,
    target_repo: Path | str,
    *,
    feature: str = "",
    target_files: list[str] | None = None,
    mapping: dict[str, Any] | None = None,
    min_completeness_bps: int = 8500,
    strict_required: bool = True,
    signing_key: str = "",
) -> GateResult:
    """Run the hard-blocking Rattle Teardown Completeness Gate and return a GateResult."""
    from .teardown import audit_teardown_completeness

    start = time.monotonic()
    rep = audit_teardown_completeness(
        upstream_repo,
        target_repo,
        feature=feature,
        target_files=target_files,
        mapping=mapping,
        min_completeness_bps=min_completeness_bps,
        strict_required=strict_required,
        signing_key=signing_key,
    )
    duration = time.monotonic() - start
    s = rep["summary"]
    passed = bool(rep["passed"])
    lines = [
        f"teardown_completeness verdict={rep['verdict']} completeness={s['completeness_pct']:.2f}% "
        f"built={s['built']} partial={s['partial']} missing={s['missing']} waived={s['waived']} "
        f"copied_lines={s['copied_source_lines']}",
    ]
    lines.extend(rep.get("blocking_failures") or [])
    msg = "\n".join(lines)[:MAX_OUTPUT_TAIL_CHARS]
    return GateResult(
        name="teardown_completeness",
        command="sf-teardown-gate",
        exit_code=0 if passed else 1,
        passed=passed,
        duration_s=duration,
        output_tail=msg,
        output_sha256=_sha256_bytes(msg.encode("utf-8")),
    )


def check_teardown_completeness_receipt(
    receipt_path: Path,
    *,
    signing_key: str = "",
) -> GateResult:
    """Verify an emitted .factory/teardown-completeness-receipt.json artifact offline."""
    from .teardown import verify_teardown_receipt

    start = time.monotonic()
    try:
        data = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else data
        ok_sig, errs = verify_teardown_receipt(receipt, signing_key=signing_key)
        payload = receipt.get("payload") or {}
        verdict_ok = (
            data.get("verdict") == "win"
            if "verdict" in data
            else (
                int(payload.get("required_missing", 1)) == 0
                and int(payload.get("copied_source_lines", 1)) == 0
                and int(payload.get("completeness_bps", 0)) >= int(payload.get("min_completeness_bps", 8500))
                and bool(payload.get("license_compliant", False))
            )
        )
        passed = ok_sig and verdict_ok
        msg = (
            f"teardown_completeness_receipt passed={passed} completeness_bps={payload.get('completeness_bps')} "
            f"missing={payload.get('missing_count')} copied={payload.get('copied_source_lines')}"
            + (f" errors={'; '.join(errs)}" if errs else "")
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        passed = False
        msg = f"teardown_completeness_receipt unreadable: {exc}"
    return GateResult(
        name="teardown_completeness",
        command="sf-teardown-gate-verify",
        exit_code=0 if passed else 1,
        passed=passed,
        duration_s=time.monotonic() - start,
        output_tail=msg,
        output_sha256=_sha256_bytes(msg.encode("utf-8")),
    )


def check_shield_gate(
    worktree_path: Path,
    *,
    diff_text: str = "",
    fail_under: int = 80,
) -> GateResult:
    """Run Rattle Shield security scan as a deterministic factory gate."""
    from .shield import scan_diff_text, scan_path

    start = time.monotonic()
    if diff_text.strip():
        rep = scan_diff_text(diff_text, repo_root=worktree_path, fail_under=fail_under)
    else:
        rep = scan_path(worktree_path, fail_under=fail_under)
    passed = rep.get("verdict") == "pass"
    msg = (
        f"rattle_shield verdict={rep.get('verdict')} score={rep.get('score')} "
        f"findings={len(rep.get('findings') or [])}"
    )
    return GateResult(
        name="rattle_shield",
        command="sf-shield-scan",
        exit_code=0 if passed else 1,
        passed=passed,
        duration_s=time.monotonic() - start,
        output_tail=msg,
        output_sha256=_sha256_bytes(msg.encode("utf-8")),
    )


def run_gate_sandboxed(
    name: str,
    command: str,
    cwd: Path,
    *,
    gate_config: GateConfig,
    sealed_files: tuple[str, ...] = (),
    timeout_s: int = 180,
    env: dict[str, str] | None = None,
) -> GateResult:
    """Execute one deterministic gate command inside Rattle Sandbox with effects & resource caps."""
    from .sandbox import EffectsContract, ResourceLimits, run_in_sandbox

    start = time.monotonic()
    effects = EffectsContract(
        filesystem=gate_config.sandbox_filesystem,
        network=gate_config.sandbox_network,
        sealed_files=tuple(sealed_files),
        env_policy="sanitized",
    )
    limits = ResourceLimits(
        cpu_seconds=max(1, int(gate_config.sandbox_cpu_seconds)),
        memory_mb=max(64, int(gate_config.sandbox_memory_mb)),
        wall_timeout_s=float(min(timeout_s, max(1, gate_config.gate_timeout_s))),
    )
    sb = run_in_sandbox(
        trusted_command(command, Path(cwd).resolve()),
        repo=Path(cwd).resolve(),
        limits=limits,
        effects=effects,
        use_worktree=False,
        in_place=True,
        env=env,
    )
    duration = time.monotonic() - start
    violations = list(sb.get("effects_violations") or [])
    exit_code = int(sb.get("exit_code", 1))
    verdict = str(sb.get("verdict") or "rejected")
    passed = verdict == "win" and exit_code == 0 and not violations

    parts: list[str] = []
    if sb.get("stdout"):
        parts.append(str(sb["stdout"]))
    if sb.get("stderr"):
        parts.append(str(sb["stderr"]))
    if violations:
        parts.append(
            "SANDBOX EFFECTS VIOLATIONS: "
            + "; ".join(f"{v.get('category', 'effect')}:{v.get('detail', v)}" for v in violations[:8])
        )
    combined = "\n".join(parts).strip()
    digest = _sha256_bytes(combined.encode("utf-8", errors="replace"))
    return GateResult(
        name=name,
        command=command,
        exit_code=0 if passed else (exit_code if exit_code != 0 else 1),
        passed=passed,
        duration_s=duration,
        output_tail=combined[-MAX_OUTPUT_TAIL_CHARS:],
        output_sha256=digest,
    )


_TOOL_DIRS = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules",
    ".factory", ".factory-proof-stage",
})


def _bound_result(name: str, passed: bool, message: str) -> GateResult:
    tail = message[:MAX_OUTPUT_TAIL_CHARS]
    return GateResult(
        name=name, command=f"sf-{name}-bound", exit_code=0 if passed else 1, passed=passed,
        duration_s=0.0, output_tail=tail, output_sha256=_sha256_bytes(tail.encode("utf-8")),
    )


def _appends_working_rules(snapshot: PolicySnapshot, worktree: Path, rules_file: str) -> str | None:
    """The working rules file, when all it does is add error rules that pass their own samples."""
    local = Path(worktree) / rules_file
    if local.is_symlink() or not local.is_file():
        return None
    before = snapshot.text(rules_file) or ""
    mine = local.read_text(encoding="utf-8", errors="replace")
    if not rules_change_is_append_only(before, mine):
        return None
    try:
        known = {rule.id for rule in rules_from_text(before, packs=())}
        added = [rule for rule in rules_from_text(mine, packs=()) if rule.id not in known]
    except ValueError:
        return None
    return None if self_test_rules(added) else mine


def snapshot_ban_rules(
    snapshot: PolicySnapshot, worktree: Path, rules_file: str, packs: Sequence[str],
) -> list[BanRule]:
    """The rules as they stood before the coder ran, plus any error rule the coder added."""
    rules = rules_from_text(snapshot.text(rules_file) or "", packs=packs)
    mine = _appends_working_rules(snapshot, worktree, rules_file)
    if mine is not None:
        known = {rule.id for rule in rules}
        rules += [rule for rule in rules_from_text(mine, packs=()) if rule.id not in known]
    return rules


def changed_paths(worktree: Path, start_sha: GitSha) -> list[str]:
    """Every path that differs from the order's starting commit, including untracked files."""
    found: set[str] = set()
    for args in (
        ["diff", "--name-only", "--no-renames", "-z", start_sha, "--"],
        ["ls-files", "--others", "--exclude-standard", "-z"],
    ):
        proc = hardened_git(worktree, args)
        if proc.returncode != 0:
            raise PolicyError(f"git {args[0]} failed in {worktree}")
        found.update(p for p in proc.stdout.decode("utf-8", "replace").split("\0") if p)
    return sorted(found)


def _in_scope(path: PurePosixPath, scope_files: Sequence[str]) -> bool:
    name = path.as_posix()
    for entry in scope_files:
        wanted = entry.strip().removeprefix("./").rstrip("/")
        if wanted and (name == wanted or name.startswith(wanted + "/") or fnmatch.fnmatch(name, wanted)):
            return True
    return False


def check_order_bounds(
    worktree: Path, snapshot: PolicySnapshot, start_sha: GitSha, scope_files: Sequence[str],
) -> list[GateResult]:
    """Who may change what: policy files are held still and edits stay inside the order's scope."""
    try:
        touched = [
            p for p in snapshot.touched(worktree)
            if not (p.endswith("rules.toml") and _appends_working_rules(snapshot, worktree, p) is not None)
        ]
        if touched:
            return [_bound_result("policy", False, (
                f"changed policy files: {', '.join(touched)}. These judge the coder, so a person "
                "has to approve the change."
            ))]
        results = [_bound_result("policy", True, "policy files unchanged")]
        if not scope_files:
            return [*results, _bound_result("scope", True, "scope not set")]
        outside = [
            p for p in changed_paths(worktree, start_sha)
            if not _TOOL_DIRS.intersection(p.split("/")) and not p.endswith(".pyc")
            and p not in snapshot.watched and not _in_scope(PurePosixPath(p), scope_files)
        ]
    except (OSError, PolicyError) as exc:
        return [_bound_result("policy", False, f"cannot establish what changed: {exc}")]
    if outside:
        return [*results, _bound_result("scope", False, (
            f"changed outside this order's scope_files: {', '.join(outside[:20])}. Revert those files."
        ))]
    return [*results, _bound_result("scope", True, "all changes are inside scope_files")]


def run_all_gates(
    worktree_path: Path,
    gate_config: GateConfig,
    order: WorkOrder,
    sealed_hashes: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
    diff_text: str = "",
    ban_report_out: list[BanReport] | None = None,
    gate_cache_dir: Path | None = None,
    cache_stats_out: dict[str, int] | None = None,
    policy: PolicySnapshot | None = None,
    start_sha: GitSha | None = None,
) -> tuple[bool, list[GateResult]]:
    """Run Brake 1 (deterministic gates, ban guard, ecosystem diff review, Rattle guard) and Brake 2 (sealed holdouts)."""
    results: list[GateResult] = []
    timeout = gate_config.gate_timeout_s

    # Brake 2 integrity check FIRST so tampered holdouts fail immediately
    if sealed_hashes:
        tampered = verify_sealed_integrity(worktree_path, sealed_hashes)
        if tampered:
            msg = f"SEALED FILE TAMPER DETECTED: {', '.join(tampered)}"
            results.append(
                GateResult(
                    name="sealed_integrity",
                    command="sha256-verify",
                    exit_code=99,
                    passed=False,
                    duration_s=0.0,
                    output_tail=msg,
                    output_sha256=_sha256_bytes(msg.encode("utf-8")),
                )
            )
            return False, results
        msg = f"Verified {len(sealed_hashes)} sealed file(s) unmodified"
        results.append(
            GateResult(
                name="sealed_integrity",
                command="sha256-verify",
                exit_code=0,
                passed=True,
                duration_s=0.0,
                output_tail=msg,
                output_sha256=_sha256_bytes(msg.encode("utf-8")),
            )
        )

    # Policy snapshot: the coder cannot edit the rules that judge it, nor leave its scope.
    if policy is not None and start_sha is not None:
        bounds = check_order_bounds(worktree_path, policy, start_sha, order.scope_files)
        results.extend(bounds)
        if not all(g.passed for g in bounds):
            return False, results

    # Rattle contract-first & ICM check.md guard when enabled or contracts/ exists
    rattle_ran = False
    if gate_config.rattle_guard or (Path(worktree_path) / "contracts").is_dir():
        rattle_ran = True
        rattle_res = check_rattle_contracts(
            worktree_path,
            diff_text=diff_text,
            allow_reason=order.weakening_allowance,
        )
        results.append(rattle_res)
        if not rattle_res.passed:
            return False, results

    # Ecosystem diff-weakening guard (rattle-kit review optional-first, internal fallback)
    if gate_config.diff_weakening_guard and diff_text.strip() and not rattle_ran:
        weak_res = check_diff_weakening(
            worktree_path,
            diff_text,
            allow_reason=order.weakening_allowance,
        )
        results.append(weak_res)
        if not weak_res.passed:
            return False, results

    # Deterministic diff-scoped ban & ratchet guard (fails in <10ms before slow tests)
    if gate_config.ban_guard:
        held = (
            snapshot_ban_rules(policy, worktree_path, gate_config.rules_file, gate_config.ban_packs)
            if policy is not None and not Path(gate_config.rules_file).is_absolute()
            else None
        )
        ban_res, ban_rep = check_bans(
            worktree_path,
            diff_text=diff_text,
            rules=held,
            packs=gate_config.ban_packs,
            rules_file=gate_config.rules_file,
        )
        if ban_report_out is not None:
            ban_report_out.append(ban_rep)
        results.append(ban_res)
        if not ban_res.passed:
            return False, results

    # Deterministic anti-slop guard (rattle-unslop optional-first, stdlib fallback)
    if gate_config.unslop_guard:
        unslop_res = check_unslop_gate(
            worktree_path,
            diff_text=diff_text,
            min_score=gate_config.unslop_min_score,
        )
        results.append(unslop_res)
        if not unslop_res.passed:
            return False, results

    # Fastlane brake: an optimization receipt that is not a proven win blocks.
    fastlane_receipt = Path(worktree_path) / ".factory" / "fastlane-receipt.json"
    if gate_config.fastlane_guard and fastlane_receipt.is_file():
        try:
            fl_data = json.loads(fastlane_receipt.read_text(encoding="utf-8"))
            verdict = str(fl_data.get("verdict") or (fl_data.get("payload") or {}).get("verdict") or "")
            sig_ok = True
            sig_err = ""
            if "payload_sha256" in fl_data and isinstance(fl_data.get("payload"), dict):
                from .fastlane import verify_fastlane_receipt
                sig_ok, sig_errs = verify_fastlane_receipt(fl_data)
                if not sig_ok:
                    sig_err = "; ".join(sig_errs)
        except (OSError, json.JSONDecodeError, ImportError):
            verdict = "unreadable"
            sig_ok = False
            sig_err = "unreadable receipt"
        passed = verdict == "win" and sig_ok
        msg = f"Rattle Fastlane verdict: {verdict or 'missing'}" + (f" ({sig_err})" if sig_err else "")
        results.append(GateResult(
            name="rattle_fastlane", command="sf-fast-verify", exit_code=0 if passed else 1,
            passed=passed, duration_s=0.0, output_tail=msg,
            output_sha256=_sha256_bytes(msg.encode("utf-8")),
        ))
        if not passed:
            return False, results

    # Teardown completeness gate: if .factory/teardown-completeness-receipt.json exists, it must be a verified win.
    td_receipt_path = Path(worktree_path) / ".factory" / "teardown-completeness-receipt.json"
    if td_receipt_path.is_file():
        td_res = check_teardown_completeness_receipt(td_receipt_path)
        results.append(td_res)
        if not td_res.passed:
            return False, results

    commands: list[tuple[str, str]] = []
    if gate_config.lint_cmd.strip():
        commands.append(("lint", gate_config.lint_cmd.strip()))
    if gate_config.typecheck_cmd.strip():
        commands.append(("typecheck", gate_config.typecheck_cmd.strip()))
    if gate_config.test_cmd.strip():
        commands.append(("test", gate_config.test_cmd.strip()))
    for idx, extra in enumerate(gate_config.extra_cmds, start=1):
        if extra.strip():
            commands.append((f"extra_{idx}", extra.strip()))
    if order.acceptance_cmd.strip():
        commands.append(("acceptance", order.acceptance_cmd.strip()))
    if order.holdout_cmd.strip():
        commands.append(("holdout", order.holdout_cmd.strip()))

    all_passed = True
    sealed_tuple = tuple(sorted((sealed_hashes or {}).keys()))
    resolved_cache_dir = (
        Path(gate_cache_dir)
        if gate_cache_dir is not None
        else (Path(worktree_path) / ".factory" / "gate-cache")
    )

    def _exec_gate(g_name: str, g_cmd: str, g_cwd: Path, g_timeout: int, g_env: dict[str, str] | None) -> GateResult:
        if gate_config.sandbox_gates:
            return run_gate_sandboxed(
                g_name,
                g_cmd,
                g_cwd,
                gate_config=gate_config,
                sealed_files=sealed_tuple,
                timeout_s=g_timeout,
                env=g_env,
            )
        return run_gate(g_name, g_cmd, g_cwd, timeout_s=g_timeout, env=g_env)

    cache_policy = "open"
    if gate_config.sandbox_gates:
        cache_policy = json.dumps([
            "sandboxed", gate_config.sandbox_network, gate_config.sandbox_filesystem,
            gate_config.sandbox_cpu_seconds, gate_config.sandbox_memory_mb, sealed_hashes or {},
        ], sort_keys=True)

    for name, cmd in commands:
        if gate_config.gate_cache:
            from .gate_cache import run_gate_cached
            res, _was_hit = run_gate_cached(
                name,
                cmd,
                worktree_path,
                cache_dir=resolved_cache_dir,
                timeout_s=timeout,
                env=env,
                runner_fn=_exec_gate,
                cache_stats_out=cache_stats_out,
                policy=cache_policy,
            )
        else:
            res = _exec_gate(name, cmd, worktree_path, timeout, env)
        results.append(res)
        if not res.passed:
            all_passed = False
            break

    return all_passed, results


def build_receipt(
    run_id: str,
    order: WorkOrder,
    mode: str,
    gates: list[GateResult],
    review: ReviewVerdict | None,
    usage: TokenUsage,
    sealed_files_verified: list[str],
    signing_key: HmacKey | str | None = None,
    proofs: list[ProofArtifact] | None = None,
    proof_card_path: str = "",
    proof_dir: str = "",
) -> Receipt:
    """Build a canonical offline-verifiable receipt (Receipt v2.0, SHA-256 + optional HMAC)."""
    key = key_text(HmacKey.from_env() if signing_key is None else signing_key)
    route = [
        {"attempt": str(rec.attempt), "tier": rec.tier, "model_id": rec.model_id, "outcome": rec.outcome}
        for rec in order.attempts
    ]
    receipt = Receipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        run_id=run_id,
        work_order_id=order.id,
        title=order.title,
        mode=mode,
        branch=order.branch,
        commit_sha=order.commit_sha,
        merge_sha=order.merge_sha,
        model_route=route,
        gates=gates,
        review=review,
        usage=usage,
        sealed_files_verified=list(sealed_files_verified),
        proofs=list(proofs or []),
        proof_card_path=proof_card_path,
        proof_dir=proof_dir,
    )
    canonical = _canonical_json_bytes(receipt.payload_dict())
    receipt.payload_sha256 = _sha256_bytes(canonical)
    if key:
        receipt.signature_hmac_sha256 = hmac.new(
            key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    return receipt


def verify_receipt_data(data: dict[str, Any], signing_key: str = "") -> tuple[bool, list[str]]:
    """Verify a receipt JSON dictionary completely offline.

    Checks canonical SHA-256 digest and (when present or ``signing_key`` provided)
    HMAC-SHA256 signature.
    """
    errors: list[str] = []
    expected_sha = data.get("payload_sha256")
    if not expected_sha or not isinstance(expected_sha, str):
        return False, ["missing payload_sha256 field"]

    payload = {
        k: v
        for k, v in data.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(payload)
    actual_sha = _sha256_bytes(canonical)
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(
            f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}"
        )

    present_sig = data.get("signature_hmac_sha256", "")
    if signing_key:
        if not present_sig:
            errors.append("missing signature_hmac_sha256 for provided signing key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(present_sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    return len(errors) == 0, errors


def verify_receipt_file(
    path: Path,
    signing_key: str = "",
    *,
    verify_proofs: bool = False,
) -> tuple[bool, list[str]]:
    p = Path(path)
    if not p.is_file():
        return False, [f"receipt file not found: {p}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"invalid JSON: {exc}"]
    if not isinstance(data, dict):
        return False, ["receipt root must be a JSON object"]
    ok, errors = verify_receipt_data(data, signing_key=signing_key)
    if verify_proofs:
        proof_errors = verify_proof_artifacts(data, p)
        if proof_errors:
            errors.extend(proof_errors)
            ok = False
    return ok, errors
