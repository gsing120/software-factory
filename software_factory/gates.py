"""Deterministic gates, sealed holdout integrity hashing, and signed receipts."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import GateConfig
from .models import GateResult, Receipt, ReviewVerdict, TokenUsage, WorkOrder

RECEIPT_SCHEMA_VERSION = "1.0"
MAX_OUTPUT_TAIL_CHARS = 4000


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
            command,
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


def run_all_gates(
    worktree_path: Path,
    gate_config: GateConfig,
    order: WorkOrder,
    sealed_hashes: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[bool, list[GateResult]]:
    """Run Brake 1 (deterministic gates) and Brake 2 (sealed holdouts)."""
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
    for name, cmd in commands:
        res = run_gate(name, cmd, worktree_path, timeout_s=timeout, env=env)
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
    signing_key: str | None = None,
) -> Receipt:
    """Build a canonical offline-verifiable receipt (SHA-256 + optional HMAC)."""
    key = os.environ.get("SF_RECEIPT_KEY", "") if signing_key is None else signing_key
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


def verify_receipt_file(path: Path, signing_key: str = "") -> tuple[bool, list[str]]:
    p = Path(path)
    if not p.is_file():
        return False, [f"receipt file not found: {p}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"invalid JSON: {exc}"]
    if not isinstance(data, dict):
        return False, ["receipt root must be a JSON object"]
    return verify_receipt_data(data, signing_key=signing_key)
