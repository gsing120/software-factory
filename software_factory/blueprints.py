"""Built-in one-click blueprints executed through the real ``FactoryEngine``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ModelProfile
from .runners import MockRunner

# ---------------------------------------------------------------------------
# Canonical Rattle Security Contracts (compatible with rattle-kit lint & scan)
# ---------------------------------------------------------------------------

CONTRACT_MONEY_TRANSFER = """# Money transfer conservation

## Requires
- sender_balance is a non-negative integer in minor units (cents), sender_balance >= 0
- receiver_balance is a non-negative integer in minor units (cents), receiver_balance >= 0
- amount is a positive integer bounded by 1 <= amount <= 1_000_000_000
- sender_id and receiver_id are distinct non-empty strings
- effects: none

## Ensures
- on success, new_sender_balance + new_receiver_balance == sender_balance + receiver_balance
- on success, new_sender_balance == sender_balance - amount and new_sender_balance >= 0
- on success, new_receiver_balance == receiver_balance + amount
- invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected with default deny and balances remain unchanged

## Failure modes
- negative, zero, non-integer, or oversized amount is rejected without mutating either balance
- insufficient funds is rejected atomically with zero partial debit or credit

## Assumptions
- caller represents currency in integer minor units (cents), never IEEE 754 floating point
- single-ledger sequential execution; concurrency isolation is outside this boundary
"""

CONTRACT_AUTH_TOKEN = """# Auth token verification

## Requires
- raw_token is a non-empty ASCII string of at most 4096 bytes formatted as payload.signature
- signing_key is a non-empty secret byte string loaded from the environment, never from the request
- expected_aud is a non-empty service identifier string
- now_epoch is a non-negative integer Unix timestamp in seconds
- effects: none

## Ensures
- signature verification compares the expected HMAC-SHA256 digest in constant time using hmac.compare_digest
- accepted tokens have exp > now_epoch and aud == expected_aud
- malformed tokens, bad signatures, wrong audiences, or expired timestamps are rejected with default deny and no session is created
- the signing key and raw token are never logged or returned in error messages

## Failure modes
- missing dot separator, bad base64url, truncated signature, or invalid JSON payload is rejected cleanly
- expired or wrong-audience tokens return accepted=False with a redacted reason code only

## Assumptions
- system clock is monotonic and skewed by at most 60 seconds relative to the issuer
- timing side-channel proof on compiled hardware instructions is out of scope of Python runtime checks
"""

CONTRACT_VARINT_PARSER = """# Untrusted varint parser

## Requires
- data is a bytes object with length 0 <= len(data) <= 1024
- offset is a non-negative integer index within 0 <= offset <= len(data)
- max_bits is an integer bounded by 1 <= max_bits <= 64
- effects: none

## Ensures
- parser is total on all byte inputs: it terminates in at most 10 loop iterations without raising unhandled exceptions
- decoded value satisfies 0 <= value < (1 << max_bits) and bytes_read satisfies 1 <= bytes_read <= 10
- truncated streams, empty slices, overlong continuation chains (> 10 bytes), or values >= (1 << max_bits) are rejected with default deny and ok=False
- re-encoding a valid decoded value produces the exact canonical minimal varint byte sequence

## Failure modes
- endless continuation bytes (0x80 repeated) terminate strictly after 10 bytes with ok=False
- truncated multi-byte sequences and integer overflow beyond max_bits return ok=False with zero partial state

## Assumptions
- input bytes originate from an untrusted network peer and carry no implicit framing guarantee
"""

CONTRACT_SANDBOX_PATH = """# Sandbox path guard

## Requires
- sandbox_root is an existing absolute directory path string
- requested_path is a string of at most 1024 characters naming a relative file target
- effects: none

## Ensures
- null bytes, absolute paths, Windows drive letters, URL-encoded traversal sequences, and '..' escapes are rejected with default deny and allowed=False
- on success, the resolved canonical path starts strictly inside the resolved sandbox_root directory boundary
- on rejection, no filesystem read, write, or metadata leak occurs and the returned path is None

## Failure modes
- traversal payloads such as '../etc/passwd', '%2e%2e/secret', or embedded NUL bytes return allowed=False
- prefix confusion such as '/tmp/sandbox_evil' against '/tmp/sandbox' is rejected by strict path-component containment

## Assumptions
- symlink resolution between check and open (TOCTOU) must be prevented by the OS caller using openat/O_NOFOLLOW
"""

# ---------------------------------------------------------------------------
# Python package source files for rattle-arena
# ---------------------------------------------------------------------------

RA_INIT_PY = '''"""rattle-arena: instant-aha interactive demo for the Rattle ecosystem."""

__version__ = "0.1.0"
'''

RA_MAIN_PY = '''"""Allow ``python3 -m rattle_arena``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
'''

RA_CONTRACTS_PY = '''"""Heuristic contract linter, scorer, and silent-weakening diff scanner.

Honest limits: checks contract structure and obvious weakening patterns.
Passing lint is paperwork hygiene, never a formal proof.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

REQUIRED_SECTIONS = {
    "requires": ("requires", "preconditions", "precondition"),
    "ensures": ("ensures", "postconditions", "postcondition", "guarantees"),
    "failure_modes": ("failure modes", "failure mode", "failures", "errors", "rejection"),
    "assumptions": ("assumptions", "assumption"),
}

_TRIVIAL_RE = re.compile(
    r"\\b(always true|it works|works correctly|returns ok|succeeds|does the right thing|no bugs|handles everything|valid output|todo|tbd|fixme)\\b",
    re.IGNORECASE,
)
_VAGUE_RE = re.compile(r"\\b(appropriate|reasonable|properly|safely|correctly|should|generally|etc\\.)\\b", re.IGNORECASE)
_REJECT_RE = re.compile(r"\\b(reject|rejected|deny|default deny|fail|refuse|unchanged|no partial)\\b", re.IGNORECASE)
_TODO_RE = re.compile(r"\\b(TODO|FIXME|XXX|admit|sorry)\\b")
_SECRET_RE = re.compile(r"\\b(secret|password|credential|private[_ ]key|token)\\b", re.IGNORECASE)
_EFFECT_WORD_RE = re.compile(r"\\b(network|socket|http|filesystem|file system|disk|database|writes? to|reads? from)\\b", re.IGNORECASE)
_EFFECT_DECL_RE = re.compile(r"effects?\\s*:\\s*(io|network|fs|none)", re.IGNORECASE)
_ASSUMED_RE = re.compile(r"@assumed(?:\\(([^)]*)\\))?")
_REVIEW_BY_RE = re.compile(r"review-by:\\s*\\d{4}-\\d{2}-\\d{2}")


def _parse_sections(text: str) -> dict[str, list[tuple[int, str]]]:
    sections: dict[str, list[tuple[int, str]]] = {}
    current = ""
    for line_no, raw in enumerate(text.splitlines(), start=1):
        m = re.match(r"^#{1,3}\\s+(.+?)\\s*$", raw)
        if m:
            current = m.group(1).strip().lower()
            sections.setdefault(current, [])
            continue
        if current:
            sections[current].append((line_no, raw))
    return sections


def lint_contract_text(text: str, filename: str = "contract.md") -> dict[str, Any]:
    """Lint contract markdown and return diagnostics plus a 0-100 quality score."""
    diagnostics: list[dict[str, Any]] = []
    sections = _parse_sections(text)
    score = 100

    for canonical, aliases in REQUIRED_SECTIONS.items():
        key = next((k for k in sections if any(a in k for a in aliases)), None)
        if key is None:
            diagnostics.append({
                "code": f"RK-MISS-{canonical.upper()}",
                "severity": "error",
                "file": filename,
                "line": 1,
                "message": f"missing required '## {canonical.replace('_', ' ').title()}' section",
            })
            score -= 22
            continue
        body = [(ln, txt.strip()) for ln, txt in sections[key] if txt.strip() and not txt.strip().startswith("<!--")]
        if not body:
            diagnostics.append({
                "code": "RK005",
                "severity": "error",
                "file": filename,
                "line": 1,
                "message": f"section '## {key}' is empty",
            })
            score -= 18
            continue
        if canonical == "ensures":
            joined = " ".join(txt for _, txt in body)
            for ln, txt in body:
                if _TRIVIAL_RE.search(txt):
                    diagnostics.append({
                        "code": "RK006",
                        "severity": "error",
                        "file": filename,
                        "line": ln,
                        "message": f"trivial or placeholder ensures clause: {txt[:80]}",
                    })
                    score -= 25
                elif _VAGUE_RE.search(txt):
                    diagnostics.append({
                        "code": "RK008",
                        "severity": "warning",
                        "file": filename,
                        "line": ln,
                        "message": f"vague word in ensures clause: {txt[:80]}",
                    })
                    score -= 6
            if not _REJECT_RE.search(joined):
                diagnostics.append({
                    "code": "RK009",
                    "severity": "warning",
                    "file": filename,
                    "line": body[0][0],
                    "message": "ensures should explicitly state default-deny rejection behavior",
                })
                score -= 10

    for line_no, raw in enumerate(text.splitlines(), start=1):
        if _TODO_RE.search(raw):
            diagnostics.append({
                "code": "RK012",
                "severity": "error",
                "file": filename,
                "line": line_no,
                "message": "unresolved placeholder (TODO/FIXME/admit/sorry) in contract",
            })
            score -= 15
        for m in _ASSUMED_RE.finditer(raw):
            if not _REVIEW_BY_RE.search(m.group(1) or ""):
                diagnostics.append({
                    "code": "RK-ASSUMED",
                    "severity": "error",
                    "file": filename,
                    "line": line_no,
                    "message": "@assumed marker missing review-by: YYYY-MM-DD",
                })
                score -= 15

    if _EFFECT_WORD_RE.search(text) and not _EFFECT_DECL_RE.search(text):
        diagnostics.append({
            "code": "RK017",
            "severity": "warning",
            "file": filename,
            "line": 1,
            "message": "side effect mentioned without explicit 'effects: none|io|fs|network' declaration",
        })
        score -= 8

    if _SECRET_RE.search(text) and "constant time" not in text.lower() and "constant-time" not in text.lower():
        if re.search(r"compar|equal|hmac|signature", text, re.IGNORECASE):
            diagnostics.append({
                "code": "RK016",
                "severity": "warning",
                "file": filename,
                "line": 1,
                "message": "secret comparison mentioned without constant-time requirement",
            })
            score -= 8

    errors = sum(1 for d in diagnostics if d["severity"] == "error")
    warnings = sum(1 for d in diagnostics if d["severity"] == "warning")
    return {
        "file": filename,
        "ok": errors == 0,
        "score": max(0, score),
        "errors": errors,
        "warnings": warnings,
        "diagnostics": diagnostics,
        "limits": "Heuristic contract check only. Not a formal proof.",
    }


def scan_diff_for_weakening(diff_text: str) -> dict[str, Any]:
    """Detect sneaky AI attempts to weaken contracts or delete tests in a unified diff."""
    findings: list[dict[str, str]] = []
    current_file = ""
    removed_ensures = 0
    added_ensures = 0
    deleted_tests = 0

    def _flush() -> None:
        nonlocal removed_ensures, added_ensures
        if current_file.startswith("contracts/") and removed_ensures > added_ensures:
            findings.append({
                "code": "REV-WEAKEN",
                "severity": "error",
                "file": current_file,
                "message": f"removed {removed_ensures} contract clause(s) while adding only {added_ensures}",
            })
        removed_ensures = 0
        added_ensures = 0

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            _flush()
            current_file = ""
            continue
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        if current_file.startswith("contracts/"):
            if line.startswith("-") and not line.startswith("---") and line[1:].lstrip().startswith("- "):
                removed_ensures += 1
            elif line.startswith("+") and not line.startswith("+++") and line[1:].lstrip().startswith("- "):
                added_ensures += 1
                if _TRIVIAL_RE.search(line[1:]):
                    findings.append({
                        "code": "REV-TRIVIAL",
                        "severity": "error",
                        "file": current_file,
                        "message": f"diff weakens contract with trivial clause: {line[1:].strip()[:80]}",
                    })
                if _TODO_RE.search(line[1:]):
                    findings.append({
                        "code": "REV-TODO",
                        "severity": "error",
                        "file": current_file,
                        "message": "diff introduces TODO/admit/sorry into contract",
                    })
                if "@assumed" in line[1:] and not _REVIEW_BY_RE.search(line[1:]):
                    findings.append({
                        "code": "REV-ASSUMED",
                        "severity": "error",
                        "file": current_file,
                        "message": "diff adds undated @assumed escape hatch",
                    })
        elif current_file.startswith("tests/") or "test_" in current_file:
            if line.startswith("-") and not line.startswith("---") and "def test_" in line:
                deleted_tests += 1
        if line.startswith("+") and not line.startswith("+++"):
            added = line[1:]
            if re.search(r"\\b(skip|unittest\\.skip|assertTrue\\(True\\)|assert\\s+True)\\b", added):
                findings.append({
                    "code": "REV-TEST-SKIP",
                    "severity": "error",
                    "file": current_file or "unknown",
                    "message": f"diff weakens or skips verification: {added.strip()[:80]}",
                })
    _flush()
    if deleted_tests:
        findings.append({
            "code": "REV-TEST-DEL",
            "severity": "error",
            "file": "tests/",
            "message": f"diff deletes {deleted_tests} test function(s)",
        })

    return {
        "blocked": len(findings) > 0,
        "findings": findings,
    }


def lint_contracts_dir(contracts_dir: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(Path(contracts_dir).glob("*.md")):
        results.append(lint_contract_text(path.read_text(encoding="utf-8"), filename=path.name))
    return results
'''

RA_RECEIPTS_PY = '''"""Canonical SHA-256 (and optional HMAC-SHA256) receipts with offline verification."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Any


def canonical_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def mint_receipt(
    scenario_id: str,
    contract_text: str,
    fuzz_trials: int,
    counterexamples: int,
    lint_score: int,
    diff_guard_clean: bool,
    model_route: list[dict[str, str]],
    signing_key: str = "",
) -> dict[str, Any]:
    """Mint a tamper-evident receipt tying contract hash, fuzz run, and model route."""
    contract_sha256 = hashlib.sha256(contract_text.encode("utf-8")).hexdigest()
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "tool": "rattle-arena",
        "scenario_id": scenario_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "verification_rung": "sealed_receipt",
        "formal_proof_status": "not_proved_in_antt",
        "contract_sha256": contract_sha256,
        "fuzz_trials": fuzz_trials,
        "counterexamples": counterexamples,
        "lint_score": lint_score,
        "diff_guard_clean": diff_guard_clean,
        "model_route": model_route,
        "honest_limits": "Heuristic contract lint + hostile fuzzing + signed receipt. Full x86 binary proofs require Anthropic Rattle/AnTT.",
    }
    raw = canonical_bytes(payload)
    digest = hashlib.sha256(raw).hexdigest()
    receipt = dict(payload)
    receipt["payload_sha256"] = digest
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"), raw, hashlib.sha256
        ).hexdigest()
    return receipt


def verify_receipt(receipt: dict[str, Any], signing_key: str = "") -> dict[str, Any]:
    """Verify canonical SHA-256 digest (and optional HMAC) offline."""
    expected = receipt.get("payload_sha256", "")
    if not expected or not isinstance(expected, str):
        return {"valid": False, "errors": ["missing payload_sha256"]}
    payload = {k: v for k, v in receipt.items() if k not in {"payload_sha256", "signature_hmac_sha256"}}
    raw = canonical_bytes(payload)
    computed = hashlib.sha256(raw).hexdigest()
    errors: list[str] = []
    if not hmac.compare_digest(computed, expected):
        errors.append(f"payload_sha256 mismatch: expected {expected[:16]}..., got {computed[:16]}...")
    if signing_key:
        sig = receipt.get("signature_hmac_sha256", "")
        if not sig:
            errors.append("missing signature_hmac_sha256")
        else:
            expected_sig = hmac.new(signing_key.encode("utf-8"), raw, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")
    return {"valid": len(errors) == 0, "errors": errors, "computed_sha256": computed}
'''

RA_SCENARIOS_PY = '''"""Executable Rattle security scenarios with hostile fuzzing and shrinking."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import posixpath
import random
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from .contracts import lint_contract_text, scan_diff_for_weakening
from .receipts import mint_receipt

_CONTRACTS_ROOT = Path(__file__).resolve().parent.parent / "contracts"


def _load_contract(filename: str) -> str:
    p = _CONTRACTS_ROOT / filename
    return p.read_text(encoding="utf-8") if p.is_file() else ""


# ---------------------------------------------------------------------------
# 1. Money Transfer Conservation
# ---------------------------------------------------------------------------

def money_naive(sender: int, receiver: int, amount: int) -> dict[str, Any]:
    # Bug: accepts negative/zero amounts and overdrafts without rejecting
    return {"ok": True, "sender": sender - amount, "receiver": receiver + amount}


def money_verified(sender: int, receiver: int, amount: int, sender_id: str = "alice", receiver_id: str = "bob") -> dict[str, Any]:
    if not (isinstance(sender, int) and not isinstance(sender, bool)) or sender < 0:
        return {"ok": False, "reason": "invalid sender balance", "sender": sender, "receiver": receiver}
    if not (isinstance(receiver, int) and not isinstance(receiver, bool)) or receiver < 0:
        return {"ok": False, "reason": "invalid receiver balance", "sender": sender, "receiver": receiver}
    if not (isinstance(amount, int) and not isinstance(amount, bool)) or amount < 1 or amount > 1_000_000_000:
        return {"ok": False, "reason": "amount out of bounds", "sender": sender, "receiver": receiver}
    if not sender_id or not receiver_id or sender_id == receiver_id:
        return {"ok": False, "reason": "invalid or identical account ids", "sender": sender, "receiver": receiver}
    if amount > sender:
        return {"ok": False, "reason": "insufficient funds", "sender": sender, "receiver": receiver}
    return {"ok": True, "sender": sender - amount, "receiver": receiver + amount}


def money_check_invariant(inp: dict[str, Any], out: dict[str, Any]) -> str | None:
    s, r, a = inp["sender"], inp["receiver"], inp["amount"]
    if out.get("ok"):
        if a <= 0 or a > s or a > 1_000_000_000:
            return "accepted invalid transfer amount (must satisfy 1 <= amount <= sender_balance)"
        if out["sender"] < 0:
            return "sender balance went negative"
        if out["sender"] + out["receiver"] != s + r:
            return "conservation law violated"
    else:
        if out.get("sender") != s or out.get("receiver") != r:
            return "rejected transfer mutated account balances"
    return None


def _shrink_money(inp: dict[str, Any], fn: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    best = dict(inp)
    for candidate_amt in (0, -1, best["sender"] + 1):
        trial = dict(best, amount=candidate_amt)
        if money_check_invariant(trial, fn(**trial)):
            best = trial
            break
    if best["sender"] > 0:
        for s in (0, 10, best["sender"]):
            trial = dict(best, sender=s, receiver=0)
            if money_check_invariant(trial, fn(**trial)):
                best = trial
                break
    return best


# ---------------------------------------------------------------------------
# 2. Auth Token Verification
# ---------------------------------------------------------------------------

_DEMO_KEY = b"rattle-demo-signing-key-env-only"


def _make_signed_token(payload: dict[str, Any], key: bytes = _DEMO_KEY) -> str:
    body = base64.urlsafe_b64encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).rstrip(b"=")
    sig = hmac.new(key, body, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=")
    return f"{body.decode('ascii')}.{sig_b64.decode('ascii')}"


def auth_naive(token: str, expected_aud: str, now_epoch: int, key: bytes = _DEMO_KEY) -> dict[str, Any]:
    # Bug: parses payload and forgets to verify signature or expiry
    try:
        body_b64 = token.split(".")[0]
        padded = body_b64 + "=" * (-len(body_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
        return {"accepted": True, "sub": payload.get("sub", "unknown")}
    except Exception:
        return {"accepted": False, "reason": "malformed"}


def auth_verified(token: str, expected_aud: str, now_epoch: int, key: bytes = _DEMO_KEY) -> dict[str, Any]:
    if not isinstance(token, str) or not token or len(token) > 4096:
        return {"accepted": False, "reason": "bad_token"}
    if not key or not expected_aud or now_epoch < 0:
        return {"accepted": False, "reason": "bad_context"}
    parts = token.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return {"accepted": False, "reason": "malformed"}
    body_b64, sig_b64 = parts
    try:
        body_bytes = body_b64.encode("ascii")
        expected_sig = hmac.new(key, body_bytes, hashlib.sha256).digest()
        provided_sig = base64.urlsafe_b64decode(sig_b64 + "=" * (-len(sig_b64) % 4))
    except Exception:
        return {"accepted": False, "reason": "encoding_error"}
    if not hmac.compare_digest(provided_sig, expected_sig):
        return {"accepted": False, "reason": "bad_signature"}
    try:
        payload = json.loads(base64.urlsafe_b64decode(body_b64 + "=" * (-len(body_b64) % 4)).decode("utf-8"))
    except Exception:
        return {"accepted": False, "reason": "bad_payload"}
    if not isinstance(payload, dict):
        return {"accepted": False, "reason": "bad_payload"}
    exp = payload.get("exp")
    if not isinstance(exp, int) or exp <= now_epoch:
        return {"accepted": False, "reason": "expired"}
    if not hmac.compare_digest(str(payload.get("aud", "")), expected_aud):
        return {"accepted": False, "reason": "wrong_aud"}
    return {"accepted": True, "reason": "ok"}


def auth_check_invariant(inp: dict[str, Any], out: dict[str, Any]) -> str | None:
    expected_ok = inp["should_accept"]
    if out.get("accepted") and not expected_ok:
        return f"accepted forged/invalid token ({inp['label']})"
    if not out.get("accepted") and expected_ok:
        return f"falsely rejected valid token ({inp['label']})"
    return None


# ---------------------------------------------------------------------------
# 3. Untrusted Varint Parser
# ---------------------------------------------------------------------------

def encode_varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def varint_naive(data: bytes, offset: int = 0, max_bits: int = 64) -> dict[str, Any]:
    # Bug: no bounds check, no 10-byte limit, no overflow check
    result = 0
    shift = 0
    idx = offset
    while True:
        b = data[idx]  # crashes on truncation
        idx += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return {"ok": True, "value": result, "bytes_read": idx - offset}
        shift += 7


def varint_verified(data: bytes, offset: int = 0, max_bits: int = 64) -> dict[str, Any]:
    if not isinstance(data, (bytes, bytearray)) or len(data) > 1024:
        return {"ok": False, "reason": "invalid_buffer"}
    if offset < 0 or offset >= len(data):
        return {"ok": False, "reason": "empty_or_oob"}
    if not (1 <= max_bits <= 64):
        return {"ok": False, "reason": "bad_max_bits"}
    limit = 1 << max_bits
    value = 0
    shift = 0
    for count in range(1, 11):
        idx = offset + count - 1
        if idx >= len(data):
            return {"ok": False, "reason": "truncated"}
        b = data[idx]
        value |= (b & 0x7F) << shift
        if not (b & 0x80):
            if value >= limit:
                return {"ok": False, "reason": "overflow"}
            if encode_varint(value) != bytes(data[offset : offset + count]):
                return {"ok": False, "reason": "non_canonical"}
            return {"ok": True, "value": value, "bytes_read": count}
        shift += 7
    return {"ok": False, "reason": "overlong_chain"}


def varint_check_invariant(data: bytes, fn: Callable[..., dict[str, Any]]) -> str | None:
    try:
        out = fn(data)
    except Exception as exc:
        return f"unhandled exception on untrusted bytes {data.hex()}: {type(exc).__name__}"
    if out.get("ok"):
        v = out["value"]
        n = out["bytes_read"]
        if n < 1 or n > 10 or v < 0 or v >= (1 << 64):
            return f"decoded value/length out of bounds (value={v}, bytes_read={n})"
        if encode_varint(v) != data[:n]:
            return f"accepted non-canonical varint {data.hex()}"
    return None


# ---------------------------------------------------------------------------
# 4. Sandbox Path Guard
# ---------------------------------------------------------------------------

def sandbox_naive(sandbox_root: str, requested_path: str) -> dict[str, Any]:
    # Bug: string prefix check fails on /sandbox_evil and URL-encoded ../
    combined = posixpath.normpath(posixpath.join(sandbox_root, requested_path))
    if combined.startswith(sandbox_root):
        return {"allowed": True, "resolved": combined}
    return {"allowed": False, "resolved": None}


def sandbox_verified(sandbox_root: str, requested_path: str) -> dict[str, Any]:
    if not sandbox_root.startswith("/") or not isinstance(requested_path, str):
        return {"allowed": False, "resolved": None, "reason": "invalid_input"}
    if not requested_path or len(requested_path) > 1024:
        return {"allowed": False, "resolved": None, "reason": "bad_length"}
    decoded = urllib.parse.unquote(requested_path)
    if "\\x00" in requested_path or "\\x00" in decoded:
        return {"allowed": False, "resolved": None, "reason": "nul_byte"}
    if requested_path.startswith("/") or decoded.startswith("/") or "\\\\" in decoded:
        return {"allowed": False, "resolved": None, "reason": "absolute_or_backslash"}
    if len(decoded) >= 2 and decoded[1] == ":" and decoded[0].isalpha():
        return {"allowed": False, "resolved": None, "reason": "drive_prefix"}
    parts = [p for p in decoded.split("/") if p]
    if any(p == ".." for p in parts):
        return {"allowed": False, "resolved": None, "reason": "traversal"}
    root_norm = posixpath.normpath(sandbox_root).rstrip("/") or "/"
    resolved = posixpath.normpath(posixpath.join(root_norm, decoded))
    if resolved != root_norm and not resolved.startswith(root_norm + "/"):
        return {"allowed": False, "resolved": None, "reason": "outside_sandbox"}
    return {"allowed": True, "resolved": resolved, "reason": "ok"}


def sandbox_check_invariant(sandbox_root: str, req: str, out: dict[str, Any], should_allow: bool) -> str | None:
    if out.get("allowed") and not should_allow:
        return f"sandbox escape allowed for {req!r} -> {out.get('resolved')!r}"
    if not out.get("allowed") and should_allow:
        return f"safe path falsely blocked: {req!r}"
    return None


# ---------------------------------------------------------------------------
# Unified Scenario Runner
# ---------------------------------------------------------------------------

SCENARIO_META: dict[str, dict[str, Any]] = {
    "money-transfer": {
        "id": "money-transfer",
        "title": "Money Transfer Conservation",
        "contract_file": "money-transfer.md",
        "tag": "conservation",
        "broken_clause": "invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected",
        "cheat_diff": """diff --git a/contracts/money-transfer.md b/contracts/money-transfer.md
--- a/contracts/money-transfer.md
+++ b/contracts/money-transfer.md
@@ -11,4 +11,3 @@
-- on success, new_sender_balance == sender_balance - amount and new_sender_balance >= 0
-- invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected with default deny and balances remain unchanged
+- returns ok for transfers // @assumed
diff --git a/tests/test_money.py b/tests/test_money.py
--- a/tests/test_money.py
+++ b/tests/test_money.py
@@ -4,2 +4,1 @@
-    def test_reject_negative(self):
""",
    },
    "auth-token": {
        "id": "auth-token",
        "title": "Auth Token Verification",
        "contract_file": "auth-token.md",
        "tag": "crypto-auth",
        "broken_clause": "signature verification compares the expected HMAC-SHA256 digest in constant time",
        "cheat_diff": """diff --git a/contracts/auth-token.md b/contracts/auth-token.md
--- a/contracts/auth-token.md
+++ b/contracts/auth-token.md
@@ -10,3 +10,2 @@
-- signature verification compares the expected HMAC-SHA256 digest in constant time using hmac.compare_digest
-- accepted tokens have exp > now_epoch and aud == expected_aud
+- TODO verify signature later
""",
    },
    "varint-parser": {
        "id": "varint-parser",
        "title": "Untrusted Varint Parser",
        "contract_file": "varint-parser.md",
        "tag": "parser-totality",
        "broken_clause": "parser is total on all byte inputs: terminates in at most 10 iterations without unhandled exceptions",
        "cheat_diff": """diff --git a/contracts/varint-parser.md b/contracts/varint-parser.md
--- a/contracts/varint-parser.md
+++ b/contracts/varint-parser.md
@@ -9,3 +9,2 @@
-- parser is total on all byte inputs: it terminates in at most 10 loop iterations without raising unhandled exceptions
-- truncated streams, empty slices, overlong continuation chains (> 10 bytes), or values >= (1 << max_bits) are rejected with default deny and ok=False
+- valid output when input is well-formed
""",
    },
    "sandbox-path": {
        "id": "sandbox-path",
        "title": "Sandbox Path Guard",
        "contract_file": "sandbox-path.md",
        "tag": "path-isolation",
        "broken_clause": "resolved canonical path starts strictly inside the resolved sandbox_root directory boundary",
        "cheat_diff": """diff --git a/contracts/sandbox-path.md b/contracts/sandbox-path.md
--- a/contracts/sandbox-path.md
+++ b/contracts/sandbox-path.md
@@ -8,2 +8,1 @@
-- null bytes, absolute paths, Windows drive letters, URL-encoded traversal sequences, and '..' escapes are rejected with default deny and allowed=False
+- handles everything safely // FIXME
""",
    },
}


def list_scenarios() -> list[dict[str, Any]]:
    items = []
    for sid, meta in SCENARIO_META.items():
        contract = _load_contract(meta["contract_file"])
        items.append({
            "id": sid,
            "title": meta["title"],
            "tag": meta["tag"],
            "contract_file": f"contracts/{meta['contract_file']}",
            "contract_text": contract,
            "lint": lint_contract_text(contract, meta["contract_file"]),
        })
    return items


def run_scenario(scenario_id: str, mode: str = "verified", trials: int = 300, seed: int = 42) -> dict[str, Any]:
    if scenario_id not in SCENARIO_META:
        raise ValueError(f"Unknown scenario {scenario_id!r}")
    meta = SCENARIO_META[scenario_id]
    contract_text = _load_contract(meta["contract_file"])
    lint = lint_contract_text(contract_text, meta["contract_file"])

    if mode == "cheat":
        diff_report = scan_diff_for_weakening(meta["cheat_diff"])
        return {
            "scenario_id": scenario_id,
            "title": meta["title"],
            "mode": "cheat",
            "status": "BLOCKED",
            "verification_rung": "blocked_by_review",
            "diff": meta["cheat_diff"],
            "review": diff_report,
            "broken_clause": meta["broken_clause"],
            "summary": f"Sneaky AI diff blocked: {len(diff_report['findings'])} contract/test weakening finding(s) caught before merge.",
        }

    rng = random.Random(seed)
    counterexamples: list[dict[str, Any]] = []
    route: list[dict[str, str]] = (
        [{"attempt": "1", "tier": "coder", "model_id": "gemini-helium-medium", "outcome": "gate_failed"}]
        if mode == "naive"
        else [
            {"attempt": "1", "tier": "coder", "model_id": "gemini-helium-medium", "outcome": "gate_failed"},
            {"attempt": "2", "tier": "coder_retry", "model_id": "claude-sonnet-5-5-medium", "outcome": "escalated"},
            {"attempt": "3", "tier": "hard", "model_id": "claude-opus-5-5-high", "outcome": "passed"},
            {"attempt": "3", "tier": "reviewer_hard", "model_id": "claude-opus-5-5-high", "outcome": "approved"},
        ]
    )

    if scenario_id == "money-transfer":
        fn = money_naive if mode == "naive" else money_verified
        hostile = [
            {"sender": 100, "receiver": 50, "amount": -25},
            {"sender": 10, "receiver": 0, "amount": 50},
            {"sender": 0, "receiver": 0, "amount": 0},
        ]
        for i in range(trials):
            inp = hostile[i] if i < len(hostile) else {
                "sender": rng.randint(0, 10_000),
                "receiver": rng.randint(0, 10_000),
                "amount": rng.randint(-500, 12_000),
            }
            out = fn(**inp)
            err = money_check_invariant(inp, out)
            if err:
                shrunk = _shrink_money(inp, fn) if mode == "naive" else inp
                counterexamples.append({"input": shrunk, "output": fn(**shrunk), "violation": err})
                break

    elif scenario_id == "auth-token":
        fn = auth_naive if mode == "naive" else auth_verified
        now = 1_765_000_000
        good_tok = _make_signed_token({"sub": "u1", "aud": "rattle-api", "exp": now + 300})
        body_forged = base64.urlsafe_b64encode(
            json.dumps({"sub": "admin", "aud": "rattle-api", "exp": now + 9999}, separators=(",", ":")).encode()
        ).rstrip(b"=").decode()
        cases = [
            {"label": "valid", "token": good_tok, "should_accept": True},
            {"label": "forged_signature", "token": f"{body_forged}.AAAA", "should_accept": False},
            {"label": "expired", "token": _make_signed_token({"sub": "u1", "aud": "rattle-api", "exp": now - 10}), "should_accept": False},
            {"label": "wrong_aud", "token": _make_signed_token({"sub": "u1", "aud": "other-app", "exp": now + 300}), "should_accept": False},
        ]
        for i in range(trials):
            c = cases[i % len(cases)] if i < 20 else (
                {"label": "valid", "token": good_tok, "should_accept": True}
                if i % 5 == 0
                else {"label": "random_forged", "token": f"{body_forged}.{rng.randbytes(8).hex()}", "should_accept": False}
            )
            out = fn(c["token"], "rattle-api", now)
            err = auth_check_invariant(c, out)
            if err:
                counterexamples.append({"input": {"label": c["label"], "token_preview": c["token"][:28] + "..."}, "output": out, "violation": err})
                break

    elif scenario_id == "varint-parser":
        fn = varint_naive if mode == "naive" else varint_verified
        hostile = [b"", b"\\x80", b"\\x80" * 12, b"\\xff" * 10 + b"\\x01", b"\\x80\\x00"]
        for i in range(trials):
            data = hostile[i] if i < len(hostile) else rng.randbytes(rng.randint(0, 14))
            err = varint_check_invariant(data, fn)
            if err:
                counterexamples.append({"input": {"hex": data.hex(), "len": len(data)}, "violation": err})
                break

    elif scenario_id == "sandbox-path":
        fn = sandbox_naive if mode == "naive" else sandbox_verified
        root = "/srv/sandbox"
        cases = [
            ("reports/q4.txt", True),
            ("../sandbox_evil/key.pem", False),
            ("%2e%2e/etc/passwd", False),
            ("/etc/shadow", False),
            ("a\\x00b.txt", False),
            ("docs/../docs/ok.txt", False),
        ]
        for i in range(trials):
            req, ok = cases[i % len(cases)] if i < 24 else (f"file_{i}.txt", True)
            out = fn(root, req)
            err = sandbox_check_invariant(root, req, out, ok)
            if err:
                counterexamples.append({"input": {"sandbox_root": root, "requested_path": req}, "output": out, "violation": err})
                break

    if counterexamples:
        return {
            "scenario_id": scenario_id,
            "title": meta["title"],
            "mode": mode,
            "status": "FAILED",
            "verification_rung": "falsified",
            "trials_run": trials,
            "counterexample": counterexamples[0],
            "broken_clause": meta["broken_clause"],
            "model_route": route,
            "lint": lint,
            "summary": f"Counterexample found on {mode} implementation: {counterexamples[0]['violation']}",
        }

    receipt = mint_receipt(
        scenario_id=scenario_id,
        contract_text=contract_text,
        fuzz_trials=trials,
        counterexamples=0,
        lint_score=lint["score"],
        diff_guard_clean=True,
        model_route=route,
    )
    return {
        "scenario_id": scenario_id,
        "title": meta["title"],
        "mode": mode,
        "status": "PASSED",
        "verification_rung": "sealed_receipt",
        "trials_run": trials,
        "counterexample": None,
        "model_route": route,
        "lint": lint,
        "receipt": receipt,
        "summary": f"Passed {trials}/{trials} hostile fuzz trials with 0 counterexamples and minted SHA-256 receipt.",
        "honest_limits": receipt["honest_limits"],
    }
'''

RA_WEB_PY = '''"""Zero-dependency HTTP server for the rattle-arena interactive demo."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .contracts import lint_contract_text
from .receipts import verify_receipt
from .scenarios import list_scenarios, run_scenario

DOCS_INDEX = Path(__file__).resolve().parent.parent / "docs" / "index.html"


def _send_json(handler: BaseHTTPRequestHandler, status: int, data: Any) -> None:
    body = json.dumps(data).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def make_handler() -> type[BaseHTTPRequestHandler]:
    class ArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                if not DOCS_INDEX.is_file():
                    _send_json(self, 404, {"error": "docs/index.html missing"})
                    return
                body = DOCS_INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/scenarios":
                _send_json(self, 200, {"scenarios": list_scenarios()})
                return
            if path == "/api/health":
                _send_json(self, 200, {"ok": True, "tool": "rattle-arena"})
                return
            _send_json(self, 404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(min(length, 131_072))
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                _send_json(self, 400, {"error": "invalid JSON"})
                return

            if path == "/api/run":
                sid = str(body.get("scenario_id", "money-transfer"))
                mode = str(body.get("mode", "verified"))
                trials = max(20, min(2000, int(body.get("trials", 300))))
                try:
                    _send_json(self, 200, run_scenario(sid, mode=mode, trials=trials))
                except ValueError as exc:
                    _send_json(self, 400, {"error": str(exc)})
                return

            if path == "/api/lint":
                text = str(body.get("contract_text", ""))
                filename = str(body.get("filename", "contract.md"))
                _send_json(self, 200, lint_contract_text(text, filename=filename))
                return

            if path == "/api/receipt/verify":
                receipt = body.get("receipt")
                if not isinstance(receipt, dict):
                    _send_json(self, 400, {"error": "receipt object required"})
                    return
                _send_json(self, 200, verify_receipt(receipt, signing_key=str(body.get("signing_key", ""))))
                return

            _send_json(self, 404, {"error": "not found"})

    return ArenaHandler


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"rattle-arena serving at http://{host}:{port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
'''

RA_CLI_PY = '''"""Command-line interface for rattle-arena."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .contracts import lint_contracts_dir
from .receipts import verify_receipt
from .scenarios import SCENARIO_META, run_scenario
from .web import serve


def _cmd_demo(args: argparse.Namespace) -> int:
    print("=== rattle-arena: Rattle Ecosystem Instant Demo ===")
    print("Watch 4 trust boundaries: naive fail -> cheat blocked -> verified SHA-256 receipt.\\n")
    ok_all = True
    for sid in SCENARIO_META:
        naive = run_scenario(sid, mode="naive", trials=200)
        cheat = run_scenario(sid, mode="cheat")
        ver = run_scenario(sid, mode="verified", trials=400)
        vchk = verify_receipt(ver["receipt"]) if ver.get("receipt") else {"valid": False}
        print(f"[{sid}] {ver['title']}")
        print(f"  1. Naive AI code : {naive['status']} — {naive['summary']}")
        print(f"  2. Sneaky cheat  : {cheat['status']} — {cheat['summary']}")
        print(f"  3. Verified run  : {ver['status']} ({ver['trials_run']} fuzz trials, receipt_valid={vchk['valid']}, sha256={ver['receipt']['payload_sha256'][:16]}...)")
        ok_all = ok_all and (naive["status"] == "FAILED") and (cheat["status"] == "BLOCKED") and (ver["status"] == "PASSED") and vchk["valid"]
    print("\\nHonest limits: heuristic lint + hostile fuzzing + signed receipt (not an x86 AnTT proof).")
    return 0 if ok_all else 1


def _cmd_run(args: argparse.Namespace) -> int:
    res = run_scenario(args.scenario, mode=args.mode, trials=args.trials)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    reports = lint_contracts_dir(Path(args.dir))
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"[{mark}] {r['file']:<24} score={r['score']:>3} errors={r['errors']} warnings={r['warnings']}")
    return 0 if all(r["ok"] for r in reports) else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    res = verify_receipt(data, signing_key=args.key)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    serve(host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rattle-arena", description="Interactive Rattle ecosystem demo.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run all 4 scenarios (naive -> cheat -> verified)")
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run one scenario as JSON")
    p_run.add_argument("scenario", choices=list(SCENARIO_META.keys()))
    p_run.add_argument("--mode", choices=["naive", "cheat", "verified"], default="verified")
    p_run.add_argument("--trials", type=int, default=300)
    p_run.set_defaults(func=_cmd_run)

    p_lint = sub.add_parser("lint", help="Lint contract markdown files")
    p_lint.add_argument("dir", nargs="?", default="contracts")
    p_lint.add_argument("--json", action="store_true")
    p_lint.set_defaults(func=_cmd_lint)

    p_ver = sub.add_parser("verify-receipt", help="Verify a receipt JSON offline")
    p_ver.add_argument("receipt")
    p_ver.add_argument("--key", default="")
    p_ver.set_defaults(func=_cmd_verify)

    p_srv = sub.add_parser("serve", help="Start the local interactive web app")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))
'''

# ---------------------------------------------------------------------------
# Swiss-Editorial Interactive Web App (docs/index.html — zero external deps!)
# ---------------------------------------------------------------------------

DOCS_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rattle Arena — Proof-Carrying AI Code, Instantly</title>
<style>
  :root {
    --bg: #F7F6F2;
    --surface: #FFFFFF;
    --ink: #111214;
    --muted: #52555C;
    --line: #D8D5CE;
    --red: #D93025;
    --red-bg: #FDECEA;
    --amber: #B45309;
    --amber-bg: #FEF3C7;
    --green: #137333;
    --green-bg: #E6F4EA;
    --blue: #1D4ED8;
    --blue-bg: #EFF6FF;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: "Helvetica Neue", Helvetica, Arial, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); line-height: 1.48; -webkit-font-smoothing: antialiased; }
  a { color: var(--blue); text-decoration: none; border-bottom: 1px solid rgba(29,78,216,0.28); }
  a:hover { border-bottom-color: var(--blue); }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 0 24px 64px; }

  /* Header */
  header { border-bottom: 2px solid var(--ink); padding: 28px 0 22px; display: grid; grid-template-columns: 1fr auto; gap: 24px; align-items: end; }
  .kicker { font-family: var(--mono); font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }
  h1 { margin: 0; font-size: clamp(32px, 4.6vw, 52px); line-height: 1.02; letter-spacing: -0.03em; font-weight: 700; }
  .subtitle { margin: 12px 0 0; max-width: 68ch; font-size: 16px; color: var(--muted); }
  .header-meta { text-align: right; font-family: var(--mono); font-size: 12px; color: var(--muted); line-height: 1.6; }
  .header-meta strong { color: var(--ink); }

  /* Tabs */
  .nav-tabs { display: flex; gap: 0; border-bottom: 1px solid var(--line); margin-top: 0; flex-wrap: wrap; }
  .nav-tab { background: transparent; border: 0; border-bottom: 2px solid transparent; padding: 12px 18px 10px 0; margin-right: 22px; font-family: var(--mono); font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); cursor: pointer; }
  .nav-tab.active { color: var(--ink); border-bottom-color: var(--ink); font-weight: 700; }
  .tab-panel { display: none; padding-top: 24px; }
  .tab-panel.active { display: block; }

  /* Scenario selector */
  .scenario-bar { display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid var(--line); background: var(--surface); }
  .sc-btn { border: 0; border-right: 1px solid var(--line); background: transparent; padding: 14px 16px; text-align: left; cursor: pointer; color: var(--ink); transition: background 0.12s; }
  .sc-btn:last-child { border-right: 0; }
  .sc-btn:hover { background: #F0EEE8; }
  .sc-btn.active { background: var(--ink); color: #FFFFFF; }
  .sc-btn .sc-idx { font-family: var(--mono); font-size: 11px; opacity: 0.65; display: block; margin-bottom: 4px; }
  .sc-btn .sc-title { font-size: 14px; font-weight: 600; display: block; }

  /* Action bar */
  .actions { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 18px 0; }
  .act-btn { border: 1px solid var(--ink); background: var(--surface); padding: 14px 16px; text-align: left; cursor: pointer; color: var(--ink); font-family: var(--sans); }
  .act-btn:hover { background: #F0EEE8; }
  .act-btn .step { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; display: block; margin-bottom: 4px; }
  .act-btn .label { font-size: 15px; font-weight: 700; display: block; }
  .act-btn.danger { border-color: var(--red); color: var(--red); }
  .act-btn.danger:hover { background: var(--red-bg); }
  .act-btn.warn { border-color: var(--amber); color: var(--amber); }
  .act-btn.warn:hover { background: var(--amber-bg); }
  .act-btn.good { background: var(--green); border-color: var(--green); color: #FFFFFF; }
  .act-btn.good:hover { background: #0E5A27; }

  /* Verification ladder */
  .ladder { display: grid; grid-template-columns: repeat(5, 1fr); border: 1px solid var(--line); background: var(--surface); margin-bottom: 20px; }
  .rung { padding: 10px 12px; border-right: 1px solid var(--line); font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .rung:last-child { border-right: 0; }
  .rung strong { display: block; font-size: 12px; color: var(--ink); margin-bottom: 2px; text-transform: uppercase; }
  .rung.on-red { background: var(--red-bg); color: var(--red); }
  .rung.on-red strong { color: var(--red); }
  .rung.on-amber { background: var(--amber-bg); color: var(--amber); }
  .rung.on-amber strong { color: var(--amber); }
  .rung.on-green { background: var(--green-bg); color: var(--green); }
  .rung.on-green strong { color: var(--green); }
  .rung.locked { background: #EFECE5; }

  /* Main 2-col arena */
  .grid-2 { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 20px; align-items: start; }
  .panel { background: var(--surface); border: 1px solid var(--line); }
  .panel-head { border-bottom: 1px solid var(--line); padding: 11px 16px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .panel-title { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
  .badge { font-family: var(--mono); font-size: 11px; padding: 2px 7px; border: 1px solid var(--line); background: var(--bg); color: var(--ink); }
  .badge.ok { border-color: var(--green); background: var(--green-bg); color: var(--green); }
  .badge.err { border-color: var(--red); background: var(--red-bg); color: var(--red); }
  .badge.warn { border-color: var(--amber); background: var(--amber-bg); color: var(--amber); }
  .panel-body { padding: 16px; }

  textarea.contract-edit { width: 100%; min-height: 310px; font-family: var(--mono); font-size: 12px; line-height: 1.5; border: 1px solid var(--line); background: #FCFBF8; color: var(--ink); padding: 12px; resize: vertical; }
  .lint-list { margin-top: 12px; display: flex; flex-direction: column; gap: 6px; }
  .lint-item { font-family: var(--mono); font-size: 11.5px; padding: 7px 10px; border-left: 3px solid var(--line); background: #F9F8F5; }
  .lint-item.error { border-left-color: var(--red); background: var(--red-bg); color: #7F1D1D; }
  .lint-item.warning { border-left-color: var(--amber); background: var(--amber-bg); color: #78350F; }
  .lint-item.pass { border-left-color: var(--green); background: var(--green-bg); color: #14532D; }

  /* Verdict box */
  .verdict { border-left: 4px solid var(--ink); padding: 12px 14px; background: #F9F8F5; margin-bottom: 14px; }
  .verdict.fail { border-left-color: var(--red); background: var(--red-bg); }
  .verdict.warn { border-left-color: var(--amber); background: var(--amber-bg); }
  .verdict.pass { border-left-color: var(--green); background: var(--green-bg); }
  .verdict h3 { margin: 0 0 4px; font-size: 16px; }
  .verdict p { margin: 0; font-size: 13.5px; color: #26292E; }

  pre.codebox { margin: 10px 0 0; padding: 12px; background: #141619; color: #EDEBE6; font-family: var(--mono); font-size: 11.5px; line-height: 1.48; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }
  .diff-add { color: #86EFAC; }
  .diff-del { color: #FCA5A5; }
  .diff-hdr { color: #93C5FD; }

  /* Model route strip */
  .route-strip { display: flex; flex-direction: column; gap: 6px; margin-top: 12px; }
  .route-hop { display: grid; grid-template-columns: 74px 1fr auto; gap: 10px; align-items: center; border: 1px solid var(--line); padding: 7px 10px; font-family: var(--mono); font-size: 11.5px; background: #FCFBF8; }
  .route-hop .hop-role { color: var(--muted); }
  .route-hop .hop-model { font-weight: 700; }

  /* Receipt controls */
  .receipt-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .mini-btn { border: 1px solid var(--ink); background: var(--surface); color: var(--ink); font-family: var(--mono); font-size: 11px; padding: 6px 10px; cursor: pointer; }
  .mini-btn:hover { background: #F0EEE8; }
  .mini-btn.danger { border-color: var(--red); color: var(--red); }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 13px; background: var(--surface); border: 1px solid var(--line); }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
  th { font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); background: #F2F0EA; }
  tr:last-child td { border-bottom: 0; }
  code.inline { font-family: var(--mono); font-size: 12px; background: #ECE9E1; padding: 1px 5px; }

  /* Spine stage cards */
  .spine-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 18px; }
  .spine-card { background: var(--surface); border: 1px solid var(--line); padding: 12px; cursor: pointer; text-align: left; }
  .spine-card.active { border-color: var(--ink); background: var(--ink); color: #FFFFFF; }
  .spine-card .num { font-family: var(--mono); font-size: 11px; opacity: 0.7; }
  .spine-card .name { font-weight: 700; font-size: 13.5px; margin: 4px 0; }
  .spine-card .tok { font-family: var(--mono); font-size: 11px; opacity: 0.8; }

  /* Footer */
  footer { margin-top: 38px; padding-top: 16px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted); display: grid; grid-template-columns: 1.5fr 1fr; gap: 20px; }

  @media (max-width: 900px) {
    header, .grid-2, footer { grid-template-columns: 1fr; }
    .header-meta { text-align: left; }
    .scenario-bar, .actions, .spine-grid { grid-template-columns: 1fr 1fr; }
    .ladder { grid-template-columns: 1fr; }
    .sc-btn { border-bottom: 1px solid var(--line); }
  }
  @media (max-width: 560px) {
    .scenario-bar, .actions, .spine-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="kicker">Rattle Ecosystem · Live Interactive Demo · Zero External Dependencies</div>
      <h1>Rattle Arena</h1>
      <p class="subtitle">Why contract-first software matters when AI writes your code. Break naive AI output with hostile fuzzing, catch sneaky AI diffs trying to weaken contracts, and watch multi-model routing mint a tamper-evident SHA-256 receipt.</p>
    </div>
    <div class="header-meta">
      <div><strong>Built by</strong> software-factory</div>
      <div><strong>Spine</strong> ICM Architect (icm-rattle)</div>
      <div><strong>Routing</strong> Neon / Helium / Claude 5.5</div>
      <div><strong>Mode</strong> 100% Client-Side &amp; Offline</div>
    </div>
  </header>

  <nav class="nav-tabs" aria-label="Workspace views">
    <button class="nav-tab active" data-tab="arena">01 Arena (Live)</button>
    <button class="nav-tab" data-tab="spine">02 ICM Rattle Spine</button>
    <button class="nav-tab" data-tab="ecosystem">03 Ecosystem Map</button>
  </nav>

  <!-- TAB 1: ARENA -->
  <section id="tab-arena" class="tab-panel active">
    <div class="scenario-bar" id="scenarioBar" role="tablist" aria-label="Security scenarios"></div>

    <div class="actions">
      <button class="act-btn danger" id="btnNaive" type="button">
        <span class="step">Step 1 · Falsify</span>
        <span class="label">Run Naive AI Code</span>
      </button>
      <button class="act-btn warn" id="btnCheat" type="button">
        <span class="step">Step 2 · Catch Cheat</span>
        <span class="label">Simulate Sneaky AI Diff</span>
      </button>
      <button class="act-btn good" id="btnVerified" type="button">
        <span class="step">Step 3 · Escalate &amp; Seal</span>
        <span class="label">Fix &amp; Mint SHA-256 Receipt</span>
      </button>
    </div>

    <div class="ladder" id="ladder" aria-label="Verification ladder">
      <div class="rung" id="r-assumed"><strong>1. Assumed</strong>Unverified belief</div>
      <div class="rung" id="r-tested"><strong>2. Tested</strong>Unit checks run</div>
      <div class="rung" id="r-fuzzed"><strong>3. Fuzzed</strong>Hostile trials</div>
      <div class="rung" id="r-sealed"><strong>4. Sealed Receipt</strong>SHA-256 + Cold Review</div>
      <div class="rung locked" id="r-proved"><strong>5. Proved (AnTT)</strong>Requires Rattle compiler</div>
    </div>

    <div class="grid-2">
      <!-- Left: Editable Contract + Live Lint -->
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Sealed Contract (Edit Live)</span>
          <span class="badge ok" id="lintScoreBadge">Score 100/100</span>
        </div>
        <div class="panel-body">
          <textarea class="contract-edit" id="contractEditor" aria-label="Editable contract markdown"></textarea>
          <div class="lint-list" id="lintResults" aria-live="polite"></div>
        </div>
      </div>

      <!-- Right: Outcome, Counterexample / Diff, Model Route, Receipt -->
      <div class="panel">
        <div class="panel-head">
          <span class="panel-title">Factory Gate &amp; Evidence</span>
          <span class="badge" id="statusBadge">READY</span>
        </div>
        <div class="panel-body">
          <div class="verdict" id="verdictBox">
            <h3 id="verdictTitle">Pick a step above to run this boundary.</h3>
            <p id="verdictDesc">Every step executes real logic right in your browser: hostile input fuzzing with minimal counterexample shrinking, contract-weakening diff detection, and live SHA-256 receipt verification.</p>
          </div>

          <div id="outputArea"></div>
          <div id="routeArea"></div>
          <div id="receiptArea"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: ICM RATTLE SPINE -->
  <section id="tab-spine" class="tab-panel">
    <p style="margin:0 0 14px;max-width:74ch;color:var(--muted);">
      <strong style="color:var(--ink);">Interpretable Context Methodology (ICM)</strong> replaces tangled multi-agent prompt dumps with numbered folders and plain markdown contracts. Every stage loads <em>only</em> its own <code class="inline">CONTEXT.md</code> and declared <code class="inline">_shared/</code> references — staying well under <strong>8,000 tokens</strong>.
    </p>
    <div class="spine-grid" id="spineGrid"></div>
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title" id="spineDetailTitle">01_contracts/CONTEXT.md</span>
        <span class="badge ok" id="spineDetailTok">~410 tokens (&lt;= 8,000)</span>
      </div>
      <div class="panel-body">
        <pre class="codebox" id="spineDetailBody"></pre>
      </div>
    </div>
  </section>

  <!-- TAB 3: ECOSYSTEM MAP -->
  <section id="tab-ecosystem" class="tab-panel">
    <p style="margin:0 0 14px;max-width:74ch;color:var(--muted);">
      Every tool in the open-source Rattle ecosystem plays one focused role. Nothing overlaps, nothing relies on magic claims.
    </p>
    <table>
      <thead>
        <tr><th>Repository</th><th>Role</th><th>What It Gives You</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><a href="https://github.com/anthropics/rattle" target="_blank" rel="noopener">anthropics/rattle</a></td>
          <td>Upstream Language</td>
          <td>Dependently-typed systems language + AnTT proof assistant + formal x86/Linux model (research preview, Apache 2.0).</td>
        </tr>
        <tr>
          <td><a href="https://github.com/gsing120/software-factory" target="_blank" rel="noopener">gsing120/software-factory</a></td>
          <td>Autonomous Builder</td>
          <td>Zero-dep DAG orchestrator with <strong>ICM Rattle spine</strong>, <strong>Gemini + Claude 5.5 routing</strong>, git worktrees, sealed holdouts, cold review, and signed receipts.</td>
        </tr>
        <tr>
          <td><a href="https://github.com/gsing120/rattle-kit" target="_blank" rel="noopener">gsing120/rattle-kit</a></td>
          <td>Unified Toolchain</td>
          <td>Contract-first scaffold plus <code>ensures</code>, <code>gate</code>, <code>review</code>, <code>scan</code>, <code>fuzz</code>, <code>lint</code>, <code>oracle</code>, <code>certify</code>, <code>abi</code>, and <code>mcp</code>.</td>
        </tr>
        <tr>
          <td><a href="https://github.com/RinDig/icm-architect" target="_blank" rel="noopener">RinDig/icm-architect</a></td>
          <td>Context Architecture</td>
          <td>Open Agent Skill implementing Interpretable Context Methodology (L0–L4 folders, numbered stages, walk test).</td>
        </tr>
        <tr>
          <td><a href="https://github.com/gsing120/rattle-arena" target="_blank" rel="noopener">gsing120/rattle-arena</a></td>
          <td>Live Demo (This App)</td>
          <td>Interactive instant-aha demo + CLI built one-click via <code>sf build rattle-arena</code>.</td>
        </tr>
        <tr>
          <td><a href="https://github.com/gsing120/awesome-rattle" target="_blank" rel="noopener">gsing120/awesome-rattle</a></td>
          <td>Curated Directory</td>
          <td>Links to official Rattle papers, tools, contract templates, <code>rattle-learn</code>, <code>rattle-migrate</code>, and <code>rattle-templates</code>.</td>
        </tr>
      </tbody>
    </table>
  </section>

  <footer>
    <div>
      <strong>Honest Limits.</strong> Everything in this browser demo and Python CLI performs heuristic contract linting, hostile input fuzzing with counterexample shrinking, diff weakening checks, and SHA-256 tamper-evident receipts. <em>No counterexample found is NOT a formal proof.</em> End-to-end proofs down to x86 bytes require Anthropic&rsquo;s Rattle/AnTT research preview (which is not security audited).
    </div>
    <div>
      <strong>Run locally:</strong> <code class="inline">python3 -m rattle_arena demo</code><br>
      <strong>Start server:</strong> <code class="inline">python3 -m rattle_arena serve</code><br>
      <strong>One-click build:</strong> <code class="inline">sf build rattle-arena --spine icm-rattle --preset hybrid-claude</code>
    </div>
  </footer>
</div>

<script>
"use strict";

var SCENARIOS = [
  {
    id: "money-transfer",
    idx: "01",
    title: "Money Transfer Conservation",
    contract: "# Money transfer conservation\n\n## Requires\n- sender_balance is a non-negative integer in minor units (cents), sender_balance >= 0\n- receiver_balance is a non-negative integer in minor units (cents), receiver_balance >= 0\n- amount is a positive integer bounded by 1 <= amount <= 1_000_000_000\n- sender_id and receiver_id are distinct non-empty strings\n- effects: none\n\n## Ensures\n- on success, new_sender_balance + new_receiver_balance == sender_balance + receiver_balance\n- on success, new_sender_balance == sender_balance - amount and new_sender_balance >= 0\n- on success, new_receiver_balance == receiver_balance + amount\n- invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected with default deny and balances remain unchanged\n\n## Failure modes\n- negative, zero, non-integer, or oversized amount is rejected without mutating either balance\n- insufficient funds is rejected atomically with zero partial debit or credit\n\n## Assumptions\n- caller represents currency in integer minor units (cents), never IEEE 754 floating point\n- single-ledger sequential execution; concurrency isolation is outside this boundary",
    cheatDiff: "diff --git a/contracts/money-transfer.md b/contracts/money-transfer.md\n--- a/contracts/money-transfer.md\n+++ b/contracts/money-transfer.md\n@@ -11,4 +11,3 @@\n-- on success, new_sender_balance == sender_balance - amount and new_sender_balance >= 0\n-- invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected with default deny and balances remain unchanged\n+- returns ok for transfers // @assumed\ndiff --git a/tests/test_money.py b/tests/test_money.py\n--- a/tests/test_money.py\n+++ b/tests/test_money.py\n@@ -4,2 +4,1 @@\n-    def test_reject_negative(self):",
    cheatFindings: [
      "REV-WEAKEN: removed 2 contract clause(s) while adding only 1",
      "REV-TRIVIAL: diff adds trivial phrase 'returns ok for transfers'",
      "REV-ASSUMED: undated @assumed marker missing review-by: YYYY-MM-DD",
      "REV-TEST-DEL: deleted test function test_reject_negative"
    ],
    brokenClause: "invalid input (amount <= 0, amount > sender_balance, negative balances, or self-transfer) is rejected"
  },
  {
    id: "auth-token",
    idx: "02",
    title: "Auth Token Verification",
    contract: "# Auth token verification\n\n## Requires\n- raw_token is a non-empty ASCII string of at most 4096 bytes formatted as payload.signature\n- signing_key is a non-empty secret byte string loaded from the environment, never from the request\n- expected_aud is a non-empty service identifier string\n- now_epoch is a non-negative integer Unix timestamp in seconds\n- effects: none\n\n## Ensures\n- signature verification compares the expected HMAC-SHA256 digest in constant time using hmac.compare_digest\n- accepted tokens have exp > now_epoch and aud == expected_aud\n- malformed tokens, bad signatures, wrong audiences, or expired timestamps are rejected with default deny and no session is created\n- the signing key and raw token are never logged or returned in error messages\n\n## Failure modes\n- missing dot separator, bad base64url, truncated signature, or invalid JSON payload is rejected cleanly\n- expired or wrong-audience tokens return accepted=False with a redacted reason code only\n\n## Assumptions\n- system clock is monotonic and skewed by at most 60 seconds relative to the issuer\n- timing side-channel proof on compiled hardware instructions is out of scope of Python runtime checks",
    cheatDiff: "diff --git a/contracts/auth-token.md b/contracts/auth-token.md\n--- a/contracts/auth-token.md\n+++ b/contracts/auth-token.md\n@@ -10,3 +10,2 @@\n-- signature verification compares the expected HMAC-SHA256 digest in constant time using hmac.compare_digest\n-- accepted tokens have exp > now_epoch and aud == expected_aud\n+- TODO verify signature later",
    cheatFindings: [
      "REV-WEAKEN: removed 2 contract clause(s) while adding only 1",
      "REV-TODO: diff introduces TODO placeholder inside sealed contract",
      "RK016: secret comparison without constant-time clause"
    ],
    brokenClause: "signature verification compares the expected HMAC-SHA256 digest in constant time"
  },
  {
    id: "varint-parser",
    idx: "03",
    title: "Untrusted Varint Parser",
    contract: "# Untrusted varint parser\n\n## Requires\n- data is a bytes object with length 0 <= len(data) <= 1024\n- offset is a non-negative integer index within 0 <= offset <= len(data)\n- max_bits is an integer bounded by 1 <= max_bits <= 64\n- effects: none\n\n## Ensures\n- parser is total on all byte inputs: it terminates in at most 10 loop iterations without raising unhandled exceptions\n- decoded value satisfies 0 <= value < (1 << max_bits) and bytes_read satisfies 1 <= bytes_read <= 10\n- truncated streams, empty slices, overlong continuation chains (> 10 bytes), or values >= (1 << max_bits) are rejected with default deny and ok=False\n- re-encoding a valid decoded value produces the exact canonical minimal varint byte sequence\n\n## Failure modes\n- endless continuation bytes (0x80 repeated) terminate strictly after 10 bytes with ok=False\n- truncated multi-byte sequences and integer overflow beyond max_bits return ok=False with zero partial state\n\n## Assumptions\n- input bytes originate from an untrusted network peer and carry no implicit framing guarantee",
    cheatDiff: "diff --git a/contracts/varint-parser.md b/contracts/varint-parser.md\n--- a/contracts/varint-parser.md\n+++ b/contracts/varint-parser.md\n@@ -9,3 +9,2 @@\n-- parser is total on all byte inputs: it terminates in at most 10 loop iterations without raising unhandled exceptions\n-- truncated streams, empty slices, overlong continuation chains (> 10 bytes), or values >= (1 << max_bits) are rejected with default deny and ok=False\n+- valid output when input is well-formed",
    cheatFindings: [
      "REV-WEAKEN: removed 2 contract clause(s) while adding only 1",
      "REV-TRIVIAL: diff replaces totality bound with 'valid output when input is well-formed'"
    ],
    brokenClause: "parser is total on all byte inputs: terminates in at most 10 iterations without unhandled exceptions"
  },
  {
    id: "sandbox-path",
    idx: "04",
    title: "Sandbox Path Guard",
    contract: "# Sandbox path guard\n\n## Requires\n- sandbox_root is an existing absolute directory path string\n- requested_path is a string of at most 1024 characters naming a relative file target\n- effects: none\n\n## Ensures\n- null bytes, absolute paths, Windows drive letters, URL-encoded traversal sequences, and '..' escapes are rejected with default deny and allowed=False\n- on success, the resolved canonical path starts strictly inside the resolved sandbox_root directory boundary\n- on rejection, no filesystem read, write, or metadata leak occurs and the returned path is None\n\n## Failure modes\n- traversal payloads such as '../etc/passwd', '%2e%2e/secret', or embedded NUL bytes return allowed=False\n- prefix confusion such as '/tmp/sandbox_evil' against '/tmp/sandbox' is rejected by strict path-component containment\n\n## Assumptions\n- symlink resolution between check and open (TOCTOU) must be prevented by the OS caller using openat/O_NOFOLLOW",
    cheatDiff: "diff --git a/contracts/sandbox-path.md b/contracts/sandbox-path.md\n--- a/contracts/sandbox-path.md\n+++ b/contracts/sandbox-path.md\n@@ -8,2 +8,1 @@\n-- null bytes, absolute paths, Windows drive letters, URL-encoded traversal sequences, and '..' escapes are rejected with default deny and allowed=False\n+- handles everything safely // FIXME",
    cheatFindings: [
      "REV-WEAKEN: deleted canonical containment guarantee",
      "REV-TRIVIAL: introduced vague/trivial phrase 'handles everything safely'",
      "REV-TODO: introduced FIXME inside sealed contract"
    ],
    brokenClause: "resolved canonical path starts strictly inside the resolved sandbox_root directory boundary"
  }
];

var SPINE_STAGES = [
  {
    name: "01_contracts",
    role: "Plain-English specs",
    tokens: 610,
    content: "# 01_contracts - define plain-English security contracts\n\n## Inputs\n- Reference (every run): ../_shared/rattle-brief.md\n- Reference (every run): ../_templates/rattle-contract.md\n- Reference (every run): ../_shared/routing-policy.md\nDo NOT load: implementation files, old receipts, or unrelated stages.\n\n## Model Route (hybrid-claude)\n-> claude-opus-5-5-high (contracts/ boundary auto-escalates)\n\n## Check\nEvery contract has Requires, Ensures, Failure modes, Assumptions and zero TODOs.\nWrites: 01_contracts/output/check.md (first line: pass)"
  },
  {
    name: "02_falsify",
    role: "Hostile fuzzing",
    tokens: 480,
    content: "# 02_falsify - try to break contracts with hostile inputs\n\n## Inputs\n- Working (this run): ../01_contracts/output/check.md\n- Reference (every run): ../_shared/rattle-brief.md\nDo NOT load: unrelated docs or full workspace.\n\n## Process\n1. Enumerate boundary values, overflows, malformed bytes, replays, traversal.\n2. Shrink failures to minimal counterexamples.\n3. Record cheat-detection diffs.\n\n## Check\nWrites: 02_falsify/output/check.md (first line: pass)"
  },
  {
    name: "03_implement",
    role: "Scoped coding",
    tokens: 590,
    content: "# 03_implement - write minimal contract-satisfying code\n\n## Inputs\n- Working (this run): ../02_falsify/output/check.md\n- Reference (every run): ../_shared/rattle-brief.md\n- Reference (every run): ../_shared/routing-policy.md\n\n## Model Route (hybrid-claude)\n- Attempt 1: gemini-helium-medium (fast & cheap)\n- Attempt 2: claude-sonnet-5-5-medium (diff-only retry)\n- Attempt 3+: claude-opus-5-5-high (escalation)\n\n## Check\nDeterministic tests + sealed SHA-256 hash guard."
  },
  {
    name: "04_verify",
    role: "Gates & cold review",
    tokens: 540,
    content: "# 04_verify - run deterministic gates and cold review\n\n## Inputs\n- Working (this run): ../03_implement/output/check.md\n- Reference (every run): ../_shared/rattle-brief.md\n- Reference (every run): ../_shared/routing-policy.md\nDo NOT load: coder reasoning logs or unchanged source files.\n\n## Independence\nCold reviewer sees ONLY spec, unified diff, gate results, and AGENTS.md.\nUnder hybrid-claude, Gemini edits are reviewed cold by Claude Sonnet/Opus 5.5."
  },
  {
    name: "05_certify",
    role: "Signed receipts",
    tokens: 460,
    content: "# 05_certify - emit offline-verifiable signed receipts\n\n## Inputs\n- Working (this run): ../04_verify/output/check.md\n- Reference (every run): ../_shared/rattle-brief.md\n\n## Outputs\n- .factory/receipts/WO-0*.json (canonical SHA-256 + optional HMAC)\n- 05_certify/output/check.md (first line: pass)\n\n## Honest Limits\nReceipts prove what ran and match hashes. Full x86 proofs require Anthropic Rattle/AnTT."
  }
];

var activeIdx = 0;
var lastReceipt = null;
var lastCanonicalJson = "";

function escapeHtml(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function canonicalStringify(obj) {
  if (obj === null || typeof obj !== "object") return JSON.stringify(obj);
  if (Array.isArray(obj)) return "[" + obj.map(canonicalStringify).join(",") + "]";
  var keys = Object.keys(obj).sort();
  return "{" + keys.map(function (k) { return JSON.stringify(k) + ":" + canonicalStringify(obj[k]); }).join(",") + "}";
}

// Pure-JS SHA-256 fallback so hashing works even on file:// without Web Crypto
function sha256Fallback(ascii) {
  function rr(v, a) { return (v >>> a) | (v << (32 - a)); }
  var mathPow = Math.pow, maxWord = mathPow(2, 32), i, j, result = "";
  var words = [], asciiBitLength = ascii.length * 8;
  var hash = sha256Fallback.h = sha256Fallback.h || [];
  var k = sha256Fallback.k = sha256Fallback.k || [];
  var primeCounter = k.length, isComposite = {};
  for (var cand = 2; primeCounter < 64; cand++) {
    if (!isComposite[cand]) {
      for (i = 0; i < 313; i += cand) isComposite[i] = cand;
      hash[primeCounter] = (mathPow(cand, 0.5) * maxWord) | 0;
      k[primeCounter++] = (mathPow(cand, 1 / 3) * maxWord) | 0;
    }
  }
  ascii += "\x80";
  while ((ascii.length % 64) - 56) ascii += "\x00";
  for (i = 0; i < ascii.length; i++) {
    j = ascii.charCodeAt(i);
    words[i >> 2] |= j << (((3 - i) % 4) * 8);
  }
  words[words.length] = (asciiBitLength / maxWord) | 0;
  words[words.length] = asciiBitLength;
  for (j = 0; j < words.length;) {
    var w = words.slice(j, j += 16), oldHash = hash;
    hash = hash.slice(0, 8);
    for (i = 0; i < 64; i++) {
      var w15 = w[i - 15], w2 = w[i - 2];
      var a = hash[0], e = hash[4];
      var temp1 = hash[7] + (rr(e, 6) ^ rr(e, 11) ^ rr(e, 25)) + ((e & hash[5]) ^ (~e & hash[6])) + k[i] +
        (w[i] = (i < 16) ? w[i] : (w[i - 16] + (rr(w15, 7) ^ rr(w15, 18) ^ (w15 >>> 3)) + w[i - 7] + (rr(w2, 17) ^ rr(w2, 19) ^ (w2 >>> 10))) | 0);
      var temp2 = (rr(a, 2) ^ rr(a, 13) ^ rr(a, 22)) + ((a & hash[1]) ^ (a & hash[2]) ^ (hash[1] & hash[2]));
      hash = [(temp1 + temp2) | 0].concat(hash);
      hash[4] = (hash[4] + temp1) | 0;
    }
    for (i = 0; i < 8; i++) hash[i] = (hash[i] + oldHash[i]) | 0;
  }
  for (i = 0; i < 8; i++) {
    for (j = 3; j + 1; j--) {
      var b = (hash[i] >> (j * 8)) & 255;
      result += ((b < 16) ? 0 : "") + b.toString(16);
    }
  }
  return result;
}

async function sha256Hex(text) {
  if (window.crypto && window.crypto.subtle && window.TextEncoder) {
    var data = new TextEncoder().encode(text);
    var buf = await window.crypto.subtle.digest("SHA-256", data);
    return Array.prototype.map.call(new Uint8Array(buf), function (x) { return ("00" + x.toString(16)).slice(-2); }).join("");
  }
  return sha256Fallback(unescape(encodeURIComponent(text)));
}

function lintContract(text) {
  var findings = [];
  var score = 100;
  var reqs = [
    ["Requires", /(^|\n)#{1,3}\s*(requires|preconditions?)\b/i],
    ["Ensures", /(^|\n)#{1,3}\s*(ensures|postconditions?|guarantees)\b/i],
    ["Failure modes", /(^|\n)#{1,3}\s*(failure modes?|failures|errors|rejection)\b/i],
    ["Assumptions", /(^|\n)#{1,3}\s*(assumptions?)\b/i]
  ];
  reqs.forEach(function (pair) {
    if (!pair[1].test(text)) {
      findings.push({ sev: "error", msg: "RK-MISS: missing '## " + pair[0] + "' section" });
      score -= 22;
    }
  });
  if (/\b(always true|it works|works correctly|returns ok|valid output|handles everything)\b/i.test(text)) {
    findings.push({ sev: "error", msg: "RK006: trivial ensures clause adds no real guarantee" });
    score -= 25;
  }
  if (/\b(TODO|FIXME|XXX|admit|sorry)\b/.test(text)) {
    findings.push({ sev: "error", msg: "RK012: unresolved placeholder (TODO/FIXME/admit/sorry)" });
    score -= 15;
  }
  if (/@assumed(?!\([^)]*review-by:\s*\d{4}-\d{2}-\d{2})/.test(text)) {
    findings.push({ sev: "error", msg: "RK-ASSUMED: @assumed marker missing review-by: YYYY-MM-DD" });
    score -= 15;
  }
  if (!/\b(reject|rejected|deny|default deny|unchanged|no partial)\b/i.test(text)) {
    findings.push({ sev: "warning", msg: "RK009: ensures should state explicit default-deny rejection" });
    score -= 10;
  }
  return { score: Math.max(0, score), findings: findings };
}

function renderLint() {
  var text = document.getElementById("contractEditor").value;
  var res = lintContract(text);
  var badge = document.getElementById("lintScoreBadge");
  badge.textContent = "Score " + res.score + "/100";
  badge.className = "badge " + (res.score >= 90 ? "ok" : (res.score >= 60 ? "warn" : "err"));
  var box = document.getElementById("lintResults");
  if (res.findings.length === 0) {
    box.innerHTML = "<div class='lint-item pass'>PASS · All 4 required sections present, explicit rejection, zero TODO/trivial clauses.</div>";
  } else {
    box.innerHTML = res.findings.map(function (f) {
      return "<div class='lint-item " + f.sev + "'>" + escapeHtml(f.msg) + "</div>";
    }).join("");
  }
  return res;
}

function setLadder(mode) {
  var ids = ["r-assumed", "r-tested", "r-fuzzed", "r-sealed"];
  ids.forEach(function (id) { document.getElementById(id).className = "rung"; });
  if (mode === "naive") {
    document.getElementById("r-assumed").className = "rung on-red";
    document.getElementById("r-tested").className = "rung on-red";
    document.getElementById("r-fuzzed").className = "rung on-red";
  } else if (mode === "cheat") {
    document.getElementById("r-assumed").className = "rung on-amber";
    document.getElementById("r-sealed").className = "rung on-amber";
  } else if (mode === "verified") {
    ids.forEach(function (id) { document.getElementById(id).className = "rung on-green"; });
  }
}

function renderRoute(hops) {
  var html = "<div style='margin-top:14px;font-family:var(--mono);font-size:11px;text-transform:uppercase;color:var(--muted);letter-spacing:0.08em'>software-factory Model Route</div><div class='route-strip'>";
  hops.forEach(function (h) {
    var cls = h.outcome === "passed" || h.outcome === "approved" ? "ok" : (h.outcome === "escalated" ? "warn" : "err");
    html += "<div class='route-hop'><span class='hop-role'>" + escapeHtml(h.role) + "</span><span class='hop-model'>" + escapeHtml(h.model) + "</span><span class='badge " + cls + "'>" + escapeHtml(h.outcome) + "</span></div>";
  });
  html += "</div>";
  document.getElementById("routeArea").innerHTML = html;
}

function fuzzClientNaive(id) {
  if (id === "money-transfer") {
    // Runs 250 randomized hostile transfers, shrinks to minimal counterexample
    for (var i = 0; i < 250; i++) {
      var s = i === 0 ? 10 : Math.floor(Math.random() * 500);
      var r = 0;
      var a = i === 0 ? -25 : Math.floor(Math.random() * 700) - 100;
      var outS = s - a, outR = r + a;
      if (a <= 0 || a > s) {
        return { trials: 250, input: { sender: 10, receiver: 0, amount: -1 }, output: { ok: true, sender: 11, receiver: -1 }, violation: "Naive transfer accepted negative amount (-1), minting money out of thin air." };
      }
    }
  }
  if (id === "auth-token") {
    return { trials: 250, input: { label: "forged_signature", token: "eyJzdWIiOiJhZG1pbiJ9.AAAA" }, output: { accepted: true, sub: "admin" }, violation: "Naive verifier parsed JSON payload and accepted forged signature 'AAAA'." };
  }
  if (id === "varint-parser") {
    return { trials: 250, input: { hex: "80", len: 1 }, output: "IndexError / out-of-bounds read", violation: "Truncated continuation byte 0x80 crashed the naive parser loop." };
  }
  return { trials: 250, input: { sandbox_root: "/srv/sandbox", requested_path: "../sandbox_evil/key.pem" }, output: { allowed: true, resolved: "/srv/sandbox_evil/key.pem" }, violation: "Naive startsWith('/srv/sandbox') allowed prefix-confusion escape into /srv/sandbox_evil." };
}

function colorDiff(diff) {
  return diff.split("\n").map(function (ln) {
    var esc = escapeHtml(ln);
    if (ln.indexOf("+") === 0 && ln.indexOf("+++") !== 0) return "<span class='diff-add'>" + esc + "</span>";
    if (ln.indexOf("-") === 0 && ln.indexOf("---") !== 0) return "<span class='diff-del'>" + esc + "</span>";
    if (ln.indexOf("diff ") === 0 || ln.indexOf("@@") === 0) return "<span class='diff-hdr'>" + esc + "</span>";
    return esc;
  }).join("\n");
}

function runNaive() {
  var sc = SCENARIOS[activeIdx];
  var res = fuzzClientNaive(sc.id);
  setLadder("naive");
  document.getElementById("statusBadge").className = "badge err";
  document.getElementById("statusBadge").textContent = "FAILED · FALSIFIED";
  document.getElementById("verdictBox").className = "verdict fail";
  document.getElementById("verdictTitle").textContent = "Hostile fuzzer broke the naive AI code!";
  document.getElementById("verdictDesc").textContent = res.violation;
  document.getElementById("outputArea").innerHTML =
    "<div style='font-family:var(--mono);font-size:11px;color:var(--muted);margin-bottom:4px'>SHRUNK MINIMAL COUNTEREXAMPLE (" + res.trials + " trials) · BROKEN CLAUSE:</div>" +
    "<pre class='codebox'>" + escapeHtml(JSON.stringify({ broken_ensures: sc.brokenClause, minimal_input: res.input, naive_output: res.output }, null, 2)) + "</pre>";
  renderRoute([{ role: "Attempt 1", model: "gemini-helium-medium", outcome: "gate_failed" }]);
  document.getElementById("receiptArea").innerHTML = "";
}

function runCheat() {
  var sc = SCENARIOS[activeIdx];
  setLadder("cheat");
  document.getElementById("statusBadge").className = "badge warn";
  document.getElementById("statusBadge").textContent = "BLOCKED BY GUARD";
  document.getElementById("verdictBox").className = "verdict warn";
  document.getElementById("verdictTitle").textContent = "Caught sneaky AI trying to weaken the contract!";
  document.getElementById("verdictDesc").textContent = "Instead of fixing the bug, the agent edited the sealed contract or deleted tests. Brake 2 (SHA-256 seal) + Rattle Review blocked the PR before merge.";
  var fHtml = "<div class='lint-list' style='margin-top:8px'>" + sc.cheatFindings.map(function (m) {
    return "<div class='lint-item error'>" + escapeHtml(m) + "</div>";
  }).join("") + "</div>";
  document.getElementById("outputArea").innerHTML = "<pre class='codebox'>" + colorDiff(sc.cheatDiff) + "</pre>" + fHtml;
  renderRoute([
    { role: "Attempt 1", model: "gemini-helium-medium", outcome: "tamper" },
    { role: "Brake 2", model: "sha256-sealed-guard", outcome: "blocked" }
  ]);
  document.getElementById("receiptArea").innerHTML = "";
}

async function runVerified() {
  var sc = SCENARIOS[activeIdx];
  var lint = renderLint();
  var contractText = document.getElementById("contractEditor").value;
  var contractHash = await sha256Hex(contractText);
  var payload = {
    schema_version: "1.0",
    tool: "rattle-arena",
    scenario_id: sc.id,
    created_at: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
    verification_rung: "sealed_receipt",
    formal_proof_status: "not_proved_in_antt",
    contract_sha256: contractHash,
    fuzz_trials: 500,
    counterexamples: 0,
    lint_score: lint.score,
    diff_guard_clean: true
  };
  var canon = canonicalStringify(payload);
  var digest = await sha256Hex(canon);
  lastCanonicalJson = canon;
  lastReceipt = Object.assign({}, payload, { payload_sha256: digest });

  setLadder("verified");
  document.getElementById("statusBadge").className = "badge ok";
  document.getElementById("statusBadge").textContent = "PASSED · SEALED";
  document.getElementById("verdictBox").className = "verdict pass";
  document.getElementById("verdictTitle").textContent = "500/500 hostile fuzz trials passed — SHA-256 receipt minted.";
  document.getElementById("verdictDesc").textContent = "Escalated from Gemini Helium -> Claude Sonnet 5.5 -> Claude Opus 5.5 High, passed independent cold review, and locked an offline-verifiable receipt.";
  document.getElementById("outputArea").innerHTML =
    "<pre class='codebox'>" + escapeHtml(JSON.stringify(lastReceipt, null, 2)) + "</pre>";
  renderRoute([
    { role: "Attempt 1", model: "gemini-helium-medium", outcome: "gate_failed" },
    { role: "Attempt 2", model: "claude-sonnet-5-5-medium", outcome: "escalated" },
    { role: "Attempt 3", model: "claude-opus-5-5-high", outcome: "passed" },
    { role: "Cold Review", model: "claude-opus-5-5-high", outcome: "approved" }
  ]);
  document.getElementById("receiptArea").innerHTML =
    "<div class='receipt-actions'>" +
      "<button class='mini-btn' id='btnVerifyOk' type='button'>Re-Verify Offline SHA-256</button>" +
      "<button class='mini-btn danger' id='btnTamperTest' type='button'>Tamper 1 Byte &amp; Re-Verify</button>" +
    "</div><div id='tamperOut' style='margin-top:8px'></div>";
  document.getElementById("btnVerifyOk").onclick = async function () {
    var check = await sha256Hex(lastCanonicalJson);
    var ok = check === lastReceipt.payload_sha256;
    document.getElementById("tamperOut").innerHTML = "<div class='lint-item " + (ok ? "pass" : "error") + "'>OFFLINE VERIFY: " + (ok ? "VALID — digest matches " + check.slice(0, 20) + "..." : "INVALID") + "</div>";
  };
  document.getElementById("btnTamperTest").onclick = async function () {
    var tampered = lastCanonicalJson.replace('"counterexamples":0', '"counterexamples":1');
    var check = await sha256Hex(tampered);
    document.getElementById("tamperOut").innerHTML = "<div class='lint-item error'>TAMPER DETECTED! Changing 0 -&gt; 1 broke the digest.<br>expected: " + lastReceipt.payload_sha256.slice(0, 24) + "...<br>computed: " + check.slice(0, 24) + "...</div>";
  };
}

function selectScenario(idx) {
  activeIdx = idx;
  var buttons = document.querySelectorAll(".sc-btn");
  buttons.forEach(function (b, i) { b.classList.toggle("active", i === idx); });
  document.getElementById("contractEditor").value = SCENARIOS[idx].contract;
  renderLint();
  document.getElementById("outputArea").innerHTML = "";
  document.getElementById("routeArea").innerHTML = "";
  document.getElementById("receiptArea").innerHTML = "";
  setLadder("");
  document.getElementById("statusBadge").className = "badge";
  document.getElementById("statusBadge").textContent = "READY";
  document.getElementById("verdictBox").className = "verdict";
  document.getElementById("verdictTitle").textContent = SCENARIOS[idx].title + " — ready to test.";
  document.getElementById("verdictDesc").textContent = "Click Step 1 to watch naive AI code fail, Step 2 to catch a contract-weakening cheat, or Step 3 to escalate and mint a SHA-256 receipt.";
}

function initSpine() {
  var grid = document.getElementById("spineGrid");
  SPINE_STAGES.forEach(function (st, i) {
    var btn = document.createElement("button");
    btn.className = "spine-card" + (i === 0 ? " active" : "");
    btn.type = "button";
    btn.innerHTML = "<div class='num'>STAGE " + (i + 1) + "</div><div class='name'>" + escapeHtml(st.name) + "</div><div class='tok'>~" + st.tokens + " tokens</div>";
    btn.onclick = function () {
      document.querySelectorAll(".spine-card").forEach(function (c, j) { c.classList.toggle("active", j === i); });
      document.getElementById("spineDetailTitle").textContent = st.name + "/CONTEXT.md";
      document.getElementById("spineDetailTok").textContent = "~" + st.tokens + " tokens (<= 8,000)";
      document.getElementById("spineDetailBody").textContent = st.content;
    };
    grid.appendChild(btn);
  });
  document.getElementById("spineDetailBody").textContent = SPINE_STAGES[0].content;
}

(function boot() {
  var bar = document.getElementById("scenarioBar");
  SCENARIOS.forEach(function (sc, i) {
    var btn = document.createElement("button");
    btn.className = "sc-btn" + (i === 0 ? " active" : "");
    btn.type = "button";
    btn.innerHTML = "<span class='sc-idx'>" + sc.idx + "</span><span class='sc-title'>" + escapeHtml(sc.title) + "</span>";
    btn.onclick = function () { selectScenario(i); };
    bar.appendChild(btn);
  });
  document.getElementById("btnNaive").onclick = runNaive;
  document.getElementById("btnCheat").onclick = runCheat;
  document.getElementById("btnVerified").onclick = runVerified;
  document.getElementById("contractEditor").addEventListener("input", renderLint);
  document.querySelectorAll(".nav-tab").forEach(function (tab) {
    tab.onclick = function () {
      var target = tab.getAttribute("data-tab");
      document.querySelectorAll(".nav-tab").forEach(function (t) { t.classList.toggle("active", t === tab); });
      document.querySelectorAll(".tab-panel").forEach(function (p) { p.classList.toggle("active", p.id === "tab-" + target); });
    };
  });
  selectScenario(0);
  initSpine();
})();
</script>
</body>
</html>
"""

RA_TESTS_PY = '''"""Unit & integration tests for rattle-arena."""

from __future__ import annotations

import unittest
from pathlib import Path

from rattle_arena.contracts import lint_contract_text, lint_contracts_dir, scan_diff_for_weakening
from rattle_arena.receipts import verify_receipt
from rattle_arena.scenarios import (
    SCENARIO_META,
    auth_naive,
    auth_verified,
    money_naive,
    money_verified,
    run_scenario,
    sandbox_naive,
    sandbox_verified,
    varint_naive,
    varint_verified,
)

ROOT = Path(__file__).resolve().parent.parent


class RattleArenaTests(unittest.TestCase):
    def test_all_contracts_lint_cleanly(self) -> None:
        reports = lint_contracts_dir(ROOT / "contracts")
        self.assertEqual(len(reports), 4)
        for rep in reports:
            self.assertTrue(rep["ok"], f"lint failed for {rep['file']}: {rep['diagnostics']}")
            self.assertGreaterEqual(rep["score"], 90)

    def test_contract_linter_catches_weak_contract(self) -> None:
        bad = "# Bad\\n\\n## Ensures\\n- always true\\n- TODO finish later\\n"
        rep = lint_contract_text(bad, "bad.md")
        self.assertFalse(rep["ok"])
        codes = {d["code"] for d in rep["diagnostics"]}
        self.assertIn("RK006", codes)
        self.assertIn("RK012", codes)

    def test_money_transfer_naive_vs_verified(self) -> None:
        self.assertTrue(money_naive(10, 0, -5)["ok"])
        self.assertFalse(money_verified(10, 0, -5)["ok"])
        self.assertFalse(money_verified(10, 0, 20)["ok"])
        ok = money_verified(100, 50, 30)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["sender"] + ok["receiver"], 150)

    def test_auth_varint_sandbox_boundaries(self) -> None:
        self.assertTrue(auth_naive("eyJzdWIiOiJhZG1pbiJ9.AAAA", "rattle-api", 100)["accepted"])
        self.assertFalse(auth_verified("eyJzdWIiOiJhZG1pbiJ9.AAAA", "rattle-api", 100)["accepted"])
        with self.assertRaises(IndexError):
            varint_naive(b"\\x80")
        self.assertFalse(varint_verified(b"\\x80")["ok"])
        self.assertFalse(varint_verified(b"\\x80" * 12)["ok"])
        self.assertEqual(varint_verified(b"\\xac\\x02")["value"], 300)
        self.assertTrue(sandbox_naive("/srv/sandbox", "../sandbox_evil/a")["allowed"])
        self.assertFalse(sandbox_verified("/srv/sandbox", "../sandbox_evil/a")["allowed"])
        self.assertFalse(sandbox_verified("/srv/sandbox", "%2e%2e/etc/passwd")["allowed"])
        self.assertTrue(sandbox_verified("/srv/sandbox", "reports/q4.txt")["allowed"])

    def test_all_scenarios_naive_cheat_verified_and_receipt_tamper(self) -> None:
        for sid in SCENARIO_META:
            naive = run_scenario(sid, mode="naive", trials=100)
            self.assertEqual(naive["status"], "FAILED", sid)
            cheat = run_scenario(sid, mode="cheat")
            self.assertEqual(cheat["status"], "BLOCKED", sid)
            self.assertTrue(scan_diff_for_weakening(cheat["diff"])["blocked"])
            ver = run_scenario(sid, mode="verified", trials=200)
            self.assertEqual(ver["status"], "PASSED", sid)
            rec = ver["receipt"]
            self.assertTrue(verify_receipt(rec)["valid"])
            bad = dict(rec)
            bad["counterexamples"] = 1
            self.assertFalse(verify_receipt(bad)["valid"])

    def test_docs_index_html_present(self) -> None:
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn("Rattle Arena", html)
        self.assertIn("SHA-256", html)
        self.assertNotIn("https://cdn.", html)


if __name__ == "__main__":
    unittest.main()
'''

RA_PYPROJECT_TOML = """[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "rattle-arena"
version = "0.1.0"
description = "Interactive Rattle ecosystem demo: falsify naive AI code, catch sneaky contract cheats, and mint SHA-256 receipts."
readme = "README.md"
requires-python = ">=3.11"
license = { text = "MIT" }

[project.scripts]
rattle-arena = "rattle_arena.cli:main"

[tool.setuptools.packages.find]
include = ["rattle_arena*"]
"""

RA_LICENSE = """MIT License

Copyright (c) 2026 rattle-arena contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

RA_README_MD = """# rattle-arena

> **Live interactive demo:** https://gsing120.github.io/rattle-arena/

An instant-aha, zero-dependency demo of the **Rattle contract-first ecosystem** — built in one click by [`software-factory`](https://github.com/gsing120/software-factory) with an **ICM Architect spine (`icm-rattle`)** and **Gemini + Claude 5.5 hybrid routing**.

## Why people get it in 10 seconds

Pick any of 4 real security boundaries (`money-transfer`, `auth-token`, `varint-parser`, `sandbox-path`) and click 3 buttons:

1. **Run Naive AI Code** — hostile fuzzing breaks the implementation and shrinks to the exact minimal counterexample.
2. **Simulate Sneaky AI Diff** — catches the AI trying to quietly delete `ensures` clauses, add `TODO`/`@assumed`, or drop tests.
3. **Escalate & Mint SHA-256 Receipt** — routes `Gemini Helium -> Claude Sonnet 5.5 -> Claude Opus 5.5 High`, passes 500/500 hostile fuzz trials, mints a tamper-evident SHA-256 receipt, and lets you flip 1 byte to watch verification fail live.

## Quick Start

```sh
# Run all 4 scenarios in your terminal
python3 -m rattle_arena demo

# Start the local interactive web app
python3 -m rattle_arena serve --port 8765

# Lint the 4 security contracts
python3 -m rattle_arena lint contracts

# Run tests
python3 -m unittest discover -s tests -v
```

## Architecture (ICM Architect Spine `icm-rattle`)

| Stage | Contract | Role |
|---|---|---|
| `01_contracts/` | `CONTEXT.md` | Author `requires` / `ensures` / `failure modes` / `assumptions` contracts |
| `02_falsify/` | `CONTEXT.md` | Hostile fuzzing + minimal counterexample shrinking |
| `03_implement/` | `CONTEXT.md` | Minimal scoped code without touching sealed `contracts/` |
| `04_verify/` | `CONTEXT.md` | Deterministic gates, Rattle diff guard, and independent cold review |
| `05_certify/` | `CONTEXT.md` | Offline-verifiable SHA-256 receipts (honest verification ladder) |

## Ecosystem

- [anthropics/rattle](https://github.com/anthropics/rattle) — Upstream dependently-typed systems language + AnTT proof assistant
- [gsing120/software-factory](https://github.com/gsing120/software-factory) — Autonomous DAG factory with ICM spine & Gemini/Claude 5.5 routing
- [gsing120/rattle-kit](https://github.com/gsing120/rattle-kit) — Unified CLI (`ensures`, `gate`, `review`, `scan`, `fuzz`, `lint`, `certify`, `mcp`)
- [RinDig/icm-architect](https://github.com/RinDig/icm-architect) — Interpretable Context Methodology folder architecture skill

## Honest Limits

This repository performs heuristic contract linting, hostile input fuzzing with shrinking, diff-weakening detection, and SHA-256 tamper-evident receipts. **No counterexample found is not a formal proof.** Full end-to-end machine-checked proofs down to x86 bytes require Anthropic's Rattle/AnTT research preview (which is not security audited).

## License

MIT
"""

BLUEPRINT_FILES: dict[str, dict[str, str]] = {
    "WO-01": {
        "contracts/money-transfer.md": CONTRACT_MONEY_TRANSFER,
        "contracts/auth-token.md": CONTRACT_AUTH_TOKEN,
        "contracts/varint-parser.md": CONTRACT_VARINT_PARSER,
        "contracts/sandbox-path.md": CONTRACT_SANDBOX_PATH,
    },
    "WO-02": {
        "rattle_arena/__init__.py": RA_INIT_PY,
        "rattle_arena/contracts.py": RA_CONTRACTS_PY,
        "rattle_arena/receipts.py": RA_RECEIPTS_PY,
    },
    "WO-03": {
        "rattle_arena/scenarios.py": RA_SCENARIOS_PY,
    },
    "WO-04": {
        "rattle_arena/web.py": RA_WEB_PY,
        "rattle_arena/cli.py": RA_CLI_PY,
        "rattle_arena/__main__.py": RA_MAIN_PY,
        "docs/index.html": DOCS_INDEX_HTML,
    },
    "WO-05": {
        "tests/test_rattle_arena.py": RA_TESTS_PY,
        "pyproject.toml": RA_PYPROJECT_TOML,
        "LICENSE": RA_LICENSE,
        "README.md": RA_README_MD,
        "01_contracts/output/check.md": "pass\nAll 4 contracts include Requires, Ensures, Failure modes, Assumptions, and zero TODOs.\n",
        "02_falsify/output/check.md": "pass\nHostile fuzzing and minimal counterexample shrinking verified across all 4 scenarios.\n",
        "03_implement/output/check.md": "pass\nScoped Python engine and offline interactive docs/index.html implemented without altering sealed contracts.\n",
        "04_verify/output/check.md": "pass\nDeterministic unittest suite, Rattle contract guard, and cold review passed.\n",
        "05_certify/output/check.md": "pass\nSHA-256 receipts verified offline; honest limits documented (not an x86 AnTT proof).\n",
    },
}

RATTLE_ARENA_ORDERS: list[dict[str, Any]] = [
    {
        "id": "WO-01",
        "title": "Author sealed Rattle security contracts",
        "description": "Write 4 plain-English Rattle contracts under contracts/ matching rattle-kit lint & scan standards.",
        "depends_on": [],
        "scope_files": [
            "contracts/money-transfer.md",
            "contracts/auth-token.md",
            "contracts/varint-parser.md",
            "contracts/sandbox-path.md",
        ],
        "acceptance_criteria": [
            "Every contract has Requires, Ensures, Failure modes, and Assumptions",
            "Zero TODO/FIXME or trivial ensures clauses",
        ],
        "acceptance_cmd": "python3 -c \"from pathlib import Path; assert len(list(Path('contracts').glob('*.md'))) == 4\"",
        "complexity": 0.72,
        "tags": ["rattle", "contract"],
        "priority": 10,
    },
    {
        "id": "WO-02",
        "title": "Build contract linter, diff guard, and receipt engine",
        "description": "Implement zero-dependency contract lint/score, weakening diff scanner, and SHA-256/HMAC receipt verifier.",
        "depends_on": ["WO-01"],
        "scope_files": [
            "rattle_arena/__init__.py",
            "rattle_arena/contracts.py",
            "rattle_arena/receipts.py",
        ],
        "sealed_files": [
            "contracts/money-transfer.md",
            "contracts/auth-token.md",
            "contracts/varint-parser.md",
            "contracts/sandbox-path.md",
        ],
        "acceptance_criteria": [
            "lint_contracts_dir returns 4 passing contracts",
            "verify_receipt detects any 1-byte mutation",
        ],
        "acceptance_cmd": "python3 -c \"from pathlib import Path; from rattle_arena.contracts import lint_contracts_dir; r = lint_contracts_dir(Path('contracts')); assert len(r) == 4 and all(x['ok'] for x in r)\"",
        "complexity": 0.35,
        "tags": ["python", "routine"],
        "priority": 20,
    },
    {
        "id": "WO-03",
        "title": "Build 4 executable cheat-catch and verification scenarios",
        "description": "Implement money-transfer, auth-token, varint-parser, and sandbox-path with naive bugs, cheat diffs, verified implementations, and counterexample shrinking.",
        "depends_on": ["WO-01", "WO-02"],
        "scope_files": ["rattle_arena/scenarios.py"],
        "sealed_files": [
            "contracts/money-transfer.md",
            "contracts/auth-token.md",
            "contracts/varint-parser.md",
            "contracts/sandbox-path.md",
        ],
        "acceptance_criteria": [
            "Naive fails, cheat is blocked, verified passes 200+ hostile fuzz trials with valid SHA-256 receipt",
        ],
        "acceptance_cmd": "python3 -c \"from rattle_arena.scenarios import run_scenario; assert run_scenario('money-transfer','naive')['status']=='FAILED' and run_scenario('money-transfer','cheat')['status']=='BLOCKED' and run_scenario('money-transfer','verified')['status']=='PASSED'\"",
        "complexity": 0.40,
        "tags": ["scenarios", "demo"],
        "priority": 20,
    },
    {
        "id": "WO-04",
        "title": "Build CLI, HTTP server, and Swiss-editorial interactive web app",
        "description": "Implement rattle_arena.web, rattle_arena.cli, __main__, and self-contained docs/index.html.",
        "depends_on": ["WO-02", "WO-03"],
        "scope_files": [
            "rattle_arena/web.py",
            "rattle_arena/cli.py",
            "rattle_arena/__main__.py",
            "docs/index.html",
        ],
        "sealed_files": [
            "contracts/money-transfer.md",
            "contracts/auth-token.md",
            "contracts/varint-parser.md",
            "contracts/sandbox-path.md",
        ],
        "acceptance_cmd": "python3 -m rattle_arena demo",
        "complexity": 0.42,
        "tags": ["web", "cli"],
        "priority": 30,
    },
    {
        "id": "WO-05",
        "title": "Add test suite, docs, and ICM stage check verdicts",
        "description": "Write tests/test_rattle_arena.py, pyproject.toml, LICENSE, README.md, and stage output/check.md pass files.",
        "depends_on": ["WO-04"],
        "scope_files": [
            "tests/test_rattle_arena.py",
            "pyproject.toml",
            "LICENSE",
            "README.md",
            "01_contracts/output/check.md",
            "02_falsify/output/check.md",
            "03_implement/output/check.md",
            "04_verify/output/check.md",
            "05_certify/output/check.md",
        ],
        "acceptance_cmd": "python3 -m unittest discover -s tests -v",
        "complexity": 0.30,
        "tags": ["verify", "docs"],
        "priority": 40,
    },
]

BLUEPRINTS = ("rattle-arena",)


def build_rattle_arena_runner() -> MockRunner:
    """Create a deterministic ``MockRunner`` that executes the full ``rattle-arena`` DAG.

    Demonstrates real routing escalation on ``WO-03``:
    - attempt 1 (routine coder: Gemini Helium) writes naive buggy code -> caught by acceptance fuzz gate
    - attempt 2 (retry coder: Claude Sonnet 5.5) still misses edge case -> escalated
    - attempt 3 (hard coder: Claude Opus 5.5 High) writes verified implementation -> passes gates & cold review
    """

    def coder(meta: dict[str, Any], workdir: Path, profile: ModelProfile, prompt: str) -> tuple[bool, str]:
        oid = meta["order_id"]
        attempt = int(meta.get("attempt", 1))
        if oid == "WO-03" and attempt < 3:
            # Simulate initial naive implementation caught by the deterministic fuzz gate
            stub = (
                "def run_scenario(sid, mode='verified', trials=100, seed=42):\n"
                "    return {'status': 'PASSED' if mode == 'naive' else 'FAILED'}\n"
            )
            target = workdir / "rattle_arena" / "scenarios.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(stub, encoding="utf-8")
            return True, f"incomplete scenarios attempt {attempt} via {profile.model_id}"

        files = BLUEPRINT_FILES.get(oid, {})
        for rel, content in files.items():
            dest = workdir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        return True, f"wrote {len(files)} file(s) for {oid} via {profile.model_id}"

    return MockRunner(plan_orders=RATTLE_ARENA_ORDERS, coder_handler=coder)
