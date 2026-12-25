"""Run-level cryptographic attestation, Merkle manifests, DSSE wiring, and universal offline receipt verification.

Unifies verification across all factory receipt formats (Receipt v1/v2, DSSE
in-toto PAE envelopes, Factory Run Manifests, Rattle Loops, Rattle Oneshot,
Spatial Receipts, Gear Train Receipts, Fastlane, Shield, Sandbox, Decay, Recall,
Browse, Scene, Teardown, Anything, and Split-Conformal checker gates).

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import FactoryConfig
from .dsse import (
    RECEIPT_PAYLOAD_TYPE,
    attest_receipt,
    verify_receipt_attestation,
)
from .gates import verify_receipt_data, verify_receipt_file
from .ids import HmacKey, key_text
from .ledger import EVENT_CHAIN_GENESIS, FactoryLedger
from .models import FactoryState, utc_now_iso
from .proof import verify_proof_artifacts

JsonValue = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"

RUN_MANIFEST_SCHEMA_VERSION = "1.0"
RUN_MANIFEST_KIND = "factory-run-manifest"


def _canonical_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(data: Any) -> str:
    return _sha256_bytes(_canonical_bytes(data))


def merkle_root(leaves: Sequence[tuple[str, str]]) -> str:
    """Compute a domain-separated SHA-256 binary Merkle root over ``(id, digest)`` leaves."""
    if not leaves:
        return EVENT_CHAIN_GENESIS
    ordered = sorted((str(item_id), str(digest)) for item_id, digest in leaves)
    level = [
        _sha256_bytes(b"leaf:" + _canonical_bytes([item_id, digest]))
        for item_id, digest in ordered
    ]
    while len(level) > 1:
        nxt: list[str] = []
        for idx in range(0, len(level), 2):
            left = level[idx]
            right = level[idx + 1] if idx + 1 < len(level) else left
            nxt.append(_sha256_bytes(b"node:" + left.encode("ascii") + b":" + right.encode("ascii")))
        level = nxt
    return level[0]


def config_digest(config: FactoryConfig | None) -> str:
    """Canonical SHA-256 fingerprint of the active FactoryConfig."""
    if config is None:
        return ""
    return _sha256_bytes(config.to_toml().encode("utf-8"))


def _read_order_receipt_digest(receipt_path: str) -> tuple[str, int]:
    if not receipt_path:
        return "", 0
    path = Path(receipt_path)
    if not path.is_file():
        return "", 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "", 0
    if not isinstance(raw, dict):
        return "", 0
    sha = str(raw.get("payload_sha256") or "")
    proofs = raw.get("proofs")
    proof_count = len(proofs) if isinstance(proofs, list) else 0
    return sha, proof_count


def build_run_manifest(
    state: FactoryState,
    ledger: FactoryLedger,
    *,
    config: FactoryConfig | None = None,
    signing_key: str | None = None,
) -> dict[str, Any]:
    """Build a canonical offline-verifiable run manifest binding all orders and the event chain."""
    chain_ok, _chain_errors, chain_head = ledger.verify_event_chain()
    events = ledger.load_events()
    order_entries: list[dict[str, Any]] = []
    merkle_leaves: list[tuple[str, str]] = []

    for order in sorted(state.orders, key=lambda o: o.id):
        receipt_sha, proof_count = _read_order_receipt_digest(order.receipt_path)
        receipt_rel = ""
        if order.receipt_path:
            try:
                receipt_rel = Path(order.receipt_path).resolve().relative_to(Path(state.repo_root).resolve()).as_posix()
            except ValueError:
                receipt_rel = order.receipt_path
        entry = {
            "id": order.id,
            "title": order.title,
            "status": order.status,
            "depends_on": list(order.depends_on),
            "branch": order.branch,
            "commit_sha": order.commit_sha,
            "merge_sha": order.merge_sha,
            "assigned_tier": order.assigned_tier,
            "attempts": len(order.attempts),
            "receipt_path": receipt_rel,
            "receipt_sha256": receipt_sha,
            "proof_count": proof_count,
        }
        order_entries.append(entry)
        leaf_val = receipt_sha if receipt_sha else f"status:{order.status}:{order.commit_sha}"
        merkle_leaves.append((order.id, leaf_val))

    summary = {
        "total_orders": len(order_entries),
        "done_orders": sum(1 for o in order_entries if o["status"] == "done"),
        "failed_orders": sum(1 for o in order_entries if o["status"] == "failed"),
        "blocked_orders": sum(1 for o in order_entries if o["status"] == "blocked"),
        "pending_orders": sum(1 for o in order_entries if o["status"] == "pending"),
    }

    payload: dict[str, Any] = {
        "schema_version": RUN_MANIFEST_SCHEMA_VERSION,
        "kind": RUN_MANIFEST_KIND,
        "generated_at": utc_now_iso(),
        "run_id": state.run_id,
        "repo_root": state.repo_root,
        "base_branch": state.base_branch,
        "mode": state.mode,
        "status": state.status,
        "error": state.error,
        "config_sha256": config_digest(config),
        "event_count": len(events),
        "event_chain_genesis": EVENT_CHAIN_GENESIS,
        "event_chain_head": chain_head,
        "event_chain_verified": chain_ok,
        "orders_merkle_root": merkle_root(merkle_leaves),
        "orders": order_entries,
        "summary": summary,
        "total_usage": state.recompute_usage().to_dict(),
    }

    canonical = _canonical_bytes(payload)
    result = dict(payload)
    result["payload_sha256"] = _sha256_bytes(canonical)
    key = os.environ.get("SF_RECEIPT_KEY", "") if signing_key is None else signing_key
    if key:
        result["signature_hmac_sha256"] = hmac.new(
            key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    return result


def write_run_manifest(
    ledger: FactoryLedger,
    state: FactoryState,
    *,
    config: FactoryConfig | None = None,
    signing_key: str | None = None,
    keyid: str = "software-factory",
    write_dsse: bool | None = None,
) -> tuple[Path, Path | None]:
    """Persist the run manifest JSON and optional DSSE attestation envelope."""
    key = os.environ.get("SF_RECEIPT_KEY", "") if signing_key is None else signing_key
    manifest = build_run_manifest(state, ledger, config=config, signing_key=key)
    manifests_dir = ledger.factory_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / f"run-{state.run_id}.manifest.json"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)

    should_dsse = bool(key) if write_dsse is None else bool(write_dsse)
    dsse_path: Path | None = None
    if should_dsse:
        if not key:
            raise ValueError("write_dsse=True requires a non-empty signing_key or SF_RECEIPT_KEY")
        envelope = attest_receipt(
            manifest,
            key.encode("utf-8"),
            keyid=keyid,
            subject_name=f"run-{state.run_id}",
        )
        dsse_path = manifests_dir / f"run-{state.run_id}.manifest.dsse.json"
        dsse_tmp = dsse_path.with_suffix(".json.tmp")
        dsse_tmp.write_text(json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(dsse_tmp, dsse_path)

    return manifest_path, dsse_path


def verify_run_manifest(
    data: Mapping[str, Any],
    *,
    signing_key: str = "",
    repo_root: Path | None = None,
    verify_orders: bool = False,
    verify_proofs: bool = False,
) -> tuple[bool, list[str]]:
    """Verify a Factory Run Manifest offline, recomputing Merkle root and summary."""
    errors: list[str] = []
    if not isinstance(data, Mapping):
        return False, ["run manifest must be a JSON object"]
    if data.get("kind") != RUN_MANIFEST_KIND:
        errors.append(f"unexpected manifest kind: {data.get('kind')!r}")

    ok_sig, sig_errors = verify_receipt_data(dict(data), signing_key=signing_key)
    if not ok_sig:
        errors.extend(sig_errors)

    orders = data.get("orders")
    if not isinstance(orders, list):
        return False, errors + ["manifest missing orders list"]

    leaves: list[tuple[str, str]] = []
    for item in orders:
        if not isinstance(item, Mapping):
            errors.append("manifest order entry is not an object")
            continue
        oid = str(item.get("id", ""))
        rsha = str(item.get("receipt_sha256", ""))
        status = str(item.get("status", ""))
        csha = str(item.get("commit_sha", ""))
        leaf_val = rsha if rsha else f"status:{status}:{csha}"
        leaves.append((oid, leaf_val))

    expected_merkle = merkle_root(leaves)
    recorded_merkle = str(data.get("orders_merkle_root", ""))
    if not hmac.compare_digest(expected_merkle, recorded_merkle):
        errors.append(
            f"orders_merkle_root mismatch: expected {expected_merkle}, recorded {recorded_merkle}"
        )

    expected_summary = {
        "total_orders": len(orders),
        "done_orders": sum(1 for o in orders if isinstance(o, Mapping) and o.get("status") == "done"),
        "failed_orders": sum(1 for o in orders if isinstance(o, Mapping) and o.get("status") == "failed"),
        "blocked_orders": sum(1 for o in orders if isinstance(o, Mapping) and o.get("status") == "blocked"),
        "pending_orders": sum(1 for o in orders if isinstance(o, Mapping) and o.get("status") == "pending"),
    }
    if data.get("summary") != expected_summary:
        errors.append(f"summary mismatch: expected {expected_summary}, recorded {data.get('summary')}")

    if data.get("event_chain_genesis") != EVENT_CHAIN_GENESIS:
        errors.append("event_chain_genesis is not 64 zero hex digits")

    if verify_orders:
        base_root = Path(repo_root).resolve() if repo_root is not None else Path(str(data.get("repo_root", "."))).resolve()
        ledger = FactoryLedger(base_root / ".factory")
        chain_ok, chain_errs, actual_head = ledger.verify_event_chain()
        if not chain_ok:
            errors.extend(f"event_chain: {e}" for e in chain_errs)
        recorded_head = str(data.get("event_chain_head", ""))
        if recorded_head and not hmac.compare_digest(actual_head, recorded_head):
            errors.append(
                f"event_chain_head mismatch on disk: manifest={recorded_head[:16]}... disk={actual_head[:16]}..."
            )

        for item in orders:
            if not isinstance(item, Mapping):
                continue
            rpath_raw = str(item.get("receipt_path") or "")
            expected_rsha = str(item.get("receipt_sha256") or "")
            if not rpath_raw:
                if item.get("status") == "done":
                    errors.append(f"order {item.get('id')}: done order missing receipt_path")
                continue
            candidate = Path(rpath_raw)
            if not candidate.is_absolute():
                candidate = (base_root / candidate).resolve()
            ok_ord, ord_errs = verify_receipt_file(
                candidate,
                signing_key=signing_key,
                verify_proofs=verify_proofs,
            )
            if not ok_ord:
                errors.extend(f"order {item.get('id')}: {e}" for e in ord_errs)
                continue
            raw_ord = json.loads(candidate.read_text(encoding="utf-8"))
            actual_rsha = str(raw_ord.get("payload_sha256") or "")
            if expected_rsha and not hmac.compare_digest(actual_rsha, expected_rsha):
                errors.append(
                    f"order {item.get('id')}: receipt_sha256 mismatch against manifest"
                )

    return len(errors) == 0, errors


def attest_receipt_file(
    receipt_path: Path,
    out_path: Path,
    *,
    signing_key: str,
    keyid: str = "software-factory",
) -> dict[str, Any]:
    """Wrap any JSON receipt file into a DSSE PAE attestation envelope."""
    if not signing_key:
        raise ValueError("signing_key must be non-empty for DSSE attestation")
    src = Path(receipt_path).resolve()
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("receipt root must be a JSON object")
    envelope = attest_receipt(
        data,
        signing_key.encode("utf-8"),
        keyid=keyid,
        subject_name=src.name,
    )
    dst = Path(out_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return envelope


def _verify_conformal_receipt(data: Mapping[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    recorded_sha = data.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        return False, ["missing or malformed receipt_sha256"]
    body = {k: v for k, v in data.items() if k != "receipt_sha256"}
    expected_sha = _sha256_json(body)
    if not hmac.compare_digest(recorded_sha, expected_sha):
        errors.append("conformal receipt_sha256 mismatch")

    cal = data.get("calibration")
    if not isinstance(cal, Mapping):
        return False, errors + ["missing calibration object"]

    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or math.isnan(float(score)):
        errors.append("invalid conformal score")
        return False, errors

    is_inf = bool(cal.get("threshold_is_inf", False))
    threshold = math.inf if is_inf else cal.get("threshold")
    if not is_inf and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))):
        errors.append("invalid calibration threshold")
        return False, errors

    expected_accept = float(score) <= float(threshold)
    if bool(data.get("accepted")) != expected_accept:
        errors.append(
            f"conformal accepted={data.get('accepted')} contradicts score={score} vs threshold={threshold}"
        )
    expected_decision = "accept" if expected_accept else "reject"
    if data.get("decision") != expected_decision:
        errors.append(f"conformal decision={data.get('decision')!r} != {expected_decision!r}")
    return len(errors) == 0, errors


def detect_receipt_kind(data: Mapping[str, Any]) -> str:
    """Identify the schema kind of any software-factory receipt or attestation envelope."""
    if not isinstance(data, Mapping):
        return "unknown"

    if (
        isinstance(data.get("payloadType"), str)
        and isinstance(data.get("payload"), str)
        and isinstance(data.get("signatures"), list)
    ):
        return "dsse-attestation"

    kind = str(data.get("kind") or "")
    if kind == RUN_MANIFEST_KIND:
        return RUN_MANIFEST_KIND
    if kind == "rattle-loops":
        return "rattle-loops"
    if kind in ("oneshot-run", "oneshot-plan"):
        return "rattle-oneshot"

    tool = str(data.get("tool") or "")
    if tool == "spatial-receipts":
        return "spatial-receipts"
    if tool == "gear-train":
        return "gear-train"
    if tool == "rattle-fastlane":
        return "rattle-fastlane"
    if tool == "rattle-shield":
        return "rattle-shield"
    if tool == "rattle-sandbox":
        return "rattle-sandbox"
    if tool == "rattle-recall":
        return "rattle-recall"
    if tool == "rattle-browse":
        return "rattle-browse"
    if tool == "rattle-scene":
        return "rattle-scene"
    if tool == "rattle-anything":
        return "rattle-anything"

    payload = data.get("payload")
    if isinstance(payload, Mapping):
        if payload.get("schema_version") == "rattle-decay-1.0" or data.get("schema_version") == "rattle-decay-1.0":
            return "rattle-decay"
        if "completeness_bps" in payload and "copied_source_lines" in payload:
            return "teardown-completeness"
        if payload.get("tool") == "rattle-sandbox":
            return "rattle-sandbox"

    if data.get("schema_version") == "rattle-decay-1.0":
        return "rattle-decay"

    nested = data.get("receipt")
    if isinstance(nested, Mapping):
        nested_kind = detect_receipt_kind(nested)
        if nested_kind != "unknown":
            return f"wrapped:{nested_kind}"

    if "work_order_id" in data and "payload_sha256" in data:
        return "factory-receipt"

    if (
        "checker" in data
        and isinstance(data.get("calibration"), Mapping)
        and "receipt_sha256" in data
    ):
        return "conformal-checker"

    return "unknown"


def verify_any_receipt(
    data: Mapping[str, Any],
    *,
    signing_key: str = "",
    receipt_path: Path | None = None,
    repo_root: Path | None = None,
    verify_proofs: bool = False,
    verify_orders: bool = False,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Verify any software-factory receipt or DSSE envelope offline.

    Fails closed on unrecognized schemas or tampered payloads/signatures/chains.
    ``authenticated`` is true only when a key was given and its signature
    matched. Without a key, ``valid`` means "not altered since it was hashed",
    which anyone can arrange: it does not say who wrote the receipt.
    """
    res = _judge_receipt(
        data, HmacKey(signing_key) if signing_key else None, receipt_path, repo_root, workdir,
        verify_proofs=verify_proofs, verify_orders=verify_orders,
    )
    return {**res, "authenticated": bool(res["valid"] and signing_key)}


def _judge_receipt(
    data: Mapping[str, JsonValue], signer: HmacKey | None, receipt_path: Path | None, repo_root: Path | None,
    workdir: Path | None, *, verify_proofs: bool, verify_orders: bool,
) -> dict[str, JsonValue]:
    signing_key = key_text(signer)
    kind = detect_receipt_kind(data)
    errors: list[str] = []
    inner_kind: str = ""

    if kind == "dsse-attestation":
        if not signing_key:
            return {
                "valid": False,
                "kind": kind,
                "errors": ["DSSE attestation verification requires a non-empty signing_key (or SF_RECEIPT_KEY)"],
            }
        try:
            inner = verify_receipt_attestation(data, signing_key.encode("utf-8"))
        except (ValueError, TypeError) as exc:
            return {"valid": False, "kind": kind, "errors": [f"DSSE verification failed: {exc}"]}
        # The envelope's signature already covers a conformal receipt, which has none of its own.
        inner_key = "" if detect_receipt_kind(inner) == "conformal-checker" else signing_key
        inner_res = verify_any_receipt(
            inner,
            signing_key=inner_key,
            receipt_path=receipt_path,
            repo_root=repo_root,
            verify_proofs=verify_proofs,
            verify_orders=verify_orders,
            workdir=workdir,
        )
        inner_kind = str(inner_res.get("kind") or "")
        return {
            "valid": bool(inner_res["valid"]),
            "kind": kind,
            "inner_kind": inner_kind,
            "payload_type": data.get("payloadType", RECEIPT_PAYLOAD_TYPE),
            "errors": list(inner_res.get("errors") or []),
        }

    if kind.startswith("wrapped:"):
        inner_obj = data.get("receipt")
        if isinstance(inner_obj, Mapping):
            sub_kind = kind.split(":", 1)[1]
            if sub_kind == "rattle-anything":
                from .anything import verify_recording_receipt
                ok, errs = verify_recording_receipt(dict(data), receipt_key=signing_key)
                return {"valid": ok, "kind": sub_kind, "errors": errs}
            loose = sorted(str(k) for k in data if k != "receipt")
            if loose:
                return {
                    "valid": False,
                    "kind": sub_kind,
                    "errors": [f"fields outside the receipt are not covered by it: {', '.join(loose)}. "
                               "Verify the `receipt` object on its own"],
                }
            res = verify_any_receipt(
                inner_obj,
                signing_key=signing_key,
                receipt_path=receipt_path,
                repo_root=repo_root,
                verify_proofs=verify_proofs,
                verify_orders=verify_orders,
                workdir=workdir,
            )
            return res

    if kind == RUN_MANIFEST_KIND:
        ok, errs = verify_run_manifest(
            data,
            signing_key=signing_key,
            repo_root=repo_root,
            verify_orders=verify_orders,
            verify_proofs=verify_proofs,
        )
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "factory-receipt":
        ok, errs = verify_receipt_data(dict(data), signing_key=signing_key)
        if verify_proofs and receipt_path is not None:
            proof_errs = verify_proof_artifacts(dict(data), Path(receipt_path))
            if proof_errs:
                errs.extend(proof_errs)
                ok = False
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-loops":
        from .loops import verify_loop_receipt
        ok, errs = verify_loop_receipt(dict(data), key=signing_key or None)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-oneshot":
        from .oneshot import verify_oneshot_receipt
        ok, errs = verify_oneshot_receipt(dict(data), signing_key=signing_key, workdir=workdir)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "spatial-receipts":
        from .spatial_receipts import verify_spatial_receipt
        ok, errs = verify_spatial_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "gear-train":
        from .assembly import verify_train_receipt
        ok, errs = verify_train_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-fastlane":
        from .fastlane import verify_fastlane_receipt
        ok, errs = verify_fastlane_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-shield":
        from .shield import verify_shield_receipt
        ok, errs = verify_shield_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-sandbox":
        from .sandbox import verify_sandbox_receipt
        ok, errs = verify_sandbox_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-decay":
        from .decay import verify_decay_receipt
        ok, errs = verify_decay_receipt(dict(data), key=signing_key or None)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-recall":
        from .recall import verify_recall_receipt
        ok, errs = verify_recall_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-browse":
        from .browse import verify_page_receipt
        ok, errs = verify_page_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-scene":
        from .scene import verify_scene_receipt
        ok, errs = verify_scene_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "rattle-anything":
        from .anything import verify_recording_receipt
        ok, errs = verify_recording_receipt(dict(data), receipt_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "teardown-completeness":
        from .teardown import verify_teardown_receipt
        ok, errs = verify_teardown_receipt(dict(data), signing_key=signing_key)
        return {"valid": ok, "kind": kind, "errors": errs}

    if kind == "conformal-checker":
        ok, errs = _verify_conformal_receipt(data)
        if signing_key:
            ok, errs = False, [*errs, "conformal receipts carry no signature of their own: sign one with `sf attest`"]
        return {"valid": ok, "kind": kind, "errors": errs}

    errors.append("unrecognized receipt or attestation schema (fail-closed)")
    return {"valid": False, "kind": "unknown", "errors": errors}


def verify_any_receipt_file(
    path: Path,
    *,
    signing_key: str = "",
    repo_root: Path | None = None,
    verify_proofs: bool = False,
    verify_orders: bool = False,
    workdir: Path | None = None,
) -> dict[str, Any]:
    """Load a JSON receipt or DSSE envelope from disk and verify it offline."""
    target = Path(path)
    if not target.is_file():
        return {"valid": False, "kind": "unknown", "path": str(target), "errors": [f"receipt file not found: {target}"]}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "kind": "unknown", "path": str(target), "errors": [f"invalid JSON: {exc}"]}
    if not isinstance(raw, dict):
        return {"valid": False, "kind": "unknown", "path": str(target), "errors": ["receipt root must be a JSON object"]}
    res = verify_any_receipt(
        raw,
        signing_key=signing_key,
        receipt_path=target,
        repo_root=repo_root,
        verify_proofs=verify_proofs,
        verify_orders=verify_orders,
        workdir=workdir,
    )
    res["path"] = str(target)
    return res
