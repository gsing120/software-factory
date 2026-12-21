"""DSSE-style attestation envelopes (clean-room, stdlib only).

Concept adapted from in-toto's DSSE (Dead Simple Signing Envelope,
Apache-2.0 project): a payload and its type are bound together by signing
the Pre-Auth-Encoding (PAE) ``DSSEv1 <len(type)> <type> <len(payload)>
<payload>`` so a signature can never be replayed against a different
payload type or a truncated payload.  No in-toto code is used or copied.

Deviation, stated plainly: upstream DSSE normally carries asymmetric
signatures.  Here the signature is HMAC-SHA256 with a caller-supplied key
(never hardcoded, never defaulted), which is the right trust shape for a
single-operator factory verifying its own receipts offline.  Anyone holding
the key can forge, so this is tamper-evidence inside one trust boundary,
not third-party non-repudiation.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from typing import Any, Mapping

__all__ = [
    "RECEIPT_PAYLOAD_TYPE",
    "attest_receipt",
    "decode_payload",
    "pae",
    "sign_envelope",
    "verify_and_extract",
    "verify_envelope",
    "verify_receipt_attestation",
]

RECEIPT_PAYLOAD_TYPE = "application/vnd.software-factory.receipt+json"
_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
_PREDICATE_TYPE = "https://software-factory.local/receipt/v1"


def _require_key(key: bytes) -> bytes:
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise TypeError("signing key must be bytes supplied by the caller")
    material = bytes(key)
    if not material:
        raise ValueError("signing key must not be empty")
    return material


def _payload_bytes(payload: bytes | bytearray | memoryview | str | Mapping[str, Any] | list) -> bytes:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if isinstance(payload, str):
        return payload.encode("utf-8")
    if isinstance(payload, (Mapping, list)):
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raise TypeError(f"payload must be bytes, str, mapping, or list, got {type(payload).__name__}")


def pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE Pre-Auth-Encoding of ``payload`` under ``payload_type``."""
    type_bytes = str(payload_type).encode("utf-8")
    if not type_bytes:
        raise ValueError("payload_type must not be empty")
    body = _payload_bytes(payload)
    return (
        b"DSSEv1 "
        + str(len(type_bytes)).encode("ascii")
        + b" "
        + type_bytes
        + b" "
        + str(len(body)).encode("ascii")
        + b" "
        + body
    )


def _signature(payload_type: str, payload: bytes, key: bytes) -> bytes:
    return hmac.new(key, pae(payload_type, payload), hashlib.sha256).digest()


def sign_envelope(
    payload: bytes | str | Mapping[str, Any] | list,
    key: bytes,
    *,
    payload_type: str = "application/json",
    keyid: str = "",
) -> dict[str, Any]:
    """Wrap ``payload`` in a DSSE-shaped envelope signed with ``key``."""
    material = _require_key(key)
    body = _payload_bytes(payload)
    sig = _signature(str(payload_type), body, material)
    return {
        "payloadType": str(payload_type),
        "payload": base64.b64encode(body).decode("ascii"),
        "signatures": [
            {"keyid": str(keyid), "sig": base64.b64encode(sig).decode("ascii")}
        ],
    }


def _decode_b64(value: Any, field: str) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"envelope field {field!r} must be a base64 string")
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise ValueError(f"envelope field {field!r} is not valid base64") from exc


def verify_and_extract(
    envelope: Mapping[str, Any],
    key: bytes,
    *,
    expected_payload_type: str | None = None,
) -> bytes:
    """Verify ``envelope`` against ``key`` and return the raw payload bytes.

    Raises ``ValueError`` on any structural problem, payload-type mismatch,
    or signature mismatch.  Comparison is constant-time.
    """
    material = _require_key(key)
    if not isinstance(envelope, Mapping):
        raise ValueError("envelope must be a mapping")
    payload_type = envelope.get("payloadType")
    if not isinstance(payload_type, str) or not payload_type:
        raise ValueError("envelope is missing a payloadType")
    if expected_payload_type is not None and payload_type != expected_payload_type:
        raise ValueError(
            f"payloadType {payload_type!r} != expected {expected_payload_type!r}"
        )
    body = _decode_b64(envelope.get("payload"), "payload")
    signatures = envelope.get("signatures")
    if not isinstance(signatures, list) or not signatures:
        raise ValueError("envelope carries no signatures")
    expected = _signature(payload_type, body, material)
    for entry in signatures:
        if not isinstance(entry, Mapping):
            continue
        try:
            candidate = _decode_b64(entry.get("sig"), "sig")
        except ValueError:
            continue
        if hmac.compare_digest(candidate, expected):
            return body
    raise ValueError("no signature verifies for this envelope and key")


def verify_envelope(
    envelope: Mapping[str, Any],
    key: bytes,
    *,
    expected_payload_type: str | None = None,
) -> bool:
    """Boolean form of :func:`verify_and_extract` (never raises on bad input)."""
    try:
        verify_and_extract(envelope, key, expected_payload_type=expected_payload_type)
    except (ValueError, TypeError):
        return False
    return True


def decode_payload(
    envelope: Mapping[str, Any],
    key: bytes,
    *,
    expected_payload_type: str | None = None,
) -> Any:
    """Verify, then JSON-decode the payload."""
    body = verify_and_extract(envelope, key, expected_payload_type=expected_payload_type)
    return json.loads(body.decode("utf-8"))


def attest_receipt(
    receipt: Mapping[str, Any],
    key: bytes,
    *,
    keyid: str = "",
    subject_name: str = "receipt",
) -> dict[str, Any]:
    """Attest a factory receipt as an in-toto-Statement-shaped payload.

    The statement's subject digest is the SHA-256 of the receipt's canonical
    JSON, and the receipt itself rides as the predicate, so verification
    both authenticates the envelope and re-checks the subject digest.
    """
    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    statement = {
        "_type": _STATEMENT_TYPE,
        "subject": [
            {
                "name": str(subject_name),
                "digest": {"sha256": hashlib.sha256(canonical).hexdigest()},
            }
        ],
        "predicateType": _PREDICATE_TYPE,
        "predicate": dict(receipt),
    }
    return sign_envelope(statement, key, payload_type=RECEIPT_PAYLOAD_TYPE, keyid=keyid)


def verify_receipt_attestation(envelope: Mapping[str, Any], key: bytes) -> dict[str, Any]:
    """Verify a receipt attestation and return the receipt it carries.

    Raises ``ValueError`` if the envelope, statement shape, or subject
    digest does not check out.
    """
    statement = decode_payload(envelope, key, expected_payload_type=RECEIPT_PAYLOAD_TYPE)
    if not isinstance(statement, dict) or statement.get("_type") != _STATEMENT_TYPE:
        raise ValueError("payload is not an in-toto-shaped statement")
    if statement.get("predicateType") != _PREDICATE_TYPE:
        raise ValueError("statement predicateType is not a factory receipt")
    receipt = statement.get("predicate")
    if not isinstance(receipt, dict):
        raise ValueError("statement predicate is not a receipt object")
    subjects = statement.get("subject")
    if not isinstance(subjects, list) or len(subjects) != 1:
        raise ValueError("statement must carry exactly one subject")
    digest = subjects[0].get("digest", {}) if isinstance(subjects[0], Mapping) else {}
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if digest.get("sha256") != hashlib.sha256(canonical).hexdigest():
        raise ValueError("subject digest does not match the receipt predicate")
    return receipt
