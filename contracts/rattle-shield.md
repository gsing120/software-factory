# Contract: rattle-shield static security gate

## Requires
- effects: fs (read-only under target path; scaffold writes only contracts/rattle-shield.md and rattle-shield/)
- Target is a local file or directory path with integer fail_under threshold in 0..100.
- Scanner uses Python 3.11+ stdlib only with zero network requests.

## Ensures
- Scanner inspects target files under the bounded fs path using Python 3.11+ stdlib only with zero network requests across all 5 categories: xss (CWE-79), upload (CWE-434/CWE-22), webhook (CWE-345), secret (CWE-798), and authz (CWE-862/CWE-639).
- Score is deterministic: score = max(0, 100 - 25*critical - 15*high - 8*medium), and default deny rejects with verdict="blocked" whenever critical > 0, score < fail_under, or files_scanned == 0.
- Every finding includes rule_id, category, severity, cwe, file, line, snippet, message, and a concrete root_cause_fix without suppressing checks.
- Receipt SHA-256 digests and optional HMAC-SHA256 secret signatures are compared in constant-time (constant time via hmac.compare_digest, never branching on secret bytes); any tampered or missing receipt is rejected with default deny.
- The verdict core is written in Rattle (rattle-shield/src/lib.rt) and enforced by the Python harness on every target path.

## Failure modes
- Missing or unreadable target path, or 0 scannable files: default deny returns verdict="blocked" with score=0.
- Any critical finding or score < fail_under: verdict="blocked" with remediation instructions for every finding.
- Receipt digest or HMAC signature constant-time check mismatch: verify_shield_receipt returns (False, errors) and rejects the receipt.

## Assumptions
- Static AST and pattern analysis provides fast deterministic pre-merge defense and complements runtime testing.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
