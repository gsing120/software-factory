# Contract: rattle-teardown clean-room feature dissection and rebuild

## Requires
- effects: fs (read-only on target repository during analyze/contract/rebuild; scaffold writes only contracts/rattle-teardown.md and rattle-teardown/)
- Target is a local repository path and a non-empty feature name.
- License and IP compliance: Analyze only code you have legal rights to inspect. Perform a clean-room rebuild from the extracted Rattle contract; never copy proprietary source code.
- Analyzer uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.

## Ensures
- Feature dissection maps entry points, matched files with SHA-256 hashes, symbols, call graph edges (Python AST + JS/TS regex), data flow hops, inferred effects, and external dependencies split into stdlib, third-party, and internal.
- Default deny rejects empty, missing, or unmatched feature analyses with verdict="rejected" and diagnostic reasons.
- Contract extraction generates a clean-room Rattle contract (Requires, Ensures, Failure modes, Assumptions) that passes rattle_contract_guard with zero copied proprietary source lines.
- Rebuild work order emission produces a schema-valid factory WorkOrder JSON payload consumable by sf run --orders with clean-room IP metadata, acceptance criteria, and acceptance_cmd.
- Teardown completeness gate (`audit_teardown_completeness`, `completeness_gate_is_win`) extracts untruncated upstream fine-feature manifests, detects and classifies repository licenses, verifies real normalized shingle overlap (`copied_source_lines == 0` for clean-room/copyleft boundaries), classifies every fine feature as `built`, `partial`, `missing`, or `waived` (with mandatory `reason` + `review_by` date), and rejects under default deny when any required fine feature is missing, completeness falls below `min_completeness_bps`, license compliance fails, or copied lines are detected.
- Every teardown, contract, rebuild, and completeness gate output emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified in constant time via hmac.compare_digest; tampered receipts are rejected under default deny.
- The verdict core is written in Rattle (rattle-teardown/src/lib.rt) and mirrored by the Python harness.

## Failure modes
- Missing repository directory, empty feature name, or zero matched files/symbols/entry points: returns verdict="rejected" with explicit reasons and a verifiable receipt.
- Attempting to extract a contract or emit a rebuild work order from a rejected teardown: raises ValueError.
- Receipt payload digest or HMAC signature mismatch: verify_teardown_receipt returns (False, errors) and rejects the artifact.
- Syntax errors in a target Python file: recorded explicitly without crashing the remaining repository dissection.

## Assumptions
- Static Python AST and JS/TS regex call-graph extraction provides deterministic structural proof and complements dynamic tracing.
- Clean-room rebuilds enforce behavioral equivalence via contracts and tests rather than source copying.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
