# Contract: rattle-anything behavior-recorded differential migration

## Requires
- effects: fs (read-only on target Python module during recording; optional output JSON for recordings and migration session state; scaffold writes only contracts/rattle-anything.md and rattle-anything/)
- Target is a local Python module with at least one top-level function and a deterministic workload (workload_calls, workload_fn, or workload_script).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.
- Analyze and migrate only codebases you have legal rights to inspect and rewrite.

## Ensures
- Behavior recording inspects top-level functions via Python AST, computes intra-module call graph edges and leaf-first topological migration order, and snapshots JSON-safe input arguments prior to invocation so in-place mutations cannot corrupt recorded inputs.
- Both normal return values and raised exception classes are recorded deterministically with input/output SHA-256 digests and re-raised transparently to callers.
- Default deny rejects missing modules, syntax errors, zero-function modules, and zero-trace workloads with verdict="rejected" and diagnostic reasons.
- Contract extraction generates a clean-room Rattle behavioral contract (Requires, Ensures, Failure modes, Assumptions) and a starter `.rt` skeleton verified against rattle_contract_guard.
- Differential piece verification replays every recorded trace for a target piece against a candidate implementation; `counted=True` and `verdict="win"` occur exclusively when `traces_total > 0`, `traces_matched == traces_total`, `mismatches == 0`, and offline receipt verification passes.
- MigrationSession increments `pieces_migrated` exclusively on 100% differential match; rejected candidates never increment migration progress.
- Every recording, contract, differential verification, and migration session emits an offline-verifiable canonical SHA-256 (and optional HMAC-SHA256) receipt checked in constant time via `hmac.compare_digest`.
- The verdict core is specified in Rattle (`rattle-anything/src/lib.rt`) and mirrored by the Python harness.

## Failure modes
- Missing module path, syntax error, module import failure, zero top-level functions, or zero recorded traces: returns `verdict="rejected"` with explicit diagnostic reasons and a verifiable receipt.
- Attempting contract extraction or session initialization from a rejected or unverified recording: raises `ValueError`.
- Even a single return-value mismatch, unexpected exception, missing exception, or wrong exception class during differential replay: returns `counted=False` and `verdict="rejected"` with exact per-trace mismatch details (`call_id`, `args`, `kwargs`, `expected`, `actual`).
- Tampered trace payload, modified receipt digest, or invalid HMAC signature: `verify_recording_receipt` returns `(False, errors)` and blocks downstream contract extraction or verification.

## Assumptions
- Recorded workloads exercise the representative normal, boundary, and error paths of each migrated piece.
- Floating-point outputs allow bounded tolerance (`1e-9`) while integers, strings, booleans, lists, and dictionaries require exact semantic equality.
- @assumed(review-by: 2027-01-20) Rattle `.rt` verdict core is not yet compiled by the research-preview toolchain.
