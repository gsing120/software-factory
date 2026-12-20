# Contract: rattle-loops verified maker-checker agent loops

## Requires
- effects: fs (optional JSON loop spec input, optional receipt export, and `.factory/memory.jsonl` + `.factory/steering-queue.json` lesson persistence when heal integration is attached to a repo), process (optional command-based criterion verification inside bounded subprocesses), net (none)
- Every `LoopSpec` specifies a non-empty `goal`, distinct `maker` and `checker` identities (maker and checker must never share the same role identity), a non-empty `CompletionCriteriaContract` with at least one deterministic `Criterion`, and strictly positive budgets (`max_iterations >= 1`, `max_tokens > 0`, `max_seconds > 0.0`).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.

## Ensures
- Done implies criteria verified: a loop reaches `done = True` and `verdict = "win"` exclusively when `criteria_total > 0`, `criteria_passed == criteria_total`, `criteria_failed == 0`, `checker_approved == True`, `budget_exhausted == False`, `chain_verified == True`, and `receipt_verified == True`.
- Half-done work is never declared done: whenever any completion criterion fails, the checker rejects the iteration regardless of whether the maker claimed completion, emits a structured `FailurePacket` containing every failed criterion ID, failure reason, evidence digest, and remediation guidance, and forces another iteration until proof passes or budget is exhausted.
- Checker verification is strictly independent of maker private reasoning: the checker inspects only the produced artifact, the sealed `CompletionCriteriaContract`, and deterministic criterion evidence, never trusting self-reported maker completion flags.
- Budget bounds are strictly enforced: exhausting `max_iterations`, `max_tokens`, or `max_seconds` without satisfying 100% of criteria terminates with `done = False`, `verdict = "rejected"`, and an explicit incomplete status (`incomplete_max_iterations`, `incomplete_token_budget`, or `incomplete_time_budget`).
- Every iteration appends an immutable link to a SHA-256 cryptographic hash chain (`prev_hash` starting at 64 zero hex digits through `entry_hash = sha256(prev_hash + ":" + payload_sha256)` to `chain_head`), bound into an offline-verifiable canonical SHA-256 (and optional HMAC-SHA256) `LoopReceipt` checked in constant time via `hmac.compare_digest`.
- Offline receipt verification rejects any tampered payload, broken hash chain link, mismatched `chain_head`, invalid HMAC signature, or forged `done = True` claim on incomplete criteria under default deny.
- Failed loop iterations and exhausted loops integrate with the self-healing lane by recording deduplicated `FailureLesson` entries into `.factory/memory.jsonl` and queuing human steering items in `.factory/steering-queue.json` on loop exhaustion or unrecoverable contract failures.
- The verdict core is specified in Rattle (`rattle-loops/src/lib.rt`) and mirrored by `software_factory/loops.py`.

## Failure modes
- Empty goal, zero completion criteria, non-positive token/time/iteration budget, or identical maker and checker identities: rejected prior to execution with `done = False`, `verdict = "rejected"`, and diagnostic validation errors.
- Maker submits half-done or partial work (even with `claims_done = True`): checker flags `half_done_detected = True`, rejects iteration, builds a `FailurePacket`, records heal lessons, and iterates.
- Token budget, wall-clock time budget, or `max_iterations` exhausted before 100% of criteria pass: loop halts with `done = False`, `verdict = "rejected"`, records exhaustion lesson, and adds a steering queue item.
- Tampered hash chain link, altered iteration count, modified receipt payload, invalid HMAC, or forged `done = True` on partial criteria: `verify_loop_receipt` returns `(False, errors)` and rejects the artifact.

## Assumptions
- Completion criteria verifiers are deterministic functions or bounded local checks whose pass/fail evidence is hashed into each iteration record.
- Maker and checker agents in offline demos run deterministically with zero external LLM calls and zero token spend; real runs plug in any maker/checker callable honoring the same contract.
- @assumed(review-by: 2027-01-20) Rattle `.rt` verdict core is not yet compiled by the research-preview toolchain.
