# rattle-anything

Behavior-recorded, contract-extracted, piece-by-piece differentially-verified legacy migration lane (`sf anything record|contract|verify|demo|scaffold`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Records real execution traces (pre-call deep-copied inputs, outputs, exact exception classes, AST call graph, and leaf-first topological order) with offline-verifiable SHA-256/HMAC receipts.
- Extracts clean-room Rattle contracts + starter `.rt` skeletons validated by `rattle_contract_guard`.
- Enforces mandatory 100% differential match per migrated piece: even a single trace mismatch rejects the candidate (`counted=False`) and never increments migration progress.
