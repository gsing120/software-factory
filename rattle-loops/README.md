# rattle-loops

Verified maker-checker agent loops (`sf loops run demo | demo | verify | plan`), governed by `contracts/rattle-loops.md` and `rattle-loops/src/lib.rt`.

- **Maker-Checker Independence**: A maker agent produces artifacts while an independent checker agent verifies every completion criterion in the contract.
- **Never Done on Half Work**: Failed criteria trigger a structured `FailurePacket` fed back to the maker until 100% of criteria pass or token/time/iteration budgets are exhausted.
- **Hash-Chained Receipts**: Every iteration is linked into a SHA-256 hash chain bound into an offline-verifiable receipt (with optional HMAC-SHA256).
- **Self-Healing Integration**: Rejected iterations and exhausted loops emit structured lessons into `.factory/memory.jsonl` and queue human steering items on exhaustion.
