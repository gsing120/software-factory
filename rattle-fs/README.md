# rattle-fs

Shared workspace filesystem for agents (`software_factory/rattle_fs.py`), written around a Rattle contract. Independent clean-room implementation inspired by the Compound-style idea; no public Compound repo/licence was found and no code was copied.

- One workspace every agent sees: content-addressed SHA-256 chunk store (dedupe across files/versions) split from a versioned metadata ledger with history and rollback.
- Live change feed with subscriptions and catch-up polling; range/streaming reads fetch only the chunks they touch.
- Agent leases with expiry, optimistic-concurrency conflict detection, 3-way text merge, snapshot/restore.
- Mount-like local sync directory transferring only unseen chunks, plus ephemeral worker checkout/commit/discard.
- Zero third-party dependencies (Python 3.11+ stdlib only) with canonical SHA-256 / HMAC-SHA256 receipts. Governed by `contracts/rattle-fs.md` and `rattle-fs/src/lib.rt`.
