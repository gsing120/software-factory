# rattle-decay

Caudal attention-decay context-pollution prevention for the factory (`sf decay demo|status|prune|budget`), written around a Rattle contract.

- Exponential half-life decay + logarithmic frequency reinforcement keeps active frequent topics sharp.
- Stale tangential threads decay out of Recall ranking and the context budgeter before active topics are truncated.
- Pinned and protected sections (`priority >= 100`) are never evicted.
- Zero third-party dependencies (Python 3.11+ stdlib only) with canonical SHA-256 / HMAC-SHA256 receipts.
