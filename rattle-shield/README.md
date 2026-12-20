# rattle-shield

Deterministic securitymaxxing SAST lane of software-factory (`sf shield scan|verify|demo`), written around a Rattle contract.

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Covers 5 vulnerability classes: `xss`, `upload`, `webhook`, `secret`, `authz`.
- Produces root-cause fixes and offline-verifiable SHA-256 / HMAC-SHA256 receipts.
