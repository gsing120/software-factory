# rattle-teardown

Clean-room feature dissection, Rattle contract extraction, rebuild work-order emission, and hard-blocking teardown completeness gate (`sf teardown analyze|inventory|contract|rebuild|gate|demo|plan`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), contract surface (CLI flags, enums, constants, config schemas), data flow, license classification, clean-room shingle overlap, and fine-feature completeness with offline-verifiable SHA-256 receipts.
- **License & IP Rule**: Analyze only code you have legal rights to inspect. Perform a clean-room rebuild from the extracted Rattle contract; never copy proprietary source code.
