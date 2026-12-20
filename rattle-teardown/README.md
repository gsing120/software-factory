# rattle-teardown

Clean-room feature dissection, Rattle contract extraction, and factory rebuild work-order lane (`sf teardown analyze|contract|rebuild|demo|plan`).

- Zero third-party dependencies (Python 3.11+ stdlib only).
- Maps entry points, files, symbols, call graph edges (Python AST + JS/TS regex), data flow, and external dependencies with offline-verifiable SHA-256 receipts.
- **License & IP Rule**: Analyze only code you have legal rights to inspect. Perform a clean-room rebuild from the extracted Rattle contract; never copy proprietary source code.
