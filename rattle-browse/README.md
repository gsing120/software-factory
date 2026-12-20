# rattle-browse

Headless agent browser lane of `software-factory`, written around a Rattle contract (`contracts/rattle-browse.md`) and Rattle verdict core (`rattle-browse/src/lib.rt`).

Inspired by Obscura (Apache-2.0 Rust headless agent browser); independent MIT implementation built on Python 3.11+ standard library only with zero third-party runtime dependencies and zero copied code.

## Guarantees

- Default-deny scheme and SSRF brakes (blocks cloud metadata, loopback, link-local, and private IPs unless `allow_private_hosts=True`).
- Prompt-injection defense stripping hidden DOM subtrees and recording structured `injection_alerts`.
- XSS link quarantine (`blocked_links`) and form/CSRF inspection.
- Offline-verifiable canonical SHA-256 / HMAC-SHA256 proof receipt per page.
