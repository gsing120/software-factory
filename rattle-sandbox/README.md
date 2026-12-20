# rattle-sandbox

Kiri-inspired fast isolated execution lane for autonomous coder runs and verification tasks (`sf sandbox run|demo|scaffold`).

- **Zero third-party dependencies**: Python 3.11+ standard library only.
- **Multi-layer isolation**:
  - Ephemeral detached git worktrees or clean file snapshots (host repo is never mutated).
  - Active runtime `EffectsContract` via `sys.addaudithook` (`sitecustomize.py` + persistent warm worker) blocking unauthorized network, filesystem, allowlist, symlink-escape, and sealed-file effects.
  - OS `resource.setrlimit` (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_DATA`, `RLIMIT_AS`), process-group timeout termination, Rule-of-Two `sanitized_env`, and optional unprivileged Linux `unshare -U -r -n` network namespaces.
- **Fast warm dispatch**: `WarmSandboxPool` keeps an isolated worker ready over private pipes for sub-millisecond per-task dispatch with per-run workspaces and signed SHA-256 receipts.
- **Verdict core**: Written in Rattle (`src/lib.rt`), governed by `contracts/rattle-sandbox.md`, and mirrored by `software_factory/sandbox.py`.
