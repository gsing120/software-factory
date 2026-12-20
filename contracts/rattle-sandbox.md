# Contract: rattle-sandbox fast isolated execution lane

## Requires
- effects: fs (ephemeral git worktrees or isolated workspace snapshots only; host working tree is never mutated), process (rlimit-bounded child or warm worker), net (default-deny unless explicitly granted)
- Command or Python payload is non-empty and paired with validated ResourceLimits (positive cpu_seconds, memory_mb, max_file_bytes, wall_timeout_s; max_open_files >= 16).
- EffectsContract specifies a recognized filesystem mode (none, workspace, allowlist), network mode (none, localhost, allow), and env_policy (sanitized, minimal).
- Implementation uses Python 3.11+ standard library only with zero third-party runtime dependencies.

## Ensures
- Every sandboxed execution strips write, cloud, and signing secrets from the child environment (Rule-of-Two sanitization via sanitized_env) and clears proxy variables under network="none".
- Active runtime effects enforcement via sys.addaudithook (injected sitecustomize.py and warm worker hook) blocks forbidden network calls, filesystem writes outside the isolated workspace or allowlist, symlink escapes, and sealed-file mutations.
- Pre-run and post-run SHA-256 workspace manifests deterministically record created, modified, and deleted files and reject unauthorized mutations or sealed-file tampering.
- Process-group wall-clock timeouts and OS resource limits (RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_NOFILE, RLIMIT_DATA, RLIMIT_AS) bound runaway executions with zero leaked processes or temp directories.
- Every sandbox run emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified in constant time via hmac.compare_digest; tampered receipts are rejected under default deny.
- WarmSandboxPool executes isolated Python coder verification tasks with identical outputs and at least 2.0x median speedup over cold workspace-copy subprocess execution.
- The verdict core is written in Rattle (rattle-sandbox/src/lib.rt) and mirrored by the Python harness.

## Failure modes
- Unknown filesystem/network/env_policy mode or non-positive resource limit: rejected prior to execution with verdict="rejected" and diagnostic reasons.
- Outbound network call under network="none" or non-localhost call under network="localhost": blocked with PermissionError, recorded in effects_violations, and rejected.
- Filesystem write under filesystem="none", write outside workspace or write_allowlist, symlink escape, or sealed-file mutation: blocked and rejected with verdict="rejected".
- Wall-clock timeout expiration: process group is terminated via SIGKILL, timed_out=True, exit_code=124, verdict="rejected".
- Receipt digest or HMAC signature mismatch: verify_sandbox_receipt returns (False, errors) and rejects the artifact.

## Assumptions
- Python audit hooks enforce runtime effects for Python workloads; non-Python binaries rely on OS rlimits, sanitized env, optional Linux unshare network namespaces, isolated worktrees, and post-run SHA-256 manifest verification.
- Unprivileged Linux user/network namespaces (unshare -U -r -n) are probed gracefully and used when host kernel policy permits.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
