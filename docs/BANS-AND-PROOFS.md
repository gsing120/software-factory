# Ban Guard, Ecosystem Gates & Signed Proof Bundles

Three environment-level brakes keep autonomous PR volume safe and fast to review
using Python 3.11+ standard library only (zero third-party runtime dependencies).

## 1. Ban Guard & Monotonic Ratchets (`software_factory/bans.py`)

Configured under `[gates]` in `factory.toml` and version-controlled in `.factory/rules.toml`:

- **Diff-scoped by default (`scope = "diff_added"`):** parses unified diff hunks and checks only lines added by the agent—zero legacy noise.
- **Three zero-dependency matchers:**
  - `python_ast`: catches bare `except:` / silent `except ...: pass` (`PY-SILENT-EXCEPT`), `time.sleep()` in tests (`PY-SLEEP-IN-TESTS`), third-party imports (`PY-ZERO-DEP-IMPORT`), and `shell=True` f-strings (`shell_true_fstring`).
  - `comment_audit`: uses Python `tokenize` and a JS/TS/Go/Rust comment lexer so real comments (`# TODO`, `# FIXME`, `# workaround:`, `// hack:`, `# noqa`) are caught while string literals are ignored.
  - `regex`: bans `setTimeout`/`setInterval` (`TS-NO-SET-TIMEOUT`) and `useEffect` (`TS-NO-USE-EFFECT`) in JS/TS plus custom learned rules.
- **Monotonic ratchet (`scope = "repo_ratchet"`):** blocks any newly added violation in the diff AND fails if total repo violations exceed `max_count`. Run `sf rules ratchet` to lock `max_count` downward as legacy debt burns down.
- **Root-cause lint errors:** every violation emits `[RULE_ID] file:line | matched: <snippet> | FIX: <remediation>` so the coder fixes the root cause on retry instead of escalating.

```bash
sf rules init --repo .
sf rules test --repo .
sf rules check --repo . --base main
sf rules ratchet --repo .
```

## 2. Ecosystem Diff-Weakening Gate (`software_factory/ecosystem.py`)

`gates.py` delegates diff-weakening detection to `rattle-kit review` via
`ecosystem.review_diff_weakening()` whenever `rattle-kit` is installed (or
present as a sibling checkout), and falls back to an equivalent zero-dependency
internal scanner otherwise. Both catch:

- `assert-removed`
- `skip-added` (`@unittest.skip`, `@pytest.mark.skip`, `it.skip`, etc.)
- `deleted-test-file`
- `threshold-lowered` (e.g. `coverage_min = 90` -> `40`)
- `contract-removed` / `contract-changed` / `removed-evidence`

Legitimate refactors can supply an explicit written `weakening_allowance` on
the work order, recorded in the audit output. A person sets it: the engine
drops any allowance the planner writes.

## 3. Signed Proof Bundles & Proof-First Cold Review (`software_factory/proof.py`)

Before worktree cleanup, `FactoryEngine` runs any `order.proof_cmds` (passing
`$SF_PROOF_DIR`) and harvests behavioral evidence into `.factory/proofs/<order-id>/`:

- `PROOF.md`: 1-screen human-scannable Proof Card (gates, artifact SHA-256 table, symbol delta, embedded screenshots/SVGs, offline verify command).
- `manifest.json`: machine-readable artifact index.
- `gates/*.log` & `gates/ban_guard.json`: bounded gate logs (<= 64 KB) and ratchet status.
- `artifacts/`: `test-summary.json`, `diff-summary.json`, optional `fastlane-receipt.json`, `mesh-preview.svg` (pure-Python orthographic wireframe), and validated `$SF_PROOF_DIR` screenshots/videos/transcripts.
- **Anti-cheat validation:** rejects 0-byte files, verifies magic bytes for PNG/JPEG/WebP/WebM, checks `<svg` markup and valid JSON.
- **Receipt v2.0:** binds every `ProofArtifact` SHA-256 into `payload_sha256` (and optional HMAC-SHA256). Verify offline with:

```bash
sf proof show WO-01 --repo .
sf verify-receipt .factory/receipts/WO-01.json --verify-proofs
```

## Principle: move it out of agent judgment (Lauren Tan)
Use the codebase to move decisions out of agent judgment: types, bans,
contracts, deterministic checks, custom CLIs. It saves tokens, it is more
effective, and you get velocity and quality at the same time. Every prompt
paragraph that could be a check is a bug. Audit: grep prompts for judgment
words (should, prefer, try to) and convert each to a gate, ban, or tool.
