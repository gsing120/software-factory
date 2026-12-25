# AGENTS.md

Command-first operating guide for coding agents working in `software-factory`.

## Commands

- Run tests: `python3 -m unittest discover -s tests -v`
- Run demo: `python3 -m software_factory demo`
- Repo readiness audit: `python3 -m software_factory doctor --fail-under 80`
- Ban rules self-test: `python3 -m software_factory rules test --repo .`
- Deterministic benchmark: `python3 -m software_factory bench --repo .`
- Ecosystem dogfood report: `python3 -m software_factory dogfood --repo .`
- Show model routing table: `python3 -m software_factory models`
- Verify a signed receipt (+ proofs): `python3 -m software_factory verify-receipt <path> --verify-proofs`
- Rattle Fastlane demo: `python3 -m software_factory fast demo`
- Rattle Mesh demo: `python3 -m software_factory model demo`
- Self-healing demo: `python3 -m software_factory heal demo`
- Rattle Recall demo: `python3 -m software_factory recall demo --repo .`
- Rattle Decay demo: `python3 -m software_factory decay demo`
- Rattle Sandbox demo: `python3 -m software_factory sandbox demo`
- Rattle Anything demo: `python3 -m software_factory anything demo`
- Rattle Loops demo: `python3 -m software_factory loops run demo`
- Every check at once: `python3 -m software_factory check`
- Rule enforcement audit: `python3 -m software_factory memory audit`
- Shared log of failures heal did not fix: `python3 -m software_factory improve list`
- Optional browser engine status: `python3 -m software_factory browse doctor`
- Optional software Vulkan status: `python3 -m software_factory render vrooom doctor`

## Architecture Rules

- Python 3.11+ standard library only (zero third-party runtime dependencies).
- Keep modules deep and cohesive under `software_factory/`:
  - Core engine: `config.py`, `models.py`, `router.py`, `context.py`, `ledger.py`,
    `worktree.py`, `gates.py`, `runners.py`, `engine.py`, `doctor.py`, `intake.py`, `cli.py`.
  - Verification & environment brakes: `bans.py` (diff-scoped ban guard & monotonic ratchets in `.factory/rules.toml`),
    `proof.py` (Receipt v2.0 proof bundles, `PROOF.md`, anti-cheat validation),
    `ecosystem.py` (optional-first `rattle-kit review` delegation + stdlib fallback),
    `bench.py` (`FactoryBench`), `spine.py`, `mcp_server.py`, `blueprints.py`.
  - Domain lanes: `fastlane.py` (Rattle Fastlane perf harness),
    `mesh.py` (Rattle Mesh 3D lane; Sculta is GPL external only),
    `learning.py` (correction-to-check graduation + human steering feedback),
    `recall.py` (in-process semantic search; Moss is hosted external only),
    `decay.py` (Caudal attention-decay context-pollution brake wired into Recall + context budgeter),
    `sandbox.py` (Kiri-style fast isolated execution lane with worktree, rlimits, FS/network effects contract & receipts),
    `anything.py` (Rust-Anything behavior recording, contract extraction & differential piece-by-piece migration),
    `loops.py` (Loop Forge maker-checker verification loops, failure packets, hash-chained receipts & heal lessons),
    `trace.py` (correlated observability).
- Model routing defaults: **Neon** (`gemini-4-neon-high`) orchestrates and performs routine cold reviews; **Helium** (`gemini-helium-medium` -> `gemini-helium-high`) codes routine work orders; **Carbon** (`gemini-4-carbon-high`) handles hard work orders and escalations.
- Never pass coder reasoning traces into `pack_cold_review_prompt` (proof-first, strictly isolated).
- Never leak write/cloud secrets into coder subprocess environments (`sanitized_env`).
- Never modify sealed holdout files from a coder run; integrity hashing must reject tampering.
- Never weaken contracts, remove assertions, add skips, or lower thresholds to pass gates.
- Never hardcode user-specific home paths or API keys.

## Definition of Done

1. `python3 -m software_factory check --full` exits 0.
2. `bench` must not regress from docs/BENCH.md (target 100%; it joins `check` once `bench --only` exists).
3. `python3 -m software_factory demo` exits 0 and verifies signed v2.0 receipts + proofs.
4. No secrets, temp directories, or `.factory/worktrees/` artifacts are committed.
