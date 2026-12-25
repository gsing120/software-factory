# software-factory

Open-source, zero-dependency Python 3.11+ autonomous **software factory** synthesizing the best patterns from the [top 20 open-source software factories](docs/TOP-20-FACTORIES.md) and [top agent skills](docs/SKILLS-CATALOG.md).

## Built Around Multi-Family Routing & ICM Architect Spine

- **Three routing presets** (all IDs verified against `agy models`):
  - `antigravity` (default): Gemini **Neon** (`gemini-4-neon-high`) / **Helium** (`gemini-helium-medium` → `high`) / **Carbon** (`gemini-4-carbon-high`) / **Hydrogen** (`gemini-4-hydrogen-low`)
  - `hybrid-claude`: Gemini Neon orchestrator + Helium fast coder → **Claude Sonnet 5.5** retries & cross-family cold review → **Claude Opus 5.5 High** hard/Rattle/contract escalation
  - `claude`: **Claude Sonnet 5.5** + **Claude Opus 5.5** end to end
- **ICM Architect Spine (`icm-rattle`)**: synthesizes [`RinDig/icm-architect`](https://github.com/RinDig/icm-architect) (arXiv:2603.16021) fine-tuned for Rattle (`01_contracts` → `02_falsify` → `03_implement` → `04_verify` → `05_certify`), enforcing ≤ 60-line `AGENTS.md`, vendor pointers (`CLAUDE.md`, `GEMINI.md`), ≤ 8,000-token stage context loads, `output/check.md` gates, and an automated 7-check Walk Test (`sf spine audit`).
- **One-Click Blueprints (`sf build`)**: builds the interactive [`rattle-arena`](https://github.com/gsing120/rattle-arena) killer demo end to end through the real `FactoryEngine` (git worktrees, escalation, Rattle contract guard, sealed hashes, cold review, signed receipts).
- **Rattle Fastlane (`sf fast`)**: contract-first performance optimization harness converted from the Fast Anything workflow and written around Rattle — hotspot scan (12+ languages), `contracts/fast-anything.md`, verdict core in Rattle (`rattle-fastlane/src/lib.rt`), interleaved A/B verification where a win requires byte-identical output, >= 1.10x speedup clear of noise, and memory <= 1.25x. See [docs/FASTLANE-RATTLE.md](docs/FASTLANE-RATTLE.md).
- **Rattle Mesh (`sf model`)**: agent-first 3D modeling lane converted from the Sculta pipe-DSL idea and written around Rattle — one line like `box(4, 2, 0.4) | bevel(0.08)` or `box(3, 2, 1.5) | shell(0.12)` produces a watertight, contract-checked mesh with deterministic STL/OBJ export; CSG routes to the external Sculta engine (GPL-3.0, never bundled). See [docs/MESH-RATTLE.md](docs/MESH-RATTLE.md).
- **Self-Learning, Self-Healing & Correction-to-Check (`sf heal`)**: many agent loops (coder, cold-review, fastlane, mesh, learning), people steering. Failures classify into a fixed heal taxonomy; recurring lessons (`hit_count >= 2`) auto-generate self-tested diff-scoped ban rules in `.factory/rules.toml`, or propose unittest stubs under `.factory/proposed-checks/`; only an enforced check retires the prose from `.factory/LESSONS.md`. Human steering decisions (`sf heal graduate|steer|correct`) feed straight back into executable checks. Verdict core in Rattle (`rattle-heal/src/lib.rt`). See [docs/SELF-HEALING.md](docs/SELF-HEALING.md).
- **Ban Guard & Monotonic Ratchets (`sf rules`)**: diff-scoped AST, comment-lexer (`tokenize` / JS-TS scanner), and regex ban rules loaded from built-in packs and `.factory/rules.toml`. Rejects silent `except`/`pass`, shipped `TODO`/`FIXME` comments, explanatory workaround comments, and `setTimeout`/`useEffect` in JS/TS with root-cause lint messages in <10 ms before tests run. Supports downward `repo_ratchet` burn-down (`sf rules ratchet`). See [docs/BANS-AND-PROOFS.md](docs/BANS-AND-PROOFS.md).
- **Ecosystem Diff-Weakening Gate (`software_factory/ecosystem.py`)**: optional-first delegation to `rattle-kit review` with a zero-dependency internal fallback catching `assert-removed`, `skip-added`, `deleted-test-file`, `threshold-lowered`, and contract/evidence weakening.
- **Hashed Proof Bundles & Proof-First Cold Review (`sf proof`)**: every completed work order harvests verified behavioral proofs (test counts, ban/ratchet status, diff/symbol summary, Fastlane/Mesh stats + SVG wireframes, `$SF_PROOF_DIR` artifacts with magic-byte validation) under `.factory/proofs/<order-id>/` with a 1-screen `PROOF.md` card, bound into **Receipt v2.0** SHA-256 digests (`sf verify-receipt <file> --verify-proofs`). Cold review prompts lead with the Verified Proof Manifest ahead of the diff while remaining strictly isolated from coder traces. See [docs/BANS-AND-PROOFS.md](docs/BANS-AND-PROOFS.md).
- **Rattle Recall (`sf recall`)**: Moss-style semantic search inside the agent runtime, independent implementation, no hosted service or API key. Indexes contracts, docs, lessons, and code; hybrid TF-IDF/trigram/synonym ranking; median query measured under the 10 ms contract budget. Wired into the core: coder prompts, cold review standards, and heal precedents all recall relevant memory automatically. See [docs/RECALL-RATTLE.md](docs/RECALL-RATTLE.md).
- **Rattle Decay (`sf decay`)**: Caudal-inspired context-pollution brake wired into Recall ranking and the context budgeter. Exponential half-life attention decay with logarithmic frequency reinforcement keeps active frequent topics warm while stale one-off threads fall out of prompts (`sf decay demo` proves >75% token savings at equal 100% recall accuracy). Governed by [contracts/rattle-decay.md](contracts/rattle-decay.md) and `rattle-decay/src/lib.rt`, exposed via MCP (`decay_context`).
- **Rattle Sandbox (`sf sandbox`)**: Kiri-inspired fast isolated execution lane for coder runs. Combines ephemeral git worktrees/snapshots, kernel `rlimit` resource caps, Rule-of-Two env sanitization, active `sys.addaudithook` + optional Linux `unshare` network/filesystem effects contracts, warm pre-forked execution (`WarmSandboxPool`), and offline-verifiable SHA-256 receipts per run. Governed by [contracts/rattle-sandbox.md](contracts/rattle-sandbox.md) and `rattle-sandbox/src/lib.rt`, exposed via MCP (`sandbox_run`).
- **Rattle Anything (`sf anything`)**: Rust-Anything-inspired incremental legacy migration lane. Records deterministic function behavior traces (`sf anything record`), extracts clean-room Rattle contracts + leaf-first topological order (`sf anything contract`), and verifies piece-by-piece replacements differentially against every recorded trace before a piece counts (`sf anything verify`, `sf anything demo`). Governed by [contracts/rattle-anything.md](contracts/rattle-anything.md) and `rattle-anything/src/lib.rt`, exposed via MCP (`anything_record`, `anything_verify`).
- **Rattle Loops (`sf loops`)**: Loop Forge-inspired verified maker-checker agent loop lane (clean-room stdlib architecture). Independent checker agents verify maker deliverables strictly against a sealed `CompletionCriteriaContract` under token, wall-clock time, and iteration budgets, rejecting half-done attempts with structured `FailurePacket` feedback until 100% of criteria pass or budget is exhausted. Every iteration links into a SHA-256 hash chain bound into an offline-verifiable `LoopReceipt`, and failed/exhausted iterations feed lessons into the self-healing lane. Governed by [contracts/rattle-loops.md](contracts/rattle-loops.md) and `rattle-loops/src/lib.rt`, exposed via MCP (`loops_demo`).
- **Run-Level Attestation, Transactional Dark Merges & Evolution (`attestation.py`, `planner_sim.py`, `gate_cache.py`, `evolution.py`)**: crash-resumable SHA-256 hash-chained `.factory/events.jsonl` (`sf verify-chain`), Merkle Run Manifests + optional DSSE PAE attestation envelopes (`sf attest`), universal offline verification across 16 receipt formats (`sf verify-receipt`), transactional dark-mode staging branches with rollback and rebase+re-gate recovery (`sf run --transactional`), pre-flight zero-token DAG/budget simulation (`sf simulate`), content-addressed deterministic gate caching + sandboxed gates + wired `AttentionLedger`, and split-conformal gate calibration + GEPA Pareto maker-checker evolution (`sf calibrate`, `sf evolve demo`).

## Features

- **DAG Scheduler & Crash-Resumable Ledger** (`beads` + `SWE-AF` + `superplane`): cycle detection, priority ordering, atomic `state.json`, JSONL event log, file-scope conflict avoidance.
- **Isolated Git Worktrees & Serialized Merge Lock** (`gastown` + `symphony` + `ccpm`): one branch & worktree per work order, clean merge/abort in `dark` mode, draft PR handoff in `light` mode.
- **Rule-of-Two Env Sanitization** (`agentrail-co/software-factory` + `gh-aw`): strips write/cloud credentials from coder subprocesses.
- **Three Brakes**:
  1. Deterministic gates (`ban_guard`, `diff_weakening_guard`, `rattle_contract_guard`, `lint`, `typecheck`, `test`, `acceptance_cmd`)
  2. Sealed pre-implementation holdout hashing (`attractor` + `loki-mode`) — coder tampering fails immediately
  3. Proof-first cold independent reviewer (`vercel-labs/eve-software-factory-template`) — sees the Verified Proof Manifest, spec, targeted diff, gates, and standards (never coder reasoning)
- **Offline-Verifiable Receipts (v2.0) & Proof Bundles**: canonical SHA-256 digest, signed with HMAC-SHA256 only when `SF_RECEIPT_KEY` is set (without it a receipt shows it was not altered, not who wrote it), written to `.factory/receipts/<wo-id>.json`, binding SHA-256 hashes of every harvested proof artifact under `.factory/proofs/<wo-id>/` and its `PROOF.md` card.
- **Token-Efficient Context Packing**: AST repo map, scoped file packing, diff-only retry compression, budget circuit breaker, and deduplicated failure memory (`.factory/memory.jsonl`).
- **Zero Runtime Dependencies**: Python 3.11+ standard library + `git`.

## Quick Start

```sh
pip install -e .

# Inspect routing presets (antigravity | hybrid-claude | claude)
sf models --preset hybrid-claude

# Scaffold & audit an ICM Architect Rattle spine (0-100 Walk Test)
sf spine init --repo /path/to/repo --preset icm-rattle
sf spine audit --repo /path/to/repo --fail-under 100

# One-click build the killer Rattle ecosystem demo app
sf build rattle-arena --out ./rattle-arena --spine icm-rattle --preset hybrid-claude --mode dark

# Rattle Fastlane: prove a speedup under contract (identical output or no win)
sf fast demo
sf fast scan --repo .
sf fast plan --repo .
sf fast verify --repo . --before "python3 slow.py" --after "python3 fast.py"

# Rattle Mesh: agent-first 3D modeling under contract (watertight or no export)
sf model demo
sf model eval 'box(4, 2, 0.4) | bevel(0.08)' --out flange.stl
sf model doctor

# Ban guard & monotonic ratchets (.factory/rules.toml)
sf rules test --repo .
sf rules check --repo .
sf rules ratchet --repo .

# Self-healing factory: lessons, check graduation, steering feedback
sf heal demo
sf heal report --repo .
sf heal promote --repo .
sf heal graduate <lesson-id> --repo .
sf heal steer <item-id> --decision enforce_rule --repo .

# Deterministic brakes benchmark (zero tokens)
sf bench --repo .

# Verify signed Receipt v2.0 + every proof artifact offline, or view PROOF.md
# (signed only when SF_RECEIPT_KEY is set; otherwise the check covers hashes, not authorship)
sf proof show WO-01 --repo /path/to/repo
sf verify-receipt /path/to/repo/.factory/receipts/WO-01.json --verify-proofs

# Semantic search over factory memory, in-process
sf recall demo --repo .
sf recall query "how do lessons get promoted" --repo .

# Rattle Decay: attention-decay context-pollution proof (token savings at equal recall accuracy)
sf decay demo
sf decay status --repo .

# Rattle Sandbox: fast isolated execution with effects contract + per-run receipt
sf sandbox demo
sf sandbox run "python3 -c 'print(1+1)'" --repo . --fs workspace --net none

# Rattle Anything: record legacy module traces, extract contract, differentially verify migration
sf anything demo
sf anything record path/to/legacy.py --calls-file calls.json --out recording.json

# Rattle Loops: maker-checker agent loops (reject half-done work, iterate with failure packet, hash-chained receipts)
sf loops run demo
sf loops verify loop_receipt.json

# Run the zero-token end-to-end demo (real git repo and gates; a mock runner stands in for the models)
sf demo

# Audit any repository's factory readiness (0-100)
sf doctor --repo . --fail-under 80

# Initialize a repo for autonomous runs
sf init --repo /path/to/repo --mode light --runner agy

# Plan a spec into a DAG and run it
sf plan spec.md --repo /path/to/repo
sf run --repo /path/to/repo --resume

# Check status or verify a receipt offline
sf status --repo /path/to/repo
sf verify-receipt /path/to/repo/.factory/receipts/WO-01.json
```

## Codebase as memory

An agent starts every session with an empty head, so a correction that lives only
in prose is easy to lose. Here each written rule is registered against the ban
rule, type, test or policy that enforces it, and the link is resolved again on
every run.

```bash
sf check            # every deterministic check at once, one verdict
sf memory audit     # which written rules does a machine enforce, proven now
```

A check that did not run is never a win, and policy files are judged from the
base commit, so a change cannot loosen the rule that judges it. Details and
limits: [docs/CODEBASE-AS-MEMORY.md](docs/CODEBASE-AS-MEMORY.md).

## CLI Commands

| Command | Purpose |
|---|---|
| `sf init` | Write `factory.toml`, starter `AGENTS.md` (or `--spine icm-rattle`), and `--preset` routing |
| `sf spine init\|audit` | Scaffold an ICM Architect spine (`icm` / `icm-rattle`) or run the 7-check Walk Test (0–100) |
| `sf build <target>` | One-click build a built-in blueprint (`rattle-arena`) or `spec.md` with ICM spine & receipts |
| `sf fast scan\|plan\|verify\|demo` | Rattle Fastlane performance harness: hotspot scan, Rattle contract + `.rt` scaffold, A/B equivalence/noise/memory verdict |
| `sf model eval\|demo\|plan\|doctor` | Rattle Mesh 3D lane: pipe DSL, watertight contract check, STL/OBJ export, Sculta engine routing |
| `sf heal demo\|report\|promote\|graduate\|steer\|correct\|plan` | Self-learning factory: heal taxonomy, auto-graduation to `.factory/rules.toml`, test proposals, steering feedback |
| `sf rules init\|test\|check\|ratchet` | Deterministic diff-scoped ban guard and monotonic ratchets in `.factory/rules.toml` |
| `sf proof show <wo-id>` | Print a work order's 1-screen `PROOF.md` card (or `--json` proof manifest) |
| `sf bench` | Run `FactoryBench` deterministic brakes benchmark (zero tokens; `--write` updates `docs/BENCH.md`) |
| `sf dogfood` | Run optional-first ecosystem tools (`rattle-kit`, `skill-scan`, `agentmd-lint`) on a repo |
| `sf recall query\|bench\|demo\|plan` | In-process semantic search over contracts, docs, lessons, code |
| `sf decay demo\|status\|prune\|plan` | Rattle Decay: attention-decay ranking & context budgeting proving token savings at equal recall accuracy |
| `sf sandbox run\|demo\|doctor\|plan` | Rattle Sandbox: fast isolated worktree execution with resource limits, FS/network effects contract & receipts |
| `sf anything record\|contract\|verify\|demo\|plan` | Rattle Anything: behavior trace recording, contract extraction & differential piece-by-piece migration |
| `sf loops run\|demo\|verify\|plan` | Rattle Loops: maker-checker verification loops with failure packets, hash-chained receipts & heal lessons |
| `sf doctor` | Score repository readiness and determinism 0–100 (plus optional `spine_score`) with actionable fixes |
| `sf check [lint\|types]` | Every deterministic check at once, all findings, one verdict (`--full` adds tests and probes) |
| `sf memory audit\|suggest\|render\|link` | Which written rules a machine enforces, proven on every run |
| `sf improve log\|list\|triage\|apply\|verify` | Shared log of failures self-heal did not fix; repeats become checks ([docs](docs/IMPROVE.md)) |
| `sf browse doctor\|fetch\|bench\|verify` | Static headless browser with receipts; optional Obscura engine for JavaScript pages ([docs](docs/OBSCURA.md)) |
| `sf render vrooom doctor\|bench\|frame` | Optional software-Vulkan lane; reports `absent` when no driver is installed ([docs](docs/VROOOM.md)) |
| `sf models` | Print routing table (`--preset antigravity\|hybrid-claude\|claude`) |
| `sf plan <spec.md>` | Decompose a spec into a validated DAG (`--offline` uses deterministic markdown parser) |
| `sf run` | Execute the autonomous DAG (`--resume`, `--mode light\|dark`, `--transactional`, `--runner agy\|cmd\|mock`) |
| `sf simulate` | Pre-flight zero-token DAG wave, critical-path, scope-conflict, routing, and budget simulator |
| `sf status` | Show DAG status table, routing trace, token/cost totals, and receipt paths |
| `sf verify-receipt <file>` | Universal offline verifier for Receipt v1/v2, Run Manifests, DSSE envelopes, and all lane receipts (`--verify-proofs`, `--verify-orders`) |
| `sf attest <file>` | Wrap any JSON receipt in a signed DSSE PAE attestation envelope |
| `sf verify-chain` | Verify the cryptographic SHA-256 hash chain of `.factory/events.jsonl` offline |
| `sf calibrate fit\|check` | Split-conformal finite-sample calibration and evaluation for checker gates |
| `sf evolve demo` | Run zero-token split-conformal + GEPA Pareto maker-checker evolution proof |
| `sf oneshot` | Rattle Oneshot: problem to parallel cached verified result and receipt (`plan\|run\|verify-receipt\|templates`) |
| `sf showfloor` | Replay a fresh demo run as an offline 3D WebGL2 page driven by a verified planetary gear train |
| `sf issues` | Import labeled GitHub issues (`factory-ready`) as work orders |
| `sf demo` | Run an offline E2E demo of planning, parallel coding, escalation, holdout gate, cold review & receipts. Git and the gates are real; a mock runner plays the models, so its token and cost figures are not measurements |

## Documentation

- [Top 20 Open-Source Software Factories & Synthesis](docs/TOP-20-FACTORIES.md)
- [Skills Catalog (Installed & Rejected)](docs/SKILLS-CATALOG.md)
- [Architecture & Token Economics](docs/ARCHITECTURE.md)
- [Ban Guard, Ecosystem Gates & Proof Bundles](docs/BANS-AND-PROOFS.md)
- [Codebase as Memory](docs/CODEBASE-AS-MEMORY.md)
- [VROOOM optional lane](docs/VROOOM.md)
- [Obscura optional browser engine](docs/OBSCURA.md)
- [FactoryBench Published Numbers](docs/BENCH.md)
- [Rattle Fastlane](docs/FASTLANE-RATTLE.md) · [Rattle Mesh](docs/MESH-RATTLE.md) · [Self-Healing Factory](docs/SELF-HEALING.md) · [Rattle Recall](docs/RECALL-RATTLE.md) · [Rattle Trace](docs/TRACE-RATTLE.md)
- [Contributing](CONTRIBUTING.md)

## Tests

```sh
python3 -m unittest discover -s tests -v
```

Status on Dec 25, 2026, one process per test file on a small shared machine:
1,782 tests, 0 errors, 6 skipped (they need Blender or a denoiser that is not in
the repository). Seven failed. Four were time limits on a busy machine and pass
when run again alone. One was a benchmark test whose workload was too short to
time reliably; it now uses a longer one and passes. Two fail every time here:

- `test_256x256_baker_performance`: the skin bake misses its 0.30 s limit on this
  machine (0.35 s at best).
- `test_pores_survive_the_noise_filter`: the current skin look renders 13.6%
  darker than the old one, and the test allows 12%.

So `sf check --full` does not pass yet. Known gaps in the guards are listed under
Limits in [Codebase as memory](docs/CODEBASE-AS-MEMORY.md).

## GitHub Action

```yaml
- uses: gsing120/software-factory@main
  with:
    command: doctor
    fail-under: "80"
```

## License

MIT
