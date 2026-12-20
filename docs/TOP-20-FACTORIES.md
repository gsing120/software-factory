# Top 20 Open-Source Software Factories & Synthesis

Verified against the GitHub API on **2026-12-20** (stars, primary language, license, and description reflect live upstream metadata).

## Top 20 Repositories

| # | Repository | Stars | Lang | License | Core Pattern Synthesized |
|---|---|---|---|---|---|
| 1 | [`obra/superpowers`](https://github.com/obra/superpowers) | 340,968 | Shell | MIT | TDD, git worktree isolation, verification-before-completion |
| 2 | [`github/spec-kit`](https://github.com/github/spec-kit) | 156,303 | Python | MIT | Spec -> plan -> tasks structured decomposition |
| 3 | [`OpenHands/OpenHands`](https://github.com/OpenHands/OpenHands) | 95,909 | TypeScript | MIT | Sandboxed event-sourced agent execution |
| 4 | [`Fission-AI/OpenSpec`](https://github.com/Fission-AI/OpenSpec) | 77,443 | TypeScript | MIT | Delta specs & durable spec archive |
| 5 | [`bmad-code-org/BMAD-METHOD`](https://github.com/bmad-code-org/BMAD-METHOD) | 57,043 | Python | Custom | Right-sized role-specialized planning |
| 6 | [`gastownhall/beads`](https://github.com/gastownhall/beads) | 29,734 | Go | MIT | Git-friendly DAG task ledger surviving restarts |
| 7 | [`openai/symphony`](https://github.com/openai/symphony) | 28,540 | Elixir | Apache-2.0 | Issue polling, per-issue isolated workspaces, bounded concurrency & reconciliation |
| 8 | [`coleam00/Archon`](https://github.com/coleam00/Archon) | 24,161 | TypeScript | MIT | Deterministic workflow harness + explicit verification gates |
| 9 | [`snarktank/ralph`](https://github.com/snarktank/ralph) | 22,495 | TypeScript | MIT | Fresh-context iteration loop per atomic story |
| 10 | [`gastownhall/gastown`](https://github.com/gastownhall/gastown) | 19,156 | Go | MIT | Multi-agent worktree fleet & serialized merge refinery |
| 11 | [`superplanehq/superplane`](https://github.com/superplanehq/superplane) | 10,601 | Go | Custom | Durable workflow stages, retries, approval gates |
| 12 | [`automazeio/ccpm`](https://github.com/automazeio/ccpm) | 8,518 | Shell | MIT | GitHub Issues -> parallel worktree agents -> PRs |
| 13 | [`awslabs/aidlc-workflows`](https://github.com/awslabs/aidlc-workflows) | 6,645 | TypeScript | MIT-0 | Harness-neutral lifecycle & audit evidence |
| 14 | [`github/gh-aw`](https://github.com/github/gh-aw) | 5,869 | Go | MIT | Least-privilege safe-output agentic workflows |
| 15 | [`fabro-sh/fabro`](https://github.com/fabro-sh/fabro) | 2,019 | Rust | MIT | Graph workflows with model routing & git checkpoints |
| 16 | [`open-kitty/spec-kitty`](https://github.com/open-kitty/spec-kitty) | 1,789 | Python | MIT | Git-stored work packages & merge controls |
| 17 | [`strongdm/attractor`](https://github.com/strongdm/attractor) | 1,382 | Docs (NLSpec) | Apache-2.0 | Non-interactive factory agent spec & holdout scenarios |
| 18 | [`vercel-labs/eve-software-factory-template`](https://github.com/vercel-labs/eve-software-factory-template) | 1,224 | TypeScript | MIT | Cold independent reviewer isolated from coder reasoning |
| 19 | [`Agent-Field/SWE-AF`](https://github.com/Agent-Field/SWE-AF) | 1,164 | Go | Apache-2.0 | Dependency-aware DAG parallel coding + bounded CI repair |
| 20 | [`asklokesh/loki-mode`](https://github.com/asklokesh/loki-mode) | 1,138 | TypeScript | Custom | Sealed pre-implementation checks & offline-verifiable signed receipts |

## Notable Mentions & Adjacent Ecosystem

- [`owainlewis/machinist`](https://github.com/owainlewis/machinist) (651★, Go, MIT) — durable event logs, bounded workspaces, retained artifacts.
- [`coleam00/ai-software-factory`](https://github.com/coleam00/ai-software-factory) (592★, Python, MIT) — end-to-end GitHub issue to independently reviewed PR pipeline.
- [`addyosmani/factory`](https://github.com/addyosmani/factory) (468★, Shell, MIT) — reference light-factory operating model for draft PRs.
- [`junhoyeo/contrabass`](https://github.com/junhoyeo/contrabass) (233★, Go, Apache-2.0) — Go implementation of the Symphony pattern.
- [`mosonlab/anneal`](https://github.com/mosonlab/anneal) (203★, TypeScript, MIT) — unattended agent chains with dual reviewers.
- [`mksglu/hatice`](https://github.com/mksglu/hatice) (174★, TypeScript, MIT) — polling orchestrator with retries and reconciliation.
- [`os-factory/har`](https://github.com/os-factory/har) (155★, TypeScript, Apache-2.0) — deterministic verification harness & proof artifacts.
- [`doordash-oss/agentic-orchestrator`](https://github.com/doordash-oss/agentic-orchestrator) (145★, Go, Apache-2.0) — gated research/design/plan/implement/review/publish phases.
- [`sandgardenhq/sgai`](https://github.com/sandgardenhq/sgai) (141★, Go) — coordinator + executable success checks.
- [`agentrail-co/software-factory`](https://github.com/agentrail-co/software-factory) (129★, TypeScript, Apache-2.0) — Rule-of-Two sandboxed runs with zero write credentials & exact-commit approvals.
- [`AixleHQ/flow`](https://github.com/AixleHQ/flow) (51★, Ruby, Apache-2.0) — durable Kanban workflow with per-session token/cost tracking.
- [`thomasmeadows/HiveDispatch`](https://github.com/thomasmeadows/HiveDispatch) (20★, Go, Apache-2.0) — multi-backend ticket-driven dispatcher (supports Antigravity CLI).
- Curated directories: [`camplight/awesome-software-factories`](https://github.com/camplight/awesome-software-factories) and [`varun1505/awesome-software-factories`](https://github.com/varun1505/awesome-software-factories) (224★).

## Synthesis Matrix (How Each Pattern Maps to Code)

| # | Synthesized Pattern | Primary Source(s) | Module in `software_factory/` |
|---|---|---|---|
| 1 | 3-tier model routing (Neon / Helium / Carbon) + complexity escalation | `fabro`, Antigravity Orchestrator | `config.py`, `router.py` |
| 2 | Atomic story decomposition into a fresh-context DAG | `ralph`, `spec-kit`, `SWE-AF` | `context.py`, `engine.py` |
| 3 | Persistent crash-resumable DAG ledger + JSONL event log | `beads`, `superplane`, `machinist` | `ledger.py`, `models.py` |
| 4 | File-scope conflict avoidance for parallel workers | `SWE-AF`, `symphony`, `gastown` | `ledger.py` |
| 5 | Isolated git worktree per work order + serialized merge lock | `gastown`, `symphony`, `ccpm`, `superpowers` | `worktree.py`, `engine.py` |
| 6 | Rule-of-Two credential stripping in coder subprocesses | `agentrail-co/software-factory`, `gh-aw` | `worktree.py` |
| 7 | Sealed pre-implementation holdout hashing & tamper detection | `attractor`, `loki-mode`, `dark-factory` | `gates.py` |
| 8 | Cold independent reviewer isolated from coder reasoning trace | `vercel-labs/eve-software-factory-template` | `context.py`, `engine.py` |
| 9 | Offline-verifiable SHA-256 / HMAC signed run receipts | `loki-mode`, `har`, `aidlc-workflows` | `gates.py`, `cli.py` |
| 10 | Token-budgeted AST repo map, diff-only retry compression & failure memory | `harness-engineering`, `context-budget` | `context.py`, `ledger.py`, `doctor.py` |
