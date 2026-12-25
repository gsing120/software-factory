# Architecture

`software-factory` synthesizes the strongest patterns from the top 20 open-source software factories into a zero-dependency Python 3.11+ engine powered by **three-tier Antigravity model routing**.

## Pipeline Flow

```mermaid
flowchart TD
    A["Spec (.md) / GitHub Issues"] --> B["Neon Orchestrator (gemini-4-neon-high)"]
    B --> C["DAG Ledger (.factory/state.json)"]
    C --> D{"Conflict-Free Ready Orders + Budget Check"}
    D --> E["Isolated Git Worktree Pool (.factory/worktrees/)"]
    E --> F["Router: Complexity Score + Attempt"]
    F -->|"Routine (attempt 1)"| G["Helium Coder (gemini-helium-medium)"]
    F -->|"Retry (attempt 2)"| H["Helium High (gemini-helium-high)"]
    F -->|"Hard (>=0.70) or Escalated"| I["Carbon Hard (gemini-4-carbon-high)"]
    G --> J["Brake 1: Deterministic Gates (lint/typecheck/test/accept)"]
    H --> J
    I --> J
    J --> K["Brake 2: Sealed Holdout Integrity + Holdout Command"]
    K -->|"Tamper or Failure"| L["Failure Memory (.factory/memory.jsonl)"]
    L -->|"Diff-Only Compressed Retry"| F
    K -->|"Pass"| M["Brake 3: Cold Independent Reviewer (Neon or Carbon)"]
    M -->|"request_changes"| L
    M -->|"escalate"| I
    M -->|"approve"| N["Commit + Signed Receipt (.factory/receipts/)"]
    N -->|"mode = light"| O["Branch / Draft PR for Human Merge"]
    N -->|"mode = dark"| P["Serialized Merge Lock -> Base Branch"]
```

## Three-Tier Model Routing

| Role | Tier | Default Model ID | Effort | Prompt Budget |
|---|---|---|---|---|
| Orchestrator / Planner | **Neon** | `gemini-4-neon-high` | `high` | 24,000 tokens |
| Routine Coder | **Helium** | `gemini-helium-medium` | `medium` | 12,000 tokens |
| Retry Coder | **Helium High** | `gemini-helium-high` | `high` | 14,000 tokens |
| Hard / Escalation Coder | **Carbon** | `gemini-4-carbon-high` | `high` | 24,000 tokens |
| Cold Reviewer (routine) | **Neon** | `gemini-4-neon-high` | `high` | 16,000 tokens |
| Cold Reviewer (hard/security) | **Carbon** | `gemini-4-carbon-high` | `high` | 24,000 tokens |
| Triage (optional) | **Hydrogen** | `gemini-4-hydrogen-low` | `low` | 6,000 tokens |

### Escalation Rules

1. **Attempt 1**: Orders with deterministic complexity score `>= 0.70` or tagged `"hard"` jump straight to **Carbon**. All other orders start on **Helium Medium**.
2. **Attempt 2**: Bumps to **Helium High** unless the previous failure was a security/architectural review escalation or repeated identical failure signature — in which case it jumps straight to **Carbon**.
3. **Attempt >= 3** (after `max_helium_attempts=2`): Escalates automatically to **Carbon**.

## Token Efficiency Mechanics

1. **AST Repo Map** (`context.py`): Replaces full-repo dumps with a compact directory tree + Python AST symbol outline (classes, functions, signatures).
2. **Scoped File Packing**: Attempt 1 reads only `AGENTS.md` (capped), the work order, the repo map, matching failure lessons, and the order's `scope_files`.
3. **Diff-Only Retry Compression**: Retry attempts drop full unchanged files and send only the compact work order, `git diff --stat` + bounded diff, bounded failing gate tail (<= 4,000 chars), cold reviewer findings, and matching failure lessons.
4. **Budget Circuit Breaker**: Cumulative `max_total_tokens`, `max_cost_usd`, and `max_wall_seconds` are checked before every dispatch.
5. **Failure Memory**: Normalized failure signatures deduplicate into `.factory/memory.jsonl`, preventing repeated mistakes across retries and runs.

## Three Brakes & Security

- **Policy snapshot and scope**: before the coder runs, the engine records the order's starting commit and its policy files (`policy.POLICY_FILES`). The `policy` gate fails if any of them changed (appending an error rule with both samples is allowed), and ban rules are read from the snapshot. The `scope` gate rejects changes outside a non-empty `scope_files`. Both are checked again just before commit. Gate commands that call `python -m software_factory` run from the installed factory (`-P` plus `PYTHONPATH`), not from the judged tree. Planner output cannot set `weakening_allowance`.
- **Brake 1 — Deterministic Gates**: `rattle_contract_guard`, `diff_weakening_guard` (optional-first `rattle-kit review` via `ecosystem.py` with zero-dep internal fallback), `ban_guard` (diff-scoped AST/comment/regex rules and monotonic ratchets from `.factory/rules.toml`), `lint`, `typecheck`, `test`, and per-order `acceptance_cmd` run before expensive retries with bounded output and SHA-256 digests.
- **Brake 2 — Sealed Holdout Integrity**: SHA-256 hashes of sealed/holdout files are snapshotted *before* the coder runs. Any modification or deletion fails immediately before the holdout command executes.
- **Brake 3 — Proof-First Cold Independent Reviewer**: Sees the **Verified Proof Manifest** (harvested behavioral proofs + deterministic gate outcomes) FIRST, followed by the targeted unified diff and repo standards — never coder logs, thoughts, or tool transcripts. Reviewer findings can emit `rule_candidate` / `banned_pattern` / `fix_guidance` so recurring anti-patterns graduate into `.factory/rules.toml`.
- **Rule-of-Two Environment Sanitization**: Coder subprocesses run with write/cloud credentials stripped (`GH_TOKEN`, `GITHUB_TOKEN`, `AWS_*`, `NPM_TOKEN`, `PYPI_*`, `DATABASE_URL`, etc.).
- **Offline-Verifiable Signed Receipts (v2.0) & Proof Bundles**: Every completed work order harvests behavioral proofs under `.factory/proofs/<id>/` (with a 1-screen `PROOF.md` card and `manifest.json`) before worktree cleanup, and writes canonical Receipt v2.0 JSON under `.factory/receipts/<id>.json` binding every proof artifact's SHA-256 (`sf verify-receipt <file> --verify-proofs`).

## Light vs. Dark Mode

- **Light mode (default)**: Stops after commit + signed receipt on branch `factory/<id>` (ready for draft PR + human merge).
- **Dark mode**: Acquires a serialized merge lock, merges verified branch into `base_branch`, aborts cleanly on conflict, and records merge commit SHA.

## ICM Architect Rattle Spine & Claude Routing

- **Spine presets (`sf spine init --preset icm-rattle|icm`)**:
  - `AGENTS.md` (L0 router, `<= 60` lines), `CLAUDE.md` (`@AGENTS.md`), `GEMINI.md` (`@./AGENTS.md`).
  - `CONTEXT.md` (L1 catalog), `_shared/` + `_templates/` + `_tools/check_links.py` (L3 factory files).
  - Numbered stages `01_contracts` → `02_falsify` → `03_implement` → `04_verify` → `05_certify` with stage `CONTEXT.md` contracts (L2) and `output/check.md` gates (L4).
  - Context packing detects the spine automatically and loads only the matching stage's `CONTEXT.md` + declared L3 references (`<= 8,000` tokens).
- **Rattle contract guard (`rattle_contract_guard`)**: verifies required contract sections (`Requires`, `Ensures`, `Failure modes`, `Assumptions`), rejects `TODO`/`FIXME` and trivial `ensures`, blocks contract-weakening diffs and undated `@assumed` markers, and enforces `pass` on `0*_*/output/check.md`.
- **Hybrid-Claude routing (`--preset hybrid-claude`)**: keeps planning on `gemini-4-neon-high` and routine edits on `gemini-helium-medium`, escalates retries to `claude-sonnet-5-5-medium`, routes `rattle`/`contract`/`proof`/`contracts/*`/`*.rt` and hard escalations straight to `claude-opus-5-5-high`, and uses cross-family cold review (`claude-sonnet-5-5-high` / `claude-opus-5-5-high`).
- **One-click build (`sf build rattle-arena`)**: executes a 5-order DAG through `FactoryEngine` to generate, test, cold-review, merge, and receipt-sign the interactive `rattle-arena` app.
