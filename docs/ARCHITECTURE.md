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

- **Brake 1 — Deterministic Gates**: `lint`, `typecheck`, `test`, and per-order `acceptance_cmd` run in subprocesses with bounded output and SHA-256 digests.
- **Brake 2 — Sealed Holdout Integrity**: SHA-256 hashes of sealed/holdout files are snapshotted *before* the coder runs. Any modification or deletion fails immediately before the holdout command executes.
- **Brake 3 — Cold Independent Reviewer**: Sees *only* the work order spec, unified `git diff`, deterministic gate results, and repo standards — never coder logs, thoughts, or tool transcripts.
- **Rule-of-Two Environment Sanitization**: Coder subprocesses run with write/cloud credentials stripped (`GH_TOKEN`, `GITHUB_TOKEN`, `AWS_*`, `NPM_TOKEN`, `PYPI_*`, `DATABASE_URL`, etc.).
- **Offline-Verifiable Signed Receipts**: Every completed work order writes canonical JSON under `.factory/receipts/<id>.json` with a deterministic SHA-256 `payload_sha256` digest (plus optional HMAC-SHA256 signature via `SF_RECEIPT_KEY`).

## Light vs. Dark Mode

- **Light mode (default)**: Stops after commit + signed receipt on branch `factory/<id>` (ready for draft PR + human merge).
- **Dark mode**: Acquires a serialized merge lock, merges verified branch into `base_branch`, aborts cleanly on conflict, and records merge commit SHA.
