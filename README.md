# software-factory

Open-source, zero-dependency Python 3.11+ autonomous **software factory** synthesizing the best patterns from the [top 20 open-source software factories](docs/TOP-20-FACTORIES.md) and [top agent skills](docs/SKILLS-CATALOG.md).

Built around **three-tier Antigravity model routing**:

- **Neon** (`gemini-4-neon-high`) — orchestrates DAG planning & routine cold reviews
- **Helium** (`gemini-helium-medium` → `gemini-helium-high`) — writes routine code fast & cheap
- **Carbon** (`gemini-4-carbon-high`) — handles hard work orders & automatic retry escalations
- **Hydrogen** (`gemini-4-hydrogen-low`) — optional lightweight triage tier

## Features

- **DAG Scheduler & Crash-Resumable Ledger** (`beads` + `SWE-AF` + `superplane`): cycle detection, priority ordering, atomic `state.json`, JSONL event log, file-scope conflict avoidance.
- **Isolated Git Worktrees & Serialized Merge Lock** (`gastown` + `symphony` + `ccpm`): one branch & worktree per work order, clean merge/abort in `dark` mode, draft PR handoff in `light` mode.
- **Rule-of-Two Env Sanitization** (`agentrail-co/software-factory` + `gh-aw`): strips write/cloud credentials from coder subprocesses.
- **Three Brakes**:
  1. Deterministic gates (`lint`, `typecheck`, `test`, `acceptance_cmd`)
  2. Sealed pre-implementation holdout hashing (`attractor` + `loki-mode`) — coder tampering fails immediately
  3. Cold independent reviewer (`vercel-labs/eve-software-factory-template`) — sees only spec, diff, gates, and standards (never coder reasoning)
- **Offline-Verifiable Signed Receipts**: canonical SHA-256 digest (plus optional HMAC-SHA256 via `SF_RECEIPT_KEY`) written to `.factory/receipts/<wo-id>.json`.
- **Token-Efficient Context Packing**: AST repo map, scoped file packing, diff-only retry compression, budget circuit breaker, and deduplicated failure memory (`.factory/memory.jsonl`).
- **Zero Runtime Dependencies**: Python 3.11+ standard library + `git`.

## Quick Start

```sh
pip install -e .

# Inspect model routing table
sf models

# Run the zero-token end-to-end demo (real git repo + Helium -> Carbon escalation + signed receipts)
sf demo

# Audit any repository's factory readiness (0-100)
sf doctor --repo . --fail-under 80

# Initialize a repo for autonomous runs
sf init --repo /path/to/repo --mode light --runner agy

# Plan a spec into a DAG and run it
sf plan spec.md --repo /path/to/repo
sf run --repo /path/to/repo --resume

# Check status or verify a signed receipt offline
sf status --repo /path/to/repo
sf verify-receipt /path/to/repo/.factory/receipts/WO-01.json
```

## CLI Commands

| Command | Purpose |
|---|---|
| `sf init` | Write `factory.toml`, starter `AGENTS.md` (if missing), and `.factory/.gitignore` |
| `sf doctor` | Score repository readiness 0–100 with actionable fixes (`--json`, `--fail-under`) |
| `sf models` | Print the 3-tier Neon / Helium / Carbon (+ Hydrogen) routing table |
| `sf plan <spec.md>` | Decompose a spec into a validated DAG (`--offline` uses deterministic markdown parser) |
| `sf run` | Execute the autonomous DAG (`--resume`, `--mode light\|dark`, `--runner agy\|cmd\|mock`) |
| `sf status` | Show DAG status table, routing trace, token/cost totals, and receipt paths |
| `sf verify-receipt <file>` | Verify receipt SHA-256 digest (and optional HMAC) offline |
| `sf issues` | Import labeled GitHub issues (`factory-ready`) as work orders |
| `sf demo` | Run an offline E2E demo showing Neon planning, parallel Helium coding, Carbon escalation, holdout gate, cold review & signed receipts |

## Documentation

- [Top 20 Open-Source Software Factories & Synthesis](docs/TOP-20-FACTORIES.md)
- [Skills Catalog (Installed & Rejected)](docs/SKILLS-CATALOG.md)
- [Architecture & Token Economics](docs/ARCHITECTURE.md)
- [Contributing](CONTRIBUTING.md)

## Tests

```sh
python3 -m unittest discover -s tests -v
```

## GitHub Action

```yaml
- uses: gsing120/software-factory@main
  with:
    command: doctor
    fail-under: "80"
```

## License

MIT
