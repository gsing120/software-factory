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
- **Self-Learning, Self-Healing (`sf heal`)**: many agent loops (coder, cold-review, fastlane, mesh, learning), people steering. Failures classify into a fixed heal taxonomy, safe heals auto-apply (context shrink, scope split, gate rerun, tier escalation), contract/tamper/auth go to a human steering queue, and recurring lessons promote to company-wide rules every loop reads. Verdict core in Rattle (`rattle-heal/src/lib.rt`). See [docs/SELF-HEALING.md](docs/SELF-HEALING.md).
- **Rattle Recall (`sf recall`)**: Moss-style semantic search inside the agent runtime, independent implementation, no hosted service or API key. Indexes contracts, docs, lessons, and code; hybrid TF-IDF/trigram/synonym ranking; median query measured under the 10 ms contract budget (1.55 ms on this repo). Wired into the core: coder prompts, cold review standards, and heal precedents all recall relevant memory automatically. See [docs/RECALL-RATTLE.md](docs/RECALL-RATTLE.md).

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

# Self-healing factory: lessons, heal actions, human steering queue
sf heal demo
sf heal report --repo .
sf heal promote --repo .

# Semantic search over factory memory, in-process
sf recall demo --repo .
sf recall query "how do lessons get promoted" --repo .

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
| `sf init` | Write `factory.toml`, starter `AGENTS.md` (or `--spine icm-rattle`), and `--preset` routing |
| `sf spine init\|audit` | Scaffold an ICM Architect spine (`icm` / `icm-rattle`) or run the 7-check Walk Test (0–100) |
| `sf build <target>` | One-click build a built-in blueprint (`rattle-arena`) or `spec.md` with ICM spine & receipts |
| `sf fast scan\|plan\|verify\|demo` | Rattle Fastlane performance harness: hotspot scan, Rattle contract + `.rt` scaffold, A/B equivalence/noise/memory verdict |
| `sf model eval\|demo\|plan\|doctor` | Rattle Mesh 3D lane: pipe DSL, watertight contract check, STL/OBJ export, Sculta engine routing |
| `sf heal demo\|report\|promote\|plan` | Self-learning factory: heal taxonomy, lesson promotion, human steering queue |
| `sf recall query\|bench\|demo\|plan` | In-process semantic search over contracts, docs, lessons, code |
| `sf doctor` | Score repository readiness 0–100 (plus optional `spine_score`) with actionable fixes |
| `sf models` | Print routing table (`--preset antigravity\|hybrid-claude\|claude`) |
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
- [Rattle Fastlane](docs/FASTLANE-RATTLE.md) · [Rattle Mesh](docs/MESH-RATTLE.md) · [Self-Healing Factory](docs/SELF-HEALING.md)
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
