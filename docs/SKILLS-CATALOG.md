# Software Factory Skills Catalog

Surveyed from `skills.sh` and upstream GitHub repositories on **2026-12-20**. All installed skills were fetched directly from raw GitHub and audited with `skill-scan` before use.

## Installed & Synthesized Skills

| Skill | Source | Installs (skills.sh) | `skill-scan` Result | Contribution |
|---|---|---|---|---|
| `mattpocock-software-factory` | `mattpocock/skills` (`skills/in-progress/software-factory/`) | 64.3K | `SKILL.md`: 100/100 clean (slot surveys contain reference URLs only; 1 doc-mention keyword in `OBSERVABILITY-PLATFORMS.md`, no beacons) | Canonical factory vocabulary, three-brake model, stateless runner design |
| `coleam00-build-dark-factory` | `coleam00/skills` (`.claude/skills/build-dark-factory/`) | 263 | 100/100 clean | Five-component dark factory stack & validation independence line |
| `github-harness-engineering` | `github/awesome-copilot` (`skills/harness-engineering/`) | 651 | 100/100 clean | `Harness = Instructions + Constraints + Feedback + Memory + Evaluation + Governance` |
| `broomva-harness-engineering-playbook` | `broomva/harness-engineering` (`.skills/harness-engineering-playbook/`) | 390 | 100/100 clean | One-command deterministic gates, compact `AGENTS.md`, entropy audits |
| `snarktank-ralph` | `snarktank/ralph` (`skills/ralph/`, `skills/prd/`) | 1.1K | 100/100 clean | Fresh-context iteration loop & atomic story sizing rules |
| `gastownhall-beads` | `gastownhall/beads` (`internal/templates/skills/beads/`) | 2.3K | 100/100 clean | Persistent DAG task ledger surviving crashes and restarts |
| `icm-architect` | `RinDig/icm-architect` (`main`, MIT) | 641 | 100/100 clean (zero telemetry/beacons) | Interpretable Context Methodology (L0–L4 hierarchy, numbered stages, `CONTEXT.md` contracts, check-gated `check.md`, walk test) fine-tuned for Rattle (`icm-rattle` spine) |
| `fast-anything` | `EL4CTEO/fast-anything` (`skills/fast-anything/`, MIT/Apache-2.0) | 255 | 100/100 clean | Profile real command, private-copy fix, identical-output + noise-clear verification; converted to Rattle Fastlane harness (`sf fast`, `.rt` verdict core), no upstream code copied |
| `sculta` | `wrong-nebula/sculta` (`SKILL.md`, GPL-3.0) | n/a (33,330 repo stars Dec 20, 2026) | 100/100 clean | Agent-first 3D pipe DSL (`box \| bevel \| shell`), watertight contract; converted to independent MIT Rattle Mesh lane (`sf model`, `.rt` verdict core), Sculta kept as optional external engine only, no upstream code copied |

## Top 20 Researched Skills (Including Related Patterns)

1. `mattpocock/skills@software-factory` — 64.3K installs *(installed)*
2. `obra/superpowers@using-git-worktrees` — 268.9K installs *(pattern synthesized)*
3. `mattpocock/skills@writing-for-agents` — 685K installs *(pattern synthesized in `AGENTS.md`)*
4. `claude-agent-kit.surge.sh@claude-multi-agent-orchestration` — 32.1K installs *(surveyed)*
5. `langchain-ai/langchain-skills@deep-agents-orchestration` — 17.3K installs *(surveyed)*
6. `affaan-m/ecc@ralphinho-rfc-pipeline` — 13.2K installs *(surveyed)*
7. `affaan-m/ecc@dmux-workflows` — 13K installs *(surveyed)*
8. `affaan-m/ecc@team-agent-orchestration` — 8.9K installs *(surveyed)*
9. `andrelandgraf/fullstackrecipes@ralph-loop` — 3.5K installs *(surveyed)*
10. `mastra-ai/mastra@ralph-plan` — 2.7K installs *(surveyed)*
11. `gastownhall/beads@beads` — 2.3K installs *(installed)*
12. `sentimony/skills@git-worktree-isolation` — 2.3K installs *(pattern synthesized)*
13. `qodex-ai/ai-agent-skills@multi-agent-orchestration` — 2.2K installs *(surveyed)*
14. `giuseppe-trisciuoglio/developer-kit@ralph-loop` — 1.7K installs *(surveyed)*
15. `fstandhartinger/ralph-wiggum@ralph-wiggum` — 1.5K installs *(surveyed)*
16. `yonatangross/orchestkit@agent-orchestration` — 1.4K installs *(surveyed)*
17. `subsy/ralph-tui@ralph-tui-prd` — 1.3K installs *(surveyed)*
18. `snarktank/ralph@ralph` — 1.1K installs *(installed)*
19. `github/awesome-copilot@harness-engineering` — 651 installs *(installed)*
20. `broomva/harness-engineering@harness-engineering-playbook` — 390 installs *(installed)*

## Rejected Skills

| Skill | Reason |
|---|---|
| `8090-inc/software-factory-plugin@software-factory` | Vendor-gated: hard-requires proprietary Software Factory MCP server |
| `leonvanzyl/skills@create-upstash-software-factory` | Vendor-gated: requires Upstash cloud services |
| Duplicate translated/fork clones (`devcxl/mattpocock-skills-zh`, `rromanchuk/mattpocock-skills`, `kruoop-th/mattpocock-skills`) | Redundant forks of upstream `mattpocock/skills` |
