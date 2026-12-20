---
name: software-factory
description: Deterministic brakes for agent coding - semantic recall before editing, failure classification before retrying, watertight 3D mesh checks, performance hotspot scans, and repo readiness audits, via the sf CLI or MCP tools. Use when an agent is about to edit code, retry a failure, optimize performance, or generate a 3D solid.
---

# Software Factory brakes for agents

Agents are the main users. These tools are deterministic: they decide, you advise.
Never weaken a contract to make a check pass.

## MCP (preferred)

Run `sf mcp` (stdio JSON-RPC, MCP 2026-07-28 stateless + legacy 2024-11-05).
Tools: `recall_query`, `heal_classify`, `heal_report`, `mesh_eval`,
`fast_scan`, `doctor`. All read-only, zero tokens, no network.

## CLI equivalents

- Before editing: `sf recall query "<what you are about to change>" --repo .`
  Semantic search over contracts, docs, lessons and code, median under 10 ms.
  Read the governing contract it returns before writing code.
- Before retrying a failure: `sf heal report --repo .`
  Auth, tamper and contract failures go to human steering. Never retry them,
  never escalate them to a bigger model.
- Performance: `sf fast scan --repo .` ranks hotspot hypotheses across 12+
  languages. Confirm with `sf fast verify` A/B benchmark: a win needs
  identical output and a gain clear of noise.
- 3D: `sf model eval "box(4,2,0.4) | bevel(0.08)" --out part.stl`
  Export happens only on a watertight contract win. CSG booleans route to
  the external Sculta engine, never faked.
- Readiness: `sf doctor --repo . --fail-under 80`

## Rules

- Contracts are law. If a check fails, fix the code, not the clause.
- A speedup claim needs identical output, measured, never asserted.
- A mesh claim needs watertight manifold edges and positive volume.
- Recurring lessons promote to company rules every loop reads.
