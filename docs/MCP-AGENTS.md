# sf mcp: factory brakes as tools for every agent

Agents are the factory's main users, so the deterministic lanes ship as MCP
tools any harness can call without adopting the whole factory.

## Run

```bash
sf mcp              # stdio JSON-RPC server
sf mcp --list-tools # print tool names
```

Dual protocol: current MCP revision 2026-07-28 (stateless, `server/discover`,
per-request `_meta`, `resultType`, `ttlMs`/`cacheScope` on tools/list) and
legacy 2024-11-05 (`initialize` handshake).

## Tools (all read-only, zero tokens, no network)

| Tool | What it decides |
|---|---|
| `recall_query` | Semantic search over contracts/docs/lessons/code, median under 10 ms |
| `heal_classify` | Failure taxonomy: safe auto-heal vs human steering |
| `heal_report` | Loops, lessons, precedents, steering queue state |
| `mesh_eval` | Pipe DSL 3D solid + watertight contract verdict |
| `fast_scan` | Performance hotspot hypotheses, 12+ languages |
| `doctor` | Repo factory-readiness audit 0-100 |

## Skill pack

Root `SKILL.md` teaches any agent the workflow: recall before editing,
classify before retrying, benchmark before claiming speed, watertight
before exporting. Install it wherever your harness reads skills.
