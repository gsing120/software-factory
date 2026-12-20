# Rattle Trace: observability for factory runs

ClickStack unifies logs, metrics, traces, and session replays so engineers
can find why production broke. Rattle Trace does the same for agent factory
runs, independent implementation under a Rattle contract, no ClickHouse,
no collector, no network. The factory's own files are the database.

## Signals, correlated by order id

- **Logs:** `.factory/events.jsonl`
- **Metrics:** orders done/failed, tokens, cost from state
- **Traces:** per-order attempt spans, tier, duration, gate outcomes
- **Errors:** failure lessons with hit counts and heal classification
- **Replay:** steering queue decisions waiting on a human

## Commands

```bash
sf trace report --repo .            # correlated report
sf trace report --repo . --query gate --json
sf trace demo                       # synthetic proof
sf trace plan --repo .              # scaffold contract + .rt verdict core
```

Also an MCP tool: `trace_report`.
