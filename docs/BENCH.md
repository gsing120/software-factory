# FactoryBench: published numbers

Deterministic brakes benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo .`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 24/24 (100%)**
- Recall median latency: **2.319 ms** over 745 chunks (budget 10 ms)
- Fastlane proof: **3.4344x** speedup, identical output
- Token cost of this bench: **0**

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.015 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.007 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.001 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.005 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.006 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.006 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.008 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.708 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.439 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.123 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.441 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.399 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.212 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 2.319 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 1.061 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.053 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/bluep | 3.044 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 3.699 |
| recall-latency-budget | PASS | median 2.319ms over 745 chunks, budget 10ms | 2.319 |
| fastlane-speedup-proof | PASS | 3.4344x identical output | 1377.989 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.106 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.646 |

Honest limits: Deterministic brakes only. No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
