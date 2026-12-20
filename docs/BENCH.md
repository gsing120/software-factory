# FactoryBench: published numbers

Deterministic brakes benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo .`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 23/23 (100%)**
- Recall median latency: **2.203 ms** over 724 chunks (budget 10 ms)
- Fastlane proof: **3.4115x** speedup, identical output
- Token cost of this bench: **0**

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.012 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.006 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.004 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.005 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.006 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.006 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.007 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.65 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.431 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.141 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.317 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.481 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.227 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 2.203 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 1.02 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.076 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/bluep | 2.92 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 3.515 |
| recall-latency-budget | PASS | median 2.203ms over 724 chunks, budget 10ms | 2.203 |
| fastlane-speedup-proof | PASS | 3.4115x identical output | 1305.747 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.144 |

Honest limits: Deterministic brakes only. No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
