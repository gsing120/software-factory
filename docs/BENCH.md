# FactoryBench: published numbers

Deterministic brakes benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo .`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 32/32 (100%)**
- Recall median latency: **2.858 ms** over 845 chunks (budget 10 ms)
- Fastlane proof: **3.5647x** speedup, identical output
- Token cost of this bench: **0**

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.015 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.008 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.006 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.007 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.008 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.628 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.44 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.121 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.357 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.638 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.356 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 2.858 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 1.075 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.194 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/bluep | 3.32 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 3.985 |
| recall-latency-budget | PASS | median 2.858ms over 845 chunks, budget 10ms | 2.858 |
| fastlane-speedup-proof | PASS | 3.5647x identical output | 1584.55 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.125 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.467 |
| ban:ast-silent-except | PASS | violations=1 | 1.508 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 3.4 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 1.277 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 2.483 |
| heal:correction-to-check | PASS | auto_enforced=1 | 3.582 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 4.262 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 102.675 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 5.674 |

Honest limits: Deterministic brakes only. No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
