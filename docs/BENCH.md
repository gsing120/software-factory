# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 54/54 (100%)**
- Recall median latency: **1.87 ms** over 2483 chunks (budget 10 ms)
- Fastlane CLI demo proof: **3.4524x** speedup, identical output
- Rattle Decay context savings: **75.72%** fewer tokens at equal 100% recall accuracy
- Rattle Sandbox isolated execution: **14.63x** faster than naive copy + cold subprocess
- Rattle Anything differential migration: **4/4** pieces verified across **46** recorded traces (buggy candidate rejected)
- Rattle Loops maker-checker verification: **5/5** criteria verified across **3** chained iterations (half-done attempt rejected, **14** heal lessons recorded)
- Photoreal Human Factory: **11,284** tris one-shot pack in **6.056s** with **100%** adversarial G1-G7 gate catch rate (0% FPR) & offline MCP Receipt v2.0 verification
- Speed proofs vs naive baselines: **115.47x** geometric mean, **2499.32x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 67.296 | 0.495 | **135.99x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (2483 chunks) | 1300.464 | 3.238 | **401.69x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 162.679 | 2.039 | **79.79x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 2883.063 | 1.154 | **2499.32x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 38.757 | 2.607 | **14.87x** | YES |
| sandbox-warm-vs-naive-subprocess | workspace copy + cold Python subprocess | 43.664 | 2.986 | **14.63x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.011 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.006 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.006 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.007 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.008 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.609 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.404 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.11 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.396 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.173 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.186 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 1.866 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 0.629 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.194 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/recal | 3.039 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 4.025 |
| recall-latency-budget | PASS | median 1.87ms over 2483 chunks, budget 10ms | 1.87 |
| fastlane-speedup-proof | PASS | 3.4524x identical output | 1432.477 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.095 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.002 |
| ban:ast-silent-except | PASS | violations=1 | 1.203 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.857 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.792 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.645 |
| heal:correction-to-check | PASS | auto_enforced=1 | 2.19 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 2.855 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 75.771 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 3.667 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 171.444 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 6.99 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=11 hardened_score=100 | 12.695 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 26.889 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=4 symbols=16 edges=135(25 resolved) flow=14 clean_room=True | 489.2 |
| decay:token-savings-equal-accuracy | PASS | tokens=1627->395 (-75.72%) acc=1.0 stale_evicted=12/12 | 24.543 |
| sandbox:isolated-effects-and-speed | PASS | speedup=14.63x (43.6644ms->2.9856ms) net_blocked=True fs_escape_blocked=True secrets_stripped=True | 1336.158 |
| anything:record-contract-diff-migrate | PASS | pieces=4/4 traces=46/46 buggy_rejected=True | 16.598 |
| loops:maker-checker-reject-half-done | PASS | iters=3 criteria=5/5 half_done_rejected=True chain=3 heal_lessons=14 | 21.238 |
| human:sphere-outward-winding | PASS | outward_vol=0.5088(win) inward_vol=-0.5088(rejected) | 2.983 |
| human:seamless-subdiv-cage | PASS | tris=5536 nm=0 vol=0.0630 z_min=0.0 ratio=7.50 | 35.69 |
| human:rig-65-and-52-facs | PASS | bones=65 weights_ok=True facs=52/52 | 145.602 |
| human:adversarial-visual-gates | PASS | 7/7 hostile caught (FPR=0%) | 337.851 |
| human:one-shot-demo-pack | PASS | verdict=win tris=11,284 offline_safe=True wall=6.056s | 6055.751 |
| human:mcp-verify | PASS | verified=True offline_safe=True sha=8b83c07c014c... | 33.329 |
| speed:fastlane-dedupe-n2500 | PASS | 135.99x faster (67.3ms naive -> 0.495ms rattle, eq=True) | 0.495 |
| speed:recall-index-vs-unindexed-search | PASS | 401.69x faster (1300.46ms naive -> 3.238ms rattle, eq=True) | 3.238 |
| speed:shield-inproc-vs-subprocess | PASS | 79.79x faster (162.68ms naive -> 2.039ms rattle, eq=True) | 2.039 |
| speed:unslop-diff-vs-full-subprocess | PASS | 2499.32x faster (2883.06ms naive -> 1.154ms rattle, eq=True) | 1.154 |
| speed:browse-inproc-vs-naive-cli | PASS | 14.87x faster (38.76ms naive -> 2.607ms rattle, eq=True) | 2.607 |
| speed:sandbox-warm-vs-naive-subprocess | PASS | 14.63x faster (43.66ms naive -> 2.986ms rattle, eq=True) | 2.986 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 427.327 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
