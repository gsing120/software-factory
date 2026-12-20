# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 48/48 (100%)**
- Recall median latency: **1.781 ms** over 2175 chunks (budget 10 ms)
- Fastlane CLI demo proof: **3.4639x** speedup, identical output
- Rattle Decay context savings: **75.72%** fewer tokens at equal 100% recall accuracy
- Rattle Sandbox isolated execution: **14.91x** faster than naive copy + cold subprocess
- Rattle Anything differential migration: **4/4** pieces verified across **46** recorded traces (buggy candidate rejected)
- Rattle Loops maker-checker verification: **5/5** criteria verified across **3** chained iterations (half-done attempt rejected, **14** heal lessons recorded)
- Speed proofs vs naive baselines: **116.77x** geometric mean, **1933.56x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 64.375 | 0.314 | **204.75x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (2175 chunks) | 1178.214 | 3.225 | **365.39x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 167.511 | 2.038 | **82.19x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 1975.464 | 1.022 | **1933.56x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 36.724 | 2.568 | **14.3x** | YES |
| sandbox-warm-vs-naive-subprocess | workspace copy + cold Python subprocess | 44.614 | 2.993 | **14.91x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.012 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.007 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.006 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.007 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.007 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.636 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.443 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.121 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.46 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.412 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.202 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 1.739 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 0.6 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.086 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/recal | 2.661 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 3.522 |
| recall-latency-budget | PASS | median 1.781ms over 2175 chunks, budget 10ms | 1.781 |
| fastlane-speedup-proof | PASS | 3.4639x identical output | 1333.69 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.099 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.051 |
| ban:ast-silent-except | PASS | violations=1 | 1.2 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.305 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.765 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.788 |
| heal:correction-to-check | PASS | auto_enforced=1 | 2.238 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 7.234 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 82.185 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 3.883 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 177.387 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 7.248 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=11 hardened_score=100 | 12.886 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 30.144 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=4 symbols=16 edges=135(25 resolved) flow=14 clean_room=True | 417.5 |
| decay:token-savings-equal-accuracy | PASS | tokens=1627->395 (-75.72%) acc=1.0 stale_evicted=12/12 | 24.936 |
| sandbox:isolated-effects-and-speed | PASS | speedup=14.91x (44.6135ms->2.9928ms) net_blocked=True fs_escape_blocked=True secrets_stripped=True | 1385.058 |
| anything:record-contract-diff-migrate | PASS | pieces=4/4 traces=46/46 buggy_rejected=True | 47.774 |
| loops:maker-checker-reject-half-done | PASS | iters=3 criteria=5/5 half_done_rejected=True chain=3 heal_lessons=14 | 22.398 |
| speed:fastlane-dedupe-n2500 | PASS | 204.75x faster (64.38ms naive -> 0.314ms rattle, eq=True) | 0.314 |
| speed:recall-index-vs-unindexed-search | PASS | 365.39x faster (1178.21ms naive -> 3.225ms rattle, eq=True) | 3.225 |
| speed:shield-inproc-vs-subprocess | PASS | 82.19x faster (167.51ms naive -> 2.038ms rattle, eq=True) | 2.038 |
| speed:unslop-diff-vs-full-subprocess | PASS | 1933.56x faster (1975.46ms naive -> 1.022ms rattle, eq=True) | 1.022 |
| speed:browse-inproc-vs-naive-cli | PASS | 14.3x faster (36.72ms naive -> 2.568ms rattle, eq=True) | 2.568 |
| speed:sandbox-warm-vs-naive-subprocess | PASS | 14.91x faster (44.61ms naive -> 2.993ms rattle, eq=True) | 2.993 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 433.16 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
