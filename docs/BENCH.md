# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 43/43 (100%)**
- Recall median latency: **1.63 ms** over 1563 chunks (budget 10 ms)
- Fastlane CLI demo proof: **3.4346x** speedup, identical output
- Speed proofs vs naive baselines: **158.02x** geometric mean, **1273.33x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 66.002 | 0.346 | **190.93x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (1563 chunks) | 831.422 | 2.604 | **319.28x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 158.725 | 1.992 | **79.67x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 1422.753 | 1.117 | **1273.33x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 42.6 | 2.674 | **15.93x** | YES |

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
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.007 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.006 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.007 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.007 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.635 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.403 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.119 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.494 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.418 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.206 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 1.598 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 0.458 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 0.979 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/bluep | 1.909 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 2.8 |
| recall-latency-budget | PASS | median 1.63ms over 1563 chunks, budget 10ms | 1.63 |
| fastlane-speedup-proof | PASS | 3.4346x identical output | 1307.623 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.084 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 0.959 |
| ban:ast-silent-except | PASS | violations=1 | 1.098 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.564 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.896 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.76 |
| heal:correction-to-check | PASS | auto_enforced=1 | 2.468 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 2.889 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 76.28 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 4.201 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 173.646 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 7.422 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=11 hardened_score=100 | 13.359 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 29.006 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=4 symbols=16 edges=135(25 resolved) flow=14 clean_room=True | 387.393 |
| speed:fastlane-dedupe-n2500 | PASS | 190.93x faster (66.0ms naive -> 0.346ms rattle, eq=True) | 0.346 |
| speed:recall-index-vs-unindexed-search | PASS | 319.28x faster (831.42ms naive -> 2.604ms rattle, eq=True) | 2.604 |
| speed:shield-inproc-vs-subprocess | PASS | 79.67x faster (158.73ms naive -> 1.992ms rattle, eq=True) | 1.992 |
| speed:unslop-diff-vs-full-subprocess | PASS | 1273.33x faster (1422.75ms naive -> 1.117ms rattle, eq=True) | 1.117 |
| speed:browse-inproc-vs-naive-cli | PASS | 15.93x faster (42.6ms naive -> 2.674ms rattle, eq=True) | 2.674 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 432.488 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
