# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 42/42 (100%)**
- Recall median latency: **1.411 ms** over 1146 chunks (budget 10 ms)
- Fastlane CLI demo proof: **3.5499x** speedup, identical output
- Speed proofs vs naive baselines: **157.16x** geometric mean, **1375.89x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 66.454 | 0.356 | **186.82x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (1146 chunks) | 616.808 | 1.791 | **344.49x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 156.274 | 2.018 | **77.46x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 1371.107 | 0.997 | **1375.89x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 38.129 | 2.728 | **13.98x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.015 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.008 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.003 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.007 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.008 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.009 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.007 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.705 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.406 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.122 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.361 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.424 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.211 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 1.411 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 0.444 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 0.599 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/bluep | 1.533 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 2.24 |
| recall-latency-budget | PASS | median 1.411ms over 1146 chunks, budget 10ms | 1.411 |
| fastlane-speedup-proof | PASS | 3.5499x identical output | 1388.915 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.086 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 0.94 |
| ban:ast-silent-except | PASS | violations=1 | 1.196 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.333 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.796 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.658 |
| heal:correction-to-check | PASS | auto_enforced=1 | 2.226 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 2.864 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 77.986 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 4.569 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 183.755 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 7.373 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=11 hardened_score=100 | 13.775 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 29.953 |
| speed:fastlane-dedupe-n2500 | PASS | 186.82x faster (66.45ms naive -> 0.356ms rattle, eq=True) | 0.356 |
| speed:recall-index-vs-unindexed-search | PASS | 344.49x faster (616.81ms naive -> 1.791ms rattle, eq=True) | 1.791 |
| speed:shield-inproc-vs-subprocess | PASS | 77.46x faster (156.27ms naive -> 2.018ms rattle, eq=True) | 2.018 |
| speed:unslop-diff-vs-full-subprocess | PASS | 1375.89x faster (1371.11ms naive -> 0.997ms rattle, eq=True) | 0.997 |
| speed:browse-inproc-vs-naive-cli | PASS | 13.98x faster (38.13ms naive -> 2.728ms rattle, eq=True) | 2.728 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 427.338 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
