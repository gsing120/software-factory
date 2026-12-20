# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 47/47 (100%)**
- Recall median latency: **1.678 ms** over 1728 chunks (budget 10 ms)
- Fastlane CLI demo proof: **2.8241x** speedup, identical output
- Rattle Decay context savings: **75.72%** fewer tokens at equal 100% recall accuracy
- Rattle Sandbox isolated execution: **17.4x** faster than naive copy + cold subprocess
- Rattle Anything differential migration: **4/4** pieces verified across **46** recorded traces (buggy candidate rejected)
- Speed proofs vs naive baselines: **126.95x** geometric mean, **2450.85x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 71.211 | 0.451 | **157.81x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (1728 chunks) | 1583.066 | 3.012 | **525.5x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 249.411 | 2.179 | **114.47x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 2611.374 | 1.065 | **2450.85x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 41.018 | 3.966 | **10.34x** | YES |
| sandbox-warm-vs-naive-subprocess | workspace copy + cold Python subprocess | 66.417 | 3.817 | **17.4x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.014 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.007 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.005 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.006 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.007 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.007 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.009 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.697 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.457 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.12 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.444 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.435 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.207 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md software_factory/recall.py contracts/self-healing-factory.m | 1.673 |
| recall:prove a speedup with identical o | PASS | top3=software_factory/fastlane.py README.md contracts/fast-anything.md | 0.507 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.034 |
| recall:never weaken a contract clause | PASS | top3=software_factory/learning.py software_factory/learning.py software_factory/recal | 2.108 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md software_factory/recall.py contracts/rattle-recall.md | 2.95 |
| recall-latency-budget | PASS | median 1.678ms over 1728 chunks, budget 10ms | 1.678 |
| fastlane-speedup-proof | PASS | 2.8241x identical output | 2070.127 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.098 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.039 |
| ban:ast-silent-except | PASS | violations=1 | 1.176 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.359 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.801 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.697 |
| heal:correction-to-check | PASS | auto_enforced=1 | 2.207 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 2.812 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 148.61 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 4.681 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 275.724 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 7.219 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=11 hardened_score=100 | 24.509 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 30.144 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=4 symbols=16 edges=135(25 resolved) flow=14 clean_room=True | 790.252 |
| decay:token-savings-equal-accuracy | PASS | tokens=1627->395 (-75.72%) acc=1.0 stale_evicted=12/12 | 23.455 |
| sandbox:isolated-effects-and-speed | PASS | speedup=17.4x (66.4174ms->3.8172ms) net_blocked=True fs_escape_blocked=True secrets_stripped=True | 2056.318 |
| anything:record-contract-diff-migrate | PASS | pieces=4/4 traces=46/46 buggy_rejected=True | 20.73 |
| speed:fastlane-dedupe-n2500 | PASS | 157.81x faster (71.21ms naive -> 0.451ms rattle, eq=True) | 0.451 |
| speed:recall-index-vs-unindexed-search | PASS | 525.5x faster (1583.07ms naive -> 3.012ms rattle, eq=True) | 3.012 |
| speed:shield-inproc-vs-subprocess | PASS | 114.47x faster (249.41ms naive -> 2.179ms rattle, eq=True) | 2.179 |
| speed:unslop-diff-vs-full-subprocess | PASS | 2450.85x faster (2611.37ms naive -> 1.065ms rattle, eq=True) | 1.065 |
| speed:browse-inproc-vs-naive-cli | PASS | 10.34x faster (41.02ms naive -> 3.966ms rattle, eq=True) | 3.966 |
| speed:sandbox-warm-vs-naive-subprocess | PASS | 17.4x faster (66.42ms naive -> 3.817ms rattle, eq=True) | 3.817 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 678.195 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
