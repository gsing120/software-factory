# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 70/70 (100%)**
- Recall median latency: **1.328 ms** over 9794 chunks (budget 10 ms)
- Fastlane CLI demo proof: **2.8207x** speedup, identical output
- Rattle Decay context savings: **75.72%** fewer tokens at equal 100% recall accuracy
- Rattle Sandbox isolated execution: **16.23x** faster than naive copy + cold subprocess
- Rattle Anything differential migration: **4/4** pieces verified across **46** recorded traces (buggy candidate rejected)
- Rattle Loops maker-checker verification: **5/5** criteria verified across **3** chained iterations (half-done attempt rejected, **14** heal lessons recorded)
- Human Factory: **51,836** tris one-shot pack in **8.048s** with **100%** adversarial G1-G7 gate catch rate (0% FPR) & offline MCP Receipt v2.0 verification
- Rattle Render (BVH + Path Tracer + Denoiser + Cache-First): **251.83x** BVH speedup (100% exact hits), **+1.092 dB** denoiser SNR gain, **50.02 ms** progressive Pass-0 preview, **5750.2x** frame cache speedup
- Speed proofs vs naive baselines: **214.37x** geometric mean, **10577.58x** peak measured speedup. The baselines are plain or uncached versions written for this bench, not other tools, and none of this says how much faster a real run is
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR on our own 20 cases** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 98.584 | 0.539 | **182.76x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (9794 chunks) | 16293.669 | 3.397 | **4797.12x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 269.145 | 2.253 | **119.48x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 14155.088 | 1.338 | **10577.58x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 75.736 | 3.2 | **23.67x** | YES |
| sandbox-warm-vs-naive-subprocess | workspace copy + cold Python subprocess | 79.91 | 4.924 | **16.23x** | YES |
| render-bvh-vs-naive-raytrace | O(N) linear scan (6,368 tris+hair primitives) | 794.712 | 3.156 | **251.81x** | YES |
| gate-cache-hit-vs-cold-subprocess | cold Python test subprocess | 33.04 | 0.794 | **41.61x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 1.835 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.367 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.009 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.039 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.45 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.678 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.526 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.677 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.505 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.578 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.494 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.186 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.395 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 1.658 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.245 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md contracts/self-healing-factory.md docs/RECALL-RATTLE.md | 1.226 |
| recall:prove a speedup with identical o | PASS | top3=contracts/fast-anything.md docs/FASTLANE-RATTLE.md docs/FASTLANE-RATTLE.md | 0.839 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 1.244 |
| recall:never weaken a contract clause | PASS | top3=contracts/self-healing-factory.md contracts/fast-anything.md docs/SELF-HEALING.m | 2.048 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md contracts/rattle-recall.md docs/COMBINATIONS.md | 2.14 |
| recall-latency-budget | PASS | median 1.328ms over 9794 chunks, budget 10ms | 1.328 |
| fastlane-speedup-proof | PASS | 2.8207x identical output | 2871.36 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.189 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 1.294 |
| ban:ast-silent-except | PASS | violations=1 | 1.354 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 2.356 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 0.853 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 1.759 |
| heal:correction-to-check | PASS | auto_enforced=1 | 3.114 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 3.053 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 101.892 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 4.035 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 268.604 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 28.318 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=15 hardened_score=100 | 17.959 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 56.074 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=11 symbols=63 edges=661(82 resolved) flow=58 clean_room=True | 3837.523 |
| teardown:inventory-and-surface | PASS | features=120 cli_flags=480 enums=22 constants=512 | 11157.128 |
| decay:token-savings-equal-accuracy | PASS | tokens=1627->395 (-75.72%) acc=1.0 stale_evicted=12/12 | 88.757 |
| sandbox:isolated-effects-and-speed | PASS | speedup=16.23x (79.9105ms->4.9241ms) net_blocked=True fs_escape_blocked=True secrets_stripped=True | 3020.86 |
| anything:record-contract-diff-migrate | PASS | pieces=4/4 traces=46/46 buggy_rejected=True | 45.277 |
| loops:maker-checker-reject-half-done | PASS | iters=3 criteria=5/5 half_done_rejected=True chain=3 heal_lessons=14 | 66.385 |
| attestation:manifest-dsse-universal | PASS | manifest+dsse+chain+universal(6 kinds, fail_closed=True) | 19.93 |
| planner:dag-simulation-and-budget | PASS | waves=2 crit=2 conflicts=1 over_caught=True | 10.77 |
| evolution:conformal-and-pareto-loop | PASS | conformal=(accept/reject) pareto_iters=4 dominated_excluded=True | 6.523 |
| oneshot:parallel-cached-receipt | PASS | steps=12/12 warm_hits=6 audit_undeclared=0 verified=True | 2162.168 |
| human:sphere-outward-winding | PASS | outward_vol=0.5088(win) inward_vol=-0.5088(rejected) | 4.679 |
| human:seamless-subdiv-cage | PASS | tris=5536 nm=0 vol=0.0630 z_min=0.0 ratio=7.50 | 294.529 |
| human:rig-65-and-52-facs | PASS | bones=65 weights_ok=True facs=52/52 | 204.058 |
| human:adversarial-visual-gates | PASS | 7/7 hostile caught (FPR=0%) | 494.929 |
| human:one-shot-demo-pack | PASS | verdict=win tris=51,836 offline_safe=True wall=8.048s | 8048.086 |
| human:mcp-verify | PASS | verified=True offline_safe=True sha=63fe7d1d2fb2... | 103.027 |
| human:head-morph-and-photo-fit | PASS | sliders=26 openxr=68 udim=7 iou=0.9571 delta_e=0.0 | 23201.302 |
| multiview:capture-and-recon-contracts | PASS | cams=6 hull_pts=180 gates=5/5 receipt_verified=True | 3079.459 |
| forge3d:csg-cleanup-rig-render-proof | PASS | weld=10.711x identical=True csg_watertight=True render=win | 581.877 |
| cloth:xpbd-vs-naive | PASS | speedup=3.71x max_diff=0.0 particles=324 | 3480.301 |
| rune-ui:headless-layout-render | PASS | layout=2.3x render=545.87x identical=True elements=667 | 1578.029 |
| taxonomy:technique-graph-search-connect | PASS | search=15.62x connect=3.61x identical=True edges=168 | 24.205 |
| rattle-fs:delta-sync-vs-naive-copy | PASS | bytes_saved=93.8% propagation=0.9387ms hashes_identical=True | 246.673 |
| render:bvh-pathtrace-denoise-receipt | PASS | verdict=win bvh=251.83x (100.0% match) snr=+1.092dB preview=50.02ms cache=5750.2x | 9279.148 |
| render:mcp-pathtrace | PASS | verdict=win verified=True rays=10582 | 958.511 |
| speed:fastlane-dedupe-n2500 | PASS | 182.76x faster (98.58ms naive -> 0.539ms rattle, eq=True) | 0.539 |
| speed:recall-index-vs-unindexed-search | PASS | 4797.12x faster (16293.67ms naive -> 3.397ms rattle, eq=True) | 3.397 |
| speed:shield-inproc-vs-subprocess | PASS | 119.48x faster (269.14ms naive -> 2.253ms rattle, eq=True) | 2.253 |
| speed:unslop-diff-vs-full-subprocess | PASS | 10577.58x faster (14155.09ms naive -> 1.338ms rattle, eq=True) | 1.338 |
| speed:browse-inproc-vs-naive-cli | PASS | 23.67x faster (75.74ms naive -> 3.2ms rattle, eq=True) | 3.2 |
| speed:sandbox-warm-vs-naive-subprocess | PASS | 16.23x faster (79.91ms naive -> 4.924ms rattle, eq=True) | 4.924 |
| speed:render-bvh-vs-naive-raytrace | PASS | 251.81x faster (794.71ms naive -> 3.156ms rattle, eq=True) | 3.156 |
| speed:gate-cache-hit-vs-cold-subprocess | PASS | 41.61x faster (33.04ms naive -> 0.794ms rattle, eq=True) | 0.794 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 1095.328 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
