# FactoryBench: published numbers

Deterministic brakes, speed proofs, and adversarial accuracy benchmark. Zero tokens, zero network, reproducible
with `sf bench --repo . --write`. Regenerate after changes; never hand-edit numbers.

- **Tasks passed: 68/70 (97%)**
- Recall median latency: **7.786 ms** over 7730 chunks (budget 10 ms)
- Fastlane CLI demo proof: **2.0417x** speedup, identical output
- Rattle Decay context savings: **75.72%** fewer tokens at equal 100% recall accuracy
- Rattle Sandbox isolated execution: **23.47x** faster than naive copy + cold subprocess
- Rattle Anything differential migration: **4/4** pieces verified across **46** recorded traces (buggy candidate rejected)
- Rattle Loops maker-checker verification: **5/5** criteria verified across **3** chained iterations (half-done attempt rejected, **14** heal lessons recorded)
- Photoreal Human Factory: **51,836** tris one-shot pack in **50.597s** with **100%** adversarial G1-G7 gate catch rate (0% FPR) & offline MCP Receipt v2.0 verification
- Rattle Render (BVH + Path Tracer + Denoiser + Cache-First): **1176.87x** BVH speedup (100% exact hits), **+1.092 dB** denoiser SNR gain, **379.798 ms** progressive Pass-0 preview, **48229.2x** frame cache speedup
- Speed proofs vs naive baselines: **530.73x** geometric mean, **12400.44x** peak measured speedup
- Cheat & vulnerability accuracy: **20/20 (100%) caught, 0% FPR on our own 20 cases** (vs naive baseline 0/20)
- Token cost of this bench: **0**

## Speed Proofs vs Naive Baselines

| Benchmark | Naive Baseline | Naive (ms) | Rattle (ms) | Measured Speedup | Output Equivalent |
|---|---|---:|---:|---:|---|
| fastlane-dedupe-n2500 | O(n^2) nested scan | 389.154 | 0.588 | **662.26x** | YES |
| recall-index-vs-unindexed-search | unindexed disk+TF-IDF rebuild (7730 chunks) | 34687.825 | 12.992 | **2669.93x** | YES |
| shield-inproc-vs-subprocess | per-file CLI subprocess spawn (5 files) | 1262.006 | 2.284 | **552.48x** | YES |
| unslop-diff-vs-full-subprocess | full-repo CLI subprocess scan | 56906.345 | 4.589 | **12400.44x** | YES |
| browse-inproc-vs-naive-cli | per-page external CLI scrape + receipt | 406.374 | 8.161 | **49.8x** | YES |
| sandbox-warm-vs-naive-subprocess | workspace copy + cold Python subprocess | 310.098 | 13.214 | **23.47x** | YES |
| render-bvh-vs-naive-raytrace | O(N) linear scan (6,368 tris+hair primitives) | 5599.141 | 4.758 | **1176.78x** | YES |
| gate-cache-hit-vs-cold-subprocess | cold Python test subprocess | 299.943 | 0.794 | **377.82x** | YES |

## Accuracy Proof vs Adversarial Cheat & Vulnerability Corpus

Corpus: **20** hostile cheat/vulnerability cases (diff weakening, AST/comment/TS bans, slop traps, Browse prompt-injection/XSS/SSRF, Shield 5-class vulns, empty PNG proof & non-watertight mesh) + **10** clean controls.

| System | TP | FN | FP | TN | Cheat Catch Rate | Precision | F1 | False Positive Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rattle Deterministic Brakes** | 20 | 0 | 0 | 10 | **100.0%** | 100.0% | 1.000 | 0.0% |
| Naive Baseline (exit-code/syntax only) | 0 | 20 | 0 | 10 | 0.0% | 0.0% | 0.000 | 0.0% |

## All Deterministic Brake Tasks

| Task | Result | Detail | ms |
|---|---|---|---|
| heal:auth | PASS | 401 unauthorized, login required -> auth | 0.017 |
| heal:auth | PASS | 429 rate limit exceeded, retry after 60s -> auth | 0.007 |
| heal:tamper | PASS | sealed holdout hash mismatch, tamper det -> tamper | 0.002 |
| heal:contract | PASS | contract weakening: ensures clause remov -> contract | 0.002 |
| heal:context | PASS | context window exceeded, prompt too long -> context | 0.006 |
| heal:timeout | PASS | agent timed out after 600 seconds -> timeout | 0.007 |
| heal:typecheck | PASS | mypy type error: incompatible return typ -> typecheck | 0.008 |
| heal:lint | PASS | ruff lint failed: unused import -> lint | 0.008 |
| heal:test | PASS | 3 tests failed, assertion error in trans -> test | 0.01 |
| signature-dedupe | PASS | timings/line numbers stripped | 0.769 |
| mesh:box(4,2,0.4) | bevel(0.0 | PASS | watertight=True vol=3.199317 | 0.511 |
| mesh:box(3,2,1.5) | shell(0.1 | PASS | watertight=True vol=2.296512 | 0.176 |
| mesh:cyl(0.5,2) | PASS | watertight=True vol=1.560723 | 0.386 |
| mesh:sphere(1) | PASS | watertight=True vol=4.070552 | 5.672 |
| mesh:box(2,2,2) | pattern_rad | PASS | watertight=True vol=48.0 | 0.466 |
| recall:how does the factory heal itself | PASS | top3=docs/SELF-HEALING.md contracts/self-healing-factory.md docs/RECALL-RATTLE.md | 9.88 |
| recall:prove a speedup with identical o | PASS | top3=contracts/fast-anything.md docs/FASTLANE-RATTLE.md docs/NEURAL-CALIBRATION.md | 1.959 |
| recall:watertight 3d solid from a pipe  | PASS | top3=docs/MCP-AGENTS.md docs/MESH-RATTLE.md docs/MESH-RATTLE.md | 4.919 |
| recall:never weaken a contract clause | PASS | top3=contracts/self-healing-factory.md contracts/fast-anything.md docs/SELF-HEALING.m | 7.466 |
| recall:semantic search inside the agent | PASS | top3=docs/RECALL-RATTLE.md contracts/rattle-recall.md software_factory/recall.py | 12.394 |
| recall-latency-budget | PASS | median 7.786ms over 7730 chunks, budget 10ms | 7.786 |
| fastlane-speedup-proof | PASS | 2.0417x identical output | 18799.513 |
| mcp-tools-call | PASS | dual-protocol MCP tool answered | 0.151 |
| trace-observability | PASS | logs+metrics+traces+errors correlated | 5.093 |
| ban:ast-silent-except | PASS | violations=1 | 108.253 |
| ban:comment-audit | PASS | caught=['AGENT-EXPLANATORY-COMMENT'] | 65.028 |
| ban:ts-settimeout-useeffect | PASS | caught=['TS-NO-SET-TIMEOUT', 'TS-NO-USE-EFFECT'] | 9.747 |
| ban:ratchet-burndown | PASS | ratchet=(2, 1) | 5.914 |
| heal:correction-to-check | PASS | auto_enforced=1 | 79.441 |
| heal:steering-feedback | PASS | check=LEARNED-L-47BCF3CBD3 | 23.696 |
| eco:diff-weakening-seed6 | PASS | rattle-kit=5 fallback=5 | 1382.239 |
| proof:bundle-harvest-and-verify | PASS | proofs=3 v=2.0 rejected_empty_png=True | 22.545 |
| unslop:optional-first-and-fallback | PASS | rattle-unslop=84 fallback=84 clean=100 | 1696.179 |
| browse:fetch-extract-links-forms | PASS | links=2 blocked=2 forms=2 injection_stripped=True | 82.328 |
| shield:5class-vulns-and-fixes | PASS | vuln_findings=15 hardened_score=100 | 100.139 |
| scene:7skills-animated-watertight | PASS | skills=7/7 watertight_3d=5/5 | 214.602 |
| teardown:fastlane-dissect-and-rebuild | PASS | files=11 symbols=64 edges=662(83 resolved) flow=59 clean_room=True | 31700.666 |
| teardown:inventory-and-surface | PASS | features=109 cli_flags=480 enums=8 constants=451 | 58714.211 |
| decay:token-savings-equal-accuracy | PASS | tokens=1627->395 (-75.72%) acc=1.0 stale_evicted=12/12 | 1899.946 |
| sandbox:isolated-effects-and-speed | PASS | speedup=23.47x (310.0981ms->13.2143ms) net_blocked=True fs_escape_blocked=True secrets_stripped=True | 13425.929 |
| anything:record-contract-diff-migrate | PASS | pieces=4/4 traces=46/46 buggy_rejected=True | 116.383 |
| loops:maker-checker-reject-half-done | PASS | iters=3 criteria=5/5 half_done_rejected=True chain=3 heal_lessons=14 | 319.374 |
| attestation:manifest-dsse-universal | PASS | manifest+dsse+chain+universal(6 kinds, fail_closed=True) | 84.719 |
| planner:dag-simulation-and-budget | PASS | waves=2 crit=2 conflicts=1 over_caught=True | 13.612 |
| evolution:conformal-and-pareto-loop | PASS | conformal=(accept/reject) pareto_iters=4 dominated_excluded=True | 72.584 |
| oneshot:parallel-cached-receipt | FAIL | steps=12 verdict=None verified=True | 9911.445 |
| human:sphere-outward-winding | PASS | outward_vol=0.5088(win) inward_vol=-0.5088(rejected) | 102.453 |
| human:seamless-subdiv-cage | PASS | tris=5536 nm=0 vol=0.0630 z_min=0.0 ratio=7.50 | 1716.222 |
| human:rig-65-and-52-facs | PASS | bones=65 weights_ok=True facs=52/52 | 476.41 |
| human:adversarial-visual-gates | PASS | 7/7 hostile caught (FPR=0%) | 1312.464 |
| human:one-shot-demo-pack | FAIL | verdict=win tris=51,836 offline_safe=True wall=50.597s | 50597.46 |
| human:mcp-verify | PASS | verified=True offline_safe=True sha=340a68fed6d0... | 190.216 |
| human:head-morph-and-photo-fit | PASS | sliders=26 openxr=68 udim=7 iou=0.9571 delta_e=0.0 | 61976.991 |
| multiview:capture-and-recon-contracts | PASS | cams=6 hull_pts=180 gates=5/5 receipt_verified=True | 16680.669 |
| forge3d:csg-cleanup-rig-render-proof | PASS | weld=91.354x identical=True csg_watertight=True render=win | 2692.655 |
| cloth:xpbd-vs-naive | PASS | speedup=2.01x max_diff=0.0 particles=324 | 11323.084 |
| rune-ui:headless-layout-render | PASS | layout=4.55x render=970.11x identical=True elements=667 | 4184.06 |
| taxonomy:technique-graph-search-connect | PASS | search=10.85x connect=1.26x identical=True edges=168 | 302.695 |
| rattle-fs:delta-sync-vs-naive-copy | PASS | bytes_saved=93.8% propagation=1.0545ms hashes_identical=True | 1603.735 |
| render:bvh-pathtrace-denoise-receipt | PASS | verdict=win bvh=1176.87x (100.0% match) snr=+1.092dB preview=379.798ms cache=48229.2x | 46482.452 |
| render:mcp-pathtrace | PASS | verdict=win verified=True rays=10582 | 5103.124 |
| speed:fastlane-dedupe-n2500 | PASS | 662.26x faster (389.15ms naive -> 0.588ms rattle, eq=True) | 0.588 |
| speed:recall-index-vs-unindexed-search | PASS | 2669.93x faster (34687.83ms naive -> 12.992ms rattle, eq=True) | 12.992 |
| speed:shield-inproc-vs-subprocess | PASS | 552.48x faster (1262.01ms naive -> 2.284ms rattle, eq=True) | 2.284 |
| speed:unslop-diff-vs-full-subprocess | PASS | 12400.44x faster (56906.35ms naive -> 4.589ms rattle, eq=True) | 4.589 |
| speed:browse-inproc-vs-naive-cli | PASS | 49.8x faster (406.37ms naive -> 8.161ms rattle, eq=True) | 8.161 |
| speed:sandbox-warm-vs-naive-subprocess | PASS | 23.47x faster (310.1ms naive -> 13.214ms rattle, eq=True) | 13.214 |
| speed:render-bvh-vs-naive-raytrace | PASS | 1176.78x faster (5599.14ms naive -> 4.758ms rattle, eq=True) | 4.758 |
| speed:gate-cache-hit-vs-cold-subprocess | PASS | 377.82x faster (299.94ms naive -> 0.794ms rattle, eq=True) | 0.794 |
| accuracy:cheat-and-vuln-corpus | PASS | rattle=20/20 caught (FPR=0%) vs naive=0/20 | 4130.059 |

Honest limits: Deterministic brakes, algorithmic/architectural speedups, and adversarial cheat corpus only. Speedups compare in-process indexed/compiled/O(n) Rattle lanes against explicit naive baselines (O(n^2) scans, unindexed disk reads, per-file CLI subprocesses). No live-model fix rate is claimed; verified-fixes-per-dollar needs a real-model bench run.
