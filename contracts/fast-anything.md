# Contract: fast-anything optimization (software_factory/blueprints.py:200)

## Requires
- A repeatable workload command with deterministic output exists before any edit.
- The baseline is profiled first; the hotspot is measured, not guessed.
- Edits happen in a private copy or factory worktree, never directly on main.

## Ensures
- Optimized output is byte-identical to baseline output on the workload (equivalence).
- Project checks and tests pass unchanged; no test is deleted or weakened.
- Median speedup is at least 1.10x and the gain is clear of benchmark noise.
- Peak memory stays within 1.25x of baseline unless the contract is renegotiated.
- The diff touches only the hotspot scope; contracts are never silently weakened.
- A signed receipt records before/after medians, noise, output hashes, and verdict.

## Failure modes
- Output differs, exit code differs, or memory budget is exceeded: verdict rejected, patch cannot apply.
- Gain inside noise or below 1.10x: verdict inconclusive, patch cannot apply; rerun longer.
- Workload is non-deterministic: stop and fix the workload before optimizing.

## Assumptions
- Timing is measured on one machine with interleaved A/B runs; absolute numbers do not transfer.
- Static hotspot scores are hypotheses until a profile confirms them.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
