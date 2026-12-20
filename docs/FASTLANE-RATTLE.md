# Rattle Fastlane

Contract-first performance optimization as a factory harness brake, written
around Rattle. Inspired by the workflow popularized by
[EL4CTEO/fast-anything](https://github.com/EL4CTEO/fast-anything) (7,970 stars
at Dec 20, 2026 check; MIT/Apache-2.0): profile the real command, test a fix
in a private copy, and prove the time saved with the diff and memory cost.
This is an independent implementation; no upstream code is copied.

## The Rattle difference

Fast Anything asks: is it faster with the same output? Rattle Fastlane makes
that a contract the factory cannot silently weaken:

- `contracts/fast-anything.md` — requires/ensures/failure modes/assumptions.
- `rattle-fastlane/src/lib.rt` — the verdict core written in Rattle (`.rt`),
  with `ensures` clauses: a win implies identical output, passing checks,
  speedup >= 1100 permille, gain clear of noise, memory <= 1250 permille.
- The Python harness mirrors the `.rt` decision until Anthropic's
  research-preview Rattle/AnTT toolchain runs in CI. Honest limit: the `.rt`
  scaffold is not yet compiled or proved here, and the gate forbids
  `unproved`/`axioms` escapes instead of pretending otherwise.

## Harness flow

1. Neon orchestrator: `sf fast scan` ranks hotspot hypotheses across 12+
   languages (nested loops, I/O or query in loop, quadratic accumulation,
   sort/regex/membership scans in loops). Rankings are hypotheses.
2. `sf fast plan` scaffolds the Rattle contract + `.rt` source and emits
   work order `WO-FAST-01` scoped to the measured hotspot.
3. Helium coder edits only in a factory worktree (private copy).
4. Carbon / Claude Opus verifies: `sf fast verify --before ... --after ...`
   runs interleaved A/B benchmarks. Verdict is `win` only when output is
   byte-identical, exit codes match, median speedup >= 1.10x, the gain is
   clear of noise, and peak memory stays within 1.25x. Otherwise
   `inconclusive` or `rejected`, and the fastlane gate blocks the merge.
5. Receipt: `.factory/fastlane-receipt.json` records medians, noise, output
   SHA-256 hashes, memory ratio, and verdict.

## Try it

```sh
sf fast demo
sf fast scan --repo .
sf fast plan --repo .
sf fast verify --repo . --before "python3 slow.py" --after "python3 fast.py"
```

Workloads run with your permissions. Use trusted projects and disposable
data. Absolute timings do not transfer between machines; the contract is
about identical output and a gain clear of noise on the same machine.
