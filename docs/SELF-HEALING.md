# Self-learning, self-healing factory

A software factory is one that learns and heals itself. Agents do the core
work, people work alongside them steering and making the calls, and every
lesson improves the entire company. The basic unit is an agent working in a
loop; the factory is many of those loops running at once.

## How ours does it

Loops running in this factory: coder, cold-review, fastlane, mesh, and the
learning loop itself. Each loop records failures as lessons with stable
signatures (`.factory/memory.jsonl`, already matched back into coder prompts
by scope). The learning lane closes the rest of the circuit:

- **Classify:** every failure maps to a fixed taxonomy (test, typecheck,
  lint, context, timeout, contract, tamper, auth) with one heal action each.
  Actions are never invented per incident.
- **Heal automatically, only when safe:** shrink context, split scope,
  rerun the failing gate, escalate tier with matched lessons.
- **People steer:** contract weakening, test deletion, tamper, and auth
  failures are never auto-healed. They enter `.factory/steering-queue.json`
  for a human decision.
- **Every lesson improves the company:** a lesson that recurs is promoted
  to `.factory/LESSONS.md`, company-wide rules every loop reads before work.
  One loop's failure teaches all the others.
- **Rattle verdict core:** `rattle-heal/src/lib.rt` states the rule as
  `ensures` clauses. Honest limit: the `.rt` scaffold is not yet compiled by
  the research-preview Rattle toolchain, dated in the contract.

## Commands

```bash
python3 -m software_factory heal demo
python3 -m software_factory heal report --repo .
python3 -m software_factory heal promote --repo .
python3 -m software_factory heal plan --repo .
```

Demo result: 5 loops, 3 lessons, 1 promoted company-wide, 2 auto-healable,
1 sent to human steering (the contract-weakening lesson).
