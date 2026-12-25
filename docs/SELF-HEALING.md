# Self-learning, self-healing factory & correction-to-check pipeline

A software factory is one that learns and heals itself. Agents do the core
work, people work alongside them steering and making the calls, and every
recurring correction graduates from soft prose into a deterministic check.

## How ours does it

Loops running in this factory: coder, cold-review, fastlane, mesh, and the
learning loop itself. Each loop records failures as lessons with stable
signatures (`.factory/memory.jsonl`, matched back into coder prompts by scope):

- **Classify:** every failure maps to a fixed taxonomy (`tamper`, `contract`,
  `auth`, `context`, `timeout`, `typecheck`, `ban`, `lint`, `test`) with one
  heal action each. Diff-weakening (`assert-removed`, `skip-added`,
  `deleted-test-file`, `threshold-lowered`) classifies as `contract` and is
  never auto-healed.
- **Heal automatically, only when safe:** shrink context, split scope,
  rerun the failing gate, retry with ban remediation, or escalate tier.
- **Correction-to-check (`hit_count >= 2`):** `promote_lessons()` synthesizes
  executable checks automatically:
  - Pattern/archetype lessons (explicit `banned_pattern` from cold review or
    recognized anti-patterns like silent `except`/`pass`, `time.sleep`,
    `setTimeout`, `useEffect`, non-stdlib imports, `shell=True`) generate a
    self-tested diff-scoped `BanRule` in `.factory/rules.toml`.
  - Behavioral/logic regressions generate a `unittest` stub under
    `.factory/proposed-checks/test_lesson_<id>.py`. The stub asserts nothing
    about your code, so it is a **proposal**: the lesson stays `proposed_check`,
    its prose stays active and the graduation rate does not count it. A person
    writes the real test under `tests/`.
  - The graduation rate counts a rule only while its samples self-test, and a
    test only while a `[[rule.probe]]` on it in `.factory/memory.toml` passes.
  - Once enforced (`enforced_rule` / `enforced_test`), a lesson retires from
    active `.factory/LESSONS.md` prompt injection (`context.stable_prefix`
    strips the `## Enforced Deterministically` footer), reclaiming prompt tokens.
- **People steer & feed back:** judgment calls (`contract`, `tamper`, `auth`)
  never auto-promote; they queue in `.factory/steering-queue.json`. Human
  decisions via `sf heal steer`, `sf heal graduate`, or `sf heal correct`
  verify and write new rules into `.factory/rules.toml` (or a test proposal
  into `.factory/proposed-checks/`), clear the queue item, and log decisions to
  `.factory/steering-decisions.jsonl`.
- **The engine stops for a person:** a contract, tamper or auth failure is not
  retried and not escalated. Contract and tamper fail the order. An auth failure
  leaves it pending for `resume` and ends the run.
- **Rattle verdict core:** `rattle-heal/src/lib.rt` states both `may_auto_heal`
  and `may_auto_promote_check` as `@total` functions with `ensures` clauses,
  mirrored in `software_factory/learning.py`.

## Commands

```bash
python3 -m software_factory heal demo
python3 -m software_factory heal report --repo .
python3 -m software_factory heal promote --repo .
python3 -m software_factory heal graduate <lesson-id> --repo .
python3 -m software_factory heal steer <item-id> --decision enforce_rule --repo .
python3 -m software_factory heal correct --title no-eval --pattern '\beval\s*\(' \
  --message 'Use ast.literal_eval or an explicit parser.' --bad 'eval(x)' --repo .
python3 -m software_factory heal plan --repo .
```
