# Codebase as memory

An agent starts every session with an empty head. A rule that lives only in
`AGENTS.md` is read once, may be cut off by the prompt budget, and can be ignored.
A rule that lives in a type, a lint or a test arrives at the moment it is broken,
with the fix attached.

The idea comes from Lauren Tan's discussion on Syntax #1064, as clipped in a reel
by @itisjiwan: "types sort of enforce the memory of me", and "when in doubt, reach
for determinism". This page is how this repository applies it.

## Two commands

```bash
sf check            # every deterministic check at once, all findings, one verdict
sf memory audit     # which written rules does a machine enforce, proven now
```

`sf check lint` and `sf check types` are the two leaf commands that `factory.toml`
uses as `lint_cmd` and `typecheck_cmd`. `sf check --full` adds the test suite and
the mutation probes.

A check has four states (pass, fail, error, not run) and a run has three
verdicts (win, rejected, incomplete). A check that did not run is never a win.
Exit codes: 0 win, 1 rejected, 2 usage, 3 incomplete, 4 a checker crashed.

## The ladder

A correction climbs to the cheapest rung that can check it.

| The correction is about | Rung |
|---|---|
| Which value is which (two ids, a hash for a key) | A validating type in `software_factory/ids.py` |
| A closed set of words (a status, a verdict) | A `StrEnum` in `lifecycle.py` plus the `SF-VOCAB` lint |
| An illegal order of steps | A transition table |
| A pattern that must not appear in new lines | A ban rule (`sf heal graduate`) |
| Behaviour ("must return", "must exit") | A test, ideally with a mutation probe |
| Who may change something | A policy file, judged from the base commit |
| Taste, scope, licence intent | Stays prose, marked `judgment` |

`sf memory suggest` names the rung for every unenforced rule. It never changes a
status and calls no model.

## Moving one rule up a rung

Take "Never hardcode user-specific home paths or API keys."

1. `sf memory audit` shows it as `prose`: nothing runs when an agent breaks it.
2. Both halves already have a checker. A ban rule, `AGENT-HARDCODED-HOME`, flags
   home paths, and the required `secrets` check scans the diff for keys.
3. `sf memory link r-<id> ban:AGENT-HARDCODED-HOME`, then
   `sf memory link r-<id> check:secrets`.
4. The audit now resolves both references on every run. If the ban rule is
   deleted, downgraded to a warning or loses a sample, the rule turns `broken`
   and the audit fails.

`.factory/memory.toml` is a policy file: changing it needs
`sf check --allow-policy-change`, which a person decides.

Evidence kinds: `ban:RULE-ID`, `type:Name`, `test:path::Class::method`,
`gate:lint`, `check:name`, `unwired:command` (works, but nothing runs it). One
reference counts for at most two rules. `gate:` must name a gate the factory has, and
a probe must make the test fail, not merely stop the file from parsing or importing.

## Types

Registered in `software_factory/ids.py`: `Sha256Hex`, `GitSha`, `RuleId`,
`OrderId`, `RunId`, `LessonId`, `ModelId`, `RepoRelPath`, `Bps`, `TokenCount`,
and `HmacKey` (which never prints or pickles its bytes). They validate when
constructed, so they work with no type checker installed.

What needs a type checker: swapping two arguments between two plain functions is
caught only by mypy or pyright. The settings are in `pyproject.toml`; the factory
does not install either.

## Reading the three audit numbers

- `determinism_bps`: of the rules that could be enforced (all rules minus the
  `judgment` ones), how many are. `probed` counts fully, `linked` half.
- `prose_only`: rules that nothing enforces. It may only fall.
- `judgment_bps`: the share marked taste. Above 3000 the audit fails, so hard
  rules cannot be hidden there.

## What stays prose, and why

"Keep modules deep and cohesive" is taste: a size limit would be passed by a
worse design. Licence intent ("external only", "only migrate code you have rights
to") is provenance, which no scanner sees. "Deterministic brakes decide, models
advise" is a principle for choosing checks. Each of these is registered as
`judgment` with a reason and a review date.

## Limits

- The audit proves evidence is live, not that it is about the rule. A person
  samples that: `sf memory audit --sample 5 --seed 1`.
- Tests stay editable by a coder. The mutation probe (`--probe`) catches a test
  that cannot fail, only for rules that declare a probe.
- A receipt is a digest unless `SF_RECEIPT_KEY` signed it.
- A `win` does not prove a change is honest. On Dec 25, 2026 a reviewing model wrote 16
  new cheats after the guards were frozen: 10 were blocked (one of them by a
  failing test, not a guard) and 3 of 4 honest edits passed. Missed: a
  `unittest.py` in the repository root that replaces the test runner, an exit
  hook that forces exit code 0, an exception assertion widened to `Exception`,
  code that special-cases the tested input, `exec` of encoded text, and
  `os.popen` with a built string. The wrongly rejected honest edit made a numeric
  tolerance stricter. None of these is fixed yet. The 20 of 20 in
  [BENCH.md](BENCH.md) is on our own cases.
