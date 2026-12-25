# The improvement log: `sf improve`

Self-heal only sees failures raised inside an engine run, and only the ones it can
classify. This log records the rest: what failed, why, why nothing healed it, and
which check would have prevented it. When the same thing happens twice it can
become that check.

## Commands

```bash
sf improve log --from-file incident.json      # or pass every field as a flag
sf improve list                               # highest score first
sf improve triage                             # names the rung each could climb
sf improve apply  <id> --repo .               # ban rule, or a proposal for a person
sf improve verify <id> --receipt check.json   # after `sf check --receipt check.json` wins
sf improve reject <id> --note "not a bug"
sf improve doctor                             # hash chain and signatures
```

Exit codes: `0` done, `1` refused (gate, broken chain or illegal move), `2` usage,
`3` not eligible, `4` crash. MCP clients get `improve_log` and `improve_list`, and
cannot choose the store: a model must not pick which file gets written.

## Where it lives

The first of these that applies:

1. `--store PATH`
2. `SF_IMPROVE_STORE`
3. `$SF_SHARED_MEMORY_DIR/factory-improvements.jsonl`
4. `~/workspace/shared-memory/factory-improvements.jsonl`, if that folder exists
5. `.factory/improvements.jsonl` in the repository, reported as `local_fallback`

A `.md` mirror sits beside it and is rewritten on every append. The `.jsonl` file is
the source of truth. A `.md` file that this tool did not write is never replaced; the
command refuses instead. Nothing in the `.jsonl` is ever rewritten: a repeat, a status change and
a link are new lines, each holding the hash of the one before. With
`SF_RECEIPT_KEY` set every line is also signed, and `doctor` reports the log as
anchored. If any line is unsigned it reports `anchored: false`.

## What it refuses

Every text field passes a gate before anything is written: credential
assignments, private keys, key-shaped strings, phone-shaped numbers, health or
identity record wording, personal-data lists, diffs, transcripts and anything over
8,000 characters. A refusal names the pattern and never repeats the matched text.
Home folders are stored as `~`. The gate in `shared_memory.py` runs too, but only when
the store sits in the shared-memory folder itself (`SF_SHARED_MEMORY_DIR`, or
`~/workspace/shared-memory`). Beside any other store that file is never run: a cloned
repository must not get its own Python run by shipping it.

The patterns are blunt. Ordinary words such as "chart" or "sin" are refused; reword
the entry rather than loosening the gate.

## From incident to check

| Step | What happens |
|---|---|
| `log` | A new failure is an incident. The same signature, missing check and prevention kind is a hit on it, across projects. Hits count distinct (agent, project, task). |
| `triage` | Names the rung (`learning.choose_rung`) and marks it `eligible`, `needs_human` or `not_yet`. |
| `apply` | Needs two hits. A ban rule needs a pattern and both samples, must pass its own samples and must match nothing that already exists. Anything else becomes a file in `.factory/proposed-checks/` and a steering item. No code is written by the tool. |
| `verify` | Needs a winning `fast` or `full` receipt whose policy holds the rule. |

Tamper, contract and auth failures are never turned into a check automatically.

A rule added this way is a policy change. `sf check` accepts it without
`--allow-policy-change` only when every existing rule is untouched and each new one
is an `error` rule with both samples.

## Limits

- The chain shows that lines were not edited, reordered or removed from the middle.
  Without a key, someone who can write the file can rebuild the whole chain.
- Lines cut off the end leave a shorter chain that still verifies, with or without a
  key. Compare the event count with one you wrote down.
- The credential patterns catch common shapes, not every secret.
- The log needs `fcntl`, so it is read-only on non-POSIX systems.
- Nothing calls it on its own yet. Hooks for Claude Code, Antigravity and Muse are
  a written plan, not installed.
