# Rattle Oneshot

A problem goes in as a sentence or a JSON spec. A verified result and a receipt
come out. Independent steps run at the same time, and steps whose inputs did not
change are replayed instead of run.

```bash
python3 -m software_factory oneshot templates
python3 -m software_factory oneshot plan "remove duplicate rows from a CSV"
python3 -m software_factory oneshot run  "remove duplicate rows from a CSV"
python3 -m software_factory oneshot run  "dedupe contacts.csv by email" --workdir out
python3 -m software_factory oneshot run  "verify this change" --repo . --tests test_bans,test_loops
python3 -m software_factory oneshot verify-receipt receipt.json --workdir out
```

`python3 -m software_factory.oneshot ...` is the same command with a faster start.

Exit codes of `run`: 0 passed, 1 a step failed, 2 the plan is not valid and
nothing ran, 3 triage only.

## Templates

| Template | What you get |
|---|---|
| `csv-dedupe` | A tool, its tests, an oracle and a worked example. With a file, the file cleaned and checked against the original |
| `dupe-files` | A tool that lists identical files and never deletes anything |
| `verify-change` | Doctor, ban rules, routing, scans and the tests that import what changed |
| `generic` | The problem written down with acceptance checks. **Not solved**, and the receipt says so |

A scaffolded tool only touches your file after its tests, its oracle and its
example passed. The original file is never written to.

`verify-change` picks at most 12 test modules and 4 files to scan. Whatever it
leaves out is listed in the plan. Use `--tests`, `--scan` and `--split-tests` to
choose yourself.

## Writing a spec

```json
{
  "problem": "Build the parser",
  "steps": [
    {"id": "src", "kind": "scaffold", "files": {"p.py": "print('ok')\n"}},
    {"id": "check", "kind": "verify", "depends_on": ["src"], "inputs": ["p.py"],
     "argv": ["{python}", "p.py"], "check": {"stdout_has": ["ok"]}}
  ]
}
```

- `kind` is `scaffold` (writes `files`), `run` or `verify`. A plan without a
  `verify` step is rejected.
- `argv` is a list; there is no shell. `{python}`, `{workdir}`, `{repo}` and
  `{factory}` are filled in.
- `inputs` are `root:path-or-glob` with root `workdir` (default), `repo`,
  `factory` or `abs`. `repo:@tracked` means every file git does not ignore.
- `outputs` are files the command must write. They are cached with the result.
- `check` accepts `exit`, `stdout_has`, `stderr_has`, `stdout_equals_file` and
  `min_tests`. Skipped tests do not count towards `min_tests`.
- `exclusive: true` runs the step with nothing beside it. Use it for anything that
  asserts on its own speed. `verify-change` sets it for such test modules.
- `env_allow` lists the host variables the step may see, `tools` the programs
  whose version matters, `cacheable: false` a step that must always run.

Rejected before anything runs: cycles, missing or duplicate ids, two steps
writing one file, paths that leave the work directory, unknown fields, and a step
that reads a file without depending on the step that writes it.

## When a cached result is used

The key covers the command, the content of every declared input, the environment
the step sees, the named tools, the interpreter, and the keys of the steps it
depends on. So one changed input re-runs that step and everything after it.

- A step gets no environment variable that is not in its key. Names that look like
  credentials are dropped even when allowed.
- An entry whose hash is wrong is deleted and counted as a miss.
- The check runs again on every replay. Failures are never stored.
- If an input changed while the step ran, the result is not stored.

**The weak point is an input nobody declared.** `--audit` records every file the
step's Python processes open in the repository and work directory, lists the ones
that were not declared, and refuses to store that step. It does not see files
opened by other programs, by Python started with `-S` or `-I`, or checks for
whether a file exists.

For test modules the inputs are found by following imports. A module that uses
`__file__`, dynamic imports or the package name in a string could read anything,
so it is keyed to every tracked file. In this repository that is most of them:
after an edit most tests run again. That is slower than guessing, and never stale.

## Receipts

Each step is a link in a hash chain with its times, exit code, output hashes,
cache state and check result. `verify-receipt` runs nothing. It checks the hashes,
then recomputes the verdict, the critical path, the counts and the ratio from the
steps, so changing the verdict or the counts and hashing again still fails. Editing
the steps as well, so that everything agrees, is only caught by a signature.

Set `SF_RECEIPT_KEY` to sign receipts. Without it a receipt proves that it was not
altered by accident or carelessly. It does not prove who wrote it, and
`verify-receipt` says so under `VALID`.

A speed-up is only printed against a receipt from the same plan on the same input
files, run with `--sequential --no-cache`:

```bash
python3 -m software_factory oneshot run plan.json --sequential --no-cache --receipt old.json
python3 -m software_factory oneshot run plan.json --baseline old.json --receipt new.json
```

The receipt also names the cause: parallel execution, cache effect, or a mix.
