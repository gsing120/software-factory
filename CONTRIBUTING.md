# Contributing

Contributions are welcome!

## Principles

1. **Zero runtime dependencies**: Everything runs on Python 3.11+ standard library and `git`.
2. **Deterministic brakes decide; LLMs advise**: Gates, holdout integrity hashes, DAG validation, and signed receipts are strictly deterministic code.
3. **Cold review isolation**: Reviewer prompts must never receive coder logs or reasoning traces.
4. **Token efficiency**: Keep prompts scoped and diff-compressed on retries.
5. **No hardcoded personal paths or secrets**: Keep everything portable and CI-ready.

## Running Tests

```sh
python3 -m unittest discover -s tests -v
python3 -m software_factory demo
python3 -m software_factory doctor --fail-under 80
```

## Pull Requests

- Keep changes focused and accompanied by `unittest` coverage.
- Run the full test suite before opening a PR.
- Add concise docs when introducing a new config field, CLI subcommand, or routing rule.
