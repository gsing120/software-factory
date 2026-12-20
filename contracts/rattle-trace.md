# Contract: rattle-trace observability

## Requires
- effects: none
- Signals are the factory's own files: events, state, lessons, steering queue.

## Ensures
- Logs, metrics, traces, errors, and steering replay correlate by order id in one report.
- Every error carries a heal category and whether a human must decide.
- An empty factory reports verdict empty, never fabricated signals.
- Queries search all signal kinds and return only real matches.

## Failure modes
- Corrupt JSON lines are skipped, never crash the report.

## Assumptions
- @assumed(review-by: 2027-01-20) .rt verdict core not yet compiled by the research-preview Rattle toolchain.
