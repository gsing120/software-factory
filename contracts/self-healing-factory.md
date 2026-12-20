# Contract: self-healing factory

## Requires
- Every failure is recorded as a lesson with a stable signature.
- Heal actions come from a fixed taxonomy, never invented per incident.
- People steer: judgment calls stay with a human.

## Ensures
- A recurring lesson is promoted to company-wide rules every loop reads.
- Automatic healing applies only to safe actions: context shrink, scope split, gate rerun, tier escalation.
- Contract weakening, test deletion, tamper, and auth failures are never auto-healed; they enter the human steering queue.
- The verdict core is written in Rattle (rattle-heal/src/lib.rt) and mirrored by the harness.

## Failure modes
- Unknown failure class: record, retry once at a higher tier, then human steering.
- Lesson store unreadable: report plainly, heal nothing.

## Assumptions
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.
