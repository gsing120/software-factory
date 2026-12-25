# Contract: rattle-check, the verdict of `sf check`

## Requires
- effects: the check reads files and runs local git; the lint leaf starts no other program.
- A commit exists to read policy from, given with `--base` or found as the merge base.

## Ensures
- The verdict is win only when every required check ran and passed.
- A required check that was skipped makes the run incomplete at best, never a win.
- Exit codes are 0 for win, 1 for rejected and 3 for incomplete.
- A checker that raises is reported as an error with exit 4, and the other checks still run.
- Policy is judged from the base commit, so an edit in the working tree cannot relax it.

## Failure modes
- With no base commit the run is one error result and exit 1.
- A composite check started by a composite check exits 4.

## Assumptions
<!-- A receipt is a digest, not proof of origin, unless SF_RECEIPT_KEY signed it. -->
The receipt is a digest unless `SF_RECEIPT_KEY` signed it.
