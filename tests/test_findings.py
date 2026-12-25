"""WP1: one vocabulary for check states, findings and verdicts."""

from __future__ import annotations

import itertools
import unittest

from software_factory.findings import (
    CheckResult,
    CheckState,
    Finding,
    Verdict,
    decide_verdict,
    exit_code,
)


def _finding(**over: object) -> Finding:
    base = dict(rule_id="SF-X", path="a.py", line=3, what="w", why="y", fix="f")
    base.update(over)
    return Finding(**base)  # type: ignore[arg-type]


def _result(state: CheckState, required: bool, name: str = "c") -> CheckResult:
    return CheckResult(
        name=name,
        state=state,
        required=required,
        duration_ms=1,
        findings=(_finding(),) if state is CheckState.FAIL else (),
        reason="because" if state in (CheckState.NOT_RUN, CheckState.ERROR) else "",
    )


class VerdictTests(unittest.TestCase):
    def test_verdict_truth_table(self) -> None:
        options = list(itertools.product(CheckState, (True, False)))
        seen = 0
        for count in (1, 2, 3):
            for combo in itertools.product(options, repeat=count):
                results = [_result(state, required) for state, required in combo]
                required_states = {state for state, required in combo if required}
                if not required_states:
                    expected = Verdict.INCOMPLETE
                elif required_states & {CheckState.FAIL, CheckState.ERROR}:
                    expected = Verdict.REJECTED
                elif CheckState.NOT_RUN in required_states:
                    expected = Verdict.INCOMPLETE
                else:
                    expected = Verdict.WIN
                self.assertIs(decide_verdict(results), expected, combo)
                seen += 1
        self.assertEqual(seen, 584)

    def test_empty_results_is_incomplete(self) -> None:
        self.assertIs(decide_verdict([]), Verdict.INCOMPLETE)

    def test_exit_codes_are_0_1_3(self) -> None:
        self.assertEqual(
            [exit_code(v) for v in (Verdict.WIN, Verdict.REJECTED, Verdict.INCOMPLETE)], [0, 1, 3]
        )


class FindingTests(unittest.TestCase):
    def test_finding_requires_what_why_fix(self) -> None:
        for field in ("rule_id", "what", "why", "fix"):
            with self.assertRaisesRegex(ValueError, field):
                _finding(**{field: "  "})

    def test_text_render_is_four_lines(self) -> None:
        self.assertEqual(_finding().render().splitlines(), ["SF-X a.py:3", "what: w", "why: y", "fix: f"])

    def test_github_render_escapes_newlines_and_commas(self) -> None:
        line = _finding(path="a,b.py", what="x%\ny").render("github")
        self.assertEqual(line, "::error file=a%2Cb.py,line=3,title=SF-X::x%25%0Ay. f")

    def test_not_run_requires_reason(self) -> None:
        for state in (CheckState.NOT_RUN, CheckState.ERROR):
            with self.assertRaisesRegex(ValueError, "reason"):
                CheckResult(name="c", state=state, required=True, duration_ms=0)

    def test_fail_requires_finding(self) -> None:
        with self.assertRaisesRegex(ValueError, "finding"):
            CheckResult(name="c", state=CheckState.FAIL, required=True, duration_ms=0)


if __name__ == "__main__":
    unittest.main()
