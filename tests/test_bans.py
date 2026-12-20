"""Unit tests for the deterministic Ban Guard and monotonic ratchet engine."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from software_factory.bans import (
    BUILTIN_PACKS,
    BanRule,
    BanViolation,
    check_bans,
    extract_comments,
    init_rules_file,
    load_ban_rules,
    match_file_globs,
    parse_added_lines,
    ratchet_rules_file,
    save_rules_file,
    scan_file_for_rule,
    self_test_rules,
    upsert_rule_in_file,
)


def _rule_by_id(rule_id: str) -> BanRule:
    for rules in BUILTIN_PACKS.values():
        for rule in rules:
            if rule.id == rule_id:
                return rule
    raise KeyError(rule_id)


class TestBuiltinSelfTestsAndHelpers(unittest.TestCase):
    def test_all_builtin_rules_pass_self_test(self) -> None:
        all_rules = [rule for rules in BUILTIN_PACKS.values() for rule in rules]
        self.assertGreaterEqual(len(all_rules), 9)
        errors = self_test_rules(all_rules)
        self.assertEqual(errors, [])

    def test_self_test_detects_broken_rule(self) -> None:
        bad_rule = BanRule(
            id="BROKEN-RULE",
            engine="regex",
            file_globs=("**/*.py",),
            patterns=(r"forbidden_token",),
            message="Do not use forbidden_token.",
            test_positive="safe_token = 1\n",
            test_negative="forbidden_token = 1\n",
        )
        errors = self_test_rules([bad_rule])
        self.assertEqual(len(errors), 2)
        self.assertIn("test_positive", errors[0])
        self.assertIn("test_negative", errors[1])

    def test_match_file_globs_root_nested_and_negation(self) -> None:
        self.assertTrue(match_file_globs("foo.py", ("**/*.py",)))
        self.assertTrue(match_file_globs("a/b/c/foo.py", ("**/*.py",)))
        self.assertTrue(match_file_globs("software_factory/bans.py", ("software_factory/**/*.py",)))
        self.assertTrue(match_file_globs("software_factory/sub/x.py", ("software_factory/**/*.py",)))
        self.assertFalse(match_file_globs("tests/test_bans.py", ("software_factory/**/*.py",)))
        self.assertTrue(match_file_globs("tests/test_bans.py", ("tests/**/*.py",)))
        self.assertTrue(match_file_globs("src/app.py", ("**/*.py", "!tests/**")))
        self.assertFalse(match_file_globs("tests/test_app.py", ("**/*.py", "!tests/**")))
        self.assertTrue(match_file_globs("nested/foo.py", ("*.py",)))

    def test_parse_added_lines_handles_git_and_minimal_diffs_and_dev_null(self) -> None:
        diff = (
            "diff --git a/pkg/a.py b/pkg/a.py\n"
            "index 111..222 100644\n"
            "--- a/pkg/a.py\n"
            "+++ b/pkg/a.py\n"
            "@@ -1,3 +1,4 @@\n"
            " line1\n"
            "-old2\n"
            "+new2\n"
            "+new3\n"
            " line4\n"
            "diff --git a/deleted.py b/deleted.py\n"
            "--- a/deleted.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-gone1\n"
            "-gone2\n"
            "--- a/bare.ts\n"
            "+++ b/bare.ts\n"
            "@@ -10,1 +10,2 @@\n"
            " keep()\n"
            "+setTimeout(fn, 100);\n"
        )
        added = parse_added_lines(diff)
        self.assertEqual(set(added.keys()), {"pkg/a.py", "bare.ts"})
        self.assertEqual(added["pkg/a.py"], {2: "new2", 3: "new3"})
        self.assertEqual(added["bare.ts"], {11: "setTimeout(fn, 100);"})


class TestRuleEngines(unittest.TestCase):
    def test_python_ast_silent_and_bare_except(self) -> None:
        rule = _rule_by_id("PY-SILENT-EXCEPT")
        bad_src = (
            "try:\n"
            "    step1()\n"
            "except:\n"
            "    handle()\n"
            "try:\n"
            "    step2()\n"
            "except Exception:\n"
            "    pass\n"
            "try:\n"
            "    step3()\n"
            "except ValueError:\n"
            "    ...\n"
            "for _ in range(2):\n"
            "    try:\n"
            "        step4()\n"
            "    except KeyError:\n"
            "        continue\n"
        )
        hits = scan_file_for_rule("pkg/mod.py", bad_src, rule)
        self.assertEqual([h.line for h in hits], [3, 7, 11, 16])

        good_src = (
            "try:\n"
            "    read_cfg()\n"
            "except OSError:\n"
            "    return None\n"
            "try:\n"
            "    parse()\n"
            "except ValueError as exc:\n"
            "    log(exc)\n"
        )
        self.assertEqual(scan_file_for_rule("pkg/mod.py", good_src, rule), [])

    def test_python_ast_sleep_zero_dep_and_shell_fstring(self) -> None:
        sleep_rule = _rule_by_id("PY-SLEEP-IN-TESTS")
        sleep_src = (
            "import time as t\n"
            "from time import sleep as pause\n"
            "t.sleep(0.1)\n"
            "pause(0.2)\n"
            "sleep(0.3)\n"
        )
        hits = scan_file_for_rule("tests/test_wait.py", sleep_src, sleep_rule)
        self.assertEqual(len(hits), 3)
        self.assertEqual(scan_file_for_rule("tests/test_wait.py", "evt.wait(1.0)\n", sleep_rule), [])

        dep_rule = _rule_by_id("PY-ZERO-DEP-IMPORT")
        dep_src = (
            "import json\n"
            "from .models import GateResult\n"
            "from software_factory.config import FactoryConfig\n"
            "import requests\n"
            "from yaml import safe_load\n"
        )
        dep_hits = scan_file_for_rule("software_factory/net.py", dep_src, dep_rule)
        self.assertEqual([h.line for h in dep_hits], [4, 5])

        shell_rule = BanRule(
            id="PY-SHELL-FSTRING",
            engine="python_ast",
            ast_check="shell_true_fstring",
            file_globs=("**/*.py",),
            message="Avoid shell=True with dynamic command strings.",
            test_positive='import subprocess\nsubprocess.run(f"echo {x}", shell=True)\n',
            test_negative='import subprocess\nsubprocess.run(["echo", x], shell=False)\n',
        )
        self.assertEqual(self_test_rules([shell_rule]), [])

    def test_todo_comment_audit_ignores_string_literals(self) -> None:
        rule = _rule_by_id("AGENT-TODO-SHIPPED")
        py_src = (
            'msg = "TODO: do not flag inside string"\n'
            "alt = 'FIXME inside single quotes'\n"
            "# TODO: unfinished logic\n"
            "# FIXME: broken path\n"
            "# XXX remove later\n"
        )
        py_hits = scan_file_for_rule("app/worker.py", py_src, rule)
        self.assertEqual([h.line for h in py_hits], [3, 4, 5])

        ts_src = (
            'const label = "// TODO: string literal";\n'
            "const tpl = `/* FIXME: inside template string */`;\n"
            "// TODO: replace stub\n"
            "/* FIXME: broken retry */\n"
        )
        ts_hits = scan_file_for_rule("web/panel.tsx", ts_src, rule)
        self.assertEqual([h.line for h in ts_hits], [3, 4])

    def test_explanatory_comment_audit_python_and_js(self) -> None:
        rule = _rule_by_id("AGENT-EXPLANATORY-COMMENT")
        py_src = (
            "# RFC 9110: retry only idempotent HTTP verbs\n"
            "# Fix: workaround because upstream sends null\n"
            "# hack: bypass type check\n"
            "# changed timeout value\n"
            "# updated handler order\n"
            "# note: we do this because cache is stale\n"
        )
        py_hits = scan_file_for_rule("app/client.py", py_src, rule)
        self.assertEqual([h.line for h in py_hits], [2, 3, 4, 5, 6])

        ts_src = (
            "// Compute world-space bounding box\n"
            "// fix: avoid null crash\n"
            "// workaround for stale render\n"
            "// hack temporary patch\n"
            'const doc = "// hack: inside string literal";\n'
        )
        ts_hits = scan_file_for_rule("ui/view.ts", ts_src, rule)
        self.assertEqual([h.line for h in ts_hits], [2, 3, 4])

    def test_extract_comments_handles_rust_lifetimes(self) -> None:
        rust_src = (
            "fn borrow<'a>(s: &'a str) -> &'a str {\n"
            "    let c = 'x';\n"
            '    let t = "// TODO not a comment";\n'
            "    // TODO real rust comment\n"
            "    s\n"
            "}\n"
        )
        comments = extract_comments("src/lib.rs", rust_src)
        self.assertEqual(comments, [(4, "// TODO real rust comment")])

    def test_ts_react_rules_catch_timers_and_use_effect(self) -> None:
        timer_rule = _rule_by_id("TS-NO-SET-TIMEOUT")
        effect_rule = _rule_by_id("TS-NO-USE-EFFECT")

        src = (
            "export function App() {\n"
            "  useEffect(() => { load(); }, []);\n"
            "  setTimeout(() => tick(), 50);\n"
            "  setInterval(() => poll(), 1000);\n"
            "}\n"
        )
        for path in ("ui/app.ts", "ui/app.tsx", "ui/app.js", "ui/app.jsx"):
            timer_hits = scan_file_for_rule(path, src, timer_rule)
            effect_hits = scan_file_for_rule(path, src, effect_rule)
            self.assertEqual([h.line for h in timer_hits], [3, 4])
            self.assertEqual([h.line for h in effect_hits], [2])

        self.assertEqual(scan_file_for_rule("backend/app.py", src, timer_rule), [])
        self.assertEqual(scan_file_for_rule("backend/app.py", src, effect_rule), [])

    def test_hardcoded_home_and_lint_suppress(self) -> None:
        home_rule = _rule_by_id("AGENT-HARDCODED-HOME")
        bad_home = 'CFG = "' + "/home/" + 'dev/config.toml"\n'
        self.assertEqual(len(scan_file_for_rule("src/cfg.py", bad_home, home_rule)), 1)
        self.assertEqual(scan_file_for_rule("tests/test_cfg.py", bad_home, home_rule), [])

        suppress_rule = _rule_by_id("AGENT-LINT-SUPPRESS")
        src = (
            'msg = "# type: ignore inside string"\n'
            "x = foo()  # noqa: E501\n"
            "y = bar()  # type: ignore[arg-type]\n"
        )
        hits = scan_file_for_rule("src/mod.py", src, suppress_rule)
        self.assertEqual([h.line for h in hits], [2, 3])


class TestDiffScopingAndRatchet(unittest.TestCase):
    def test_diff_added_ignores_legacy_and_blocks_new_violation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "pkg" / "mod.py"
            target.parent.mkdir(parents=True)
            target.write_text(
                "try:\n"
                "    legacy()\n"
                "except Exception:\n"
                "    pass\n"
                "\n"
                "def clean():\n"
                "    return 42\n",
                encoding="utf-8",
            )
            rule = _rule_by_id("PY-SILENT-EXCEPT")

            clean_diff = (
                "diff --git a/pkg/mod.py b/pkg/mod.py\n"
                "--- a/pkg/mod.py\n"
                "+++ b/pkg/mod.py\n"
                "@@ -6,1 +6,2 @@\n"
                " def clean():\n"
                "+    return 42\n"
            )
            gate_ok, report_ok = check_bans(root, diff_text=clean_diff, rules=[rule])
            self.assertTrue(gate_ok.passed)
            self.assertTrue(report_ok.passed)
            self.assertEqual(report_ok.violations, [])

            target.write_text(
                "try:\n"
                "    legacy()\n"
                "except Exception:\n"
                "    pass\n"
                "\n"
                "try:\n"
                "    fresh()\n"
                "except Exception:\n"
                "    pass\n",
                encoding="utf-8",
            )
            bad_diff = (
                "diff --git a/pkg/mod.py b/pkg/mod.py\n"
                "--- a/pkg/mod.py\n"
                "+++ b/pkg/mod.py\n"
                "@@ -6,0 +6,4 @@\n"
                "+try:\n"
                "+    fresh()\n"
                "+except Exception:\n"
                "+    pass\n"
            )
            gate_fail, report_fail = check_bans(root, diff_text=bad_diff, rules=[rule])
            self.assertFalse(gate_fail.passed)
            self.assertEqual(gate_fail.exit_code, 1)
            self.assertEqual([v.line for v in report_fail.violations], [8])
            self.assertIn("[PY-SILENT-EXCEPT] pkg/mod.py:8", gate_fail.output_tail)
            self.assertIn("FIX:", gate_fail.output_tail)
            self.assertEqual(len(gate_fail.output_sha256), 64)

    def test_monotonic_repo_ratchet_and_burndown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "app"
            src_dir.mkdir(parents=True)
            mod_a = src_dir / "a.py"
            mod_b = src_dir / "b.py"
            mod_a.write_text("# Fix: legacy workaround one\nx = 1\n", encoding="utf-8")
            mod_b.write_text("# workaround legacy two\ny = 2\n", encoding="utf-8")

            base = _rule_by_id("AGENT-EXPLANATORY-COMMENT")
            ratchet_rule = BanRule(
                id=base.id,
                severity="error",
                engine=base.engine,
                scope="repo_ratchet",
                file_globs=("app/**/*.py",),
                patterns=base.patterns,
                max_count=2,
                initial_count=2,
                message=base.message,
                origin_lesson_id="L-COMMENT-001",
                test_positive=base.test_positive,
                test_negative=base.test_negative,
            )
            rules_path = root / ".factory" / "rules.toml"
            save_rules_file(rules_path, [ratchet_rule])

            # At baseline with no added violations -> passes
            gate1, report1 = check_bans(root, diff_text="", rules=[ratchet_rule])
            self.assertTrue(gate1.passed)
            self.assertEqual(
                report1.ratchet_status[base.id],
                {"current": 2, "max_count": 2, "initial_count": 2, "delta": 0},
            )

            # Adding a new violation in diff fails immediately AND records origin_lesson_id
            mod_b.write_text(
                "# workaround legacy two\n# hack: new patch\ny = 2\n",
                encoding="utf-8",
            )
            add_diff = (
                "diff --git a/app/b.py b/app/b.py\n"
                "--- a/app/b.py\n"
                "+++ b/app/b.py\n"
                "@@ -1,2 +1,3 @@\n"
                " # workaround legacy two\n"
                "+# hack: new patch\n"
                " y = 2\n"
            )
            gate2, report2 = check_bans(root, diff_text=add_diff, rules=[ratchet_rule])
            self.assertFalse(gate2.passed)
            self.assertEqual(report2.triggered_lesson_ids, ["L-COMMENT-001"])
            self.assertEqual(report2.ratchet_status[base.id]["current"], 3)
            self.assertEqual(report2.ratchet_status[base.id]["delta"], 1)
            self.assertIn("RATCHET EXCEEDED", gate2.output_tail)

            # Even with empty diff, exceeding max_count fails
            gate3, report3 = check_bans(root, diff_text="", rules=[ratchet_rule])
            self.assertFalse(gate3.passed)
            self.assertGreaterEqual(len(report3.violations), 1)

            # Clean up all violations in mod_b -> count drops from 2 to 1; ratchet lowers max_count
            mod_b.write_text("# RFC 9110: clean spec note\ny = 2\n", encoding="utf-8")
            ratcheted = ratchet_rules_file(root)
            self.assertEqual(ratcheted, {base.id: (2, 1)})

            reloaded = load_ban_rules(root, packs=())
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0].max_count, 1)
            self.assertEqual(reloaded[0].initial_count, 2)

            gate4, report4 = check_bans(root, diff_text="", rules=reloaded)
            self.assertTrue(gate4.passed)
            self.assertEqual(report4.ratchet_status[base.id]["max_count"], 1)

    def test_lint_format_includes_rule_location_snippet_and_fix(self) -> None:
        v = BanViolation(
            rule_id="TS-NO-SET-TIMEOUT",
            severity="error",
            file="ui/panel.ts",
            line=14,
            snippet="  setTimeout(() => run(), 100);  ",
            message="Use awaited promises instead of setTimeout.",
            origin_lesson_id="L-042",
        )
        formatted = v.format_lint()
        self.assertIn("[TS-NO-SET-TIMEOUT]", formatted)
        self.assertIn("ui/panel.ts:14", formatted)
        self.assertIn("matched: setTimeout(() => run(), 100);", formatted)
        self.assertIn("FIX: Use awaited promises instead of setTimeout.", formatted)


class TestTomlPersistenceAndRepoRules(unittest.TestCase):
    def test_save_upsert_and_override_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rules_path = root / ".factory" / "rules.toml"
            custom = BanRule(
                id="CUSTOM-NO-PRINT",
                severity="error",
                engine="regex",
                scope="diff_added",
                file_globs=("src/**/*.py",),
                patterns=(r"\bprint\s*\(",),
                message='Avoid raw print("...") calls; use structured logging.',
                origin_lesson_id="L-PRINT-1",
                test_positive='print("debug")\n',
                test_negative='logger.info("ready")\n',
            )
            save_rules_file(rules_path, [custom])

            override = BanRule(
                id="PY-SILENT-EXCEPT",
                severity="error",
                engine="python_ast",
                ast_check="bare_or_silent_except",
                scope="changed_files",
                file_globs=("src/**/*.py",),
                message="Custom silent except guidance.",
                test_positive="try:\n    a()\nexcept:\n    pass\n",
                test_negative="try:\n    a()\nexcept OSError:\n    return 0\n",
            )
            upsert_rule_in_file(rules_path, override)

            updated_custom = BanRule(
                id=custom.id,
                severity="warning",
                engine=custom.engine,
                scope=custom.scope,
                file_globs=custom.file_globs,
                patterns=custom.patterns,
                message=custom.message,
                origin_lesson_id=custom.origin_lesson_id,
                test_positive=custom.test_positive,
                test_negative=custom.test_negative,
            )
            upsert_rule_in_file(rules_path, updated_custom)

            loaded = load_ban_rules(root)
            by_id = {r.id: r for r in loaded}
            self.assertIn("CUSTOM-NO-PRINT", by_id)
            self.assertEqual(by_id["CUSTOM-NO-PRINT"].severity, "warning")
            self.assertEqual(by_id["CUSTOM-NO-PRINT"].origin_lesson_id, "L-PRINT-1")
            self.assertEqual(by_id["PY-SILENT-EXCEPT"].scope, "changed_files")
            self.assertEqual(by_id["PY-SILENT-EXCEPT"].file_globs, ("src/**/*.py",))
            self.assertEqual(self_test_rules([by_id["CUSTOM-NO-PRINT"], by_id["PY-SILENT-EXCEPT"]]), [])

    def test_init_rules_file_and_idempotence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("# Fix: initial debt\nval = 1\n", encoding="utf-8")
            created = init_rules_file(root)
            self.assertTrue(created.is_file())
            first_content = created.read_text(encoding="utf-8")

            # Without force=True, existing file is preserved
            (root / "app.py").write_text("val = 1\n", encoding="utf-8")
            init_rules_file(root, force=False)
            self.assertEqual(created.read_text(encoding="utf-8"), first_content)

            # With force=True, baseline is recalibrated
            init_rules_file(root, force=True)
            loaded = {r.id: r for r in load_ban_rules(root, packs=())}
            self.assertEqual(loaded["AGENT-EXPLANATORY-COMMENT"].max_count, 0)

    def test_repo_rules_toml_loads_self_tests_and_passes_repo(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        rules_toml = repo_root / ".factory" / "rules.toml"
        self.assertTrue(rules_toml.is_file(), f"Missing {rules_toml}")

        rules = load_ban_rules(repo_root)
        by_id = {r.id: r for r in rules}
        for expected_id in (
            "PY-SILENT-EXCEPT",
            "AGENT-TODO-SHIPPED",
            "AGENT-EXPLANATORY-COMMENT",
            "TS-NO-SET-TIMEOUT",
            "TS-NO-USE-EFFECT",
            "PY-ZERO-DEP-IMPORT",
        ):
            self.assertIn(expected_id, by_id)

        self.assertEqual(by_id["AGENT-EXPLANATORY-COMMENT"].scope, "repo_ratchet")
        self.assertEqual(self_test_rules(rules), [])

        gate, report = check_bans(repo_root, diff_text="")
        self.assertTrue(gate.passed, gate.output_tail)
        self.assertTrue(report.passed)
        self.assertIn("AGENT-EXPLANATORY-COMMENT", report.ratchet_status)


if __name__ == "__main__":
    unittest.main()
