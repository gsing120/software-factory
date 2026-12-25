"""WP3: a setting that is misspelled or mistyped stops the run instead of being dropped."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from software_factory.bans import load_ban_rules
from software_factory.config import ConfigError, FactoryConfig, parse_factory_toml

ROOT = Path(__file__).resolve().parent.parent


class StrictConfigTests(unittest.TestCase):
    def assert_rejected(self, text: str, pattern: str) -> ConfigError:
        with self.assertRaisesRegex(ConfigError, pattern) as caught:
            parse_factory_toml(text)
        return caught.exception

    def test_typo_key_names_nearest(self) -> None:
        err = self.assert_rejected('[gates]\nlint_cmnd = "x"\n', r"\[gates\] lint_cmnd is not a setting. Did you mean lint_cmd\?")
        self.assertEqual((err.table, err.key), ("gates", "lint_cmnd"))

    def test_typo_table_names_nearest(self) -> None:
        self.assert_rejected('[gate]\nlint_cmd = "x"\n', r"\[gate\].*Did you mean \[gates\]\?")

    def test_wrong_table_rejected(self) -> None:
        self.assert_rejected('[factory]\nlint_cmd = "x"\n', r"It belongs in \[gates\]")

    def test_string_for_bool_rejected(self) -> None:
        self.assert_rejected('[gates]\nban_guard = "false"\n', r"\[gates\] ban_guard must be true or false")

    def test_int_for_command_rejected(self) -> None:
        self.assert_rejected("[gates]\nlint_cmd = 0\n", r"\[gates\] lint_cmd must be a string")

    def test_list_for_command_rejected(self) -> None:
        self.assert_rejected('[gates]\ntest_cmd = ["a", "b"]\n', r"\[gates\] test_cmd must be a string")

    def test_bad_number_names_key(self) -> None:
        for text, key in (('[budget]\nmax_cost_usd = "lots"\n', "max_cost_usd"),
                          ("[budget]\nmax_parallel = true\n", "max_parallel"),
                          ('[models.coder]\nmodel_id = "m"\ninput_cost_per_1m = "x"\n', "input_cost_per_1m")):
            self.assert_rejected(text, key)
        with self.assertRaisesRegex(ConfigError, "SF_MAX_COST_USD"):
            FactoryConfig.load(env={"SF_MAX_COST_USD": "lots"})

    def test_model_table_needs_model_id_and_known_tier(self) -> None:
        self.assert_rejected('[models.coder]\neffort = "low"\n', "model_id")
        self.assert_rejected('[models.codr]\nmodel_id = "m"\n', r"Did you mean coder\?")

    def test_typecheck_mode_is_closed(self) -> None:
        self.assert_rejected('[check]\ntypecheck = "requird"\n', "auto, required, off")

    def test_check_and_memory_tables(self) -> None:
        cfg = parse_factory_toml('[check]\ntypecheck = "off"\nstrict = true\n[memory]\nsources = ["A.md"]\n')
        self.assertEqual((cfg.check.typecheck, cfg.check.strict, cfg.check.full_timeout_s), ("off", True, 1800))
        self.assertEqual((cfg.memory.sources, cfg.memory.judgment_cap_bps), (("A.md",), 3000))

    def test_broken_toml_is_a_config_error(self) -> None:
        self.assert_rejected("[gates\n", "not valid TOML")

    def test_repo_factory_toml_loads_strict(self) -> None:
        FactoryConfig.load(ROOT, env={})

    def test_rendered_default_config_loads_strict(self) -> None:
        cfg = FactoryConfig()
        self.assertEqual(parse_factory_toml(cfg.to_toml()).gates, cfg.gates)

    def test_env_overrides_still_apply(self) -> None:
        cfg = FactoryConfig.load(ROOT, env={"SF_RUNNER": "mock", "SF_MAX_PARALLEL": "7"})
        self.assertEqual((cfg.runner, cfg.budget.max_parallel), ("mock", 7))

    def test_lenient_load_skips_unknown_names_but_not_bad_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "factory.toml"
            path.write_text('[gates]\nlint_cmnd = "x"\n[other]\na = 1\n', encoding="utf-8")
            FactoryConfig.load(Path(tmp), env={}, strict=False)
            with self.assertRaises(ConfigError):
                FactoryConfig.load(Path(tmp), env={})
            path.write_text('[gates]\nban_guard = "no"\n', encoding="utf-8")
            with self.assertRaises(ConfigError):
                FactoryConfig.load(Path(tmp), env={}, strict=False)


class StrictRulesTests(unittest.TestCase):
    def load(self, body: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.toml"
            path.write_text(body, encoding="utf-8")
            load_ban_rules(Path(tmp), packs=(), rules_file=str(path))

    def test_rules_file_typos_are_errors(self) -> None:
        rule = '[[rules]]\nid = "A-B"\n'
        for body, pattern in (
            (rule + 'patern = "x"\n', "Did you mean patterns"),
            (rule + 'severity = "eror"\n', "error, warning"),
            (rule + 'scope = "diff"\n', "diff_added"),
            (rule + 'engine = "regexp"\n', "regex"),
            (rule + 'max_count = "3"\n', "max_count"),
            ('[[rule]]\nid = "A-B"\n', "Did you mean rules"),
            ('[[rules]]\npatterns = ["x"]\n', "needs an id"),
        ):
            with self.subTest(body=body), self.assertRaisesRegex(ConfigError, pattern):
                self.load(body)

    def test_builtin_override_stays_partial(self) -> None:
        self.load('[[rules]]\nid = "PY-SILENT-EXCEPT"\nseverity = "warning"\n')


if __name__ == "__main__":
    unittest.main()
