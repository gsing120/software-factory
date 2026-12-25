"""WP2: ids that validate at run time, and a key that cannot print itself."""

from __future__ import annotations

import json
import pickle
import re
import traceback
import unittest
from dataclasses import dataclass
from unittest import mock

from software_factory import ids
from software_factory.ids import (
    REGISTRY,
    Bps,
    Brand,
    BrandSpec,
    GitSha,
    HmacKey,
    OrderId,
    RepoRelPath,
    RunId,
    Sha256Hex,
    TokenCount,
    checked,
    key_text,
    self_probe,
)

SECRET = "correct-horse-battery-staple"


class BrandTests(unittest.TestCase):
    def test_brand_rejects_bad_and_keeps_json(self) -> None:
        with self.assertRaisesRegex(ValueError, r"Sha256Hex: invalid value 'xyz'"):
            Sha256Hex("xyz")
        digest = "a" * 64
        self.assertEqual(Sha256Hex(digest), digest)
        self.assertEqual(json.dumps({"h": Sha256Hex(digest)}), json.dumps({"h": digest}))
        branded = GitSha("b" * 40)
        self.assertIs(GitSha(branded), branded)

    def test_error_text_says_how_to_fix(self) -> None:
        with self.assertRaisesRegex(ValueError, r"OrderId: invalid value ''; expected /.*build ids with OrderId"):
            OrderId("")

    def test_int_and_path_brands(self) -> None:
        self.assertEqual(Bps(10000) + 0, 10000)
        for bad in (-1, 10001, True, "5"):
            with self.assertRaises(ValueError):
                Bps(bad)
        with self.assertRaises(ValueError):
            TokenCount(-1)
        self.assertEqual(RepoRelPath("a/..b/c.py"), "a/..b/c.py")
        for bad in ("/etc/passwd", "a/../b", "..", "a\\b", "a\0b", ""):
            with self.assertRaises(ValueError, msg=repr(bad)):
                RepoRelPath(bad)

    def test_checked_rejects_swap_and_raw_str(self) -> None:
        @checked
        @dataclass
        class Job:
            order: OrderId
            run: RunId

        Job(OrderId("o-1"), RunId("run-1"))
        with self.assertRaisesRegex(TypeError, r"Job.order: expected OrderId, got RunId 'run-1'"):
            Job(RunId("run-1"), OrderId("o-1"))
        with self.assertRaisesRegex(TypeError, "expected RunId, got str"):
            Job(OrderId("o-1"), "run-1")

    def test_checked_wraps_init_not_post_init(self) -> None:
        @dataclass
        class Late:
            order: OrderId
            parent: OrderId | None = None

        checked(Late)
        Late(OrderId("o-1"))
        with self.assertRaises(TypeError):
            Late("o-1")
        with self.assertRaises(TypeError):
            Late(OrderId("o-1"), "o-0")

    def test_hmac_key_never_prints(self) -> None:
        key = HmacKey(SECRET)
        seen = [repr(key), str(key), f"{key}", f"{key!r}", json.dumps({"k": key}, default=str)]
        try:
            raise RuntimeError(key)
        except RuntimeError:
            seen.append(traceback.format_exc())
        for text in seen:
            self.assertNotIn(SECRET, text)
            self.assertIn("redacted", text)
        with self.assertRaises(TypeError):
            pickle.dumps(key)
        self.assertEqual(key, HmacKey(SECRET.encode()))
        self.assertEqual(key.reveal(), SECRET.encode())

    def test_checked_never_echoes_a_raw_secret(self) -> None:
        @checked
        @dataclass
        class Signer:
            key: HmacKey

        with self.assertRaises(TypeError) as caught:
            Signer(SECRET)
        self.assertNotIn(SECRET, str(caught.exception))

    def test_from_env(self) -> None:
        with mock.patch.dict("os.environ", {"SF_RECEIPT_KEY": ""}):
            self.assertIsNone(HmacKey.from_env())
        with mock.patch.dict("os.environ", {"SF_RECEIPT_KEY": SECRET}):
            self.assertEqual(HmacKey.from_env(), HmacKey(SECRET))

    def test_key_text_opens_only_what_it_is_given(self) -> None:
        self.assertEqual(key_text(HmacKey(SECRET)), SECRET)
        self.assertEqual(key_text("plain"), "plain")
        self.assertEqual(key_text(None), "")

    def test_registry_self_probe_clean(self) -> None:
        self.assertEqual(self_probe(), [])
        self.assertGreaterEqual(len(REGISTRY), 5)

    def test_registry_requires_two_bad_samples(self) -> None:
        for name, spec in REGISTRY.items():
            self.assertGreaterEqual(len(spec.bad), 2, name)
        thin = {"OrderId": BrandSpec("OrderId", OrderId, ("o",), ("",))}
        self.assertEqual([f.rule_id for f in self_probe(thin)], ["SF-TYPE-PROBE"])

    def test_probe_fails_when_a_brand_accepts_everything(self) -> None:
        class Anything(Brand):
            __slots__ = ()
            _pattern = re.compile(".*", re.DOTALL)

        findings = self_probe({"Anything": BrandSpec("Anything", Anything, ("x",), ("", "../x"))})
        self.assertEqual(len(findings), 2)
        self.assertIn("accepted", findings[0].what)
        self.assertTrue(ids.__name__)


if __name__ == "__main__":
    unittest.main()
