"""The Blackwell switch (inkling/blackwell.py): on for compute capability 12.0 only by default, main's paths elsewhere."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from vllm_gguf_plugin.inkling import blackwell


def cuda(index=0):
    return SimpleNamespace(type="cuda", index=index)


class BlackwellGate(unittest.TestCase):
    def setUp(self):
        blackwell._capability.cache_clear()

    def tearDown(self):
        blackwell._capability.cache_clear()

    def check(self, capability, env=None):
        blackwell._capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", return_value=capability), \
                patch.dict("os.environ", env or {}, clear=True):
            return blackwell.enabled(cuda())

    def test_auto_is_compute_capability_8_6_12_0_and_12_1(self):
        self.assertTrue(self.check((8, 6)))
        self.assertTrue(self.check((12, 0)))
        self.assertTrue(self.check((12, 1)))
        for capability in ((8, 9), (9, 0), (10, 0)):
            with self.subTest(capability=capability):
                self.assertFalse(self.check(capability))
        self.assertTrue(self.check((8, 6), {blackwell.ENV: "auto"}))
        self.assertTrue(self.check((12, 0), {blackwell.ENV: "auto"}))
        self.assertTrue(self.check((12, 1), {blackwell.ENV: "auto"}))

    def test_trust_me_bro_levels(self):
        for raw, expected in (("", 0), ("0", 0), ("1", 1), ("2", 2), ("3", 3), ("9", 3), ("true", 1)):
            with patch.dict("os.environ", {"KAILLM_TRUST_ME_BRO": raw}, clear=True):
                self.assertEqual(blackwell.trust_me_bro_level(), expected)

    def test_overrides(self):
        self.assertFalse(self.check((12, 0), {blackwell.ENV: "0"}))
        for capability, expected in (((8, 6), True), ((12, 1), True), ((12, 0), True), ((8, 9), False), ((9, 0), False)):
            with self.subTest(capability=capability):
                self.assertEqual(self.check(capability, {blackwell.ENV: "1"}), expected)

    def test_off_while_a_row_stable_verifier_mode_is_enabled(self):
        for name in blackwell.VERIFIER_ENVS:
            for mode in ("auto", "1"):
                with self.subTest(name=name, mode=mode):
                    self.assertFalse(self.check((12, 0), {blackwell.ENV: mode, name: "1"}))
        self.assertTrue(self.check((12, 0), {"KAILLM_INKLING_CHIMA_XS_ROW_STABLE_DS5": "0"}))
        self.assertTrue(self.check((12, 0), {"KAILLM_SPARK_DSPARK5_DRAFT_WINDOW": "1"}))

    def test_off_without_a_cuda_device(self):
        self.assertFalse(blackwell.enabled(torch.zeros(1)))
        self.assertFalse(blackwell.enabled(torch.device("cpu")))
        blackwell._capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", side_effect=RuntimeError("no GPU")):
            self.assertFalse(blackwell.enabled(cuda()))
            self.assertFalse(blackwell.enabled(SimpleNamespace(device=torch.device("cuda", 0))))


if __name__ == "__main__":
    unittest.main()
