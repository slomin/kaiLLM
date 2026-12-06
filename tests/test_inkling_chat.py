# SPDX-License-Identifier: Apache-2.0
"""Exercise Inkling chat parser defaults, prefix caching flags, and align-mode conv verify fusion."""

import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime-source"))

from vllm_gguf_plugin import serve, serving_defaults
from vllm_gguf_plugin.inkling.conv_graph import ConvGraphMetadata
from vllm_gguf_plugin.inkling.decode_fused import can_fuse_conv_verify


def _gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path: Path, architecture: str) -> None:
    entries = [("general.architecture", 8, _gguf_string(architecture))]
    if architecture == "inkling2":
        entries.append(("inkling2.num_loops", 4, struct.pack("<I", 3)))
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_string(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))


class InklingChatAndPrefixCacheTest(unittest.TestCase):
    def command(self, architecture="inkling2_loop", *extra):
        with tempfile.TemporaryDirectory() as temp:
            model = Path(temp) / "model.gguf"
            _write_gguf(model, architecture)
            args = serve.parser().parse_args([
                str(model), "--kv-cache-memory-bytes", "1048576", "--spec-tokens", "0", *extra,
            ])
            family = serving_defaults.inspect(model)
            target = {"conditional_adapter": None, "environment": {}}
            return serve.prepare_command(args, target, family=family)["command"]

    def test_inkling_defaults_enable_reasoning_and_tool_parsers(self):
        for arch in ("inkling2_loop", "inkling2"):
            with self.subTest(arch=arch):
                command = self.command(arch)
                self.assertEqual(command[command.index("--reasoning-parser") + 1], "inkling")
                self.assertIn("--enable-auto-tool-choice", command)
                self.assertEqual(command[command.index("--tool-call-parser") + 1], "inkling")
                self.assertIn("--no-enable-prefix-caching", command)
                self.assertNotIn("--mamba-cache-mode", command)

    def test_reasoning_parser_can_be_disabled_or_overridden(self):
        disabled = self.command("inkling2_loop", "--reasoning-parser", "none")
        self.assertNotIn("--reasoning-parser", disabled)

        overridden = self.command("inkling2_loop", "--reasoning-parser", "qwen3")
        self.assertEqual(overridden[overridden.index("--reasoning-parser") + 1], "qwen3")

        forwarded = json.dumps(["--reasoning-parser", "deepseek_r1", "--tool-call-parser=hermes"])
        via_extra = self.command("inkling2_loop", "--extra-vllm-args", forwarded)
        self.assertEqual(via_extra.count("--reasoning-parser"), 1)
        self.assertEqual(via_extra[via_extra.index("--reasoning-parser") + 1], "deepseek_r1")
        self.assertNotIn("--tool-call-parser", via_extra)
        self.assertIn("--tool-call-parser=hermes", via_extra)

    def test_custom_template_or_tokenizer_skips_inkling_defaults(self):
        for extra in (
            ("--tokenizer", "example/custom"),
            ("--extra-vllm-args", json.dumps(["--chat-template", "custom.jinja"])),
        ):
            with self.subTest(extra=extra):
                command = self.command("inkling2_loop", *extra)
                self.assertNotIn("--reasoning-parser", command)
                self.assertNotIn("--enable-auto-tool-choice", command)
                self.assertNotIn("--tool-call-parser", command)

    def test_enable_prefix_caching_replaces_default_disable_flag(self):
        command = self.command("inkling2_loop", "--enable-prefix-caching")
        self.assertIn("--enable-prefix-caching", command)
        self.assertNotIn("--no-enable-prefix-caching", command)
        self.assertNotIn("--mamba-cache-mode", command)

        # Also works when passed through --extra-vllm-args without duplicate flags.
        extra_cmd = self.command("inkling2_loop", "--extra-vllm-args", json.dumps(["--enable-prefix-caching"]))
        self.assertEqual(extra_cmd.count("--enable-prefix-caching"), 1)
        self.assertNotIn("--no-enable-prefix-caching", extra_cmd)

    def test_can_fuse_conv_verify_uses_aligned_slots(self):
        block_table = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int32)
        seq_lens = torch.tensor([16, 40], dtype=torch.int32)
        offsets = torch.tensor([0, 6, 12], dtype=torch.int32)
        accepted = torch.tensor([1, 2], dtype=torch.int32)
        verify = torch.tensor([True, True], dtype=torch.bool)
        md = ConvGraphMetadata(offsets=offsets, seq_lens=seq_lens, block_table=block_table,
                               block_size=16, accepted=accepted, verify=verify)
        # Verify the slot formula matches block_table[r, (seq_len - 1) // block_size].
        self.assertEqual(md.slots().tolist(), [10, 60])
        # CPU tensor returns None because can_fuse_conv_verify requires CUDA states,
        # ensuring non-CUDA states stay safe even when block_size is set.
        fake_state = SimpleNamespace(
            n_conv=4,
            metadata=lambda: md,
            states=lambda: torch.zeros((64, 16, 8), dtype=torch.bfloat16),
        )
        self.assertIsNone(can_fuse_conv_verify(fake_state, 12))


if __name__ == "__main__":
    unittest.main()
