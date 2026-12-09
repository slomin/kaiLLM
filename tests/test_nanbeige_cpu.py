# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Nanbeige GGUF metadata, weight mapping, serving defaults, and CLI auto-KV."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / "runtime-source"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from kaillm import cli  # noqa: E402
from vllm_gguf_plugin import serving_defaults  # noqa: E402
from vllm_gguf_plugin.nanbeige_metadata import nanbeige_config_dict  # noqa: E402
from vllm_gguf_plugin.weights_adapter.nanbeige import nanbeige_name_map  # noqa: E402


def _gguf_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_nanbeige_gguf(path: Path, *, num_loops: int = 2, pad_bytes: int = 0) -> None:
    entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str("nanbeige")),
        ("nanbeige.block_count", 4, struct.pack("<I", 22)),
        ("nanbeige.num_loops", 4, struct.pack("<I", num_loops)),
        ("nanbeige.attention.head_count", 4, struct.pack("<I", 48)),
        ("nanbeige.attention.head_count_kv", 4, struct.pack("<I", 8)),
        ("nanbeige.attention.key_length", 4, struct.pack("<I", 128)),
        ("nanbeige.embedding_length", 4, struct.pack("<I", 3072)),
        ("nanbeige.feed_forward_length", 4, struct.pack("<I", 10752)),
    ]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_str(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))
    if pad_bytes > len(buf):
        os.truncate(path, pad_bytes)


class NanbeigeCpuTests(unittest.TestCase):
    def test_serving_defaults_and_cli_tp(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "nanbeige.gguf"
            _write_nanbeige_gguf(model, pad_bytes=8_350_000_000)
            info = serving_defaults.inspect(model)
            self.assertEqual(info["architecture"], "nanbeige")
            self.assertEqual(info["speculation"], "none")
            self.assertIsNone(info["tokenizer"])
            self.assertEqual(info["cudagraph_mode"], "FULL_DECODE_ONLY")
            self.assertEqual(info["environment"].get("OMP_NUM_THREADS"), "1")

            args, forwarded = cli.parser().parse_known_args(
                ["serve", str(model), "--tensor-parallel-size", "2", "--max-model-len", "262144"]
            )
            gpu = {"compute_capability": "12.0", "total_memory_MiB": 32607, "name": "RTX 5090"}
            with mock.patch.object(cli, "payload_root", return_value=RUNTIME), \
                 mock.patch.object(cli, "query_gpu", return_value=gpu), \
                 mock.patch.object(cli, "check_host_compiler", return_value=None):
                command, _ = cli.prepare_serve(args, forwarded)
            self.assertIn("--tensor-parallel-size", command)
            self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "2")

    def test_config_dict_untied_and_itqvocab(self):
        md = {
            "general.architecture": "nanbeige",
            "nanbeige.block_count": 22,
            "nanbeige.num_loops": 2,
            "nanbeige.skip_loop_final_norm": False,
            "nanbeige.embedding_length": 3072,
            "nanbeige.feed_forward_length": 10752,
            "nanbeige.attention.head_count": 48,
            "nanbeige.attention.head_count_kv": 8,
            "nanbeige.attention.key_length": 128,
            "nanbeige.rope.freq_base": 120000000.0,
            "nanbeige.context_length": 524288,
            "nanbeige.attention.layer_norm_rms_epsilon": 1e-5,
            "nanbeige.vocab_size": 166144,
        }
        cfg_stock = nanbeige_config_dict(md, {"token_embd.weight", "output.weight"})
        self.assertFalse(cfg_stock["tie_word_embeddings"])
        self.assertEqual(cfg_stock["num_physical_layers"], 22)
        self.assertEqual(cfg_stock["num_loops"], 2)
        self.assertEqual(cfg_stock["num_hidden_layers"], 44)
        self.assertFalse(cfg_stock["rope_is_neox_style"])

        cfg_itq = nanbeige_config_dict(md, {"token_embd.su", "output.su", "output.c0.q"}, yaqa=True)
        self.assertFalse(cfg_itq["tie_word_embeddings"])
        self.assertTrue(cfg_itq["gguf_yaqa_profile"])

        cfg_tied = nanbeige_config_dict(md, {"token_embd.weight", "output_norm.weight"})
        self.assertTrue(cfg_tied["tie_word_embeddings"])

    def test_name_map_covers_all_physical_layers(self):
        mapping = nanbeige_name_map(22)
        self.assertEqual(mapping["token_embd.weight"], "model.embed_tokens.weight")
        self.assertEqual(mapping["output.weight"], "lm_head.weight")
        self.assertEqual(mapping["output_norm.weight"], "model.norm.weight")
        self.assertEqual(mapping["blk.0.attn_q.weight"], "model.layers.0.self_attn.q_proj.weight")
        self.assertEqual(mapping["blk.21.ffn_down.weight"], "model.layers.21.mlp.down_proj.weight")
        self.assertEqual(len(mapping), 3 + 22 * 9)


if __name__ == "__main__":
    unittest.main()
