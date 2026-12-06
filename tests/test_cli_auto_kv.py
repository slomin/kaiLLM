# SPDX-License-Identifier: Apache-2.0
"""Exercise automatic KV cache sizing for large --max-model-len in kaillm.cli."""

import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from kaillm import cli


def _gguf_str(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_inkling_gguf(path: Path, *, legacy: bool = False, pad_bytes: int = 0) -> None:
    arch = "inkling2" if legacy else "inkling2_loop"
    entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _gguf_str(arch)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
    ]
    if legacy:
        pattern = [i % 6 != 5 for i in range(48)]
        entries.extend([
            ("inkling2.block_count", 4, struct.pack("<I", 48)),
            ("inkling2.num_loops", 4, struct.pack("<I", 3)),
            ("inkling2.attention.sliding_window_pattern", 9,
             struct.pack("<IQ", 7, len(pattern)) + struct.pack("<" + "?" * len(pattern), *pattern)),
        ])
    else:
        pattern = [i % 6 != 5 for i in range(24)]
        entries.extend([
            ("inkling2_loop.block_count", 4, struct.pack("<I", 24)),
            ("inkling2_loop.loop.start", 4, struct.pack("<I", 6)),
            ("inkling2_loop.loop.end", 4, struct.pack("<I", 18)),
            ("inkling2_loop.loop.count", 4, struct.pack("<I", 3)),
            ("inkling2_loop.attention.sliding_window_pattern", 9,
             struct.pack("<IQ", 7, len(pattern)) + struct.pack("<" + "?" * len(pattern), *pattern)),
        ])
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)))
    for key, kind, payload in entries:
        buf += _gguf_str(key) + struct.pack("<I", kind) + payload
    path.write_bytes(bytes(buf))
    if pad_bytes > len(buf):
        os.truncate(path, pad_bytes)


class AutoKvCacheSizingTest(unittest.TestCase):
    def _prepare(self, argv, gpu):
        args, forwarded = cli.parser().parse_known_args(argv)
        payload = Path(__file__).resolve().parents[1] / "runtime-source"
        with mock.patch.object(cli, "payload_root", return_value=payload), \
             mock.patch.object(cli, "query_gpu", return_value=gpu), \
             mock.patch.object(cli, "check_host_compiler", return_value=None):
            command, _ = cli.prepare_serve(args, forwarded)
        return int(command[command.index("--kv-cache-memory-bytes") + 1])

    def test_default_8k_context_preserves_legacy_kv_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            gpu_5090 = {"compute_capability": "12.0", "total_memory_MiB": 32768, "name": "RTX 5090"}
            self.assertEqual(self._prepare(["serve", str(model)], gpu_3090), 2 * 2**30)
            self.assertEqual(self._prepare(["serve", str(model)], gpu_5090), 4 * 2**30)

    def test_large_context_auto_sizes_on_24gb_rtx3090(self):
        with tempfile.TemporaryDirectory() as tmp:
            for legacy in (False, True):
                model = Path(tmp) / f"inkling_{legacy}.gguf"
                _write_inkling_gguf(model, legacy=legacy, pad_bytes=11_998_715_360)
                gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
                kv = self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_3090)
                self.assertGreaterEqual(kv, int(5.8 * 2**30))
                self.assertLessEqual(kv, int(9.5 * 2**30))

    def test_explicit_kv_cache_override_is_always_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            kv = self._prepare(
                ["serve", str(model), "--max-model-len", "131072", "--kv-cache-memory-bytes", "4294967296"],
                gpu_3090,
            )
            self.assertEqual(kv, 4294967296)

    def test_insufficient_vram_raises_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling_q3km.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_16g = {"compute_capability": "8.6", "total_memory_MiB": 16384, "name": "RTX 4060 Ti 16GB"}
            with self.assertRaisesRegex(ValueError, r"131072.*--kv-cache-memory-bytes.*--cpu-fit"):
                self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_16g)

    def test_cpu_fit_and_compressed_kv_bypass_vram_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling_q3km.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_16g = {"compute_capability": "8.6", "total_memory_MiB": 16384, "name": "RTX 16GB"}
            self.assertEqual(
                self._prepare(["serve", str(model), "--max-model-len", "131072", "--cpu-fit", "128k"], gpu_16g),
                2 * 2**30,
            )
            self.assertEqual(
                self._prepare(["serve", str(model), "--max-model-len", "131072", "--kv-cache-dtype", "turboquant_k8v4"], gpu_16g),
                2 * 2**30,
            )

    def test_dspark_32k_accounts_for_drafter_kv_and_spec_conv(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=11_998_715_360)
            gpu_3090 = {"compute_capability": "8.6", "total_memory_MiB": 24576, "name": "RTX 3090"}
            kv = self._prepare(
                ["serve", str(model), "--dspark", "/tmp/drafter.gguf", "--max-model-len", "32768"],
                gpu_3090,
            )
            self.assertGreaterEqual(kv, int(2.2 * 2**30))

    def test_spark_uma_scales_without_total_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "inkling.gguf"
            _write_inkling_gguf(model, pad_bytes=12 * 1024**3)
            gpu_spark = {"compute_capability": "12.1", "total_memory_MiB": None, "name": "NVIDIA GB10"}
            kv = self._prepare(["serve", str(model), "--max-model-len", "131072"], gpu_spark)
            self.assertGreaterEqual(kv, int(6.5 * 2**30))


if __name__ == "__main__":
    unittest.main()
