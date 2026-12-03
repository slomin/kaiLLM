# SPDX-License-Identifier: Apache-2.0
"""Dense MoE compensators of an Inkling GGUF (kaillm.inkling.comp v1, vllm_gguf_plugin/inkling/comp.py) without a
model: a tiny synthetic GGUF (gguf-py writer) gets a random training state with tests/gpu/gguf_add_comp.py, then
  - the tool's verify passes (every source byte region kept, the new tensors = the BF16 rounding of the state);
  - read_compensators returns those BF16 values (pass adapters on the loop layers only) and None for the source;
  - the loader refuses a wrong version, a rank that does not match the tensors, tensors without the version key and a
    missing tensor;
  - LayerCompensator's CPU path (the matmul path) matches the float64 definition, per loop pass;
  - the Inkling name map skips the compensator tensors and still refuses unknown names.

    KAILLM_HY4_ROOT="$PWD" CUDA_VISIBLE_DEVICES= source tests/gpu/hy4_env.sh $PY
    $PY -m unittest tests/test_inkling_comp_loader.py          (also part of `unittest discover -s tests`)
"""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader")]

import gguf  # noqa: E402
from vllm_gguf_plugin.inkling import comp as C  # noqa: E402

TOOL = ROOT / "tests/gpu/gguf_add_comp.py"
N_LAYER, D, LOOP_START, LOOP_END, PASSES, RANK, PASS_RANK = 4, 64, 1, 3, 2, 16, 8


def key(k: str, v: int) -> bytes:
    """A UINT32 key-value entry as it sits in the GGUF header."""
    return struct.pack("<Q", len(k)) + k.encode() + struct.pack("<II", 4, v)


class InklingCompLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        work = Path(cls.tmp.name)
        cls.src, cls.out, cls.state_path = work / "src.gguf", work / "out.gguf", work / "state.pt"
        w = gguf.GGUFWriter(str(cls.src), "inkling2_loop")
        for k, v in (("block_count", N_LAYER), ("embedding_length", D), ("loop.start", LOOP_START),
                     ("loop.end", LOOP_END), ("loop.count", PASSES)):
            w.add_uint32(f"inkling2_loop.{k}", v)
        w.add_tensor("blk.0.ffn_norm.weight", np.linspace(0.5, 1.5, D, dtype=np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        g = torch.Generator().manual_seed(0)
        st = {}
        for il in range(N_LAYER):
            st[f"compA::{il}"] = torch.randn(RANK, D, generator=g) / D ** 0.5
            st[f"compB::{il}"] = torch.randn(D, RANK, generator=g) * 0.1
            if LOOP_START <= il < LOOP_END:
                for p in range(PASSES):
                    st[f"passA::{il}.{p}"] = torch.randn(PASS_RANK, D, generator=g) / D ** 0.5
                    st[f"passB::{il}.{p}"] = torch.randn(D, PASS_RANK, generator=g) * 0.1
        st["__meta__"] = {"unit": True}
        torch.save(st, cls.state_path)
        cls.state = st
        subprocess.run([sys.executable, str(TOOL), "add", str(cls.src), str(cls.state_path), str(cls.out), "--no-sha"],
                       check=True, capture_output=True, text=True)
        cls.args = (D, N_LAYER, LOOP_START, LOOP_END, PASSES)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def patched(self, old: bytes, new: bytes) -> Path:
        data = self.out.read_bytes()
        self.assertEqual(data.count(old), 1)
        dst = Path(self.tmp.name) / "bad.gguf"
        dst.write_bytes(data.replace(old, new, 1))
        return dst

    def test_tool_verify(self):
        v = subprocess.run([sys.executable, str(TOOL), "verify", str(self.src), str(self.state_path), str(self.out),
                            "--no-sha"], capture_output=True, text=True)
        self.assertEqual(v.returncode, 0, v.stdout[-2000:] + v.stderr[-2000:])

    def test_reader_returns_the_bf16_state(self):
        parts = C.read_compensators([self.out], *self.args)
        self.assertEqual(sorted(parts), list(range(N_LAYER)))
        for il, p in parts.items():
            self.assertTrue(torch.equal(p["a"].float(), self.state[f"compA::{il}"].bfloat16().float()))
            self.assertTrue(torch.equal(p["b"].float(), self.state[f"compB::{il}"].bfloat16().float()))
            if LOOP_START <= il < LOOP_END:
                for q in range(PASSES):
                    self.assertTrue(torch.equal(p["pa"][q].float(), self.state[f"passA::{il}.{q}"].bfloat16().float()))
                    self.assertTrue(torch.equal(p["pb"][q].float(), self.state[f"passB::{il}.{q}"].bfloat16().float()))
            else:
                self.assertNotIn("pa", p)
        self.assertIsNone(C.read_compensators([self.src], *self.args))

    def test_refusals(self):
        cases = (("version 2", key(C.KEY_VERSION, 1), key(C.KEY_VERSION, 2), "unsupported"),
                 ("rank", key(C.KEY_RANK, RANK), key(C.KEY_RANK, RANK + 1), "expected"),
                 ("no version key", C.KEY_VERSION.encode(), C.KEY_VERSION.encode()[:-1] + b"m", "without"),
                 ("missing tensor", b"blk.0.ffn_comp_a.weight", b"blk.0.ffn_cxmp_a.weight", "missing"))
        for label, old, new, expect in cases:
            with self.subTest(label):
                with self.assertRaises(ValueError) as e:
                    C.read_compensators([self.patched(old, new)], *self.args)
                self.assertIn(expect, str(e.exception))

    def test_cpu_path_matches_the_definition(self):
        parts = C.read_compensators([self.out], *self.args)
        g = torch.Generator().manual_seed(1)
        for il in (0, LOOP_START):
            comp = C.LayerCompensator(parts[il], "cpu")
            for p in (range(PASSES) if comp.rp else (0,)):
                h = torch.randn(5, D, generator=g)
                y = torch.randn(5, D, generator=g) * 0.05
                ref = y.double() + C.reference_delta(h, parts[il]["a"], parts[il]["b"], parts[il].get("pa"),
                                                     parts[il].get("pb"), p, torch.float64)
                out = comp(y, h, p)
                self.assertEqual(out.dtype, torch.float32)
                self.assertLess(float((out.double() - ref).abs().max() / ref.abs().max()), 1e-6)
            if comp.rp:                                    # the pass index selects the adapters
                h = torch.randn(3, D, generator=g)
                y = torch.zeros(3, D)
                self.assertFalse(torch.equal(comp(y, h, 0), comp(y, h, 1)))

    def test_name_map_skips_compensators(self):
        from vllm_gguf_plugin.weights_adapter.inkling import inkling_name_map
        names = {"blk.0.ffn_comp_a.weight", "blk.0.ffn_comp_b.weight", "blk.1.ffn_pass_a.weight",
                 "blk.1.ffn_pass_b.weight", "blk.0.ffn_norm.weight"}
        self.assertEqual(inkling_name_map(names), {"blk.0.ffn_norm.weight": "model.layers.0.ffn_norm"})
        with self.assertRaises(ValueError):
            inkling_name_map({"blk.0.ffn_compx_a.weight"})


if __name__ == "__main__":
    unittest.main()
