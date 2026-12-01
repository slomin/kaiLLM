# SPDX-License-Identifier: Apache-2.0
"""The IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S block layouts and the grid / sign tables of the CUDA dequantize
kernels, for the Triton kernels that decode these blocks (iq_mmq.py).  The tables are parsed from
csrc/gguf/ggml-common.h (the ones the CUDA kernels use) once, then copied to each device once."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S, IQ1_M = 16, 17, 19, 22, 29
BLOCK_BYTES = {IQ2_XXS: 66, IQ2_XS: 74, IQ1_S: 50, IQ2_S: 82, IQ1_M: 56}
TYPES = tuple(BLOCK_BYTES)
QK = 256

_COMMON = Path(__file__).resolve().parents[2] / "csrc" / "gguf" / "ggml-common.h"


def _c_table(text: str, name: str) -> list[int]:
    m = re.search(r"\b" + re.escape(name) + r"\s*\[\s*(\d+)\s*\]\s*=\s*\{(.*?)\};", text, re.S)
    if m is None:
        raise RuntimeError(f"table {name} not found in {_COMMON}")
    vals = [int(v, 0) for v in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(2))]
    if len(vals) != int(m.group(1)):
        raise RuntimeError(f"table {name}: {len(vals)} values, expected {m.group(1)}")
    return vals


@lru_cache(maxsize=1)
def host_tables() -> dict[str, np.ndarray]:
    """The CUDA kernels' tables as numpy: the uint64 grids split into int32 (low, high) pairs, the IQ1 grid's low
    32 bits (the kernel assigns it to a uint32), the sign table."""
    text = _COMMON.read_text()
    out = {}
    for key, name in (("g2xxs", "iq2xxs_grid"), ("g2xs", "iq2xs_grid"), ("g2s", "iq2s_grid")):
        v = np.array(_c_table(text, name), dtype=np.uint64)
        pairs = np.stack([(v & np.uint64(0xFFFFFFFF)), (v >> np.uint64(32))], axis=1).astype(np.uint32)
        out[key] = pairs.reshape(-1).view(np.int32).copy()
    g1 = np.array(_c_table(text, "iq1s_grid_gpu"), dtype=np.uint64) & np.uint64(0xFFFFFFFF)
    out["g1s"] = g1.astype(np.uint32).view(np.int32).copy()
    out["ksigns"] = np.array(_c_table(text, "ksigns_iq2xs"), dtype=np.int32)
    return out


_DEV_TABLES: dict = {}


def device_tables(device) -> tuple[torch.Tensor, ...]:
    key = str(device)
    if key not in _DEV_TABLES:
        h = host_tables()
        _DEV_TABLES[key] = tuple(torch.from_numpy(h[n]).to(device) for n in ("g2xxs", "g2xs", "g2s", "g1s", "ksigns"))
    return _DEV_TABLES[key]
