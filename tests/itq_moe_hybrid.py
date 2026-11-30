# SPDX-License-Identifier: Apache-2.0
"""Test helpers for hybrid itq-moe tensors (version 2: ITQ experts + native NVFP4 experts): the version-1 -> version-2
transform the Inkling encoder applies when it keeps some experts as their release NVFP4 bytes, and random valid GGML
NVFP4 rows.  Used by tests/test_itq_moe_nvfp4_format.py (CPU) and tests/gpu/test_inkling_itq_moe_nvfp4.py."""

from __future__ import annotations

import numpy as np


def nvfp4_rows(gen, E: int, m: int, n: int) -> np.ndarray:
    """Valid random GGML NVFP4 rows uint8 [E, m, n / 64 x 36]: UE4M3 scales in a sane range, random E2M1 nibbles."""
    nb = n // 64
    b = np.empty((E, m, nb, 36), dtype=np.uint8)
    b[..., :4] = gen.integers(0x30, 0x40, size=(E, m, nb, 4), dtype=np.uint8)
    b[..., 4:] = gen.integers(0, 256, size=(E, m, nb, 32), dtype=np.uint8)
    return b.reshape(E, m, nb * 36)


def make_hybrid(desc: dict, comps: dict, nvfp4_experts, nv_bytes: np.ndarray, nv_scale, base: str = "itq"):
    """Version-1 itq-moe descriptor + numpy components of all E experts, the experts to keep as NVFP4, their GGML
    NVFP4 bytes [E, m, n / 64 x 36] (indexed by expert id) and global scales [E] -> (version-2 descriptor, numpy
    components): NVFP4 experts get V = bps = 0, leave the trellis stream, put their bytes in `nvfp4` (ascending
    expert order) and their scale in wscale.  base: the tensor name without .weight (component `<base>.itq.nvfp4`)."""
    from vllm_gguf_plugin import yaqa_gguf as yg

    E, m, n = desc["shape"]
    nv = sorted(int(e) for e in set(nvfp4_experts))
    formats = yg.itq_moe_formats(desc)
    offsets = yg.itq_moe_offsets(desc)
    stream = np.asarray(comps["stream"]).reshape(-1).view(np.int8)
    keep = [e for e in range(E) if e not in nv]
    d2 = dict(desc)
    d2["version"] = 2
    d2["nvfp4_experts"] = nv
    d2["V"] = [0 if e in nv else formats[e][0] for e in range(E)]
    d2["bps"] = [0 if e in nv else formats[e][1] for e in range(E)]
    d2["components"] = dict(desc["components"], nvfp4=f"{base}.itq.nvfp4")
    c2 = {k: np.asarray(v) for k, v in comps.items()}
    c2["stream"] = (np.concatenate([stream[offsets[e]:offsets[e + 1]] for e in keep]) if keep
                    else np.zeros(0, np.int8))
    nb = np.asarray(nv_bytes).view(np.uint8)
    c2["nvfp4"] = np.concatenate([nb[e].reshape(-1) for e in nv]).view(np.int8)
    ws = c2["wscale"].astype(np.float32).reshape(-1).copy()
    ws[nv] = np.asarray(nv_scale, dtype=np.float32).reshape(-1)[nv]
    c2["wscale"] = ws
    if "post_input_scale" in c2 and c2["post_input_scale"].ndim == 2:
        pis = c2["post_input_scale"].astype(np.float32).copy()
        pis[nv] = 1.0                                       # not applied to NVFP4 experts; ones, as the encoder writes
        c2["post_input_scale"] = pis
    return d2, c2
