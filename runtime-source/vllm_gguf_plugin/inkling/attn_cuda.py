# SPDX-License-Identifier: Apache-2.0
"""Custom Blackwell sm_120 G=3 FlashDecoding CUDA wrapper for Inkling-2-Mini."""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_attn_cuda.cu"
BUILD_CONTRACT = "sm86-inkling-attn-cuda-v1"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_attn_cuda", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_attn_cuda requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        lib.inkling_flash_decode_g3.argtypes = [
            p, i,        # Q, q_is_bf16
            p,           # CACHE
            p, p, p,     # BT, SEQ, QSL
            p, p, i, p,  # REL, SINK, sink_is_bf16, BIAS
            p, p, p,     # ML, ACC, OUT
            i, i, i,     # requests, page_size, splits
            i, i,        # stride_qt, stride_qh
            ll, ll, ll,  # stride_cb, stride_ch, stride_cn
            i, i, i,     # stride_bt, stride_rel_t, stride_rel_h
            i, i, i,     # stride_sink_t, stride_ot, stride_oh
            f, i, i, p,  # scale, window, E, stream
        ]
        lib.inkling_flash_decode_g3.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _get_scratch(device: torch.device, requests: int, splits: int):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need_ml = requests * 24 * splits * 2
    need_acc = requests * 24 * splits * 128
    cur = _SCRATCH.get(idx)
    if cur is None or cur[0].numel() < need_ml or cur[1].numel() < need_acc:
        # Allocate fixed scratch once (~6.3 MiB for rs=512, covers B=1..64 with scaled splits)
        cap_rs = max(requests * splits, 512)
        ml = torch.empty(cap_rs * 24 * 2, dtype=torch.float32, device=device)
        acc = torch.empty(cap_rs * 24 * 128, dtype=torch.float32, device=device)
        _SCRATCH[idx] = (ml, acc)
        return ml, acc
    return cur


def pick_splits(requests: int, window: int | None) -> int:
    """Pick CUDA-graph-safe fixed split count per (requests, window)."""
    if window and window > 0:
        if requests <= 1:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B1", "32"))
        if requests <= 2:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B2", "32"))
        if requests <= 4:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B4", "16"))
        if requests <= 8:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B8", "8"))
        if requests <= 16:
            return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B16", "4"))
        return int(os.getenv("KAILLM_ATTN_SWA_SPLITS_B32", "4"))
    if requests <= 1:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B1", "64"))
    if requests <= 2:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B2", "32"))
    if requests <= 4:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B4", "16"))
    if requests <= 8:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B8", "16"))
    if requests <= 16:
        return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B16", "8"))
    return int(os.getenv("KAILLM_ATTN_FULL_SPLITS_B32", "8"))


def flash_decode_g3(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    bias: torch.Tensor,
    cache: torch.Tensor,
    md,
    scale: float,
    window: int | None,
    extent: int,
    splits: int | None = None,
) -> torch.Tensor:
    """Fast G=3, D=128, n_rel=16, PAGE=16 BF16-KV FlashDecoding (zero P table, zero bias SGEMM)."""
    T, H, D = q.shape
    dev = q.device
    requests = md.tiles.shape[0]
    win = int(window or 0)
    S = splits if splits is not None else pick_splits(requests, win)

    qin = q if (q.dtype in (torch.bfloat16, torch.float32) and q.stride(-1) == 1) else q.float().contiguous()
    relin = rel if (rel.dtype == torch.float32 and rel.stride(-1) == 1) else rel.float().contiguous()
    sinkin = sink if (sink.dtype in (torch.bfloat16, torch.float32) and sink.stride(-1) == 1) else sink.float().contiguous()
    biasin = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous()
    out = torch.empty((T, H, D), dtype=torch.float32, device=dev)
    ml, acc = _get_scratch(dev, requests, S)

    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    code = lib.inkling_flash_decode_g3(
        qin.data_ptr(), 1 if qin.dtype == torch.bfloat16 else 0,
        cache.data_ptr(),
        md.block_table.data_ptr(), md.seq_lens.data_ptr(), md.query_start_loc.data_ptr(),
        relin.data_ptr(), sinkin.data_ptr(), 1 if sinkin.dtype == torch.bfloat16 else 0,
        biasin.data_ptr(),
        ml.data_ptr(), acc.data_ptr(), out.data_ptr(),
        int(requests), int(cache.shape[2]), int(S),
        int(qin.stride(0)), int(qin.stride(1)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        int(md.block_table.stride(0)), int(relin.stride(0)), int(relin.stride(1)),
        int(sinkin.stride(0)), int(out.stride(0)), int(out.stride(1)),
        float(scale), win, int(extent), stream,
    )
    if code:
        raise RuntimeError(f"inkling_flash_decode_g3 failed with CUDA error {code}")
    return out
