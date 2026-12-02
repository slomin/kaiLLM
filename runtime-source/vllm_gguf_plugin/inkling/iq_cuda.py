# SPDX-License-Identifier: Apache-2.0
"""Fast CUDA MoE kernels for Inkling IQ1_S / IQ2_S / IQ3_XXS / IQ4_NL routed experts."""

from __future__ import annotations

import ctypes
import json
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library
from ..triton.gemm.iq_quant.iq_tables import get_iq_table_tensors
from .moe_triton import grouped_moe_triton

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_iq_moe.cu"
BUILD_CONTRACT = "sm86-inkling-iq-moe-v4"
SUPPORTED_TYPES = frozenset((18, 19, 20, 22))
_LIBRARIES: dict = {}
_RAW_WORKSPACES: dict = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_iq_moe", architecture=architecture)


def library(device):
    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        raise RuntimeError("Inkling IQ CUDA kernels require a supported CUDA architecture")
    identity = _build(arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.build_expert_tiles.argtypes = [p, p, p, p, i, i, i, p]
        lib.build_expert_tiles.restype = i
        lib.sort_and_build_tiles_small.argtypes = [p, p, p, p, p, i, i, i, i, p]
        lib.sort_and_build_tiles_small.restype = i
        lib.iq1_s_moe_gemv.argtypes = [p, p, p, p, p, i, i, i, i, p]
        lib.iq1_s_moe_gemv.restype = i
        lib.iq1_s_decode_bf16_all.argtypes = [p, p, p, p, i, i, i, p]
        lib.iq1_s_decode_bf16_all.restype = i
        lib.iq1_s_decode_fp16_all.argtypes = [p, p, p, p, i, i, i, f, p]
        lib.iq1_s_decode_fp16_all.restype = i
        lib.iq2_s_moe_gemv.argtypes = [p, p, p, p, p, i, i, i, i, p]
        lib.iq2_s_moe_gemv.restype = i
        lib.iq2_s_decode_bf16_all.argtypes = [p, p, p, p, i, i, i, p]
        lib.iq2_s_decode_bf16_all.restype = i
        lib.iq2_s_decode_fp16_all.argtypes = [p, p, p, p, i, i, i, f, p]
        lib.iq2_s_decode_fp16_all.restype = i
        lib.iq3_xxs_moe_gemv.argtypes = [p, p, p, p, p, p, i, i, i, i, p]
        lib.iq3_xxs_moe_gemv.restype = i
        lib.iq3_xxs_decode_bf16_all.argtypes = [p, p, p, p, p, i, i, i, p]
        lib.iq3_xxs_decode_bf16_all.restype = i
        lib.iq3_xxs_decode_fp16_all.argtypes = [p, p, p, p, p, i, i, i, f, p]
        lib.iq3_xxs_decode_fp16_all.restype = i
        lib.iq4_nl_moe_gemv.argtypes = [p, p, p, p, i, i, i, i, p]
        lib.iq4_nl_moe_gemv.restype = i
        lib.iq4_nl_decode_bf16_all.argtypes = [p, p, p, i, i, i, p]
        lib.iq4_nl_decode_bf16_all.restype = i
        lib.iq4_nl_decode_fp16_all.argtypes = [p, p, p, i, i, i, f, p]
        lib.iq4_nl_decode_fp16_all.restype = i
        lib.iq1_s_moe_gemv_grouped.argtypes = [p, p, p, p, p, p, p, p, i, i, i, i, p]
        lib.iq1_s_moe_gemv_grouped.restype = i
        lib.iq2_s_moe_gemv_grouped.argtypes = [p, p, p, p, p, p, p, p, i, i, i, i, p]
        lib.iq2_s_moe_gemv_grouped.restype = i
        lib.iq3_xxs_moe_gemv_grouped.argtypes = [p, p, p, p, p, p, p, p, p, i, i, i, i, p]
        lib.iq3_xxs_moe_gemv_grouped.restype = i
        lib.iq4_nl_moe_gemv_grouped.argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
        lib.iq4_nl_moe_gemv_grouped.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _get_raw_workspace(device: torch.device, nbytes: int) -> torch.Tensor:
    buf = _RAW_WORKSPACES.get(device.index)
    if buf is None or buf.numel() < nbytes:
        buf = _RAW_WORKSPACES[device.index] = torch.empty(nbytes, dtype=torch.uint8, device=device)
    return buf[:nbytes]


def get_i8_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n).view(torch.int8).view(E, m, n)


def get_fp16_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n * 2).view(torch.float16).view(E, m, n)


def get_bf16_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n * 2).view(torch.bfloat16).view(E, m, n)


def sort_tokens_by_expert(ids_flat: torch.Tensor, E: int):
    """Return (perm [R] int64, offs [E] int32) completely on GPU (CUDA-graph safe, zero host sync)."""
    ids32 = ids_flat.to(torch.int32)
    perm = torch.argsort(ids32, stable=False)
    sorted_e = ids32[perm]
    counts = torch.zeros(E, dtype=torch.int32, device=ids32.device)
    counts.scatter_add_(0, sorted_e.long(), torch.ones_like(sorted_e, dtype=torch.int32))
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return perm, offs


def build_expert_tiles_gpu(offs: torch.Tensor, R: int, E: int, bm: int):
    """Build compact non-padded BM tile table on GPU (<5 us, zero host sync)."""
    dev = offs.device
    max_tiles = (R + bm - 1) // bm + E
    tile_row0 = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_row_end = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.build_expert_tiles(
        offs.data_ptr(), tile_row0.data_ptr(), tile_row_end.data_ptr(),
        tile_expert.data_ptr(), E, bm, max_tiles, stream)
    if rc != 0:
        raise RuntimeError(f"build_expert_tiles failed: cuda error {rc}")
    return tile_row0, tile_row_end, tile_expert


def build_grouped_tiles_small(ids32: torch.Tensor, R: int, E: int, bm: int = 4):
    """1-block shared-memory counting sort + BM tile builder (~3 us, CUDA-graph safe)."""
    dev = ids32.device
    max_tiles = min(R, (R + bm - 1) // bm + E)
    perm32 = torch.empty(R, dtype=torch.int32, device=dev)
    tile_row0 = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_row_end = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    rc = library(dev).sort_and_build_tiles_small(
        ids32.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
        tile_row_end.data_ptr(), tile_expert.data_ptr(),
        R, E, bm, max_tiles, torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"sort_and_build_tiles_small failed: cuda error {rc}")
    return perm32, tile_row0, tile_row_end, tile_expert


def run_iq_moe_cuda(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor,
                    quant_type: int, rows: int, cols: int, shared: bool) -> torch.Tensor:
    """Fast CUDA IQ1_S / IQ2_S / IQ3_XXS / IQ4_NL routed MoE -> [T*k, rows] float32."""
    T, k = ids.shape
    R = T * k
    dev = x.device
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    tables = get_iq_table_tensors(dev)

    if R <= 512:
        xin = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids32 = ids.reshape(-1).to(torch.int32).contiguous()
        y = torch.empty((R, rows), dtype=torch.float32, device=dev)
        act_div = k if shared else 1
        if R > 32 and quant_type == 20:
            E = w.shape[0]
            perm32, tile_row0, tile_row_end, tile_expert = build_grouped_tiles_small(ids32, R, E, 4)
            max_tiles = tile_expert.shape[0]
            if quant_type == 19:
                rc = lib.iq1_s_moe_gemv_grouped(
                    xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
                    tile_row_end.data_ptr(), tile_expert.data_ptr(), tables["iq1s_grid"].data_ptr(),
                    y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            elif quant_type == 22:
                rc = lib.iq2_s_moe_gemv_grouped(
                    xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
                    tile_row_end.data_ptr(), tile_expert.data_ptr(), tables["iq2s_grid"].data_ptr(),
                    y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            elif quant_type == 18:
                rc = lib.iq3_xxs_moe_gemv_grouped(
                    xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
                    tile_row_end.data_ptr(), tile_expert.data_ptr(), tables["iq3xxs_grid"].data_ptr(),
                    tables["ksigns_iq2xs"].data_ptr(), y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            elif quant_type == 20:
                rc = lib.iq4_nl_moe_gemv_grouped(
                    xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
                    tile_row_end.data_ptr(), tile_expert.data_ptr(),
                    y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            else:
                raise ValueError(f"Unsupported IQ type {quant_type}")
            if rc != 0:
                raise RuntimeError(f"iq_moe_gemv_grouped({quant_type}) failed: cuda error {rc}")
            return y
        if quant_type == 19:
            rc = lib.iq1_s_moe_gemv(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(),
                                    tables["iq1s_grid"].data_ptr(), y.data_ptr(),
                                    R, act_div, rows, cols, stream)
        elif quant_type == 22:
            rc = lib.iq2_s_moe_gemv(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(),
                                    tables["iq2s_grid"].data_ptr(), y.data_ptr(),
                                    R, act_div, rows, cols, stream)
        elif quant_type == 18:
            rc = lib.iq3_xxs_moe_gemv(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(),
                                      tables["iq3xxs_grid"].data_ptr(), tables["ksigns_iq2xs"].data_ptr(),
                                      y.data_ptr(), R, act_div, rows, cols, stream)
        elif quant_type == 20:
            rc = lib.iq4_nl_moe_gemv(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(),
                                     y.data_ptr(), R, act_div, rows, cols, stream)
        else:
            raise ValueError(f"Unsupported IQ type {quant_type}")
        if rc != 0:
            raise RuntimeError(f"iq_moe_gemv({quant_type}) failed: cuda error {rc}")
        return y

    # Prefill path: 1-launch power-of-2-scaled FP16 active-expert decode + 233 TFLOPS FP16->FP32 Triton GEMM
    E = w.shape[0]
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    perm, offs = sort_tokens_by_expert(ids32, E)
    bm = 64 if R >= 8192 else 32
    tile_row0, tile_row_end, tile_expert = build_expert_tiles_gpu(offs, R, E, bm)
    w_fp16 = get_fp16_workspace(dev, E, rows, cols)
    pre_scale = 1.0
    if quant_type == 19:
        rc = lib.iq1_s_decode_fp16_all(w.data_ptr(), tables["iq1s_grid"].data_ptr(),
                                       offs.data_ptr(), w_fp16.data_ptr(), E, rows, cols, pre_scale, stream)
    elif quant_type == 22:
        rc = lib.iq2_s_decode_fp16_all(w.data_ptr(), tables["iq2s_grid"].data_ptr(),
                                       offs.data_ptr(), w_fp16.data_ptr(), E, rows, cols, pre_scale, stream)
    elif quant_type == 18:
        rc = lib.iq3_xxs_decode_fp16_all(w.data_ptr(), tables["iq3xxs_grid"].data_ptr(),
                                         tables["ksigns_iq2xs"].data_ptr(), offs.data_ptr(),
                                         w_fp16.data_ptr(), E, rows, cols, pre_scale, stream)
    elif quant_type == 20:
        rc = lib.iq4_nl_decode_fp16_all(w.data_ptr(), offs.data_ptr(),
                                        w_fp16.data_ptr(), E, rows, cols, pre_scale, stream)
    else:
        raise ValueError(f"Unsupported IQ type {quant_type}")
    if rc != 0:
        raise RuntimeError(f"iq_decode_fp16_all({quant_type}) failed: cuda error {rc}")

    xin_fp16 = x.to(torch.float16).contiguous()
    return grouped_moe_triton(
        xin_fp16, w_fp16, perm.to(torch.int32), tile_row0, tile_row_end, tile_expert,
        top_k=k, shared_x=shared, x_is_sorted=False, scatter_y=True,
        scalar_scale=1.0 / pre_scale, bm=bm,
    )
