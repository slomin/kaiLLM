# SPDX-License-Identifier: Apache-2.0
"""Universal Blackwell (sm_120) CUDA MoE kernels for ALL 21 GGML quant types:
  - New llama.cpp types: MXFP4 (39), NVFP4 (40), Q1_0 (41), Q2_0 (42)
  - All 9 IQ types:      IQ1_S (19), IQ1_M (29), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22),
                         IQ3_XXS (18), IQ3_S (21), IQ4_NL (20), IQ4_XS (23)
  - Standard & K-quants: Q4_0 (2), Q5_0 (6), Q8_0 (8),
                         Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14)

Features:
  - Zero-padding decode GEMV (exact FP32 accum, skips e < 0 for dynamic expert pruning)
  - Expert-grouped BM=4 verify/batch GEMV (shares weight decode across <=4 tokens)
  - L2-resident chunked coalesced FP16 prefill decoder (exact mode, bounded ~85-170 MB workspace)
  - L2-resident chunked coalesced FP8-E4M3 prefill decoder (--trust-me-bro, native FP8 TC)
"""

from __future__ import annotations

import ctypes
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library
from ..triton.gemm.iq_quant.iq_tables import get_iq_table_tensors
from . import blackwell
from .moe_triton import grouped_moe_triton, grouped_moe_triton_fp8, quantize_fp8_rowwise

_KERN_DIR = Path(__file__).parents[1] / "native/kernels"
SOURCE = _KERN_DIR / "gguf_iq_core_moe.cu"
SOURCE_NEW = _KERN_DIR / "gguf_new_moe.cu"
SOURCE_IQ_EXT = _KERN_DIR / "gguf_iq_ext_moe.cu"
SOURCE_KQUANT = _KERN_DIR / "gguf_kquant_moe.cu"

BUILD_CONTRACT = "sm86-gguf-iq-core-moe-v3"
BUILD_CONTRACT_NEW = "sm86-gguf-new-moe-v5"
BUILD_CONTRACT_IQ_EXT = "sm86-gguf-iq-ext-moe-v3"
BUILD_CONTRACT_KQUANT = "sm86-gguf-kquant-moe-v2"

NEW_TYPES = frozenset((30, 39, 40, 41, 42))
IQ_CORE_TYPES = frozenset((18, 19, 20, 22))
IQ_EXT_TYPES = frozenset((16, 17, 21, 23, 29))
IQ_ALL_TYPES = IQ_CORE_TYPES | IQ_EXT_TYPES
KQUANT_TYPES = frozenset((2, 6, 8, 10, 11, 12, 13, 14))
SUPPORTED_TYPES = NEW_TYPES | IQ_ALL_TYPES | KQUANT_TYPES

# Minimum K divisibility (GGML block size) per quant type
_BLOCK_SIZE = {
    2: 32, 6: 32, 8: 32,
    10: 256, 11: 256, 12: 256, 13: 256, 14: 256,
    16: 256, 17: 256, 18: 256, 19: 256, 20: 32, 21: 256, 22: 256, 23: 256, 29: 256,
    30: 32, 39: 32, 40: 64, 41: 128, 42: 64,
}

# Per-quant-type BM=4 grouped MoE crossover thresholds (RTX 5090 sm_120):
#   - Ultra-low-bit Q1_0 & IQ2_S/IQ3_XXS/IQ3_S: ungrouped beats BM=4 across all decode batches (R<=256)
#   - IQ1_S/M, IQ2_XXS/XS, Q2_0: ungrouped wins through B=24 (R<=192); BM=4 wins at B>=32 (R>=256)
#   - Q6_K, Q8_0, BF16 (>=6.5 bpw): BM=4 already wins at B=4 (R>=32) & DSpark verify (R>=48)
#   - 4-5 bpw (NVFP4/MXFP4/IQ4/Q4_K/Q5_K): BM=4 wins at R>=96
_GROUPED_MIN_R_BY_TYPE = {
    41: 384,  # Q1_0
    18: 384,  # IQ3_XXS
    21: 384,  # IQ3_S
    22: 384,  # IQ2_S
    19: 256,  # IQ1_S
    29: 256,  # IQ1_M
    16: 256,  # IQ2_XXS
    17: 256,  # IQ2_XS
    42: 256,  # Q2_0
    14: 32,   # Q6_K
    8: 32,    # Q8_0
    30: 32,   # BF16
}

_GB10_GROUPED_MIN_R_BY_TYPE = {
    2: 32, 6: 32, 8: 32, 12: 32, 13: 32, 14: 32, 30: 32,
    10: 64, 11: 64, 18: 64, 21: 64, 23: 64, 39: 64, 40: 64,
    16: 64, 17: 64, 19: 64, 20: 64, 22: 64, 29: 64, 41: 128, 42: 64,
}

# Measured Zipfian BM=4 crossover on Ampere sm_86 (RTX 3080: 68 SMs, 5 MiB L2, 760 GB/s):
#   - IQ1_S/M, Q4_K/Q5_K/Q6_K, Q8_0, BF16: BM=4 already wins at DSpark B=1 verify (R=48, e.g. IQ1_M +22%)
#   - Q1_0 (41) / Q2_0 (42) / IQ4_NL (20): ungrouped beats BM=4 until R=256 / 128 / 96
_AMPERE_GROUPED_MIN_R_BY_TYPE = {
    41: 256,  # Q1_0
    42: 128,  # Q2_0
    20: 96,   # IQ4_NL
    19: 48,   # IQ1_S
    29: 48,   # IQ1_M
    12: 48,   # Q4_K
    13: 48,   # Q5_K
    14: 48,   # Q6_K
    8: 48,    # Q8_0
    30: 48,   # BF16
}


def _default_grouped_min_r(quant_type: int, device: torch.device | None = None) -> int:
    env = os.environ.get("KAILLM_GGUF_GROUPED_MIN_R")
    if env is not None:
        return int(env)
    from . import blackwell
    qt = int(quant_type)
    if device is not None and blackwell.is_gb10(device):
        return _GB10_GROUPED_MIN_R_BY_TYPE.get(qt, 64)
    if device is not None and blackwell.is_ampere(device):
        return _AMPERE_GROUPED_MIN_R_BY_TYPE.get(qt, 64)
    return _GROUPED_MIN_R_BY_TYPE.get(qt, 96)


# Weight byte-size / quantization formats where grouped BM=4 beats ungrouped for R >= min_r
_GROUPED_TYPES = SUPPORTED_TYPES

_LIBRARIES: dict = {}
_RAW_WORKSPACES: dict = {}


def can_run_gguf_moe_cuda(quant_type: int, cols: int) -> bool:
    bs = _BLOCK_SIZE.get(int(quant_type))
    return bs is not None and cols > 0 and (cols % bs == 0)


@lru_cache(maxsize=16)
def _build_lib(source_str: str, contract: str, name: str, architecture=None):
    return build_cuda_library(Path(source_str), contract, name, architecture=architecture)


def _load_cdll(device, source: Path, contract: str, name: str, binder):
    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        raise RuntimeError("GGUF CUDA MoE kernels require a supported CUDA architecture")
    identity = _build_lib(str(source), contract, name, arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        binder(lib)
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _bind_core(lib):
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.build_expert_tiles.argtypes = [p, p, p, p, i, i, i, p]
    lib.build_expert_tiles.restype = i
    lib.build_expert_tiles_chunk.argtypes = [p, p, p, p, i, i, i, i, p]
    lib.build_expert_tiles_chunk.restype = i
    lib.sort_and_build_tiles_small.argtypes = [p, p, p, p, p, i, i, i, i, p]
    lib.sort_and_build_tiles_small.restype = i
    lib.sort_and_build_tiles_small_lut.argtypes = [p, p, p, p, p, p, i, i, i, i, p]
    lib.sort_and_build_tiles_small_lut.restype = i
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
    lib.iq4_nl_moe_gemv_grouped_bm8.argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
    lib.iq4_nl_moe_gemv_grouped_bm8.restype = i


def _bind_simple_family(lib, names):
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    for nm in names:
        getattr(lib, f"{nm}_moe_gemv").argtypes = [p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv").restype = i
        getattr(lib, f"{nm}_moe_gemv_grouped").argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv_grouped").restype = i
        getattr(lib, f"{nm}_decode_fp16_chunk").argtypes = [p, p, p, i, i, i, i, f, p]
        getattr(lib, f"{nm}_decode_fp16_chunk").restype = i
        getattr(lib, f"{nm}_decode_fp8_chunk").argtypes = [p, p, p, i, i, i, i, f, p]
        getattr(lib, f"{nm}_decode_fp8_chunk").restype = i


def _bind_new(lib):
    _bind_simple_family(lib, ("nvfp4", "mxfp4", "q2_0", "q1_0", "bf16"))
    p, i = ctypes.c_void_p, ctypes.c_int
    lib.nvfp4_moe_gemv_lut.argtypes = [p, p, p, p, p, i, i, i, i, p]
    lib.nvfp4_moe_gemv_lut.restype = i
    for nm in ("nvfp4", "mxfp4", "q2_0", "q1_0", "bf16"):
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").restype = i


def _bind_kquant(lib):
    _bind_simple_family(lib, ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_0"))
    p, i = ctypes.c_void_p, ctypes.c_int
    for nm in ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_0", "q4_0", "q5_0"):
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").restype = i


def _bind_iq_ext(lib):
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    for nm in ("iq2_xxs", "iq2_xs", "iq1_m", "iq3_s", "iq1_s", "iq2_s", "iq3_xxs"):
        getattr(lib, f"{nm}_moe_gemv").argtypes = [p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv").restype = i
        getattr(lib, f"{nm}_moe_gemv_grouped").argtypes = [p, p, p, p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv_grouped").restype = i
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").argtypes = [p, p, p, p, p, p, p, p, p, i, i, i, i, p]
        getattr(lib, f"{nm}_moe_gemv_grouped_bm8").restype = i
        getattr(lib, f"{nm}_decode_fp16_chunk").argtypes = [p, p, p, p, p, i, i, i, i, f, p]
        getattr(lib, f"{nm}_decode_fp16_chunk").restype = i
        getattr(lib, f"{nm}_decode_fp8_chunk").argtypes = [p, p, p, p, p, i, i, i, i, f, p]
        getattr(lib, f"{nm}_decode_fp8_chunk").restype = i
    _bind_simple_family(lib, ("iq4_xs",))
    lib.iq4_xs_moe_gemv_grouped_bm8.argtypes = [p, p, p, p, p, p, p, i, i, i, i, p]
    lib.iq4_xs_moe_gemv_grouped_bm8.restype = i
    for fn in ("iq4_nl_decode_fp16_chunk", "iq4_nl_decode_fp8_chunk"):
        getattr(lib, fn).argtypes = [p, p, p, i, i, i, i, f, p]
        getattr(lib, fn).restype = i


def library(device):
    return _load_cdll(device, SOURCE, BUILD_CONTRACT, "gguf_iq_core_moe", _bind_core)


def library_new(device):
    return _load_cdll(device, SOURCE_NEW, BUILD_CONTRACT_NEW, "gguf_new_moe", _bind_new)


def library_iq_ext(device):
    return _load_cdll(device, SOURCE_IQ_EXT, BUILD_CONTRACT_IQ_EXT, "gguf_iq_ext_moe", _bind_iq_ext)


def library_kquant(device):
    return _load_cdll(device, SOURCE_KQUANT, BUILD_CONTRACT_KQUANT, "gguf_kquant_moe", _bind_kquant)


def _get_raw_workspace(device: torch.device, nbytes: int) -> torch.Tensor:
    from .iq_moe_cuda import get_shared_moe_workspace
    return get_shared_moe_workspace(device, nbytes)


def get_i8_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n).view(torch.int8).view(E, m, n)


def get_fp8_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n).view(torch.float8_e4m3fn).view(E, m, n)


def get_fp16_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n * 2).view(torch.float16).view(E, m, n)


def get_bf16_workspace(device: torch.device, E: int, m: int, n: int) -> torch.Tensor:
    return _get_raw_workspace(device, E * m * n * 2).view(torch.bfloat16).view(E, m, n)


def default_expert_chunk(device: torch.device, E: int, *, rows: int = 2304, cols: int = 2304,
                         use_fp8: bool = False) -> int:
    env = os.environ.get("KAILLM_MOE_E_CHUNK")
    if env is not None:
        return max(1, min(E, int(env)))
    from . import blackwell
    l2_mb = blackwell.l2_cache_bytes(device) / (1024 ** 2)
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    # Size expert chunk to stay L2-friendly (1 expert FP16 = 10.6 MB, FP8 = 5.3 MB):
    #   GB10 (24 MB L2): 32 experts FP8, 2 experts FP16 for 2304x2304 (21.2 MB fits L2!) else 4
    #   5080 (64 MB L2, 16 GB): 8 experts (42 MB FP8 / 85 MB FP16)
    #   5090 (96 MB L2, 32 GB): 16 experts (85 MB FP8 / 170 MB FP16)
    if blackwell.is_gb10(device):
        if use_fp8:
            return min(E, 32)
        return min(E, 2 if (rows * cols * 2 > (8 << 20)) else 4)
    if blackwell.is_ampere(device) and total_gb > 7.5:
        # RTX 3080 (10 GB, 5 MiB L2): 1 FP16 expert (10.1 MiB) already exceeds L2, so ec=4 gets zero L2 reuse
        # while paying 32x grid-launch overhead. Budget 85 MiB shared workspace -> ec=8 (2304) / ec=16 (1152, 2.66x!).
        budget = (170 << 20) if total_gb >= 20.0 else (85 << 20)
        e_bytes = max(rows * cols * (1 if use_fp8 else 2), 1)
        return min(E, max(4, min(32, budget // e_bytes)))
    if 0 < l2_mb <= 32.0:
        return min(E, 4)
    return min(E, 16 if (total_gb >= 24.0 and (l2_mb == 0 or l2_mb >= 72.0)) else 8)


def sort_tokens_by_expert(ids_flat: torch.Tensor, E: int):
    """Return (perm [R] int64, offs [E] int32) completely on GPU (CUDA-graph safe, zero host sync).
    Negative expert ids (pruned slots) are pushed to the end (key = E) so offs[0..E-1] index only valid slots.
    """
    ids32 = ids_flat.to(torch.int32)
    valid = (ids32 >= 0) & (ids32 < E)
    sort_key = torch.where(valid, ids32, torch.full_like(ids32, E))
    perm = torch.argsort(sort_key, stable=False)
    counts = torch.zeros(E, dtype=torch.int32, device=ids32.device)
    counts.scatter_add_(0, ids32.clamp(0, E - 1).long(), valid.to(torch.int32))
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


def build_expert_tiles_chunk_gpu(offs: torch.Tensor, R: int, e_start: int, e_count: int, bm: int):
    """Build compact BM tile table for experts [e_start, e_start + e_count) with local expert IDs."""
    dev = offs.device
    max_tiles = (R + bm - 1) // bm + e_count
    tile_row0 = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_row_end = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.build_expert_tiles_chunk(
        offs.data_ptr(), tile_row0.data_ptr(), tile_row_end.data_ptr(),
        tile_expert.data_ptr(), e_start, e_count, bm, max_tiles, stream)
    if rc != 0:
        raise RuntimeError(f"build_expert_tiles_chunk failed: cuda error {rc}")
    return tile_row0, tile_row_end, tile_expert


def build_grouped_tiles_small(ids32: torch.Tensor, R: int, E: int, bm: int = 4,
                              slot_lut: torch.Tensor | None = None):
    """1-block shared-memory counting sort + BM tile builder (~3 us, CUDA-graph safe)."""
    dev = ids32.device
    max_tiles = min(R, (R + bm - 1) // bm + E)
    perm32 = torch.empty(R, dtype=torch.int32, device=dev)
    tile_row0 = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_row_end = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    if slot_lut is not None:
        rc = library(dev).sort_and_build_tiles_small_lut(
            ids32.data_ptr(), slot_lut.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
            tile_row_end.data_ptr(), tile_expert.data_ptr(),
            R, E, bm, max_tiles, stream,
        )
    else:
        rc = library(dev).sort_and_build_tiles_small(
            ids32.data_ptr(), perm32.data_ptr(), tile_row0.data_ptr(),
            tile_row_end.data_ptr(), tile_expert.data_ptr(),
            R, E, bm, max_tiles, stream,
        )
    if rc != 0:
        raise RuntimeError(f"sort_and_build_tiles_small failed: cuda error {rc}")
    return perm32, tile_row0, tile_row_end, tile_expert


_SIMPLE_NAMES = {
    30: "bf16", 39: "mxfp4", 40: "nvfp4", 41: "q1_0", 42: "q2_0",
    2: "q4_0", 6: "q5_0", 8: "q8_0",
    10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k", 14: "q6_k",
    23: "iq4_xs",
}

_IQ256_INFO = {
    16: ("iq2_xxs", "iq2xxs_grid", "ksigns_iq2xs"),
    17: ("iq2_xs",  "iq2xs_grid",  "ksigns_iq2xs"),
    18: ("iq3_xxs", "iq3xxs_grid", "ksigns_iq2xs"),
    19: ("iq1_s",   "iq1s_grid",   None),
    21: ("iq3_s",   "iq3s_grid",   None),
    22: ("iq2_s",   "iq2s_grid",   None),
    29: ("iq1_m",   "iq1s_grid",   None),
}


def _simple_lib(dev, quant_type: int):
    if quant_type in NEW_TYPES:
        return library_new(dev)
    if quant_type in KQUANT_TYPES:
        return library_kquant(dev)
    return library_iq_ext(dev)  # iq4_xs


def compute_fp8_prescale(w: torch.Tensor, quant_type: int, rows: int, cols: int) -> float:
    """Measure exact per-tensor FP8-E4M3 pre-scale (384.0 / amax) across all E experts (<0.7 ms, zero extra VRAM)."""
    E = w.shape[0]
    dev = w.device
    qt = int(quant_type)
    stream = torch.cuda.current_stream(dev).cuda_stream
    e_chunk = default_expert_chunk(dev, E)
    # Use half chunk size in FP16 so peak workspace never exceeds the FP8 prefill workspace!
    e_scan = max(1, e_chunk // 2)
    w_buf = get_fp16_workspace(dev, e_scan, rows, cols)
    offs_all = torch.arange(1, E + 1, dtype=torch.int32, device=dev)
    tables = get_iq_table_tensors(dev) if qt in _IQ256_INFO else None
    amax = 0.0
    for e_start in range(0, E, e_scan):
        e_count = min(e_scan, E - e_start)
        w_chunk = w_buf[:e_count]
        if qt in _SIMPLE_NAMES:
            fn = getattr(_simple_lib(dev, qt), f"{_SIMPLE_NAMES[qt]}_decode_fp16_chunk")
            rc = fn(w.data_ptr(), offs_all.data_ptr(), w_chunk.data_ptr(),
                    e_start, e_count, rows, cols, 1.0, stream)
        elif qt == 20:
            rc = library_iq_ext(dev).iq4_nl_decode_fp16_chunk(
                w.data_ptr(), offs_all.data_ptr(), w_chunk.data_ptr(),
                e_start, e_count, rows, cols, 1.0, stream)
        elif qt in _IQ256_INFO:
            nm, gkey, skey = _IQ256_INFO[qt]
            sptr = tables[skey].data_ptr() if skey else 0
            fn = getattr(library_iq_ext(dev), f"{nm}_decode_fp16_chunk")
            rc = fn(w.data_ptr(), tables[gkey].data_ptr(), sptr, offs_all.data_ptr(), w_chunk.data_ptr(),
                    e_start, e_count, rows, cols, 1.0, stream)
        else:
            return 1.0
        if rc != 0:
            raise RuntimeError(f"compute_fp8_prescale({qt}) failed: cuda error {rc}")
        cmax = float(w_chunk.abs().amax().item())
        if cmax > amax:
            amax = cmax
    if amax <= 1e-6 or not (amax < 1e30):
        return 1.0
    return float(max(1e-4, min(1024.0, 384.0 / amax)))


def run_nvfp4_moe_lut(x: torch.Tensor, w: torch.Tensor, ids32: torch.Tensor, slot_lut: torch.Tensor,
                      rows: int, cols: int, shared: bool, k: int, out: torch.Tensor) -> torch.Tensor:
    """Direct NVFP4 decode GEMV (ungrouped or grouped) with fused slot LUT lookup (zero PyTorch LUT kernels)."""
    dev = x.device
    xin = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    R = int(ids32.numel())
    E = int(w.shape[0])
    act_div = k if shared else 1
    stream = torch.cuda.current_stream(dev).cuda_stream
    grouped_min_r = _default_grouped_min_r(40, dev)
    if grouped_min_r > 0 and R >= grouped_min_r and E <= 256:
        use_bm8 = R >= int(os.environ.get("KAILLM_GGUF_GROUPED_BM8_MIN_R", "1024"))
        bm_g = 8 if use_bm8 else 4
        perm32, t0, t1, te = build_grouped_tiles_small(ids32, R, E, bm_g, slot_lut=slot_lut)
        fn = library_new(dev).nvfp4_moe_gemv_grouped_bm8 if use_bm8 else library_new(dev).nvfp4_moe_gemv_grouped
        rc = fn(
            xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), t0.data_ptr(),
            t1.data_ptr(), te.data_ptr(), out.data_ptr(), int(te.shape[0]),
            act_div, rows, cols, stream,
        )
        if rc != 0:
            raise RuntimeError(f"nvfp4_moe_gemv_grouped(lut) failed: cuda error {rc}")
        return out
    rc = library_new(dev).nvfp4_moe_gemv_lut(
        xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), slot_lut.data_ptr(),
        out.data_ptr(), R, act_div, rows, cols, stream,
    )
    if rc != 0:
        raise RuntimeError(f"nvfp4_moe_gemv_lut failed: cuda error {rc}")
    return out


def run_iq_moe_cuda(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor,
                    quant_type: int, rows: int, cols: int, shared: bool,
                    fp8_prescale: float | None = None,
                    out: torch.Tensor | None = None) -> torch.Tensor:
    """Fast Blackwell CUDA routed MoE for ALL 21 GGML quant types -> [T*k, rows] float32."""
    T, k = ids.shape
    R = T * k
    E = w.shape[0]
    dev = x.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    qt = int(quant_type)

    if R <= 512:
        xin = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
        ids32 = ids.reshape(-1).to(torch.int32).contiguous()
        y = out if out is not None else torch.empty((R, rows), dtype=torch.float32, device=dev)
        act_div = k if shared else 1
        grouped_min_r = _default_grouped_min_r(qt, dev)
        use_grouped = (grouped_min_r > 0 and R >= grouped_min_r and qt in _GROUPED_TYPES and E <= 256)

        if use_grouped:
            use_bm8 = R >= int(os.environ.get("KAILLM_GGUF_GROUPED_BM8_MIN_R", "1024"))
            bm_g = 8 if use_bm8 else 4
            perm32, t0, t1, te = build_grouped_tiles_small(ids32, R, E, bm_g)
            max_tiles = te.shape[0]
            if qt in _SIMPLE_NAMES:
                lib = _simple_lib(dev, qt)
                fn_name = f"{_SIMPLE_NAMES[qt]}_moe_gemv_grouped_bm8" if use_bm8 else f"{_SIMPLE_NAMES[qt]}_moe_gemv_grouped"
                fn = getattr(lib, fn_name)
                rc = fn(xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), t0.data_ptr(),
                        t1.data_ptr(), te.data_ptr(), y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            elif qt == 20:
                fn_nl = library(dev).iq4_nl_moe_gemv_grouped_bm8 if use_bm8 else library(dev).iq4_nl_moe_gemv_grouped
                rc = fn_nl(
                    xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), t0.data_ptr(),
                    t1.data_ptr(), te.data_ptr(), y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            else:
                tables = get_iq_table_tensors(dev)
                nm, gkey, skey = _IQ256_INFO[qt]
                sptr = tables[skey].data_ptr() if skey else 0
                fn_name = f"{nm}_moe_gemv_grouped_bm8" if use_bm8 else f"{nm}_moe_gemv_grouped"
                fn = getattr(library_iq_ext(dev), fn_name)
                rc = fn(xin.data_ptr(), w.data_ptr(), perm32.data_ptr(), t0.data_ptr(),
                        t1.data_ptr(), te.data_ptr(), tables[gkey].data_ptr(), sptr,
                        y.data_ptr(), max_tiles, act_div, rows, cols, stream)
            if rc != 0:
                raise RuntimeError(f"gguf_moe_gemv_grouped({qt}) failed: cuda error {rc}")
            return y

        if qt in _SIMPLE_NAMES:
            lib = _simple_lib(dev, qt)
            fn = getattr(lib, f"{_SIMPLE_NAMES[qt]}_moe_gemv")
            rc = fn(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), y.data_ptr(),
                    R, act_div, rows, cols, stream)
        elif qt == 20:
            rc = library(dev).iq4_nl_moe_gemv(
                xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), y.data_ptr(),
                R, act_div, rows, cols, stream)
        elif qt == 19:
            tables = get_iq_table_tensors(dev)
            rc = library(dev).iq1_s_moe_gemv(
                xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), tables["iq1s_grid"].data_ptr(),
                y.data_ptr(), R, act_div, rows, cols, stream)
        elif qt == 22:
            tables = get_iq_table_tensors(dev)
            rc = library(dev).iq2_s_moe_gemv(
                xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), tables["iq2s_grid"].data_ptr(),
                y.data_ptr(), R, act_div, rows, cols, stream)
        elif qt == 18:
            tables = get_iq_table_tensors(dev)
            rc = library(dev).iq3_xxs_moe_gemv(
                xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), tables["iq3xxs_grid"].data_ptr(),
                tables["ksigns_iq2xs"].data_ptr(), y.data_ptr(), R, act_div, rows, cols, stream)
        elif qt in _IQ256_INFO:
            tables = get_iq_table_tensors(dev)
            nm, gkey, skey = _IQ256_INFO[qt]
            sptr = tables[skey].data_ptr() if skey else 0
            fn = getattr(library_iq_ext(dev), f"{nm}_moe_gemv")
            rc = fn(xin.data_ptr(), w.data_ptr(), ids32.data_ptr(), tables[gkey].data_ptr(), sptr,
                    y.data_ptr(), R, act_div, rows, cols, stream)
        else:
            raise ValueError(f"Unsupported GGUF MoE quant type {qt}")
        if rc != 0:
            raise RuntimeError(f"gguf_moe_gemv({qt}) failed: cuda error {rc}")
        return y

    # Prefill path: L2-resident chunked active-expert decode + Blackwell Triton grouped MoE
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    perm, offs = sort_tokens_by_expert(ids32, E)
    perm32 = perm.to(torch.int32)
    bm = 64 if R >= 8192 else 32
    use_fp8 = (
        blackwell.trust_me_bro_level() >= 1
        and not blackwell.is_ampere(dev)
        and os.environ.get("KAILLM_T2_FP8_MOE", "1") != "0"
        and R >= 2048
    )
    e_chunk = default_expert_chunk(dev, E, rows=rows, cols=cols, use_fp8=use_fp8)

    if out is None:
        out = torch.empty((R, rows), dtype=torch.float32, device=dev)
    tables = get_iq_table_tensors(dev) if qt in _IQ256_INFO else None

    if use_fp8:
        env_ws = os.environ.get("KAILLM_T2_FP8_WSCALE")
        if env_ws is not None:
            pre_scale = float(env_ws)
        elif fp8_prescale is not None:
            pre_scale = float(fp8_prescale)
        else:
            pre_scale = compute_fp8_prescale(w, qt, rows, cols)
        x_fp8, x_scale = quantize_fp8_rowwise(x)
        w_buf_full = get_fp8_workspace(dev, e_chunk, rows, cols)
    else:
        pre_scale = 1.0
        xin_fp16 = x.to(torch.float16).contiguous()
        w_buf_full = get_fp16_workspace(dev, e_chunk, rows, cols)

    suffix = "decode_fp8_chunk" if use_fp8 else "decode_fp16_chunk"

    for e_start in range(0, E, e_chunk):
        e_count = min(e_chunk, E - e_start)
        w_chunk = w_buf_full[:e_count]
        t0, t1, te = build_expert_tiles_chunk_gpu(offs, R, e_start, e_count, bm)
        if qt in _SIMPLE_NAMES:
            lib = _simple_lib(dev, qt)
            fn = getattr(lib, f"{_SIMPLE_NAMES[qt]}_{suffix}")
            rc = fn(w.data_ptr(), offs.data_ptr(), w_chunk.data_ptr(),
                    e_start, e_count, rows, cols, pre_scale, stream)
        elif qt == 20:
            fn = getattr(library_iq_ext(dev), f"iq4_nl_{suffix}")
            rc = fn(w.data_ptr(), offs.data_ptr(), w_chunk.data_ptr(),
                    e_start, e_count, rows, cols, pre_scale, stream)
        elif qt in _IQ256_INFO:
            nm, gkey, skey = _IQ256_INFO[qt]
            sptr = tables[skey].data_ptr() if skey else 0
            fn = getattr(library_iq_ext(dev), f"{nm}_{suffix}")
            rc = fn(w.data_ptr(), tables[gkey].data_ptr(), sptr, offs.data_ptr(), w_chunk.data_ptr(),
                    e_start, e_count, rows, cols, pre_scale, stream)
        else:
            raise ValueError(f"Unsupported GGUF MoE quant type {qt}")
        if rc != 0:
            raise RuntimeError(f"gguf_{suffix}({qt}) failed: cuda error {rc}")

        if use_fp8:
            grouped_moe_triton_fp8(
                x, w_chunk, perm32, t0, t1, te,
                top_k=k, shared_x=shared, x_is_sorted=False, scatter_y=True,
                scalar_scale=1.0 / pre_scale, bm=bm, out=out, x_fp8=x_fp8, x_scale=x_scale,
            )
        else:
            grouped_moe_triton(
                xin_fp16, w_chunk, perm32, t0, t1, te,
                top_k=k, shared_x=shared, x_is_sorted=False, scatter_y=True,
                scalar_scale=1.0, bm=bm, out=out,
            )
    return out
