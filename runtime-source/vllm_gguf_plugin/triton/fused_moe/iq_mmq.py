# SPDX-License-Identifier: Apache-2.0
"""Grouped MoE GEMM of IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S experts on int8 tensor cores (llama.cpp's MMQ
products): the activations quantized to Q8_1 codes (int8 per 32 values, float32 scale amax / 127), the weights decoded
in the K loop to their exact int8 codes, int8 x int8 -> int32 dots per 32 (or 16) values, scaled by d_x * d_w in
float32 (tests/gpu/test_iq_mmq.py).  Default on sm_86 (enabled(), nt_enabled()) for prefill-size calls (min_rows /
max_rows).

Why: these types have no grouped CUDA kernel (MMVQ runs one routed row at a time), and dequantizing the experts to a
BF16 workspace writes and reads back ~1.4 GB per layer visit at a 512-token prefill step; a GeForce card runs int8
MMA at 4x its BF16 rate with float32 accumulation, and the IQ codes are small integers, so the decode becomes
integer byte arithmetic on 4 codes per word.

Weight codes (exact; weight = code * scale with the dequantize kernels' scale and values):
  IQ1_S / IQ1_M  8 (g + delta), g in {0, 1, 2} (grid nibbles), delta = -1 -+ 1/8  -> {-9, -7, -1, 1, 7, 9};
                 scale d (2 l + 1) / 8 per 32 (IQ1_S) or 16 (IQ1_M) values (the delta folded into the codes)
  IQ2_*          +-grid byte (8 / 25 / 43, the sign bits applied); scale d (0.5 + l) / 4 per 32 (IQ2_XXS) or 16
Per-16-scale types (IQ1_M / IQ2_XS / IQ2_S) take two K = 32 dots per 32 values, each with one half of the codes
zeroed (Triton's int8 dot needs K >= 32).  Not bit-identical to the BF16 paths (Q8_1 activations, as llama.cpp's MMQ
and this runtime's own decode-path MMVQ); the activation scale is kept in float32 (llama.cpp rounds it to FP16).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from .iq_tables import BLOCK_BYTES, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, QK, device_tables

TYPES = (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S)
SPLIT16 = frozenset((IQ1_M, IQ2_XS, IQ2_S))
_SIGN = tl.constexpr(-2139062144)      # 0x80808080 as int32: offset binary -> two's complement per byte


def _sm86(name: str, device) -> bool:
    from .new_types import sm86_default
    return sm86_default(name, 1, device if device is not None else torch.cuda.current_device()) == 1


def enabled(device=None) -> bool:
    """KAILLM_INKLING_IQ_MMQ=0/1; default on sm_86 only (RTX 3060 card sets with KAILLM_INKLING_NT_MMQ, KL@10 /
    EAR@10: dondon 6.5 GB 0.09975 / 89.622 %, 8 GB 0.06917 / 91.653 %; llama.cpp b12870 89.681 % / 91.710 %), off
    elsewhere until measured."""
    return _sm86("KAILLM_INKLING_IQ_MMQ", device)


def mmq_types() -> frozenset:
    """IQ types on this path (KAILLM_INKLING_IQ_MMQ_TYPES, default all five)."""
    v = os.environ.get("KAILLM_INKLING_IQ_MMQ_TYPES", "19,29,16,17,22")
    return frozenset(int(x) for x in v.split(",") if x.strip())


def mmq_large_types() -> frozenset:
    """IQ types kept on iq_mmq above max_rows() (KAILLM_INKLING_IQ_MMQ_LARGE_TYPES): IQ1_S (RTX 3060, 2,048 tokens:
    11.52 ms vs i8w 13.2); the others go to i8w there."""
    v = os.environ.get("KAILLM_INKLING_IQ_MMQ_LARGE_TYPES", "19")
    return frozenset(int(x) for x in v.split(",") if x.strip())


def iq_path(quant_type: int, routed_rows: int, device=None) -> str | None:
    """Prefill path of an IQ expert call: "mmq" (in-kernel decode), "i8w" (int8-code workspace) or None (the BF16
    paths, as before).  sm_86 defaults: iq_mmq up to max_rows() routed rows for all IQ types and above it for
    mmq_large_types(); i8w above it for the others.  Both give the same products bit for bit.  Without the GGUF
    extension's codes op (ggml_iq_codes), the calls meant for i8w stay on iq_mmq instead of the MMVQ-family Triton
    fallback (RTX 3060, dondon Q2_K_XXS, one 2,048-token prompt: 241 tok/s on that fallback)."""
    if routed_rows < min_rows():
        return None
    large = routed_rows > max_rows()
    i8w = large and quant_type in i8w_types() and quant_type not in mmq_large_types() and i8w_enabled(device)
    if i8w and i8w_available():
        return "i8w"
    if enabled(device) and quant_type in mmq_types() and (not large or quant_type in mmq_large_types() or i8w):
        return "mmq"
    return None


def min_rows() -> int:
    """Routed rows from which the prefill path takes this kernel (below: MMVQ, as before): 1,536 = 192 tokens x
    top-8, the RTX 3060 crossover."""
    return max(64, int(os.environ.get("KAILLM_INKLING_IQ_MMQ_MIN_ROWS", "1536")))


def max_rows() -> int:
    """Routed rows up to which all IQ types take this kernel; above, the i8w_types() go to the int8-code workspace
    (RTX 3060, 2,048 tokens = 16,384 rows: IQ2_XXS 21.5 ms here vs 13.2 on i8w)."""
    return int(os.environ.get("KAILLM_INKLING_IQ_MMQ_MAX_ROWS", "8192"))


def nt_enabled(device=None) -> bool:
    """KAILLM_INKLING_NT_MMQ=0/1: the new-type experts of nt_types() (down projections) on int8 tensor cores too
    (nt_mmq); default on sm_86 only (the card sets in enabled()), off elsewhere until measured."""
    return _sm86("KAILLM_INKLING_NT_MMQ", device)


# (block_m, block_n, num_stages, num_warps) per type, from the RTX 3060 sweeps (tests/gpu/test_iq_mmq.py, random
# routing over 128 experts, 512 tokens; the shared-memory grid lookups, smem_grid()): IQ1_S 64 x 128 4.64 ms, IQ1_M
# 64 x 128 8.41 (64 x 64 26.5), IQ2_XXS 64 x 128 7.27, IQ2_XS 32 x 128 7.44, IQ2_S 32 x 128 8.70 (64 x 64 40.1; the
# global-memory lookups: 6.24 / 8.91 / 8.05 / 9.58 / 12.30); Q2_0 / Q1_0 32 x 128 2.46 / 2.23 up to 8,192 routed rows,
# 64 x 128 above (2,048 tokens: 6.38 / 6.63); NVFP4 64 x 128 (5.05 / 11.94 ms at 512 / 2,048 tokens vs the BF16
# kernel's 8.82 / 23.33).  KAILLM_INKLING_IQ_MMQ_TILES="19=64,64,2,4;42=..." (or "/" between
# items) overrides, read per call.
_TILES = {IQ1_S: (64, 128, 2, 4), IQ1_M: (64, 128, 2, 4), IQ2_XXS: (64, 128, 2, 4), IQ2_XS: (32, 128, 2, 4),
          IQ2_S: (32, 128, 2, 4), 40: (64, 128, 2, 4), 41: (32, 128, 2, 4), 42: (32, 128, 2, 4)}
_TILES_LARGE = {40: (64, 128, 2, 4), 41: (64, 128, 2, 4), 42: (64, 128, 2, 4)}
_TILE_ENV: dict = {}


def tile(quant_type: int, routed_rows: int) -> tuple:
    env = os.environ.get("KAILLM_INKLING_IQ_MMQ_TILES", "")
    if env not in _TILE_ENV:
        _TILE_ENV[env] = {int(t): tuple(int(v) for v in vals.split(","))
                          for t, vals in (item.split("=") for item in env.replace("/", ";").split(";") if item)}
    over = _TILE_ENV[env]
    if quant_type in over:
        return over[quant_type]
    if routed_rows > 8192 and quant_type in _TILES_LARGE:
        return _TILES_LARGE[quant_type]
    return _TILES[quant_type]


TILES = _TILES          # the defaults (tests)


# ---- Q8_1 activations ------------------------------------------------------------------------------------------

@triton.jit
def _q8_kernel(x_ptr, q_ptr, s_ptr, n_groups, stride_xm, stride_qm, stride_sm, BLOCK_G: tl.constexpr,
               PERM: tl.constexpr):
    """Row r, groups g0 .. g0 + BLOCK_G of 32 values: d = amax / 127, q = round(x / d) (half away from zero, x / d
    correctly rounded), q = 0 for an all-zero group.  PERM 1 / 2 / 3: the codes of each group stored in the order the
    Q2_0 / Q1_0 / NVFP4 weight codes come out of their bytes (position p holds value 16 (p / 16) + 4 (p % 4) +
    (p / 4) % 4, resp. 8 (p % 4) + p / 4, resp. 16 (p / 16) + (p / 2) % 8 + 8 (p % 2)): a permutation inside each
    32-value group leaves its integer dot as is."""
    r = tl.program_id(0).to(tl.int64)
    offs_g = tl.program_id(1) * BLOCK_G + tl.arange(0, BLOCK_G)
    g_mask = offs_g < n_groups
    p = tl.arange(0, 32)
    if PERM == 1:
        v = 16 * (p // 16) + 4 * (p % 4) + (p // 4) % 4
    elif PERM == 2:
        v = 8 * (p % 4) + p // 4
    elif PERM == 3:
        v = 16 * (p // 16) + (p // 2) % 8 + 8 * (p % 2)
    else:
        v = p
    x = tl.load(x_ptr + r * stride_xm + offs_g[:, None] * 32 + v[None, :], mask=g_mask[:, None],
                other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    d = amax / 127.0
    nz = amax > 0
    val = tl.math.div_rn(x, tl.where(nz, d, 1.0)[:, None])
    q = tl.where(val >= 0, tl.floor(val + 0.5), -tl.floor(0.5 - val))
    q = tl.where(nz[:, None], q, 0.0)
    tl.store(q_ptr + r * stride_qm + offs_g[:, None] * 32 + p[None, :], q.to(tl.int8), mask=g_mask[:, None])
    tl.store(s_ptr + r * stride_sm + offs_g, d, mask=g_mask)


def quantize_q8(x: torch.Tensor, perm: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, K] (bf16 / f16 / f32, K % 32 == 0) -> (int8 codes [M, K], float32 scales [M, K / 32]); perm 1 / 2 / 3:
    each group's codes in Q2_0's / Q1_0's / NVFP4's code order (_q8_kernel)."""
    M, K = x.shape
    assert K % 32 == 0
    x = x.contiguous()
    q = torch.empty((M, K), device=x.device, dtype=torch.int8)
    s = torch.empty((M, K // 32), device=x.device, dtype=torch.float32)
    if M:
        bg = 8
        _q8_kernel[(M, triton.cdiv(K // 32, bg))](x, q, s, K // 32, x.stride(0), q.stride(0), s.stride(0),
                                                    BLOCK_G=bg, PERM=perm, num_warps=2)
    return q, s


# ---- weight codes: (halfword pointers of each column's 256-value block [BN], sub-block IB, the block's float32 scale d
#      [BN] and, for IQ1_M, its four scale words) -> int32 words [BN, 8] (byte b of word w = code of value 4 w + b of
#      the 32-value sub-block), scales of its two 16-value halves.  The per-block fields (d, IQ1_M's scale words) are
#      read once per 256 values; the uint64 IQ2 grids are read with one 8-byte gather per 8 values; the IQ2 sign
#      bytes (ksigns_iq2xs[i] = i | parity(i) << 7) are computed, not looked up.

@triton.jit
def _hw(p):
    """Little-endian uint16 at halfword pointer p (the experts viewed as int16) -> int32."""
    return tl.load(p).to(tl.int32) & 0xFFFF


@triton.jit
def _f16(p):
    return tl.load(p).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _bytes2(hb, off: tl.constexpr):
    """The 4 bytes at halfwords off, off + 1 of each column -> int32 [BN, 4] (memory order)."""
    w = _hw(hb[:, None] + off + tl.arange(0, 2)[None, :])                         # [BN, 2]
    b = (w[:, :, None] >> (tl.arange(0, 2) * 8)[None, None, :]) & 0xFF            # [BN, 2, 2]
    return tl.reshape(b, (w.shape[0], 4))


@triton.jit
def _ksigns(s7):
    """ksigns_iq2xs[s7]: the 7 sign bits and their parity as bit 7."""
    p = s7 ^ (s7 >> 4)
    p = p ^ (p >> 2)
    p = p ^ (p >> 1)
    return s7 | ((p & 1) << 7)


@triton.jit
def _signed(g, s4):
    """Bytes of g (grid magnitudes 8 / 25 / 43) negated where the 4 sign bits s4 are set: (g ^ m) + (m & 1) per
    byte, m = 0xFF for a set bit (no carry between bytes: g > 0)."""
    m = ((s4 * 0x00204081) & 0x01010101) * 0xFF
    return (g ^ m) + (m & 0x01010101)


@triton.jit
def _lk(ptr, tab, idx, SMEM: tl.constexpr):
    """Table lookup: SMEM 0 a global-memory gather (L1), 1 tl.gather on the table held in registers (lowered through
    shared memory: a random lookup costs a few bank wavefronts instead of one L1 wavefront per lane)."""
    if SMEM:
        flat = tl.reshape(idx, (idx.shape[0] * idx.shape[1],))
        return tl.reshape(tl.gather(tab, flat, 0), (idx.shape[0], idx.shape[1]))
    else:
        return tl.load(ptr + idx)


@triton.jit
def _grid2(g64tab, tab, idx, sb, SMEM: tl.constexpr):
    """uint64 IQ2 grid entries (one 8-byte gather) with the 8 sign bits sb applied -> code words (values 0-3, 4-7)."""
    g = _lk(g64tab, tab, idx, SMEM)
    lo = _signed(g.to(tl.int32), sb & 0xF)
    hi = _signed((g >> 32).to(tl.int32), (sb >> 4) & 0xF)
    return lo, hi


@triton.jit
def _iq1_codes(g32, bias):
    """iq1s_grid_gpu entry (8 nibbles g: values 0-3 in the low nibbles, 4-7 in the high ones) -> two words of codes
    8 g + 8 delta: 8 g + (0x80 + 8 delta) stays in 0..0x89 per byte (no carry), ^ 0x80 makes it signed."""
    lo = (((g32 & 0x0F0F0F0F) << 3) + bias) ^ _SIGN
    hi = ((((g32 >> 4) & 0x0F0F0F0F) << 3) + bias) ^ _SIGN
    return lo, hi


@triton.jit
def _codes_iq1_s(hb, IB: tl.constexpr, d, g1s, tab, SMEM: tl.constexpr):
    # block_iq1_s (50 B): f16 d | qs[32] | qh[8] (uint16: 4 x 3 index bits, 3-bit scale << 12, delta sign << 15)
    qh = _hw(hb + 17 + IB)
    sw = d * (2 * ((qh >> 12) & 7) + 1).to(tl.float32) * 0.125
    il = tl.arange(0, 4)[None, :]
    qs = _bytes2(hb, 1 + 2 * IB)
    g32 = _lk(g1s, tab, qs | (((qh[:, None] >> (3 * il)) & 7) << 8), SMEM)
    bias = tl.where((qh & 0x8000) != 0, 0x77777777, 0x79797979)[:, None]
    lo, hi = _iq1_codes(g32, bias)
    return tl.reshape(tl.join(lo, hi), (lo.shape[0], 8)), sw, sw


@triton.jit
def _codes_iq1_m(hb, IB: tl.constexpr, scale, scw, g1s, tab, SMEM: tl.constexpr):
    # block_iq1_m (56 B): qs[32] | qh[16] (per 8 values: 3 index bits | delta sign << 3) | scales (4 x uint16: 4 x
    # 3-bit scales per 16 values, the f16 scale in the top nibbles); scw = the scale word of this sub-block's pair
    sw0 = scale * (2 * ((scw >> (3 * ((2 * IB) % 4))) & 7) + 1).to(tl.float32) * 0.125
    sw1 = scale * (2 * ((scw >> (3 * ((2 * IB + 1) % 4))) & 7) + 1).to(tl.float32) * 0.125
    il = tl.arange(0, 4)[None, :]
    qs = _bytes2(hb, 2 * IB)
    qh = (_hw(hb + 16 + IB)[:, None] >> (8 * (il // 2))) & 0xFF                    # qh[2 IB + il / 2]
    q4 = qh >> (4 * (il % 2))
    g32 = _lk(g1s, tab, qs | ((q4 & 7) << 8), SMEM)
    bias = tl.where((q4 & 0x08) != 0, 0x77777777, 0x79797979)
    lo, hi = _iq1_codes(g32, bias)
    return tl.reshape(tl.join(lo, hi), (lo.shape[0], 8)), sw0, sw1


@triton.jit
def _codes_iq2_xxs(hb, IB: tl.constexpr, d, g2xxs, tab, SMEM: tl.constexpr):
    # block_iq2_xxs (66 B): f16 d | per 32 values: 4 grid indices, uint32 (4 x 7-bit sign indices | 4-bit scale << 28)
    a8 = _bytes2(hb, 1 + 4 * IB)
    aux32 = _hw(hb + 3 + 4 * IB) | (_hw(hb + 4 + 4 * IB) << 16)
    sw = d * (0.5 + ((aux32 >> 28) & 0xF).to(tl.float32)) * 0.25
    il = tl.arange(0, 4)[None, :]
    lo, hi = _grid2(g2xxs, tab, a8, _ksigns((aux32[:, None] >> (7 * il)) & 127), SMEM)
    return tl.reshape(tl.join(lo, hi), (lo.shape[0], 8)), sw, sw


@triton.jit
def _codes_iq2_xs(hb, IB: tl.constexpr, d, g2xs, tab, SMEM: tl.constexpr):
    # block_iq2_xs (74 B): f16 d | qs[32] uint16 (9-bit grid index | 7-bit sign index << 9) | scales[8] (2 x 4 bits)
    q = _hw(hb[:, None] + 1 + 4 * IB + tl.arange(0, 4)[None, :])
    sc = (_hw(hb + 33 + IB // 2) >> (8 * (IB % 2))) & 0xFF
    sw0 = d * (0.5 + (sc & 0xF).to(tl.float32)) * 0.25
    sw1 = d * (0.5 + ((sc >> 4) & 0xF).to(tl.float32)) * 0.25
    lo, hi = _grid2(g2xs, tab, q & 511, _ksigns(q >> 9), SMEM)
    return tl.reshape(tl.join(lo, hi), (lo.shape[0], 8)), sw0, sw1


@triton.jit
def _codes_iq2_s(hb, IB: tl.constexpr, d, g2s, tab, SMEM: tl.constexpr):
    # block_iq2_s (82 B): f16 d | qs[32] grid index bytes | signs[32] | qh[8] (4 x 2 index bits) | scales[8]
    il = tl.arange(0, 4)[None, :]
    qs = _bytes2(hb, 1 + 2 * IB)
    sg = _bytes2(hb, 17 + 2 * IB)
    qh = (_hw(hb + 33 + IB // 2) >> (8 * (IB % 2))) & 0xFF
    sc = (_hw(hb + 37 + IB // 2) >> (8 * (IB % 2))) & 0xFF
    sw0 = d * (0.5 + (sc & 0xF).to(tl.float32)) * 0.25
    sw1 = d * (0.5 + ((sc >> 4) & 0xF).to(tl.float32)) * 0.25
    lo, hi = _grid2(g2s, tab, qs | ((qh[:, None] << (8 - 2 * il)) & 0x300), sg, SMEM)
    return tl.reshape(tl.join(lo, hi), (lo.shape[0], 8)), sw0, sw1


@triton.jit
def _block_scale(hb, TYPE: tl.constexpr):
    """Per 256-value block: (d, IQ1_M's four scale words) -> float32 [BN], int32 [BN] x 4 (zeros for other types)."""
    if TYPE == 29:
        s0 = _hw(hb + 24)
        s1 = _hw(hb + 25)
        s2 = _hw(hb + 26)
        s3 = _hw(hb + 27)
        su16 = (s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000)
        d = su16.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    else:
        d = _f16(hb)
        s0 = tl.zeros(d.shape, dtype=tl.int32)
        s1 = s0
        s2 = s0
        s3 = s0
    return d, s0, s1, s2, s3


@triton.jit
def _codes(hb, IB: tl.constexpr, TYPE: tl.constexpr, d, s0, s1, s2, s3, g2xxs, g2xs, g2s, g1s, tab,
           SMEM: tl.constexpr):
    if TYPE == 19:
        words, sw0, sw1 = _codes_iq1_s(hb, IB, d, g1s, tab, SMEM)
    elif TYPE == 29:
        if IB // 2 == 0:
            scw = s0
        elif IB // 2 == 1:
            scw = s1
        elif IB // 2 == 2:
            scw = s2
        else:
            scw = s3
        words, sw0, sw1 = _codes_iq1_m(hb, IB, d, scw, g1s, tab, SMEM)
    elif TYPE == 16:
        words, sw0, sw1 = _codes_iq2_xxs(hb, IB, d, g2xxs, tab, SMEM)
    elif TYPE == 17:
        words, sw0, sw1 = _codes_iq2_xs(hb, IB, d, g2xs, tab, SMEM)
    else:
        words, sw0, sw1 = _codes_iq2_s(hb, IB, d, g2s, tab, SMEM)
    return words, sw0, sw1


@triton.jit
def _int8(words):
    """int32 words [BN, W] -> int8 [BN, 4 W] (byte b of word w -> element 4 w + b)."""
    b = (words[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :]).to(tl.int8)
    return tl.reshape(b, (words.shape[0], words.shape[1] * 4))


@triton.jit
def iq_mmq_kernel(q_ptr, s_ptr, w_ptr, y_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_valid_tokens, top_k, n, k,
                  stride_qm, stride_sm, stride_we, stride_wn, stride_ym,
                  g2xxs, g2xs, g2s, g1s,
                  TYPE: tl.constexpr, HW: tl.constexpr, SPLIT: tl.constexpr, BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr, CODES_ONLY: tl.constexpr, SMEM: tl.constexpr = 0):
    """y[slot, n] = sum over 32-value groups g of d_x[token, g] * sum_h d_w[n, g, h] * (q_x . c_w)[g, h] for the slots
    routed to the program's expert (W int16 [E, N, K / 256 * HW]; the IQ2 grids as int64, iq1s_grid_gpu as int32);
    CODES_ONLY: y [N, K] float32 = c_w * d_w of expert 0 instead (the test's check against ggml_dequantize)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n
    n_safe = tl.where(n_mask, offs_n, 0)                       # columns past n read column 0 (never stored)
    offs_k = tl.arange(0, 32)
    if SMEM:                                                     # the type's grid table, in registers
        if TYPE == 19 or TYPE == 29:
            tab = tl.load(g1s + tl.arange(0, 2048))
        elif TYPE == 16:
            tab = tl.load(g2xxs + tl.arange(0, 256))
        elif TYPE == 17:
            tab = tl.load(g2xs + tl.arange(0, 512))
        else:
            tab = tl.load(g2s + tl.arange(0, 1024))
    else:
        tab = offs_k                                             # unused
    if CODES_ONLY:
        w_rows = w_ptr + n_safe.to(tl.int64) * stride_wn
        for sb in range(0, k // 256):
            hb = w_rows + sb * HW
            d, s0, s1, s2, s3 = _block_scale(hb, TYPE)
            for ib in tl.static_range(8):
                words, sw0, sw1 = _codes(hb, ib, TYPE, d, s0, s1, s2, s3, g2xxs, g2xs, g2s, g1s, tab, SMEM)
                c = _int8(words).to(tl.float32)
                sw = tl.where(offs_k[None, :] < 16, sw0[:, None], sw1[:, None])
                tl.store(y_ptr + offs_n[:, None] * stride_ym + (sb * 256 + ib * 32 + offs_k)[None, :], c * sw,
                         mask=n_mask[:, None])
    else:
        expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        if expert >= 0:
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_output = tl.load(sorted_token_ids_ptr + offs_m).to(tl.int64)
            token_mask = (offs_output >= 0) & (offs_output < num_valid_tokens)
            offs_token = tl.where(token_mask, offs_output // top_k, 0)
            q_rows = q_ptr + offs_token[:, None] * stride_qm
            s_rows = s_ptr + offs_token * stride_sm
            w_rows = w_ptr + expert * stride_we + n_safe.to(tl.int64) * stride_wn
            wi = tl.arange(0, 8)[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for sb in range(0, k // 256):
                hb = w_rows + sb * HW
                d, s0, s1, s2, s3 = _block_scale(hb, TYPE)
                for ib in tl.static_range(8):
                    a = tl.load(q_rows + (sb * 256 + ib * 32 + offs_k)[None, :], mask=token_mask[:, None], other=0)
                    sa = tl.load(s_rows + sb * 8 + ib, mask=token_mask, other=0.0)
                    words, sw0, sw1 = _codes(hb, ib, TYPE, d, s0, s1, s2, s3, g2xxs, g2xs, g2s, g1s, tab, SMEM)
                    if SPLIT:
                        d0 = tl.dot(a, tl.trans(_int8(tl.where(wi < 4, words, 0))), out_dtype=tl.int32)
                        d1 = tl.dot(a, tl.trans(_int8(tl.where(wi >= 4, words, 0))), out_dtype=tl.int32)
                        acc += (d0.to(tl.float32) * sw0[None, :] + d1.to(tl.float32) * sw1[None, :]) * sa[:, None]
                    else:
                        d0 = tl.dot(a, tl.trans(_int8(words)), out_dtype=tl.int32)
                        acc += d0.to(tl.float32) * (sa[:, None] * sw0[None, :])
            y_ptrs = y_ptr + offs_output[:, None] * stride_ym + offs_n[None, :]
            tl.store(y_ptrs, acc, mask=token_mask[:, None] & n_mask[None, :])


def _tables(device):
    """(IQ2_XXS / IQ2_XS / IQ2_S grids as int64 [entries], iq1s_grid_gpu low words as int32 [2048])."""
    g2xxs, g2xs, g2s, g1s, _ = device_tables(device)
    return g2xxs.view(torch.int64), g2xs.view(torch.int64), g2s.view(torch.int64), g1s


# ---- IQ experts from an int8 code workspace (csrc ggml_iq_codes: exact codes + float32 sub-block scales) ----------

def i8w_enabled(device=None) -> bool:
    """KAILLM_INKLING_IQ_I8W=0/1: the IQ gate_up experts of i8w_types() above max_rows() routed rows through
    ggml_iq_codes (CUDA, 32 experts at a time into an int8 workspace) + i8w_moe_gemm; default on sm_86 (RTX 3060,
    2,048 tokens: IQ2_XXS 13.2 ms vs 15.4 with a BF16 workspace, IQ1_M / IQ2_XS / IQ2_S ~15.5 vs ~16.5)."""
    return _sm86("KAILLM_INKLING_IQ_I8W", device)


def i8w_available() -> bool:
    """The GGUF extension has the codes op (ggml_iq_codes)."""
    namespace = getattr(torch.ops, "_C_gguf", None)
    return namespace is not None and hasattr(namespace, "ggml_iq_codes")


def i8w_types() -> frozenset:
    """IQ types on the int8-code workspace path above max_rows() (KAILLM_INKLING_IQ_I8W_TYPES): all but IQ1_S."""
    v = os.environ.get("KAILLM_INKLING_IQ_I8W_TYPES", "29,16,17,22")
    return frozenset(int(x) for x in v.split(",") if x.strip())


I8W_CHUNK = int(os.environ.get("KAILLM_INKLING_IQ_I8W_CHUNK", "32"))
def i8w_tile(routed_rows: int, quant_type: int | None = None) -> tuple:
    """RTX 3060: 64 x 128 / 3 stages / 4 warps; above 8,192 routed rows 128 x 128 / 8 warps for the per-32-scale
    types (IQ2_XXS 13.2 vs 13.4 ms at 2,048 tokens; the per-16 ones take 27.7 there, so they keep 64 x 128)."""
    env = os.environ.get("KAILLM_INKLING_IQ_I8W_TILE", "")
    if env:
        return tuple(int(v) for v in env.split(","))
    if routed_rows > 8192 and quant_type not in SPLIT16:
        return (128, 128, 3, 8)
    return (64, 128, 3, 4)


@triton.jit
def i8w_moe_kernel(q_ptr, s_ptr, c_ptr, cs_ptr, y_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_valid_tokens, top_k,
                   n, k, stride_qm, stride_sm, stride_ce, stride_cn, stride_se, stride_sn, stride_ym,
                   GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """iq_mmq_kernel's products from int8 codes c [E, N, K] and float32 scales cs [E, N, K / GROUP]: the same integer
    dots per 32 values (two half-masked dots for GROUP 16) and the same float32 epilogue."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if expert >= 0:
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < n
        n_safe = tl.where(n_mask, offs_n, 0)
        offs_k = tl.arange(0, 32)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_output = tl.load(sorted_token_ids_ptr + offs_m).to(tl.int64)
        token_mask = (offs_output >= 0) & (offs_output < num_valid_tokens)
        offs_token = tl.where(token_mask, offs_output // top_k, 0)
        q_rows = q_ptr + offs_token[:, None] * stride_qm
        s_rows = s_ptr + offs_token * stride_sm
        c_rows = c_ptr + expert * stride_ce + n_safe[:, None].to(tl.int64) * stride_cn
        w_rows = cs_ptr + expert * stride_se + n_safe.to(tl.int64) * stride_sn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for g in range(0, k // 32):
            a = tl.load(q_rows + (g * 32 + offs_k)[None, :], mask=token_mask[:, None], other=0)
            sa = tl.load(s_rows + g, mask=token_mask, other=0.0)
            c = tl.load(c_rows + (g * 32 + offs_k)[None, :])
            if GROUP == 16:
                sw0 = tl.load(w_rows + 2 * g)
                sw1 = tl.load(w_rows + 2 * g + 1)
                d0 = tl.dot(a, tl.trans(tl.where(offs_k[None, :] < 16, c, 0)), out_dtype=tl.int32)
                d1 = tl.dot(a, tl.trans(tl.where(offs_k[None, :] >= 16, c, 0)), out_dtype=tl.int32)
                acc += (d0.to(tl.float32) * sw0[None, :] + d1.to(tl.float32) * sw1[None, :]) * sa[:, None]
            else:
                sw0 = tl.load(w_rows + g)
                d0 = tl.dot(a, tl.trans(c), out_dtype=tl.int32)
                acc += d0.to(tl.float32) * (sa[:, None] * sw0[None, :])
        y_ptrs = y_ptr + offs_output[:, None] * stride_ym + offs_n[None, :]
        tl.store(y_ptrs, acc, mask=token_mask[:, None] & n_mask[None, :])


def i8w_moe_gemm(q: torch.Tensor, s: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor,
                 sorted_token_ids: torch.Tensor, expert_ids: torch.Tensor, row: int, top_k: int, tokens: int,
                 out: torch.Tensor, block_m: int = 64, block_n: int = 128, num_stages: int = 3,
                 num_warps: int = 4) -> torch.Tensor:
    """q / s: quantize_q8 of the [tokens, K] activations; codes int8 [E, row, K], scales float32 [E, row, K / group]
    (ggml_iq_codes) -> `out` float32 [tokens * top_k, row] (rows routed to an expert id < 0 untouched)."""
    K = q.shape[1]
    group = K // scales.shape[2]
    assert group in (16, 32) and codes.dtype == torch.int8 and codes.shape[2] == K
    sorted_token_ids = _pad_sorted(sorted_token_ids, expert_ids, block_m)
    i8w_moe_kernel[(expert_ids.shape[0], triton.cdiv(row, block_n))](
        q, s, codes, scales, out, sorted_token_ids, expert_ids.reshape(-1), tokens * top_k, top_k, row, K,
        q.stride(0), s.stride(0), codes.stride(0), codes.stride(1), scales.stride(0), scales.stride(1), out.stride(0),
        GROUP=group, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=num_warps, num_stages=num_stages)
    return out


# ---- Q2_0 / Q1_0 experts (the down projections) ------------------------------------------------------------------
NVFP4, Q1_0, Q2_0 = 40, 41, 42
NT_TYPES = (Q2_0, Q1_0, NVFP4)
NT_BLOCK = {Q2_0: (64, 9), Q1_0: (128, 9), NVFP4: (64, 18)}           # values, halfwords per block
NT_PERM = {Q2_0: 1, Q1_0: 2, NVFP4: 3}


def nt_types() -> frozenset:
    """New types on nt_mmq (KAILLM_INKLING_NT_MMQ_TYPES, default Q2_0 / Q1_0 / NVFP4; NVFP4 card set on dondon 8 GB:
    KL@10 0.06898 / EAR@10 91.641 % vs 0.06918 / 91.643 % with NVFP4 on the BF16 kernel, b12870 91.710 %)."""
    v = os.environ.get("KAILLM_INKLING_NT_MMQ_TYPES", "42,41,40")
    return frozenset(int(x) for x in v.split(",") if x.strip())


@triton.jit
def _ue4m3_half_f(x):
    """ggml_ue4m3_to_fp32 x 0.5 of scale bytes x (int32): unsigned E4M3 (bias 7, bit 7 ignored), 0 and 0x7F -> 0;
    the power of two built from its bits (exact)."""
    e = (x >> 3) & 0xF
    m = (x & 7).to(tl.float32)
    p2 = ((e + 120) << 23).to(tl.float32, bitcast=True)                          # 2^(e - 7)
    raw = tl.where(e == 0, m * 0.001953125, (1.0 + m * 0.125) * p2)
    return tl.where((x == 0) | (x == 0x7F), 0.0, raw * 0.5)


@triton.jit
def _fp4_code(n):
    """KVALUES_FP4[n] = 2 x E2M1(n): 0, 1, 2, 3, 4, 6, 8, 12, then the same negated."""
    e = (n >> 1) & 3
    m = n & 1
    mag = tl.where(e == 0, m, (2 + m) << tl.maximum(e - 1, 0))
    return tl.where((n & 8) != 0, -mag, mag)


@triton.jit
def _codes_nvfp4(hb, H: tl.constexpr):
    """block_nvfp4 (36 B): 4 UE4M3 scales (one per 16 values) | 4 x 8 bytes (sub-block s: byte b holds values b (low
    nibble) and b + 8 (high)); 32-value half H = sub-blocks 2 H, 2 H + 1 = bytes 4 + 16 H .. 19 + 16 H -> int8 codes
    [BN, 32] (position p = 2 byte + nibble: value 16 (p / 16) + (p / 2) % 8 + 8 (p % 2)), the halves' scales."""
    sc = _hw(hb + H)                                                              # scale bytes 2 H, 2 H + 1
    sw0 = _ue4m3_half_f(sc & 0xFF)
    sw1 = _ue4m3_half_f(sc >> 8)
    hw = _hw(hb[:, None] + 2 + 8 * H + tl.arange(0, 8)[None, :])                  # [BN, 8]
    b = tl.reshape((hw[:, :, None] >> (tl.arange(0, 2) * 8)[None, None, :]) & 0xFF, (hw.shape[0], 16))
    c = tl.reshape(tl.join(_fp4_code(b & 15), _fp4_code(b >> 4)), (hw.shape[0], 32))
    return c.to(tl.int8), sw0, sw1


@triton.jit
def _codes_q2_0(hb, H: tl.constexpr):
    """block_q2_0 (18 B): f16 d | 16 bytes of 2-bit codes (value 4 i + s = bits 2 s of byte i; weight (c - 1) d);
    32-value half H = bytes 8 H .. 8 H + 7 -> code words [BN, 8] (word 4 j + s, byte b: value 16 j + 4 b + s, code
    c - 1: (c + 0x7F) ^ 0x80 per byte, no carry)."""
    hw = _hw(hb[:, None] + 1 + 4 * H + tl.arange(0, 4)[None, :])                  # [BN, 4]
    lo, hi = tl.split(tl.reshape(hw, (hw.shape[0], 2, 2)))                        # [BN, 2] each
    w = lo | (hi << 16)                                                            # bytes 8 H + 4 j .. + 3
    c = (((w[:, :, None] >> (2 * tl.arange(0, 4))[None, None, :]) & 0x03030303) + 0x7F7F7F7F) ^ _SIGN
    return tl.reshape(c, (hw.shape[0], 8))


@triton.jit
def _codes_q1_0(hb, G: tl.constexpr):
    """block_q1_0 (18 B): f16 d | 8 halfwords of sign bits (bit b of halfword h = value 16 h + b: +d set, -d clear);
    32-value group G = halfwords 1 + 2 G, 2 + 2 G -> code words [BN, 8] (word s, byte b: value 8 b + s, code +-1)."""
    hw = _hw(hb[:, None] + 1 + 2 * G + tl.arange(0, 2)[None, :])                  # [BN, 2]
    lo, hi = tl.split(hw)
    w = lo | (hi << 16)                                                            # bit j = value j
    c = ((((w[:, None] >> tl.arange(0, 8)[None, :]) & 0x01010101) << 1) + 0x7F7F7F7F) ^ _SIGN
    return c


@triton.jit
def nt_mmq_kernel(q_ptr, s_ptr, w_ptr, y_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_valid_tokens, top_k, n, k,
                  stride_qm, stride_sm, stride_we, stride_wn, stride_ym,
                  TYPE: tl.constexpr, QB: tl.constexpr, HW: tl.constexpr, BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr, CODES_ONLY: tl.constexpr):
    """As iq_mmq_kernel for Q2_0 (64-value blocks) / Q1_0 (128-value blocks) / NVFP4 (64-value blocks, a scale per 16
    values: two half-masked dots) experts: q holds each group's activation codes in the weights' code order
    (quantize_q8 perm 1 / 2 / 3).  CODES_ONLY: y [N, K] float32 = code * d of expert 0
    at the permuted positions (the test un-permutes)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < n
    n_safe = tl.where(n_mask, offs_n, 0)
    offs_k = tl.arange(0, 32)
    GPB: tl.constexpr = QB // 32                         # 32-value groups per block
    if CODES_ONLY:
        w_rows = w_ptr + n_safe.to(tl.int64) * stride_wn
        for kb in range(0, k // QB):
            hb = w_rows + kb * HW
            for g in tl.static_range(GPB):
                if TYPE == 40:
                    c8, sw0, sw1 = _codes_nvfp4(hb, g)
                    sw = tl.where(offs_k[None, :] < 16, sw0[:, None], sw1[:, None])
                else:
                    d = _f16(hb)
                    if TYPE == 42:
                        c8 = _int8(_codes_q2_0(hb, g))
                    else:
                        c8 = _int8(_codes_q1_0(hb, g))
                    sw = d[:, None]
                tl.store(y_ptr + offs_n[:, None] * stride_ym + (kb * QB + g * 32 + offs_k)[None, :],
                         c8.to(tl.float32) * sw, mask=n_mask[:, None])
    else:
        expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        if expert >= 0:
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            offs_output = tl.load(sorted_token_ids_ptr + offs_m).to(tl.int64)
            token_mask = (offs_output >= 0) & (offs_output < num_valid_tokens)
            offs_token = tl.where(token_mask, offs_output // top_k, 0)
            q_rows = q_ptr + offs_token[:, None] * stride_qm
            s_rows = s_ptr + offs_token * stride_sm
            w_rows = w_ptr + expert * stride_we + n_safe.to(tl.int64) * stride_wn
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for kb in range(0, k // QB):
                hb = w_rows + kb * HW
                d = _f16(hb)                     # the Q2_0 / Q1_0 block scale (dead for NVFP4)
                for g in tl.static_range(GPB):
                    a = tl.load(q_rows + (kb * QB + g * 32 + offs_k)[None, :], mask=token_mask[:, None], other=0)
                    sa = tl.load(s_rows + kb * GPB + g, mask=token_mask, other=0.0)
                    if TYPE == 40:
                        c8, sw0, sw1 = _codes_nvfp4(hb, g)
                        d0 = tl.dot(a, tl.trans(tl.where(offs_k[None, :] < 16, c8, 0)), out_dtype=tl.int32)
                        d1 = tl.dot(a, tl.trans(tl.where(offs_k[None, :] >= 16, c8, 0)), out_dtype=tl.int32)
                        acc += (d0.to(tl.float32) * sw0[None, :] + d1.to(tl.float32) * sw1[None, :]) * sa[:, None]
                    else:
                        if TYPE == 42:
                            c8 = _int8(_codes_q2_0(hb, g))
                        else:
                            c8 = _int8(_codes_q1_0(hb, g))
                        d0 = tl.dot(a, tl.trans(c8), out_dtype=tl.int32)
                        acc += d0.to(tl.float32) * (sa[:, None] * d[None, :])
            y_ptrs = y_ptr + offs_output[:, None] * stride_ym + offs_n[None, :]
            tl.store(y_ptrs, acc, mask=token_mask[:, None] & n_mask[None, :])


def nt_perm_values(quant_type: int, device) -> torch.Tensor:
    """Value held at each of a group's 32 positions in quantize_q8(perm=NT_PERM[quant_type])."""
    p = torch.arange(32, device=device)
    if quant_type == Q2_0:
        return 16 * (p // 16) + 4 * (p % 4) + (p // 4) % 4
    if quant_type == Q1_0:
        return 8 * (p % 4) + p // 4
    return 16 * (p // 16) + (p // 2) % 8 + 8 * (p % 2)


def nt_mmq(q: torch.Tensor, s: torch.Tensor, W: torch.Tensor, sorted_token_ids: torch.Tensor,
           expert_ids: torch.Tensor, quant_type: int, row: int, top_k: int, tokens: int,
           out: torch.Tensor | None = None, block_m: int = 64, block_n: int = 64, num_stages: int = 2,
           num_warps: int = 4) -> torch.Tensor:
    """q / s from quantize_q8(x, NT_PERM[quant_type]); W uint8 Q2_0 / Q1_0 / NVFP4 [E, row, K / qk * block bytes] ->
    float32
    [tokens * top_k, row] (as iq_mmq)."""
    K = q.shape[1]
    qb, hw = NT_BLOCK[quant_type]
    assert K % qb == 0 and W.dtype == torch.uint8 and q.dtype == torch.int8
    if out is None:
        out = torch.zeros((tokens * top_k, row), device=q.device, dtype=torch.float32)
    sorted_token_ids = _pad_sorted(sorted_token_ids, expert_ids, block_m)
    W3 = W.reshape(W.shape[0], row, -1).view(torch.int16)
    nt_mmq_kernel[(expert_ids.shape[0], triton.cdiv(row, block_n))](
        q, s, W3, out, sorted_token_ids, expert_ids.reshape(-1), tokens * top_k, top_k, row, K,
        q.stride(0), s.stride(0), W3.stride(0), W3.stride(1), out.stride(0),
        TYPE=quant_type, QB=qb, HW=hw, BLOCK_M=block_m, BLOCK_N=block_n, CODES_ONLY=False,
        num_warps=num_warps, num_stages=num_stages)
    return out


def nt_decode_scaled_codes(W_expert: torch.Tensor, quant_type: int, row: int, K: int, block_n: int = 64):
    """code * d of one Q2_0 / Q1_0 expert as the kernel decodes it, back in value order -> [row, K] float32 (the
    test: equal to the exact torch dequantization)."""
    qb, hw = NT_BLOCK[quant_type]
    y = torch.empty((row, K), device=W_expert.device, dtype=torch.float32)
    W2 = W_expert.reshape(row, -1).view(torch.int16)
    dummy = torch.zeros(1, device=W_expert.device, dtype=torch.int32)
    nt_mmq_kernel[(1, triton.cdiv(row, block_n))](
        dummy, dummy, W2, y, dummy, dummy, 0, 1, row, K, 0, 0, 0, W2.stride(0), y.stride(0),
        TYPE=quant_type, QB=qb, HW=hw, BLOCK_M=16, BLOCK_N=block_n, CODES_ONLY=True, num_warps=4, num_stages=1)
    v = nt_perm_values(quant_type, y.device)
    out = torch.empty_like(y)
    out.view(row, K // 32, 32)[:, :, v] = y.view(row, K // 32, 32)
    return out


def _pad_sorted(sorted_token_ids, expert_ids, block_m):
    """One block_m-long id row per expert block (padding -1), as new_types._pad_sorted."""
    need = expert_ids.numel() * block_m
    if sorted_token_ids.numel() < need:
        pad = torch.full((need - sorted_token_ids.numel(),), -1, dtype=sorted_token_ids.dtype,
                         device=sorted_token_ids.device)
        sorted_token_ids = torch.cat([sorted_token_ids, pad])
    return sorted_token_ids.reshape(-1).contiguous()


def iq_mmq(q: torch.Tensor, s: torch.Tensor, W: torch.Tensor, sorted_token_ids: torch.Tensor,
           expert_ids: torch.Tensor, quant_type: int, row: int, top_k: int, tokens: int,
           out: torch.Tensor | None = None, block_m: int = 64, block_n: int = 64, num_stages: int = 2,
           num_warps: int = 4, smem: int | None = None) -> torch.Tensor:
    """q [tokens, K] int8 / s [tokens, K / 32] float32 (quantize_q8), W uint8 [E, row, K / 256 * block bytes] ->
    float32 [tokens * top_k, row]; the routing (sorted_token_ids / expert_ids) aligned to block_m (vLLM's
    moe_align_block_size).  Rows routed to an expert id < 0 are left untouched in `out`."""
    K = q.shape[1]
    assert quant_type in BLOCK_BYTES and K % QK == 0 and W.dtype == torch.uint8 and q.dtype == torch.int8
    if out is None:
        out = torch.zeros((tokens * top_k, row), device=q.device, dtype=torch.float32)
    sorted_token_ids = _pad_sorted(sorted_token_ids, expert_ids, block_m)
    W3 = W.reshape(W.shape[0], row, -1).view(torch.int16)
    tabs = _tables(q.device)
    iq_mmq_kernel[(expert_ids.shape[0], triton.cdiv(row, block_n))](
        q, s, W3, out, sorted_token_ids, expert_ids.reshape(-1), tokens * top_k, top_k, row, K,
        q.stride(0), s.stride(0), W3.stride(0), W3.stride(1), out.stride(0), *tabs,
        TYPE=quant_type, HW=BLOCK_BYTES[quant_type] // 2, SPLIT=quant_type in SPLIT16, BLOCK_M=block_m,
        BLOCK_N=block_n, CODES_ONLY=False, SMEM=smem_grid(q.device) if smem is None else smem, num_warps=num_warps,
        num_stages=num_stages)
    return out


def smem_grid(device=None) -> int:
    """KAILLM_INKLING_IQ_MMQ_SMEM=0/1: iq_mmq's grid lookups through tl.gather on a register copy of the table
    (shared memory: a random lookup costs a few bank wavefronts instead of one L1 wavefront per lane) instead of
    global-memory gathers; same outputs bit for bit.
    Default on sm_86 (RTX 3060, 512 tokens: IQ1_S 6.23 -> 4.64 ms, IQ2_S 12.30 -> 8.70), off elsewhere."""
    return 1 if _sm86("KAILLM_INKLING_IQ_MMQ_SMEM", device) else 0


def decode_scaled_codes(W_expert: torch.Tensor, quant_type: int, row: int, K: int, block_n: int = 64,
                        smem: int = 0) -> torch.Tensor:
    """codes * scales of one expert as the kernel decodes them, W_expert uint8 [row, K / 256 * bytes] -> [row, K]
    float32 (equal to ggml_dequantize's float32 output when the codes are right; the test)."""
    y = torch.empty((row, K), device=W_expert.device, dtype=torch.float32)
    W2 = W_expert.reshape(row, -1).view(torch.int16)
    tabs = _tables(W_expert.device)
    dummy = torch.zeros(1, device=W_expert.device, dtype=torch.int32)
    iq_mmq_kernel[(1, triton.cdiv(row, block_n))](
        dummy, dummy, W2, y, dummy, dummy, 0, 1, row, K, 0, 0, 0, W2.stride(0), y.stride(0), *tabs,
        TYPE=quant_type, HW=BLOCK_BYTES[quant_type] // 2, SPLIT=quant_type in SPLIT16, BLOCK_M=16,
        BLOCK_N=block_n, CODES_ONLY=True, SMEM=smem, num_warps=4, num_stages=1)
    return y
