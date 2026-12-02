# SPDX-License-Identifier: Apache-2.0
"""High-throughput Blackwell Triton grouped MoE kernels (int8->bf16->fp32 & fp16->fp32)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_moe_kernel(
    X, W, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, SCALAR_SCALE,
    R, N, K, stride_xm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    offs_k = tl.arange(0, BK)

    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0)
        acc = tl.dot(x_tile, tl.trans(w_tile.to(x_tile.dtype)), acc=acc)

    if HAS_EXPERT_SCALE:
        sc = tl.load(SCALE_PTR + e)
        acc = acc * sc
    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
    tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def grouped_moe_triton(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Grouped MoE GEMM -> exact float32 [R, N]."""
    R = perm32.shape[0]
    E, N, K = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 64
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    _grouped_moe_kernel[grid](
        x, w, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        float(scalar_scale),
        R, N, K, x.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        BM=bm,
        BN=BN,
        BK=BK,
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _quant_fp8_rowwise_kernel(X, OUT, SCALE, K, stride_x, stride_o, BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sc = tl.maximum(amax, 1.0e-12) * (1.0 / 448.0)
    inv_sc = 1.0 / sc
    tl.store(SCALE + row, sc)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(X + row * stride_x + kk, mask=kk < K, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_sc, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(OUT + row * stride_o + kk, q, mask=kk < K)


@triton.jit
def _grouped_moe_fp8_kernel(
    X, X_SCALE, W, Y, PERM, TILE_ROW0, TILE_ROW_END, TILE_EXPERT,
    SCALE_PTR, SCALAR_SCALE,
    R, N, K, stride_xm, stride_ym,
    TOP_K: tl.constexpr,
    SHARED_X: tl.constexpr,
    X_IS_SORTED: tl.constexpr,
    SCATTER_Y: tl.constexpr,
    HAS_EXPERT_SCALE: tl.constexpr,
    HAS_SCALAR_SCALE: tl.constexpr,
    K_EVEN: tl.constexpr,
    W_IS_FP8: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_m = tl.num_programs(0) // num_pid_n
    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(TILE_EXPERT + pid_m)
    if e < 0:
        return

    row0 = tl.load(TILE_ROW0 + pid_m)
    row_end = tl.load(TILE_ROW_END + pid_m)
    offs_m = row0 + tl.arange(0, BM)
    m_mask = offs_m < row_end
    row_safe = tl.where(m_mask, offs_m, 0)

    if X_IS_SORTED:
        x_row = row_safe.to(tl.int64)
        if SCATTER_Y:
            slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        else:
            slot = row_safe.to(tl.int64)
    else:
        slot = tl.load(PERM + row_safe, mask=m_mask, other=0).to(tl.int64)
        if SHARED_X:
            x_row = slot // TOP_K
        else:
            x_row = slot

    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    w_base = W + e.to(tl.int64) * (N * K) + offs_n[:, None].to(tl.int64) * K
    x_base = X + x_row[:, None] * stride_xm
    offs_k = tl.arange(0, BK)

    for k0 in range(0, K, BK):
        kk = k0 + offs_k
        if K_EVEN:
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None], other=0.0 if W_IS_FP8 else 0)
        else:
            k_mask = kk < K
            x_tile = tl.load(x_base + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + kk[None, :], mask=n_mask[:, None] & k_mask[None, :], other=0.0 if W_IS_FP8 else 0)
        w_fp8 = w_tile if W_IS_FP8 else w_tile.to(tl.float16).to(tl.float8e4nv)
        acc = tl.dot(x_tile, tl.trans(w_fp8), acc=acc, out_dtype=tl.float32)

    x_sc = tl.load(X_SCALE + x_row, mask=m_mask, other=0.0)
    acc = acc * x_sc[:, None]
    if HAS_EXPERT_SCALE:
        sc = tl.load(SCALE_PTR + e)
        acc = acc * sc
    if HAS_SCALAR_SCALE:
        acc = acc * SCALAR_SCALE

    y_row = slot if SCATTER_Y else row_safe.to(tl.int64)
    tl.store(Y + y_row[:, None] * stride_ym + offs_n[None, :], acc, mask=m_mask[:, None] & n_mask[None, :])


def quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M_x, K = x.shape
    x_fp8 = torch.empty((M_x, K), dtype=torch.float8_e4m3fn, device=x.device)
    x_scale = torch.empty((M_x,), dtype=torch.float32, device=x.device)
    _quant_fp8_rowwise_kernel[(M_x,)](x, x_fp8, x_scale, K, x.stride(0), x_fp8.stride(0), BLOCK_K=512, num_warps=4)
    return x_fp8, x_scale


def grouped_moe_triton_fp8(
    x: torch.Tensor,
    w: torch.Tensor,
    perm32: torch.Tensor,
    tile_row0: torch.Tensor,
    tile_row_end: torch.Tensor,
    tile_expert: torch.Tensor,
    *,
    top_k: int,
    shared_x: bool,
    x_is_sorted: bool,
    scatter_y: bool,
    scale_per_expert: torch.Tensor | None = None,
    scalar_scale: float = 1.0,
    bm: int = 64,
    out: torch.Tensor | None = None,
    x_fp8: torch.Tensor | None = None,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Opt-in (--trust-me-bro) FP8 Tensor-Core grouped MoE GEMM (e4m3fn/int8 x e4m3fn -> fp32)."""
    if x_fp8 is None or x_scale is None:
        x_fp8, x_scale = quantize_fp8_rowwise(x)
    M_x, K = x_fp8.shape
    R = perm32.shape[0]
    E, N, _ = w.shape
    if out is None:
        out = torch.empty((R, N), dtype=torch.float32, device=x_fp8.device)
    num_pid_m = tile_expert.shape[0]
    BN = 128
    BK = 128
    num_pid_n = triton.cdiv(N, BN)
    grid = (num_pid_m * num_pid_n,)
    has_exp_sc = scale_per_expert is not None
    has_sc = (scalar_scale != 1.0)
    w_is_fp8 = (w.dtype == torch.float8_e4m3fn)
    _grouped_moe_fp8_kernel[grid](
        x_fp8, x_scale, w, out, perm32, tile_row0, tile_row_end, tile_expert,
        scale_per_expert if has_exp_sc else out,
        float(scalar_scale),
        R, N, K, x_fp8.stride(0), out.stride(0),
        TOP_K=top_k,
        SHARED_X=shared_x,
        X_IS_SORTED=x_is_sorted,
        SCATTER_Y=scatter_y,
        HAS_EXPERT_SCALE=has_exp_sc,
        HAS_SCALAR_SCALE=has_sc,
        K_EVEN=(K % BK == 0),
        W_IS_FP8=w_is_fp8,
        BM=bm,
        BN=BN,
        BK=BK,
        num_warps=4,
        num_stages=3,
    )
    return out
