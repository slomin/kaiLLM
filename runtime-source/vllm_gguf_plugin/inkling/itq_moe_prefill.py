# SPDX-License-Identifier: Apache-2.0
"""High-throughput INT8 (per-128-K) & BF16 Tensor Core grouped GEMM for ITQ MoE prefill on sm_120."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def dense_moe_i8_blk128_kernel(
    x_ptr,          # int8 [tokens, K]
    xs_ptr,         # float32 [tokens, K // 128]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr, # int32 [num_blocks * BLOCK_M]
    expert_ids_ptr, # int32 [num_blocks]
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_xsm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    xs_base = xs_ptr + offs_tok.to(tl.int64) * stride_xsm
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_k_iters = tl.cdiv(K, BLOCK_K)
    if EVEN_NK:
        for ki in range(0, n_k_iters):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0)
            w_tile = tl.load(w_ptrs)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part.to(tl.float32) * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for ki in range(0, n_k_iters):
            k_mask = (ki * BLOCK_K + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0)
            part = tl.dot(x_tile, tl.trans(w_tile), out_dtype=tl.int32)
            xs_k = tl.load(xs_base + ki, mask=token_mask, other=0.0)
            acc += part.to(tl.float32) * xs_k[:, None]
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    ws = tl.load(ws_ptr + expert)
    out = acc * ws

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


@triton.jit
def dense_moe_bf16_kernel(
    x_ptr,          # bf16 [tokens, K]
    w_ptr,          # int8 [E, N, K]
    ws_ptr,         # float32 [E]
    y_ptr,          # float32 [R, N]
    sorted_ids_ptr,
    expert_ids_ptr,
    num_valid_tokens,
    top_k,
    N,
    K,
    stride_xm,
    stride_we,
    stride_wn,
    stride_ym,
    num_m_blocks,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_NK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_n_blocks
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_m_blocks - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    expert = tl.load(expert_ids_ptr + pid_m)
    if expert < 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_out = tl.load(sorted_ids_ptr + offs_m)
    token_mask = (offs_out >= 0) & (offs_out < num_valid_tokens)
    offs_tok = tl.where(token_mask, offs_out // top_k, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_tok[:, None].to(tl.int64) * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + expert.to(tl.int64) * stride_we + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if EVEN_NK:
        for _ in range(0, K, BLOCK_K):
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
            w_tile = tl.load(w_ptrs).to(tl.bfloat16)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    else:
        n_mask = offs_n < N
        for k0 in range(0, K, BLOCK_K):
            k_mask = (k0 + offs_k) < K
            x_tile = tl.load(x_ptrs, mask=token_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0).to(tl.bfloat16)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, out_dtype=tl.float32)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

    ws = tl.load(ws_ptr + expert)
    out = acc * ws

    y_ptrs = y_ptr + offs_out[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    if EVEN_NK:
        tl.store(y_ptrs, out, mask=token_mask[:, None])
    else:
        tl.store(y_ptrs, out, mask=token_mask[:, None] & (offs_n[None, :] < N))


def _prep_sorted(sorted_token_ids: torch.Tensor, expert_ids: torch.Tensor, block_m: int):
    num_m_blocks = int(expert_ids.numel())
    need = num_m_blocks * block_m
    if sorted_token_ids.numel() < need:
        pad = torch.full((need - sorted_token_ids.numel(),), -1, dtype=sorted_token_ids.dtype, device=sorted_token_ids.device)
        sorted_token_ids = torch.cat([sorted_token_ids, pad])
    return sorted_token_ids.reshape(-1).contiguous(), expert_ids.reshape(-1).contiguous(), num_m_blocks


def moe_dense_i8_blk128(
    x_i8: torch.Tensor,
    x_scale: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    K = x_i8.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_i8.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % 128 == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_i8_blk128_kernel[grid](
        x_i8, x_scale, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_i8.stride(0), x_scale.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=128, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out


def moe_dense_bf16_fast(
    x_bf16: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    rows: int,
    top_k: int,
    R: int,
    block_m: int = 64,
    block_n: int = 128,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 3,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    K = x_bf16.shape[1]
    if out is None:
        out = torch.empty((R, rows), device=x_bf16.device, dtype=torch.float32)
    sorted_token_ids, expert_ids, num_m_blocks = _prep_sorted(sorted_token_ids, expert_ids, block_m)
    even_nk = (rows % block_n == 0) and (K % block_k == 0)
    grid = (num_m_blocks * triton.cdiv(rows, block_n),)
    dense_moe_bf16_kernel[grid](
        x_bf16, w_i8, w_scale, out,
        sorted_token_ids, expert_ids,
        R, top_k, rows, K,
        x_bf16.stride(0), w_i8.stride(0), w_i8.stride(1), out.stride(0),
        num_m_blocks,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, EVEN_NK=even_nk,
        num_warps=num_warps, num_stages=num_stages,
    )
    return out
