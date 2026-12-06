# SPDX-License-Identifier: Apache-2.0
"""Turing (`sm_75`) FP16 & TU116 NO_TC safe QSA sparse attention & indexer kernels.

Stock `compatible-vllm/qwen4_exp/nvidia/ops/qsa*.py` hardcodes `bfloat16` and invokes
16-bit `tl.dot` on narrow tiles (`M=8`, `N=4`), which fails on `sm_75` FP16 and traps
with `CUDA illegal instruction` (`mma.sync`) on TU116 GPUs without Tensor Cores (e.g.
GTX 1660 Super).

These kernels execute strictly in FP32 scalar FMA (`tl.sum` — zero `tl.dot` / `mma.sync`)
and support both `float16` and `bfloat16` inputs/caches cleanly inside CUDA graphs.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _has_tensor_cores(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    if cap >= (8, 0):
        return True
    if cap == (7, 5):
        name = torch.cuda.get_device_name(device).upper()
        # TU116 / TU117 GTX 16-series cards report sm_75 but lack Tensor Cores.
        if "GTX 16" in name or "MX450" in name or "MX550" in name:
            return False
        return True
    return False


@triton.jit
def _qsa_sparse_gqa_sm75_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    logical_indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    output_gate_ptr,
    out_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_tok,
    stride_k_head,
    stride_v_block,
    stride_v_tok,
    stride_v_head,
    stride_idx_row,
    stride_bt_req,
    stride_g_row,
    stride_g_head,
    stride_o_row,
    stride_o_head,
    softmax_scale,
    output_scale,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    SELECTION_WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """One program per (query_row, query_head); pure FP32 FMA online softmax."""
    row = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // GROUP_SIZE

    req = tl.load(token_to_req_ptr + row)
    valid_count = tl.load(logical_indices_ptr + row * stride_idx_row + SELECTION_WIDTH)
    valid_count = tl.minimum(valid_count, SELECTION_WIDTH)

    d = tl.arange(0, HEAD_DIM)
    q_vec = tl.load(q_ptr + row * stride_q_row + q_head * stride_q_head + d).to(tl.float32)
    q_scaled = q_vec * softmax_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    n_offs = tl.arange(0, BLOCK_N)
    num_tiles = tl.cdiv(valid_count, BLOCK_N)
    for tile in range(0, num_tiles):
        cols = tile * BLOCK_N + n_offs
        col_mask = cols < valid_count
        tok_idx = tl.load(
            logical_indices_ptr + row * stride_idx_row + cols,
            mask=col_mask,
            other=-1,
        )
        valid = col_mask & (tok_idx >= 0)
        safe_tok = tl.where(valid, tok_idx, 0)
        logical_page = tl.minimum(safe_tok // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_off = safe_tok % PAGE_SIZE
        phys_page = tl.load(
            block_table_ptr + req * stride_bt_req + logical_page,
            mask=valid,
            other=0,
        ).to(tl.int64)

        k_ptrs = (
            k_cache_ptr
            + phys_page[:, None] * stride_k_block
            + page_off[:, None] * stride_k_tok
            + kv_head * stride_k_head
            + d[None, :]
        )
        k_tile = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k_tile * q_scaled[None, :], axis=1)
        scores = tl.where(valid, scores, -float("inf"))

        m_tile = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_new > -float("inf"), tl.exp(m_i - m_new), 0.0)
        probs = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(probs, axis=0)

        v_ptrs = (
            v_cache_ptr
            + phys_page[:, None] * stride_v_block
            + page_off[:, None] * stride_v_tok
            + kv_head * stride_v_head
            + d[None, :]
        )
        v_tile = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(probs[:, None] * v_tile, axis=0)
        m_i = m_new

    out_vec = tl.where(l_i > 0.0, acc / l_i, 0.0) * output_scale
    gate = tl.load(output_gate_ptr + row * stride_g_row + q_head * stride_g_head + d).to(
        tl.float32
    )
    out_vec = out_vec * tl.sigmoid(gate)
    tl.store(
        out_ptr + row * stride_o_row + q_head * stride_o_head + d,
        out_vec.to(out_ptr.dtype.element_ty),
    )


def qsa_sparse_paged_attention_sm75(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """Drop-in FP16/BF16 NO_TC-safe `qsa_sparse_paged_attention`."""
    del use_prefill_config
    if out is None:
        out = torch.empty_like(q)
    num_rows, num_q_heads, head_dim = q.shape
    if num_rows == 0:
        return out
    num_kv_heads = k_cache.shape[2]
    page_size = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    selection_width = logical_indices.shape[1] - 1
    softmax_scale = (head_dim**-0.5) * (float(k_scale) if k_scale is not None else 1.0)
    output_scale = float(v_scale) if v_scale is not None else 1.0
    gate_view = output_gate.view_as(q)

    grid = (num_rows, num_q_heads)
    _qsa_sparse_gqa_sm75_kernel[grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        gate_view,
        out,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        gate_view.stride(0),
        gate_view.stride(1),
        out.stride(0),
        out.stride(1),
        softmax_scale,
        output_scale,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        SELECTION_WIDTH=selection_width,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        BLOCK_N=32,
        num_warps=4,
    )
    return out


@triton.jit
def _qsa_mqa_paged_sm75_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    token_to_req_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_tok,
    stride_table_req,
    stride_logits_row,
    max_cols,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """Pure FP32 FMA QSA indexer scoring: sum_h relu(q_h . k_b), zero tl.dot."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    visible = tl.load(visible_blocks_ptr + row)
    col_start = tile * BLOCK_N
    if col_start >= visible or col_start >= max_cols:
        return
    req = tl.load(token_to_req_ptr + row)
    cols = col_start + tl.arange(0, BLOCK_N)
    live = (cols < visible) & (cols < max_cols)
    logical_page = tl.minimum(cols // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
    page_off = cols % PAGE_SIZE
    phys_page = tl.load(
        page_table_ptr + req * stride_table_req + logical_page,
        mask=live,
        other=0,
    ).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    k_tile = tl.load(
        k_cache_ptr
        + phys_page[:, None] * stride_cache_block
        + page_off[:, None] * stride_cache_tok
        + d[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h in tl.static_range(0, NUM_HEADS):
        q_h = tl.load(q_ptr + row * stride_q_row + h * stride_q_head + d).to(tl.float32)
        dot = tl.sum(k_tile * q_h[None, :], axis=1)
        acc += tl.maximum(dot, 0.0)
    tl.store(logits_ptr + row * stride_logits_row + cols, acc, mask=live)


def qsa_mqa_logits_sm75(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits: torch.Tensor,
) -> None:
    """Compute QSA indexer logits [num_rows, num_blocks] with zero tl.dot / mma.sync."""
    num_rows, num_heads, head_dim = q.shape
    if num_rows == 0:
        return
    max_cols = logits.shape[1]
    block_n = 32
    grid = (num_rows, triton.cdiv(max_cols, block_n))
    _qsa_mqa_paged_sm75_kernel[grid](
        q,
        k_cache,
        page_table,
        token_to_req,
        visible_blocks,
        logits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        max_cols,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        num_warps=4,
    )


def _gdn_chunk_single_seq(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state_vk: torch.Tensor | None,
    *,
    scale: float,
    chunk_size: int = 64,
    use_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch FP32 chunked GDN (cuBLAS SGEMM, zero Triton tl.dot).

    Streams one chunk (`<= 64` tokens) at a time to keep peak intermediate VRAM ~16 MiB
    even on 2048-token prefills on 6 GB Turing GPUs (vs ~500 MiB if all chunks were
    materialized simultaneously). Matches vLLM's `[HV, V, K]` recurrent state layout.
    """
    seq_len, num_k_heads, k_dim = key.shape
    num_v_heads, v_dim = value.shape[1], value.shape[2]
    initial_dtype = query.dtype
    rep = num_v_heads // num_k_heads if num_k_heads != num_v_heads else 1

    # Convert vLLM [HV, V, K] -> [HV, K, V] for chunk matmuls
    if initial_state_vk is None:
        state_kv = torch.zeros((num_v_heads, k_dim, v_dim), dtype=torch.float32, device=query.device)
    else:
        state_kv = initial_state_vk.transpose(-1, -2).to(torch.float32).contiguous()

    out = torch.empty((seq_len, num_v_heads, v_dim), dtype=initial_dtype, device=query.device)
    scale_f = float(scale)
    upper_full = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)

    for c0 in range(0, seq_len, chunk_size):
        c1 = min(c0 + chunk_size, seq_len)
        clen = c1 - c0
        qc = query[c0:c1]
        kc = key[c0:c1]
        if rep > 1:
            qc = qc.repeat_interleave(rep, dim=1)
            kc = kc.repeat_interleave(rep, dim=1)
        # [HV, clen, D] in FP32
        qc = qc.transpose(0, 1).to(torch.float32).contiguous()
        kc = kc.transpose(0, 1).to(torch.float32).contiguous()
        vc = value[c0:c1].transpose(0, 1).to(torch.float32).contiguous()
        bc = beta[c0:c1].transpose(0, 1).to(torch.float32).contiguous()
        gc = decay[c0:c1].transpose(0, 1).to(torch.float32).contiguous()

        if use_qk_l2norm:
            qc = qc * torch.rsqrt((qc * qc).sum(dim=-1, keepdim=True) + 1e-6)
            kc = kc * torch.rsqrt((kc * kc).sum(dim=-1, keepdim=True) + 1e-6)
        qc = qc * scale_f

        vb = vc * bc.unsqueeze(-1)
        kb = kc * bc.unsqueeze(-1)
        cum_g = gc.cumsum(dim=-1)
        upper = upper_full[:clen, :clen]
        pw_g = (cum_g.unsqueeze(-1) - cum_g.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()

        ut = (kb @ kc.transpose(-1, -2)) * pw_g
        intra = (qc @ kc.transpose(-1, -2)) * pw_g
        decayed_kb = kb * cum_g.exp().unsqueeze(-1)

        new_v = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
        k_cum = torch.linalg.solve_triangular(ut, decayed_kb, upper=False, unitriangular=True)

        qc_dec = qc * cum_g.exp().unsqueeze(-1)
        kc_dec = kc * (cum_g[..., -1:] - cum_g).exp().unsqueeze(-1)
        chunk_dec = cum_g[..., -1].exp()[..., None, None]

        v_new = new_v - k_cum @ state_kv
        y_c = qc_dec @ state_kv + intra @ v_new
        state_kv = state_kv * chunk_dec + kc_dec.transpose(-1, -2) @ v_new
        out[c0:c1].copy_(y_c.transpose(0, 1).to(initial_dtype))

    return out, state_kv.transpose(-1, -2).contiguous()


def chunk_gated_delta_rule_sm75(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    **_unused,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in TU116 NO_TC & sm_75 FP16 safe replacement for `fla_chunk_gated_delta_rule`."""
    if scale is None:
        scale = float(k.shape[-1]) ** -0.5

    if cu_seqlens is not None:
        # Packed varlen format: q/k/v have shape [1, total_tokens, H, D].
        starts = cu_seqlens.detach().cpu().tolist()
        num_reqs = len(starts) - 1
        out = torch.empty_like(v)
        state_dtype = initial_state.dtype if initial_state is not None else torch.float32
        final_states = (
            torch.zeros(
                (num_reqs, v.shape[2], v.shape[3], k.shape[3]),
                dtype=state_dtype,
                device=q.device,
            )
            if output_final_state
            else None
        )
        for req_idx in range(num_reqs):
            s = int(starts[req_idx])
            e = int(starts[req_idx + 1])
            init_r = initial_state[req_idx] if initial_state is not None else None
            if e <= s:
                if final_states is not None and init_r is not None:
                    final_states[req_idx].copy_(init_r)
                continue
            y_r, st_r = _gdn_chunk_single_seq(
                q[0, s:e],
                k[0, s:e],
                v[0, s:e],
                g[0, s:e],
                beta[0, s:e],
                init_r,
                scale=scale,
                use_qk_l2norm=use_qk_l2norm_in_kernel,
            )
            out[0, s:e].copy_(y_r)
            if final_states is not None:
                final_states[req_idx].copy_(st_r.to(state_dtype))
        if core_attn_out is not None:
            core_attn_out.copy_(out)
        return out, final_states

    # Batched [B, T, H, D] format
    batch_size = q.shape[0]
    out = torch.empty_like(v)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    final_states = (
        torch.zeros(
            (batch_size, v.shape[2], v.shape[3], k.shape[3]),
            dtype=state_dtype,
            device=q.device,
        )
        if output_final_state
        else None
    )
    for bi in range(batch_size):
        init_b = initial_state[bi] if initial_state is not None else None
        y_b, st_b = _gdn_chunk_single_seq(
            q[bi],
            k[bi],
            v[bi],
            g[bi],
            beta[bi],
            init_b,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm_in_kernel,
        )
        out[bi].copy_(y_b)
        if final_states is not None:
            final_states[bi].copy_(st_b.to(state_dtype))
    if core_attn_out is not None:
        core_attn_out.copy_(out)
    return out, final_states
