# SPDX-License-Identifier: Apache-2.0
"""Noncausal draft-block attention with a common left boundary at the anchor."""

import os
import torch
import triton
import triton.language as tl
from torch.nn import functional as F

_LOG2E = 1.4426950408889634


@triton.jit
def _draft_local_tc_split_kernel(
    Q, K_CUR, V_CUR, POS, BT, CACHE, ML, ACC,
    q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, pos_s0, bt_s0,
    c_s0, c_s1, c_s2,
    scale_log2, window,
    BL: tl.constexpr, G: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    PAGE: tl.constexpr, S: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    req = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)

    total_rows: tl.constexpr = BL * G
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < total_rows
    slot = ((req.to(tl.int64) * HKV + kvh) * total_rows + rows) * S + split

    anchor = tl.load(POS + req.to(tl.int64) * BL * pos_s0).to(tl.int32)
    p_start = tl.maximum(0, anchor - window)
    p_end_all = tl.maximum(0, anchor)
    n_hist = tl.maximum(0, p_end_all - p_start)
    chunk = tl.cdiv(tl.cdiv(n_hist, S), BLOCK_N) * BLOCK_N
    s_begin = p_start + split * chunk
    s_end = tl.minimum(p_end_all, s_begin + chunk)
    do_cur = split == (S - 1)

    if s_begin >= s_end and not do_cur:
        tl.store(ML + 2 * slot, tl.full([BLOCK_M], -1.0e30, dtype=tl.float32), mask=row_ok)
        tl.store(ML + 2 * slot + 1, tl.zeros([BLOCK_M], dtype=tl.float32), mask=row_ok)
        return

    qb = rows // G
    hg = rows - qb * G
    head = kvh * G + hg
    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + (req * BL + qb).to(tl.int64)[:, None] * q_s0 + head.to(tl.int64)[:, None] * q_s1 + offs_d[None, :],
        mask=row_ok[:, None], other=0.0,
    )

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    bt_row = BT + req.to(tl.int64) * bt_s0
    offs_n = tl.arange(0, BLOCK_N)

    for k0 in range(s_begin, s_end, BLOCK_N):
        kpos = k0 + offs_n
        k_ok = kpos < s_end
        blk = tl.load(bt_row + kpos // PAGE, mask=k_ok, other=0).to(tl.int64)
        base = CACHE + blk * c_s0 + kvh.to(tl.int64) * c_s1 + (kpos % PAGE).to(tl.int64) * c_s2
        k = tl.load(base[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        v = tl.load(base[:, None] + D + offs_d[None, :], mask=k_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
        vis = k_ok[None, :] & row_ok[:, None]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        p = tl.where(vis, tl.math.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    if do_cur:
        offs_c = tl.arange(0, 16)
        c_ok = offs_c < BL
        kc = tl.load(
            K_CUR + (req * BL + offs_c).to(tl.int64)[:, None] * k_s0 + kvh.to(tl.int64) * k_s1 + offs_d[None, :],
            mask=c_ok[:, None], other=0.0,
        )
        vc = tl.load(
            V_CUR + (req * BL + offs_c).to(tl.int64)[:, None] * v_s0 + kvh.to(tl.int64) * v_s1 + offs_d[None, :],
            mask=c_ok[:, None], other=0.0,
        )
        sc = tl.dot(q, tl.trans(kc), out_dtype=tl.float32) * scale_log2
        vis_c = c_ok[None, :] & row_ok[:, None]
        sc = tl.where(vis_c, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.where(l_i > 0.0, tl.math.exp2(m_i - m_new), 0.0)
        pc = tl.where(vis_c, tl.math.exp2(sc - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(pc, axis=1)
        acc = acc * alpha[:, None] + tl.dot(pc.to(q.dtype), vc, out_dtype=tl.float32)
        m_i = m_new

    tl.store(ML + 2 * slot, m_i, mask=row_ok)
    tl.store(ML + 2 * slot + 1, l_i, mask=row_ok)
    tl.store(ACC + slot[:, None] * D + offs_d[None, :], acc, mask=row_ok[:, None])


@triton.jit
def _draft_local_tc_reduce_kernel(
    ML, ACC, OUT,
    BL: tl.constexpr, G: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
):
    row_id = tl.program_id(0)
    kvh = tl.program_id(1)
    req = tl.program_id(2)
    total_rows: tl.constexpr = BL * G
    offs_s = tl.arange(0, S)
    offs_d = tl.arange(0, D)
    base = ((req.to(tl.int64) * HKV + kvh) * total_rows + row_id) * S
    slot = base + offs_s
    m = tl.load(ML + 2 * slot)
    l = tl.load(ML + 2 * slot + 1)
    m_v = tl.where(l > 0.0, m, -1.0e30)
    big = tl.max(m_v, axis=0)
    w = tl.where(l > 0.0, tl.math.exp2(m_v - big), 0.0)
    acc = tl.load(ACC + slot[:, None] * D + offs_d[None, :], mask=(l > 0.0)[:, None], other=0.0)
    num = tl.sum(acc * w[:, None], axis=0)
    den = tl.sum(l * w, axis=0)
    out_val = tl.where(den > 0.0, num / den, 0.0).to(OUT.dtype.element_ty)
    qb = row_id // G
    hg = row_id - qb * G
    head = kvh * G + hg
    out_off = (req.to(tl.int64) * BL + qb) * (HKV * G * D) + head.to(tl.int64) * D + offs_d
    tl.store(OUT + out_off, out_val)


def _flash_draft_local_tc(q, k, v, positions, block_table, cache, window, block_length):
    """Triton Tensor-Core Split-K paged non-causal BF16 draft attention (zero KV copy)."""
    rows, heads, dim = q.shape
    hkv = k.shape[1]
    g = heads // hkv
    bl = int(block_length)
    reqs = rows // bl
    dev = q.device
    qc = q if q.stride(2) == 1 else q.contiguous()
    kc = k if k.stride(2) == 1 else k.contiguous()
    vc = v if v.stride(2) == 1 else v.contiguous()
    bt = block_table if (block_table.dtype == torch.int32 and block_table.stride(1) == 1) else block_table.to(torch.int32).contiguous()
    from . import blackwell
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    target_ctas = sm if (blackwell.is_ampere(dev) and sm >= 80) else max(sm * 2, 128)
    s_raw = max(1, min(32, (int(window) + 63) // 64, (target_ctas + reqs * hkv - 1) // (reqs * hkv)))
    S = 1 << (s_raw.bit_length() - 1)
    if S < s_raw and S * 2 <= 32 and S * 2 <= max(1, (int(window) + 63) // 64):
        S *= 2
    block_m = 16 if bl * g <= 16 else 32
    ml = torch.empty((reqs, hkv, bl * g, S, 2), dtype=torch.float32, device=dev)
    acc = torch.empty((reqs, hkv, bl * g, S, dim), dtype=torch.float32, device=dev)
    out = torch.empty((rows, heads * dim), dtype=q.dtype, device=dev)
    scale_log2 = (dim ** -0.5) * _LOG2E
    _draft_local_tc_split_kernel[(reqs, hkv, S)](
        qc, kc, vc, positions, bt, cache, ml, acc,
        qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        positions.stride(0), bt.stride(0), cache.stride(0), cache.stride(1), cache.stride(2),
        scale_log2, int(window),
        BL=bl, G=g, HKV=hkv, D=dim, PAGE=int(cache.shape[2]), S=S, BLOCK_M=block_m, BLOCK_N=64,
        num_warps=4, num_stages=2,
    )
    _draft_local_tc_reduce_kernel[(bl * g, hkv, reqs)](
        ml, acc, out,
        BL=bl, G=g, HKV=hkv, D=dim, S=S, num_warps=4,
    )
    return out


def local_block_attention(q, k, v, positions, block_table, cache, window, block_length, *, prepare_window=None):
    """Read committed context from the runtime's [page, head, token, K|V] cache.

    Every query in a draft block sees all of that block and the same `window`
    tokens before its anchor. The uncommitted query K/V are never persisted.
    """
    rows, heads, dim = q.shape
    kv_heads = k.shape[1]
    requests = rows // block_length
    if requests * block_length != rows:
        raise ValueError('Inkling DSpark expects one complete query block per request')
    fast_mode = os.environ.get('KAILLM_DSPARK_FAST_ATTN', '1').strip().lower()
    if (
        fast_mode != '0'
        and q.is_cuda
        and q.dtype == k.dtype == v.dtype == cache.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and dim == 128
        and heads == kv_heads * 3
        and 1 <= block_length <= 8
        and block_table.stride(1) == 1
        and cache.ndim == 4
        and cache.shape[1] == kv_heads
        and cache.shape[3] == 2 * dim
        and cache.stride(3) == 1
    ):
        from . import blackwell
        if blackwell.enabled(q):
            if fast_mode == 'cuda' or blackwell.is_turing(q.device) or not blackwell.has_tensor_cores(q.device):
                from . import glue_cuda
                return glue_cuda.flash_draft_local_g3(
                    q, k, v, positions, block_table, cache, window, block_length
                )
            return _flash_draft_local_tc(
                q, k, v, positions, block_table, cache, window, block_length
            )
    if prepare_window is None:
        from .spark_draft_local_kv import prepare_window as _default_prepare_window
        prepare_window = _default_prepare_window
    if (prepare_window is not None and requests >= 1 and block_length >= 1
            and cache.shape[2] in (16, 32, 64)
            and block_table.stride(1) == 1 and cache.dtype == k.dtype
            and cache.dtype in (torch.bfloat16, torch.float16)):
        keys, values, keep = prepare_window(k, v, positions, block_table, cache, window, block_length, tile=512)
    else:
        anchors = positions.reshape(requests, block_length)[:, :1]
        indexes = anchors + torch.arange(-window, 0, device=q.device)
        valid = indexes >= 0
        indexes = indexes.clamp_min(0)
        page_size = cache.shape[2]
        pages = block_table[:requests].gather(1, indexes // page_size).long()
        slots = indexes % page_size
        history = cache.transpose(1, 2)[pages, slots]
        history = history.masked_fill(~valid[:, :, None, None], 0)
        context_k, context_v = history.split(dim, dim=-1)
        keys = torch.cat((context_k, k.reshape(requests, block_length, kv_heads, dim)), dim=1)
        values = torch.cat((context_v, v.reshape(requests, block_length, kv_heads, dim)), dim=1)
        keep = F.pad(valid, (0, block_length), value=True)
    # Keep GQA grouped without replicating the cached keys and values per query head.
    group = heads // kv_heads
    query = q.reshape(requests, block_length, kv_heads, group, dim).permute(0, 2, 1, 3, 4)
    query = query.reshape(requests, kv_heads, block_length * group, dim)
    out = F.scaled_dot_product_attention(query, keys.transpose(1, 2), values.transpose(1, 2),
                                         attn_mask=keep[:, None, None, :])
    return out.reshape(requests, kv_heads, block_length, group, dim).permute(0, 2, 1, 3, 4).reshape(rows, heads * dim)


def local_query(attention, hidden, positions, window, block_length):
    from vllm.forward_context import get_forward_context

    qkv, _ = attention.qkv_proj(hidden)
    q, k, v = qkv.split((attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
    dim = attention.head_dim
    q = attention.q_norm(q.reshape(-1, attention.num_heads, dim)).reshape_as(q)
    k = attention.k_norm(k.reshape(-1, attention.num_kv_heads, dim)).reshape_as(k)
    q, k = attention.rotary_emb(positions, q, k)
    ctx = get_forward_context().attn_metadata
    if ctx is None:
        return attention.o_proj(torch.zeros_like(q))[0]
    layer = attention.attn
    metadata = ctx[layer.layer_name]
    out = local_block_attention(q.reshape(-1, attention.num_heads, dim), k.reshape(-1, attention.num_kv_heads, dim),
                                v.reshape(-1, attention.num_kv_heads, dim), positions, metadata.block_table,
                                layer.kv_cache, window, block_length,
                                prepare_window=getattr(attention, '_inkling_prepare_window', None))
    return attention.o_proj(out)[0]
