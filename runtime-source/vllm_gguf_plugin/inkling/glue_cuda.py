# SPDX-License-Identifier: Apache-2.0
"""Python wrappers for Blackwell CUDA fused glue kernels (inkling_glue_cuda.cu)."""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_glue_cuda.cu"
BUILD_CONTRACT = "sm86-inkling-glue-cuda-v3"
_LIBRARIES: dict = {}


@dataclass
class NativeCtrlWeights:
    """Lossless native GGUF Q8_0 (repacked int8 + half scales) or BF16 weights for one controller."""
    down_w: torch.Tensor
    down_d: torch.Tensor | None
    down_q8: int
    gain_w: torch.Tensor
    gain_d: torch.Tensor | None
    gain_q8: int
    forget_w: torch.Tensor
    forget_d: torch.Tensor | None
    forget_q8: int


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_glue_cuda", architecture=architecture)


def library(device):
    arch = device_architecture(torch.cuda.get_device_capability(device))
    if arch is None:
        raise RuntimeError("Inkling glue CUDA kernels require a supported CUDA architecture")
    identity = _build(arch)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, arch)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(identity["library"])
        p, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        lib.inkling_depth_mix_f32.argtypes = [p] * 10 + [ll] * 4 + [i, i, i, f, p]
        lib.inkling_depth_mix_f32.restype = i
        lib.inkling_ctrl_native_batch.argtypes = [i, i, i, f] + [p] * 15 + [p, p]
        lib.inkling_ctrl_native_batch.restype = i
        lib.inkling_rms_pair_cuda.argtypes = [p, p, p, p, ll, i, f, p]
        lib.inkling_rms_pair_cuda.restype = i
        lib.inkling_rms3_bf16_cuda.argtypes = [p] * 3 + [ll] * 3 + [p] * 6 + [i, f, p]
        lib.inkling_rms3_bf16_cuda.restype = i
        lib.inkling_router_top8_cuda.argtypes = [p, p, p, p, p, p, ll, i, f, i, p]
        lib.inkling_router_top8_cuda.restype = i
        lib.inkling_post_proj_write_kv_cuda.argtypes = [p] * 13 + [ll] * 7 + [i, i, f, f, f, i, p]
        lib.inkling_post_proj_write_kv_cuda.restype = i
        lib.inkling_gate_attn_cuda.argtypes = [p, p, p, i, p]
        lib.inkling_gate_attn_cuda.restype = i
        lib.inkling_bf16_tiny_gemv_cuda.argtypes = [p, p, p, ll, i, i, p]
        lib.inkling_bf16_tiny_gemv_cuda.restype = i
        lib.inkling_rms_concat_f16_cuda.argtypes = [p, p, p, ll, ll, i, f, p]
        lib.inkling_rms_concat_f16_cuda.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def depth_mix_cuda(blocks: list, cur: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor | None:
    states = list(blocks) + [cur]
    S = len(states)
    T, D = cur.shape
    NQ = query.shape[0]
    if not (cur.is_cuda and D == 2304 and 1 <= S <= 8 and 1 <= NQ <= 4 and cur.dtype == torch.float32):
        return None
    stride = cur.stride(0)
    if any(x.stride(-1) != 1 or x.stride(0) != stride or x.shape != cur.shape or x.dtype != torch.float32
           for x in states):
        return None
    q_c = query if (query.dtype == torch.float32 and query.stride(-1) == 1) else query.float().contiguous()
    out = torch.empty((T, NQ, D), dtype=torch.float32, device=cur.device)
    if T == 0:
        return out
    ptrs = [x.data_ptr() for x in states] + [cur.data_ptr()] * (8 - S)
    lib = library(cur.device)
    rc = lib.inkling_depth_mix_f32(
        *ptrs, q_c.data_ptr(), out.data_ptr(),
        stride, q_c.stride(0), out.stride(0), out.stride(1),
        T, S, NQ, float(eps), torch.cuda.current_stream(cur.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_depth_mix_f32 failed: {rc}")
    return out


def ctrl_native_batch_cuda(
    curs: list[torch.Tensor],
    msgs: list[torch.Tensor],
    ctrls: list[NativeCtrlWeights],
    eps: float = 1e-6,
) -> list[torch.Tensor]:
    n = len(ctrls)
    T, D = curs[0].shape
    dev = curs[0].device
    rank = 64
    outs = [torch.empty((T, D), dtype=torch.float32, device=dev) for _ in range(n)]
    if T == 0:
        return outs
    g_buf = torch.empty((T, n, rank), dtype=torch.float32, device=dev)

    c_p = (ctypes.c_void_p * n)(*[x.data_ptr() for x in curs])
    c_s = (ctypes.c_longlong * n)(*[x.stride(0) for x in curs])
    m_p = (ctypes.c_void_p * n)(*[x.data_ptr() for x in msgs])
    m_s = (ctypes.c_longlong * n)(*[x.stride(0) for x in msgs])
    dw_p = (ctypes.c_void_p * n)(*[c.down_w.data_ptr() for c in ctrls])
    dd_p = (ctypes.c_void_p * n)(*[0 if c.down_d is None else c.down_d.data_ptr() for c in ctrls])
    dq_i = (ctypes.c_int * n)(*[c.down_q8 for c in ctrls])
    gw_p = (ctypes.c_void_p * n)(*[c.gain_w.data_ptr() for c in ctrls])
    gd_p = (ctypes.c_void_p * n)(*[0 if c.gain_d is None else c.gain_d.data_ptr() for c in ctrls])
    gq_i = (ctypes.c_int * n)(*[c.gain_q8 for c in ctrls])
    fw_p = (ctypes.c_void_p * n)(*[c.forget_w.data_ptr() for c in ctrls])
    fd_p = (ctypes.c_void_p * n)(*[0 if c.forget_d is None else c.forget_d.data_ptr() for c in ctrls])
    fq_i = (ctypes.c_int * n)(*[c.forget_q8 for c in ctrls])
    o_p = (ctypes.c_void_p * n)(*[y.data_ptr() for y in outs])
    o_s = (ctypes.c_longlong * n)(*[y.stride(0) for y in outs])

    lib = library(dev)
    rc = lib.inkling_ctrl_native_batch(
        n, T, rank, float(eps),
        c_p, c_s, m_p, m_s,
        dw_p, dd_p, dq_i,
        gw_p, gd_p, gq_i,
        fw_p, fd_p, fq_i,
        o_p, o_s,
        g_buf.data_ptr(), torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_ctrl_native_batch failed: {rc}")
    return outs


def rms_to_bf16_cuda(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    T, D = x.shape
    out = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    xc = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    wc = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    rc = library(x.device).inkling_rms_pair_cuda(
        xc.data_ptr(), wc.data_ptr(), 0, out.data_ptr(),
        xc.stride(0), T, float(eps), torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_rms_to_bf16 failed: {rc}")
    return out


def rms_pair_cuda(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    T, D = x.shape
    out_f = torch.empty((T, D), dtype=torch.float32, device=x.device)
    out_b = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out_f, out_b
    xc = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    wc = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    rc = library(x.device).inkling_rms_pair_cuda(
        xc.data_ptr(), wc.data_ptr(), out_f.data_ptr(), out_b.data_ptr(),
        xc.stride(0), T, float(eps), torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_rms_pair failed: {rc}")
    return out_f, out_b


def rms3_bf16_cuda(
    xs: list[torch.Tensor], ws: tuple[torch.Tensor, torch.Tensor, torch.Tensor], eps: float
) -> list[torch.Tensor]:
    T, D = xs[0].shape
    dev = xs[0].device
    ys = [torch.empty((T, D), dtype=torch.bfloat16, device=dev) for _ in range(3)]
    if T == 0:
        return ys
    xcs = [x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous() for x in xs]
    wcs = [w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous() for w in ws]
    rc = library(dev).inkling_rms3_bf16_cuda(
        xcs[0].data_ptr(), xcs[1].data_ptr(), xcs[2].data_ptr(),
        xcs[0].stride(0), xcs[1].stride(0), xcs[2].stride(0),
        wcs[0].data_ptr(), wcs[1].data_ptr(), wcs[2].data_ptr(),
        ys[0].data_ptr(), ys[1].data_ptr(), ys[2].data_ptr(),
        T, float(eps), torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_rms3_bf16 failed: {rc}")
    return ys


def router_top8_cuda(
    h: torch.Tensor, router: torch.Tensor, bias: torch.Tensor | None, w_scale: float, k_keep: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    T, D = h.shape
    dev = h.device
    ids = torch.empty((T, k_keep), dtype=torch.int32, device=dev)
    wts = torch.empty((T, k_keep), dtype=torch.float32, device=dev)
    if T == 0:
        return ids, wts
    hc = h if (h.dtype == torch.float32 and h.stride(-1) == 1) else h.float().contiguous()
    rc_w = router if (router.dtype == torch.float32 and router.is_contiguous()) else router.float().contiguous()
    b_ptr = 0 if bias is None else bias.data_ptr()
    logits = torch.empty((T, 128), dtype=torch.float32, device=dev)
    rc = library(dev).inkling_router_top8_cuda(
        hc.data_ptr(), rc_w.data_ptr(), b_ptr, logits.data_ptr(), ids.data_ptr(), wts.data_ptr(),
        hc.stride(0), T, float(w_scale), int(k_keep), torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_router_top8 failed: {rc}")
    return ids, wts


def post_proj_write_kv_cuda(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel: torch.Tensor,
    q_clip: torch.Tensor, rel_clip: torch.Tensor, tau: torch.Tensor,
    cache: torch.Tensor, slot_mapping: torch.Tensor,
    qk_clip: float, rel_clip_thr: float, eps: float, full: bool,
    need_kv_contig: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    T = q.shape[0]
    dev = q.device
    q_out = torch.empty((T, 24, 128), dtype=torch.bfloat16, device=dev)
    rel_out = torch.empty((T, 24, 16), dtype=torch.float32, device=dev)
    kc = torch.empty((T, 8, 128), dtype=torch.bfloat16, device=dev) if need_kv_contig else None
    vc = torch.empty((T, 8, 128), dtype=torch.bfloat16, device=dev) if need_kv_contig else None
    if T == 0:
        return q_out, rel_out, kc, vc
    qc = q if (q.dtype == torch.bfloat16 and q.stride(-1) == 1) else q.to(torch.bfloat16).contiguous()
    k_in = k if (k.dtype == torch.float32 and k.stride(-1) == 1) else k.float().contiguous()
    v_in = v if (v.dtype == torch.float32 and v.stride(-1) == 1) else v.float().contiguous()
    rel_in = rel if (rel.dtype == torch.bfloat16 and rel.stride(-1) == 1) else rel.to(torch.bfloat16).contiguous()
    rc = library(dev).inkling_post_proj_write_kv_cuda(
        qc.data_ptr(), k_in.data_ptr(), v_in.data_ptr(), rel_in.data_ptr(),
        q_clip.data_ptr(), rel_clip.data_ptr(), tau.data_ptr(), slot_mapping.data_ptr(),
        cache.data_ptr(), q_out.data_ptr(), rel_out.data_ptr(),
        0 if kc is None else kc.data_ptr(), 0 if vc is None else vc.data_ptr(),
        qc.stride(0), k_in.stride(0), v_in.stride(0), rel_in.stride(0),
        cache.stride(0), cache.stride(1), cache.stride(2),
        T, cache.shape[2], float(qk_clip), float(rel_clip_thr), float(eps), int(full),
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_post_proj_write_kv failed: {rc}")
    return q_out, rel_out, kc, vc


def gate_attn_cuda(att: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    T = gate.shape[0]
    out = torch.empty((T, 3072), dtype=torch.bfloat16, device=gate.device)
    if T == 0:
        return out
    ac = att.reshape(T, 3072)
    if ac.dtype != torch.float32 or not ac.is_contiguous():
        ac = ac.float().contiguous()
    gc = gate if (gate.dtype == torch.bfloat16 and gate.is_contiguous()) else gate.to(torch.bfloat16).contiguous()
    rc = library(gate.device).inkling_gate_attn_cuda(
        ac.data_ptr(), gc.data_ptr(), out.data_ptr(), T * 3072,
        torch.cuda.current_stream(gate.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_gate_attn failed: {rc}")
    return out


def bf16_tiny_gemv_cuda(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Fast BF16 GEMV/GEMM for K=2304, N<=128, T<=32 (sink_proj, k_conv_proj, v_conv_proj)."""
    T, K = x.shape
    N = w.shape[0]
    out = torch.empty((T, N), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    xc = x if (x.dtype == torch.bfloat16 and x.stride(-1) == 1 and (x.stride(0) & 7) == 0) else x.to(torch.bfloat16).contiguous()
    wc = w if (w.dtype == torch.bfloat16 and w.is_contiguous()) else w.to(torch.bfloat16).contiguous()
    rc = library(x.device).inkling_bf16_tiny_gemv_cuda(
        xc.data_ptr(), wc.data_ptr(), out.data_ptr(),
        xc.stride(0), T, N, torch.cuda.current_stream(x.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_bf16_tiny_gemv failed: {rc}")
    return out


def rms_concat_f16_cuda(cur: torch.Tensor, msg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused [rms(cur), rms(msg)] -> [T, 4608] float16 for prefill G.control."""
    T, D = cur.shape
    out = torch.empty((T, 4608), dtype=torch.float16, device=cur.device)
    if T == 0:
        return out
    cc = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1 and (cur.stride(0) & 3) == 0) else cur.float().contiguous()
    mc = msg if (msg.dtype == torch.float32 and msg.stride(-1) == 1 and (msg.stride(0) & 3) == 0) else msg.float().contiguous()
    rc = library(cur.device).inkling_rms_concat_f16_cuda(
        cc.data_ptr(), mc.data_ptr(), out.data_ptr(),
        cc.stride(0), mc.stride(0), T, float(eps),
        torch.cuda.current_stream(cur.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"inkling_rms_concat_f16 failed: {rc}")
    return out
