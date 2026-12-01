# SPDX-License-Identifier: Apache-2.0
"""KV capacity of Inkling 2 Mini per KV cache mode (per_loop, last_loop, global_only; docs/inkling-kv-modes.md), from
vLLM's real KV planner (no weights: the model is built on the meta device; CPU only). Per mode: the attention /
conv-state layers and groups, bytes per block, bytes per token of context (the full-attention layers' growth), the
fixed per-sequence blocks (sliding windows + conv states), and for each KV budget: blocks, vLLM's reported capacity
/ concurrency at max_model_len, and the longest single sequence.

    KAILLM_HY4_ROOT="$PWD" PYTHONPATH="$PWD/tests/gpu/site" CUDA_VISIBLE_DEVICES= python tests/inkling_kv_capacity.py \
        MODEL.gguf --kv-bytes 2e9 3e10 --kv-dtype fp8_e4m3 [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def plan(gguf, mode, kv_dtype, budgets, max_len, nbt):
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups, get_kv_cache_groups
    from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
    from vllm.v1.kv_cache_interface import MambaSpec
    from vllm.v1.worker.utils import customize_attention_spec
    from vllm.utils.math_utils import cdiv

    ea = EngineArgs(model=str(gguf), dtype="bfloat16", enforce_eager=True, max_model_len=max_len,
                    max_num_batched_tokens=nbt, max_num_seqs=64, enable_prefix_caching=False, kv_cache_dtype=kv_dtype,
                    quantization="gguf", load_format="gguf", hf_overrides={"recurrent_kv_cache_mode": mode})
    vc = ea.create_engine_config()
    vc.device_config.device = torch.device("cpu")
    vc.device_config.device_type = "cpu"
    out = {"mode": mode}
    with set_current_vllm_config(vc):
        ensure_model_parallel_initialized(1, 1)
        from vllm.model_executor.models.inkling2_loop import Inkling2LoopForCausalLM
        with torch.device("meta"):
            model = Inkling2LoopForCausalLM(vllm_config=vc)
        current_platform.update_block_size_for_backend(vc)
        ctx = vc.compilation_config.static_forward_context
        layers = {n: m for n, m in ctx.items() if isinstance(m, AttentionLayerBase)}
        specs = {n: customize_attention_spec(m.get_attn_backend(), m.get_kv_cache_spec(vc)) for n, m in layers.items()}
        uniq = {m.get_attn_backend() for m in layers.values()}
        layout = resolve_kv_cache_layout(vc, [[x.name for x in get_supported_kv_cache_layouts([be])] for be in uniq],
                                         specs.values())
        groups = get_kv_cache_groups(vc, dict(specs))
        kinds = {}
        for n, sp in specs.items():
            k = type(sp).__name__
            kinds[k] = kinds.get(k, 0) + 1
        out.update({"kv_mode": model.model.kv_mode, "layers": kinds, "block_size": vc.cache_config.block_size,
                    "groups": [(type(g.kv_cache_spec).__name__, len(g.layer_names)) for g in groups],
                    "layout": str(layout)})
        res = []
        for b in budgets:
            kc = get_kv_cache_config_from_groups(vc, groups, int(b))
            tokens, conc = get_kv_cache_capacity(vc, kc)

            def blocks_for(L):
                old = vc.model_config.max_model_len
                vc.model_config.max_model_len = L
                try:
                    return sum(cdiv(g.kv_cache_spec.max_memory_usage_bytes(vc), g.kv_cache_spec.page_size_bytes)
                               for g in kc.kv_cache_groups)
                finally:
                    vc.model_config.max_model_len = old

            lo, hi = 1, 1 << 23
            if blocks_for(lo) > kc.num_blocks:
                best = 0
            else:
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if blocks_for(mid) <= kc.num_blocks:
                        lo = mid
                    else:
                        hi = mid - 1
                best = lo
            res.append({"kv_bytes": int(b), "num_blocks": kc.num_blocks,
                        "bytes_per_block": int(b) // max(1, kc.num_blocks),
                        "vllm_capacity_tokens": tokens, "concurrency_at_max_len": round(conc, 3),
                        "blocks_per_seq_at_max_len": blocks_for(max_len), "fixed_blocks_per_seq": blocks_for(1),
                        "max_single_sequence_tokens": best})
        out["budgets"] = res
        if res:
            r = res[0]
            out["bytes_per_context_token"] = round(r["bytes_per_block"] * (blocks_for(65536 + 4096) - blocks_for(4096))
                                                   / 65536, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--kv-bytes", type=float, nargs="+", default=[37400501431])
    ap.add_argument("--kv-dtype", default="fp8_e4m3")
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from vllm.distributed.parallel_state import init_distributed_environment
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 1000}")
    outs = [plan(a.gguf, m, a.kv_dtype, a.kv_bytes, a.max_model_len, a.max_num_batched_tokens)
            for m in ("per_loop", "last_loop", "global_only")]
    for o in outs:
        print(json.dumps(o))
    if a.json:
        a.json.write_text(json.dumps(outs, indent=1))


if __name__ == "__main__":
    sys.exit(main())
