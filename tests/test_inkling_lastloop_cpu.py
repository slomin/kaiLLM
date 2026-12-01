# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Mini KV cache modes (`recurrent_kv_cache_mode`: per_loop, last_loop as in transformers PR #51161,
global_only) through vLLM's real layers on CPU, toy GGUF (window 16, so ~80-token sequences slide it many times):

    KAILLM_HY4_ROOT="$PWD" PYTHONPATH="$PWD/tests/gpu/site" CUDA_VISIBLE_DEVICES= \
    python tests/test_inkling_lastloop_cpu.py toy.gguf tok.i32 [--dump out.pt | --dump-only out.pt]

Builds a per_loop, a last_loop and a global_only model from the same file (hf_overrides) and steps them like the
scheduler (decodes first): one prefill, chunked prefill (0, 7, 30, 31, 80), prefill 60 + 20 decodes, two requests
batched, prefill 4 + 76 decodes. Gates:
  a. last_loop and global_only one-chunk prefill == per_loop one-chunk prefill, bit for bit;
  b. every per_loop scenario vs the float64 per_loop reference: KL within 3x the float32 floor, max |dlogit| within
     5x, top-1 no worse (test_inkling_vllm_cpu.py's bounds); last_loop and global_only vs the float64 reference run
     in the same mode with the same chunking, where the mode first matters (see below);
  c. the float64 reference: last_loop / global_only one-chunk prefill == per_loop (1e-12), their decode != per_loop;
  e. KV planner: last_loop shares every loop layer's KV cache across its passes, global_only only the
     global-attention loop layers'; conv states stay per pass.
--dump-only PATH: only the per_loop model's scenario logits (for a bitwise comparison across builds; also works on a
build without the KV modes).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODES = ("per_loop", "last_loop", "global_only")


def scenarios(seq_a, seq_b):
    """name -> list of scheduler steps; a step = [(req, start, end, prefilling)] over seq_a (req 0) / seq_b (req 1)."""
    return {"single": [[(0, 0, 80, True)]],
            "chunked": [[(0, s, e, True)] for s, e in zip((0, 7, 30, 31), (7, 30, 31, 80))],
            "decode": [[(0, 0, 60, True)]] + [[(0, i, i + 1, False)] for i in range(60, 80)],
            "batch": [[(0, 0, 60, True), (1, 0, 30, True)]] + [[(0, 60 + i, 61 + i, False), (1, 30 + i, 31 + i, False)]
                                                               for i in range(20)],
            "long-decode": [[(0, 0, 4, True)]] + [[(0, i, i + 1, False)] for i in range(4, 80)]}


def run_scenarios(run, seqs, base):
    """{name: {req: logits [T, V]}}; every scenario uses fresh request ids (base + ...)."""
    out = {}
    for k, (name, steps) in enumerate(scenarios(*seqs).items()):
        got: dict = {}
        for step in steps:
            batch = [(base + 10 * k + r, seqs[r][s:e], s, pre) for r, s, e, pre in step]
            lg = run.step(batch)
            sizes = [e - s for _, s, e, _ in step]
            for (r, _, _, _), part in zip(step, lg.split(sizes)):
                got.setdefault(r, []).append(part.cpu())
        for r in got:
            run.release(base + 10 * k + r)
        out[name] = {r: torch.cat(v) for r, v in got.items()}
    return out


def reference(hp, w, seqs, kv_mode, name):
    """The PyTorch reference (inkling/ref.py) in kv_mode, stepped with the scenario's chunking."""
    from vllm_gguf_plugin.inkling import ref
    refs, models = {}, {}
    for step in scenarios(*seqs)[name]:
        for r, s, e, _ in step:
            m = models.setdefault(r, ref.InklingReference(hp, w, kv_mode))
            refs.setdefault(r, []).append(m.forward(torch.tensor(seqs[r][s:e]), s))
    return {r: torch.cat(v) for r, v in refs.items()}


def build(gguf_path, mode, device):
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.platforms import current_platform
    kw = {} if mode is None else {"hf_overrides": {"recurrent_kv_cache_mode": mode}}
    ea = EngineArgs(model=str(gguf_path), dtype="float32", enforce_eager=True, max_model_len=256,
                    max_num_batched_tokens=256, max_num_seqs=4, enable_prefix_caching=False, **kw)
    vc = ea.create_engine_config()
    vc.device_config.device = torch.device(device)
    vc.device_config.device_type = device
    vc.compilation_config.custom_ops = ["none"]
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    with set_current_vllm_config(vc):
        ensure_model_parallel_initialized(1, 1)
        model = get_model_loader(vc.load_config).load_model(vllm_config=vc, model_config=vc.model_config)
        current_platform.update_block_size_for_backend(vc)
        from inkling_runner import Runner
        run = Runner(vc, model, num_blocks=200, device=device)
    return vc, model, run


def kl_rows(p_logits, q_logits):
    lp, lq = torch.log_softmax(p_logits.double(), -1), torch.log_softmax(q_logits.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("tokens", type=Path)
    ap.add_argument("--dump", type=Path, default=None, help="save every scenario's logits (all modes)")
    ap.add_argument("--dump-only", type=Path, default=None, help="per_loop (the build's default) logits only")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.pop("KAILLM_INKLING_KV_MODE", None)          # the modes come from hf_overrides only
    torch.set_num_threads(8)
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    sys.path.insert(0, str(ROOT / "tests"))
    import inkling_cpu_ops
    inkling_cpu_ops.install()
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized, init_distributed_environment
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 1000}")
    toks = np.fromfile(a.tokens, dtype="<i4").tolist()
    seqs = (toks[:80], toks[::-1][:80])
    if a.dump_only is not None:
        vc, model, run = build(a.gguf, None, "cpu")
        with set_current_vllm_config(vc), torch.inference_mode():
            ensure_model_parallel_initialized(1, 1)
            out = run_scenarios(run, seqs, 0)
        print("KV cache groups:", run.group_info, "KV bytes", run.kv_bytes)
        torch.save({"groups": run.group_info, "out": out}, a.dump_only)
        print("saved", a.dump_only)
        return

    res, info = {}, {}
    for mode in MODES:
        vc, model, run = build(a.gguf, mode, "cpu")
        with set_current_vllm_config(vc), torch.inference_mode():
            ensure_model_parallel_initialized(1, 1)
            res[mode] = run_scenarios(run, seqs, 0)
            info[mode] = {"groups": run.group_info, "bytes": run.kv_bytes, "kv_mode": model.model.kv_mode,
                          "kv_caches": sum(1 for s in model.model.slots if hasattr(s, "attn")),
                          "conv_states": sum(1 for s in model.model.slots if hasattr(s, "conv")),
                          "shared": model.config.kv_shared_layers, "passes": model.config.loop_count}
        i = info[mode]
        print(f"{mode}: kv_mode {i['kv_mode']}, shared layers {i['shared']}, KV caches {i['kv_caches']}, conv states "
              f"{i['conv_states']}, groups {i['groups']}, KV + states bytes {i['bytes']}")
        vc.compilation_config.static_forward_context.clear()     # the layers registered there keep the model alive
        del model, run, vc
        gc.collect()
    if a.dump is not None:
        torch.save({"res": res, "info": info}, a.dump)

    sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader"), str(ROOT / "tests")]
    from test_inkling_ref_cpu import load_dense
    from test_inkling_vllm_cpu import compare
    from vllm_gguf_plugin.inkling import ref
    hp, w = load_dense(a.gguf)
    V = hp.vocab
    ok = True

    def check(flag, msg):
        nonlocal ok
        ok &= bool(flag)
        print(("PASS " if flag else "FAIL ") + msg)

    shared = ("last_loop", "global_only")
    # a. one-chunk prefill: the shared modes == per_loop bit for bit
    for mode in shared:
        check(torch.equal(res[mode]["single"][0], res["per_loop"]["single"][0]),
              f"a. {mode} one-chunk prefill == per_loop bitwise")
    # e. planner: (passes - 1) KV caches fewer per shared layer, conv states unchanged
    pl = info["per_loop"]
    for mode in shared:
        i = info[mode]
        good = (i["kv_caches"] == pl["kv_caches"] - (i["passes"] - 1) * len(i["shared"])
                and i["conv_states"] == pl["conv_states"] and 0 < len(i["shared"]) and pl["shared"] == ())
        check(good, f"e. {mode}: KV caches {i['kv_caches']} (per_loop {pl['kv_caches']}), shared layers {i['shared']}, "
                    f"conv states {i['conv_states']}")
    check(set(info["global_only"]["shared"]) < set(info["last_loop"]["shared"])
          and all(not hp.swa[l] for l in info["global_only"]["shared"]),
          "e. global_only shares the global-attention loop layers only")
    # b / c. against the float64 reference, one mode at a time (the references' logits are large: 8 B x vocab)
    names = list(scenarios(*seqs))

    def references(mode):
        with torch.no_grad():
            ref.set_dtype(torch.float64)
            r64 = {n: reference(hp, w, seqs, mode, n) for n in names}
            ref.set_dtype(torch.float32)
            r32 = {n: reference(hp, w, seqs, mode, n) for n in names}
        return r64, r32

    R64, R32 = {}, {}
    R64["per_loop"], R32["per_loop"] = references("per_loop")
    print("per_loop: whole sequences vs the float64 reference (KL within 3x float32's own, |dlogit| within 5x, "
          "top-1 no worse):")
    for n in names:
        for r in sorted(res["per_loop"][n]):
            f = compare(f"ref32 per {n[:6]} {r}", R32["per_loop"][n][r][:, :V], R64["per_loop"][n][r])
            g = compare(f"kai   per {n[:6]} {r}", res["per_loop"][n][r][:, :V], R64["per_loop"][n][r])
            good = g[0] <= 5 * max(f[0], 1e-6) and g[1] <= 3 * max(f[1], 1e-9) + 1e-6 and g[2] >= f[2]
            check(good, f"b. per_loop {n} req {r} vs float64 reference")
    del R32["per_loop"]
    # The toy is chaotic once passes share K / V (the float32 reference itself leaves the float64 one a few tokens
    # after the first shared read, and near-tie expert routes flip between float32 and float64), so the shared modes
    # are judged where the mode first matters: the first 3 positions that read another call's cache (a new chunk /
    # decode step) of every scenario. There the semantics differ by KL >= 1e-2 (float64 references), and kaiLLM must
    # sit with its own mode's reference: KL to the float64 or the float32 reference of its mode (the closer one)
    # <= max(10x float32's own error, 1e-3), i.e. 10-1000x below the gap between the semantics. Whole-sequence
    # numbers are printed for information.
    first = {"chunked": {0: 7}, "decode": {0: 60}, "batch": {0: 60, 1: 30}, "long-decode": {0: 4}}
    for mode in shared:
        R64[mode], R32[mode] = references(mode)
        d = float((R64[mode]["single"][0] - R64["per_loop"]["single"][0]).abs().max())
        check(d < 1e-12, f"c. reference: {mode} one-chunk prefill == per_loop (max |d| {d:.1e})")
        dd = float((R64[mode]["decode"][0] - R64["per_loop"]["decode"][0]).abs().max())
        check(dd > 1e-6, f"c. reference: {mode} decode differs from per_loop (max |dlogit| {dd:.3e})")
        print(f"{mode} (shared layers {info[mode]['shared']}):")
        for n, reqs in first.items():
            for r, f0 in reqs.items():
                W = slice(f0, f0 + 3)
                k64 = kl_rows(R64[mode][n][r][W], res[mode][n][r][W, :V])
                k32 = kl_rows(R32[mode][n][r][W, :V], res[mode][n][r][W, :V])
                floor = kl_rows(R64[mode][n][r][W], R32[mode][n][r][W, :V])
                gap = kl_rows(R64[mode][n][r][W], R64["per_loop"][n][r][W])
                dist = torch.minimum(k64, k32)
                good = bool((dist <= torch.clamp(10 * floor, min=1e-3)).all()) and bool(gap.min() >= 1e-2)
                check(good, f"b. {mode} {n} req {r} positions {f0}-{f0 + 2}: KL to its mode's reference "
                            f"{float(dist.max()):.2e} (float32 vs float64 {float(floor.max()):.2e}); gap between the "
                            f"semantics {float(gap.min()):.2e}..{float(gap.max()):.2e}")
        for n in names:
            for r in sorted(res[mode][n]):
                compare(f"  info {mode[:9]} {n[:6]} {r} kai", res[mode][n][r][:, :V], R64[mode][n][r])
                compare(f"  info {mode[:9]} {n[:6]} {r} r32", R32[mode][n][r][:, :V], R64[mode][n][r])
        for n in ("chunked", "decode", "long-decode"):
            compare(f"{mode[:6]} vs per {n[:6]}", res[mode][n][0][:, :V], res["per_loop"][n][0][:, :V])
        del R64[mode], R32[mode]
        gc.collect()
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
