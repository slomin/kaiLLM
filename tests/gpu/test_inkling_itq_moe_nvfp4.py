# SPDX-License-Identifier: Apache-2.0
"""Hybrid itq-moe tensors (version 2: ITQ + native NVFP4 experts) on the GPU, at Inkling shapes (E = 16, 6 NVFP4
experts, the others mixing V4 / V2 rates, pis / post / pass scales on), fused gate_up [2304, 2304], split gate / up
[1152, 2304] and down [2304, 1152] (pis [E, n]):
  1. NVFP4 rows == kaiLLM's stock NVFP4 ExpertStage on the same bytes x wscale, then x pos, then x pass (float32), bit
     for bit, decode (1-64 tokens) and grouped prefill (160 tokens), passes none / 1;
  2. ITQ rows == the pure version-1 stage on the same codes, bit for bit;
  3. CUDA-graph replay == eager (decode, 1 / 8 tokens, two input sets);
  4. the stage's device bytes <= 1.1 x its component bytes.

    $PY tests/gpu/test_inkling_itq_moe_nvfp4.py        # after source tests/gpu/hy4_env.sh <release venv python>
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # tests/: itq_moe_hybrid

E, K, D_MODEL, D_FF = 16, 8, 2304, 1152
NV = [0, 3, 5, 8, 11, 14]


def make_v1(m, n, formats, gen, tables, pis_shape, su=None):
    auto = lambda w: "fwht" if w & (w - 1) == 0 else f"block{w & -w}"   # noqa: E731
    from vllm_gguf_plugin import yaqa_gguf as yg
    desc = {"codec": "itq-moe", "version": 1, "shape": [E, m, n], "L": 16, "hash": "mul",
            "layout": "tile16-rowmajor-steps-lsb", "V": [f[0] for f in formats], "bps": [f[1] for f in formats],
            "rotation_in": auto(n), "rotation_out": auto(m), "components": {}}
    total = yg.itq_moe_offsets(desc)[-1]
    comps = {"stream": gen.integers(-128, 128, size=total, dtype=np.int8),
             "su": su if su is not None else (gen.integers(0, 2, size=n) * 2 - 1).astype(np.int8),
             "sv": (gen.integers(0, 2, size=m) * 2 - 1).astype(np.int8),
             "wscale": (gen.uniform(0.5, 2.0, size=E) / (32 * np.sqrt(n))).astype(np.float32),
             "post_output_scale": gen.uniform(0.8, 1.25, size=(E, m)).astype(np.float32),
             "pass_output_scale": gen.uniform(0.9, 1.1, size=(3, E, m)).astype(np.float32),
             "post_input_scale": np.exp(gen.uniform(math.log(0.5), math.log(2.0), size=pis_shape)).astype(np.float32)}
    for V in sorted({f[0] for f in formats}):
        comps[f"table_v{V}"] = tables[V]
    for k in comps:
        desc["components"][k] = k
    return desc, comps


def tt(c):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in c.items()}


def main():
    from itq_moe_hybrid import make_hybrid, nvfp4_rows
    from vllm_gguf_plugin.inkling.ggml_types import NVFP4
    from vllm_gguf_plugin.inkling.itq_moe import DECODE_ROWS, ITQExpertStage, SplitGateUp
    from vllm_gguf_plugin.inkling.moe import ExpertStage
    gen = np.random.default_rng(31)
    torch.manual_seed(31)
    tables = {V: np.clip(np.round(gen.standard_normal((1 << b, V)) * 32), -127, 127).astype(np.int8)
              for V, b in ((4, 12), (2, 10))}
    pool = [(4, 5), (2, 4), (4, 8), (2, 8), (4, 12), (2, 3), (4, 6), (2, 7), (4, 4), (2, 5)]
    fm = [pool[e % len(pool)] for e in range(E)]
    su = (gen.integers(0, 2, size=D_MODEL) * 2 - 1).astype(np.int8)
    specs = {"fused": (2 * D_FF, D_MODEL, (D_MODEL,), None, "blk.5.ffn_gate_up_exps"),
             "gate": (D_FF, D_MODEL, (D_MODEL,), su, "blk.5.ffn_gate_exps"),
             "up": (D_FF, D_MODEL, (D_MODEL,), su, "blk.5.ffn_up_exps"),
             "down": (D_MODEL, D_FF, (E, D_FF), None, "blk.5.ffn_down_exps")}
    st, ref_itq, ref_nv, scales, comp_bytes = {}, {}, {}, {}, {}
    for name, (m, n, pis_shape, s, base) in specs.items():
        desc, comps = make_v1(m, n, fm, gen, tables, pis_shape, su=s)
        nvb = nvfp4_rows(gen, E, m, n)
        nvs = gen.uniform(0.05, 0.2, size=E).astype(np.float32)
        d2, c2 = make_hybrid(desc, comps, NV, nvb, nvs, base=base)
        st[name] = ITQExpertStage(d2, tt(c2), "cuda")
        ref_itq[name] = ITQExpertStage(desc, tt(comps), "cuda")
        ref_nv[name] = ExpertStage(NVFP4, torch.from_numpy(nvb), m, n, None).to("cuda")
        scales[name] = (torch.from_numpy(c2["wscale"]).cuda(), torch.from_numpy(c2["post_output_scale"]).cuda(),
                        torch.from_numpy(c2["pass_output_scale"]).cuda())
        comp_bytes[name] = sum(np.asarray(v).nbytes for v in c2.values())
    nv_is = torch.zeros(E, dtype=torch.bool)
    nv_is[NV] = True
    nv_is = nv_is.cuda()
    ok = True

    def report(label, good):
        nonlocal ok
        ok &= bool(good)
        print(f"{label} {'ok' if good else 'FAIL'}", flush=True)

    def expected_nv(name, x, ids, shared, p):
        wsc, pos, ps = scales[name]
        flat = ids.reshape(-1).long()
        y = ref_nv[name].run(x, ids, shared) * wsc[flat][:, None]
        y = y * pos[flat]
        return y * ps[p][flat] if p is not None else y

    cases = (("fused", True, D_MODEL), ("gate", True, D_MODEL), ("up", True, D_MODEL), ("down", False, D_FF))
    for name, shared, n in cases:
        worst_nv = worst_itq = True
        for T in (1, 3, 8, 32, 64, 160):
            ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).cuda().to(torch.int32)
            x = (torch.randn(T if shared else T * K, n, device="cuda") * 0.7).to(torch.bfloat16)
            for p in (None, 1):
                y = st[name].run(x, ids, shared, pass_index=p)
                rows = nv_is[ids.reshape(-1).long()]
                same_nv = torch.equal(y[rows], expected_nv(name, x, ids, shared, p)[rows])
                same_itq = torch.equal(y[~rows], ref_itq[name].run(x, ids, shared, pass_index=p)[~rows])
                worst_nv &= same_nv
                worst_itq &= same_itq
                if not (same_nv and same_itq):
                    report(f"{name} T={T} pass {p} ({'decode' if T * K <= DECODE_ROWS else 'prefill'}): "
                           f"NVFP4 rows {same_nv}, ITQ rows {same_itq}", False)
        report(f"{name}: NVFP4 rows == stock NVFP4 stage x wscale x pos x pass, ITQ rows == the version-1 stage, "
               f"1-160 tokens, bit for bit: {worst_nv and worst_itq}", worst_nv and worst_itq)
    # CUDA graphs (decode)
    for name, shared, n in cases:
        for T in (1, 8):
            sx = (torch.randn(T if shared else T * K, n, device="cuda") * 0.7).to(torch.bfloat16)
            sids = torch.stack([torch.randperm(E)[:K] for _ in range(T)]).cuda().to(torch.int32)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    st[name].run(sx, sids, shared, pass_index=1)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gy = st[name].run(sx, sids, shared, pass_index=1)
            same = True
            for _ in range(2):
                g.replay()
                torch.cuda.synchronize()
                same &= torch.equal(gy, st[name].run(sx, sids, shared, pass_index=1))
                sx.copy_((torch.randn(sx.shape) * 0.7).to(torch.bfloat16))
                sids.copy_(torch.stack([torch.randperm(E)[:K] for _ in range(T)]).to(torch.int32))
            report(f"{name} T={T}: CUDA graph replay == eager (2 input sets): {same}", same)
            del g
    # device bytes vs component bytes
    for name in specs:
        s_ = st[name]
        dev = [s_.words, s_.woff, s_.fmt, s_.wscale, s_.su, s_.sv, s_.nv_slot, s_.nv_is, s_.nv_stage.data]
        dev += list(s_.tables.values()) + [t for t in (s_.pis, s_.pos, s_.pass_scale) if t is not None]
        nbytes = sum(t.numel() * t.element_size() for t in dev)
        report(f"{name}: device bytes {nbytes} vs component bytes {comp_bytes[name]} ({nbytes / comp_bytes[name]:.3f}x "
               f"<= 1.1)", nbytes <= 1.1 * comp_bytes[name])
    # split pair as the MoE uses it
    sp = SplitGateUp(st["gate"], st["up"])
    ids = torch.stack([torch.randperm(E)[:K] for _ in range(4)]).cuda().to(torch.int32)
    x = (torch.randn(4, D_MODEL, device="cuda") * 0.7).to(torch.bfloat16)
    y = sp.run(x, ids, True, 1)
    report(f"split gate / up pair: shape {tuple(y.shape)}", tuple(y.shape) == (4 * K, 2 * D_FF))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
