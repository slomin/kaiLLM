# SPDX-License-Identifier: Apache-2.0
"""Layer-level checks of the dense MoE compensators (vllm_gguf_plugin/inkling/comp.py) on a real Inkling GGUF that
carries them, loaded as the card-set scorer loads a file (kaiLLM's loader, vLLM's planner, in-process):

  1. real inputs: a recorder around every layer's compensator captures, for each of the 48 layer visits of real
     forwards (one corpus window in one prefill; then decode steps of 1 token and of 2 batched requests), the block's
     inputs h (float32 ffn_norm output), y (the experts' float32 output) and its output; the output is compared with
     a float64 evaluation of the definition (y + B silu(A h) + PB_p (PA_p h)) on the BF16 values that gguf-py reads
     from the file: max |kaiLLM - reference| relative to the block output and to the compensator term (the prefill
     runs the matmul path, the decode steps the two CUDA kernels);
  2. the experts are untouched: with the compensators switched off in the same process (the recorder returns y), the
     first layer's experts' output on the same window equals the run with compensators bit for bit, and the window's
     logits move (reported: KL@10 of the window with / without);
  3. graph = eager: each layer's compensator in a CUDA graph (1 and 8 tokens, 2 input sets) replays equal to eager
     bit for bit, and a whole-model decode step (the runner's `hidden`) replays equal to its eager run bit for bit;
  4. speed (--speed B ...): per decode batch size, the same prepared step captured in CUDA graphs, with the
     compensators (two = K1 then K2, the default runtime; with --k12 also K12, one launch per visit) and with them
     switched off; replays timed one at a time, the graphs interleaved (a shared GPU: the minimum and the median of
     the samples are reported); kernels per step of the eager steps, and the compensator kernels' own durations from a
     profiler trace of eager steps.  (The overlap mode of branch inkling-p5v2 is not wired into this build's experts.)

    $PY tests/gpu/inkling_comp_check.py FILE.gguf --corpus HC2_DIR --ref HC2_DIR/bf16 \
        [--json out.json] [--gpu-mem 0.15] [--speed 1 8 32] [--context 16] [--speed-only] [--blocks 448] [--k12]

--k12 runs the one-launch kernel (a device-side grid barrier): validated on the RTX PRO 6000; not for a GPU that
drives a display.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tests/gpu")]


class Recorder:
    """Stands in for a layer's LayerCompensator: calls it (or returns y when `off`) and hands the tensors to `sink`."""

    def __init__(self, inner, layer: int, state: dict):
        self.inner, self.layer, self.state = inner, layer, state

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, y, h, pass_index):
        out = y if self.state["off"] else self.inner(y, h, pass_index)
        sink = self.state["sink"]
        if sink is not None:
            sink(self.layer, pass_index, h, y, out, self.inner)
        return out



def row_metrics(logits, rid, rlog, rlse, nxt, vocab):
    """Card-set metrics per position (as branch inkling-p5v2's tests/gpu/inkling_hc2_gate.py): logits [P, V] float32
    (GPU), rid / rlog [P, 10] (the BF16 reference's top-10 ids / logits), rlse [P], nxt [P] -> EAR@10, KL@10, NLL,
    KL@10 with the tail, and the two top-10 masses."""
    lg = logits[:, :vocab].double()
    lse = torch.logsumexp(lg, dim=-1)
    nll = lse - lg.gather(1, nxt[:, None])[:, 0]
    q_raw = lg.gather(1, rid)
    p = torch.softmax(rlog.double(), -1)
    q = torch.softmax(q_raw, -1)
    ear = torch.minimum(p, q).sum(-1)
    kl = (p * (torch.log(p) - torch.log(q.clamp_min(1e-300)))).sum(-1)
    lp, lq = rlog.double() - rlse.double()[:, None], q_raw - lse[:, None]
    pa, qa = lp.exp().sum(-1), lq.exp().sum(-1)
    klt = (lp.exp() * (lp - lq)).sum(-1)
    pt, qt = (1 - pa).clamp_min(0), (1 - qa).clamp_min(1e-30)
    klt = klt + torch.where(pt > 0, pt * (torch.log(pt.clamp_min(1e-300)) - torch.log(qt)), torch.zeros_like(pt))
    return ear, kl, nll, klt, pa, qa


def comp_family(name: str) -> str:
    for pat, fam in (("comp_in_kernel", "compensator K1"), ("comp_out_kernel", "compensator K2"),
                     ("comp_fused_kernel", "compensator K12")):
        if pat in name:
            return fam
    return name.split("(")[0].split("<")[0][:48]


def replay_events(g):
    """GPU activities of one profiled CUDA-graph replay: [(start us, end us, name)] in start order."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        g.replay()
        torch.cuda.synchronize()
    return sorted(((e.time_range.start, e.time_range.end, e.name) for e in prof.events()
                   if e.device_type == DeviceType.CUDA and e.time_range.end > e.time_range.start),
                  key=lambda x: (x[0], x[1]))


def timeline_of(replays):
    """From the profiled replays of ONE graph (replay_events):
      best: the replay with the shortest span: rows (name, idle gap before the activity, duration), span, busy time;
      the step's GPU time without the pauses of a shared GPU: every activity's INCREMENT = how far it moves the end of
      the timeline (its own time past the activities before it, plus the idle gap in front of it); the increments of
      a replay add up to its span.  A time-slice pause lands in one increment of one replay, so the per-position
      MEDIAN over the replays drops it; their sum is the estimate (`median_step_us`), with the same sums per kernel
      family.  Replays whose activity order differs from the first one's are left out (`aligned`)."""
    replays = [r for r in replays if r]
    names = [e[2] for e in replays[0]]
    is_aligned = [[e[2] for e in r] == names for r in replays]
    inc, dur = [], []
    best = None
    for r, al in zip(replays, is_aligned):
        rows, hi, busy, row_inc = [], r[0][0], 0.0, []
        for a, b, name in r:
            rows.append((name, max(0.0, a - hi), b - a))
            new = max(hi, b)
            row_inc.append(new - hi)
            if b > hi:
                busy += b - max(a, hi)
            hi = new
        span = hi - r[0][0]
        if best is None or span < best["span_us"]:
            best = {"span_us": float(span), "busy_us": float(busy), "kernels": len(rows), "rows": rows}
        if al:
            inc.append(row_inc)
            dur.append([b - a for a, b, _ in r])
    med = np.median(np.asarray(inc), axis=0)
    mdur = np.median(np.asarray(dur), axis=0)
    fam, after = {}, False
    for name, m, d in zip(names, med, mdur):
        f = comp_family(name)
        key = "first kernel after a compensator" if after and not f.startswith("compensator") else f
        c, mm, dd = fam.get(key, (0, 0.0, 0.0))
        fam[key] = (c + 1, mm + float(m), dd + float(d))
        after = f.startswith("compensator")
    best.update(median_step_us=float(med.sum()), aligned=int(sum(is_aligned)), replays=len(replays), families=fam,
                median_rows=[(n, float(m), float(d)) for n, m, d in zip(names, med, mdur)])
    return best


# the arm each arm is compared with: off = no compensators
BASES = {"with": ("off",), "two": ("off",), "mat": ("off",)}


def timeline_report(B, tl):
    """Per arm: the step's GPU time (median increments, see timeline_of) and the best replay's span / busy time; the
    COST of an arm = its step time minus its base arm's, in us and in % of the step without compensators; per kernel
    family the differences; the kernels around one compensator call (median increment and median duration)."""
    res = {}
    for tag, v in tl.items():
        print(f"TIMELINE B={B} {tag:5s}: step GPU time {v['median_step_us']:.0f} us (median increments, {v['aligned']} of "
              f"{v['replays']} replays aligned), {v['kernels']} activities; best replay span {v['span_us']:.0f} us, busy "
              f"{v['busy_us']:.0f} us", flush=True)
        res[tag] = {"median_step_us": v["median_step_us"], "aligned": v["aligned"], "replays": v["replays"],
                    "span_us": v["span_us"], "busy_us": v["busy_us"], "kernels": v["kernels"],
                    "families": {k: [c, round(m, 1), round(d, 1)] for k, (c, m, d) in v["families"].items()}}
    off = tl["off"]["median_step_us"] if "off" in tl else None
    for tag, bases in BASES.items():
        for base in bases:
            if tag not in tl or base not in tl:
                continue
            d = tl[tag]["median_step_us"] - tl[base]["median_step_us"]
            res[tag][f"cost_vs_{base}_us"] = d
            res[tag][f"cost_vs_{base}_pct_of_off"] = 100 * d / off
            print(f"COST B={B} {tag:5s} - {base:4s}: {d:+8.1f} us per step = {100 * d / off:+.2f} % of the step without "
                  f"compensators ({off:.0f} us); {d / 48:+.2f} us per layer visit", flush=True)
            fa, fb = tl[tag]["families"], tl[base]["families"]
            keys = sorted(set(fa) | set(fb), key=lambda k: -abs(fa.get(k, (0, 0, 0))[1] - fb.get(k, (0, 0, 0))[1]))
            for k in keys[:8]:
                a, b = fa.get(k, (0, 0.0, 0.0)), fb.get(k, (0, 0.0, 0.0))
                if abs(a[1] - b[1]) < 1.0 and a[0] == b[0]:
                    continue
                print(f"      {k[:44]:44s} {a[0]:5d} vs {b[0]:5d} kernels   step time {a[1]:8.0f} vs {b[1]:8.0f} us "
                      f"({a[1] - b[1]:+7.0f})   own durations {a[2]:8.0f} vs {b[2]:8.0f} us", flush=True)
    for tag, v in tl.items():                             # the kernels around one compensator call (a middle visit)
        rows = v["median_rows"]
        idx = [i for i, r in enumerate(rows) if comp_family(r[0]).startswith("compensator")]
        if not idx:
            continue
        i0 = idx[len(idx) // 2]
        print(f"TIMELINE B={B} {tag}: around one compensator kernel (median increment us, median duration us, kernel):",
              flush=True)
        for name, m, d in rows[max(0, i0 - 6):i0 + 9]:
            print(f"      {m:8.2f} {d:8.2f}  {name[:86]}", flush=True)
    return res


def speed(run, state, sizes, context, samples=120, timeline=False, k12=False):
    """Decode-step cost of the compensators per batch size (see the module docstring, 4)."""
    from torch.profiler import ProfilerActivity, profile
    out = {}
    for B in sizes:
        reqs = list(range(7000, 7000 + B))
        for r in reqs:                                    # contexts through the decode-size path, one request at a time
            toks = [(1000 + r * 7 + i) % 50000 for i in range(context)]
            run.step([(r, toks, 0, True)], logits_rows=[context - 1])
        prep = run.prepare([(r, [42 + i], context, False) for i, r in enumerate(reqs)])
        views = []
        for gi, (names, spec, builder, mamba) in enumerate(run.groups):
            if mamba:
                idx = torch.tensor([run.tables[(gi, r)][0] for r in reqs], device=run.device)
                ctx = run.vc.compilation_config.static_forward_context
                views += [(ctx[n].kv_cache[0], idx) for n in names]
        snap = [v[idx].clone() for v, idx in views]

        def restore():
            for (v, idx), sv in zip(views, snap):
                v[idx] = sv

        graphs, info, refs = {}, {}, {}
        from vllm_gguf_plugin.inkling import comp as C
        saved = (C.FUSED, C.KERNEL, C.FUSED_MAX_T)
        C.FUSED_MAX_T = 1 << 30                           # the "with" arm is K12 at every batch size
        # tag: (compensators off, one launch K12, kernels)
        #   two = K1 then K2 (the default runtime)      off = no compensators      with = one launch per visit (K12, --k12)
        # with --timeline also: mat = torch matmuls
        arms = [("two", False, False, True), ("off", True, False, True)]
        if k12:
            arms.append(("with", False, True, True))
        if timeline:
            arms.append(("mat", False, False, False))
        for tag, off, fused, kernels in arms:
            state["off"] = off
            C.FUSED, C.KERNEL = fused, kernels
            restore(); torch.cuda.synchronize()
            ref = run.hidden(prep).float().clone()
            refs[tag] = ref
            restore(); torch.cuda.synchronize()
            eager_twice = bool(torch.equal(run.hidden(prep).float(), ref))        # eager determinism of this build / env
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            restore()
            with torch.cuda.stream(s):
                run.hidden(prep)
            torch.cuda.current_stream().wait_stream(s)
            restore(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                static = run.hidden(prep)
            restore(); torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            equal = bool(torch.equal(static.float(), ref))
            rel = float((static.float() - ref).abs().max() / ref.abs().max())
            restore(); torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                run.hidden(prep)
                torch.cuda.synchronize()
            ev = list(prof.key_averages())

            def dev_us(e):
                return getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0)

            kern = [e for e in ev if dev_us(e) > 0]
            mine = [e for e in kern if "comp_in_kernel" in e.key or "comp_out_kernel" in e.key
                    or "comp_fused_kernel" in e.key]
            info[tag] = {"graph_equals_eager": equal, "graph_vs_eager_rel": rel, "eager_equals_eager": eager_twice,
                         "kernels": int(sum(e.count for e in kern)),
                         "kernel_us": float(sum(dev_us(e) for e in kern)),
                         "comp_kernels": int(sum(e.count for e in mine)),
                         "comp_kernel_us": float(sum(dev_us(e) for e in mine)),
                         "comp_by_kernel": {e.key[:70]: [int(e.count), float(dev_us(e))] for e in mine}}
            graphs[tag] = (g, static)
        state["off"] = False
        C.FUSED, C.KERNEL, C.FUSED_MAX_T = saved
        tags = [a[0] for a in arms]
        # the same step in every arm: the eager hidden states of K12 and K1 + K2 must be the same bits (same sums)
        same = {t: bool(torch.equal(refs[t], refs["two"])) for t in tags if t == "with"}
        if same:
            print(f"SPEED B={B} same bits as the two-kernel step (eager hidden states): {same}", flush=True)
        times = {tag: [] for tag in tags}
        for i in range(samples):                          # one replay per sample, the graphs interleaved
            k = i % len(tags)
            for tag in tags[k:] + tags[:k]:
                torch.cuda.synchronize(); t = time.perf_counter()
                graphs[tag][0].replay()
                torch.cuda.synchronize(); times[tag].append((time.perf_counter() - t) * 1e6)
        tl = None
        if timeline:                                      # profiled replays, the arms interleaved (TIMELINE_REPLAYS each)
            evs = {tag: [] for tag in tags}
            for _ in range(int(os.environ.get("TIMELINE_REPLAYS", "9"))):
                for tag in tags:
                    evs[tag].append(replay_events(graphs[tag][0]))
            tl = {tag: timeline_of(evs[tag]) for tag in tags}
        restore()
        for r in reqs:
            run.release(r)
        res = {"batch": B, "context": context, "samples": samples, "same_bits": same}
        if tl:
            for tag in tags:
                v = np.sort(np.asarray(times[tag]))
                print(f"TIMELINE B={B} {tag:5s}: step (graph replay, min / p10 / median of {samples}) {v[0]:.0f} / "
                      f"{v[len(v) // 10]:.0f} / {np.median(v):.0f} us", flush=True)
            res["timeline"] = timeline_report(B, tl)
        for tag in tags:
            if tag in ("with", "two", "off"):
                continue
            v = np.sort(np.asarray(times[tag]))
            res[tag] = {**info[tag], "step_us_min": float(v[0]), "step_us_p10": float(v[len(v) // 10]),
                        "step_us_median": float(np.median(v))}
        for tag in [t for t in ("with", "two", "off") if t in times]:      # "with" (K12) only with --k12
            v = np.sort(np.asarray(times[tag]))
            res[tag] = {**info[tag], "step_us_min": float(v[0]), "step_us_p10": float(v[len(v) // 10]),
                        "step_us_median": float(np.median(v))}
        for k in ("min", "p10", "median"):
            res[f"overhead_us_{k}"] = res["two"][f"step_us_{k}"] - res["off"][f"step_us_{k}"]
            res[f"overhead_pct_{k}"] = 100 * res[f"overhead_us_{k}"] / res["off"][f"step_us_{k}"]
            if "with" in res:
                res[f"k12_overhead_us_{k}"] = res["with"][f"step_us_{k}"] - res["off"][f"step_us_{k}"]
        out[str(B)] = res
        w_, o_ = res["two"], res["off"]
        if "with" in res:
            t_ = res["with"]
            print(f"SPEED B={B} one launch per visit (K12): step min / p10 / median {t_['step_us_min']:.0f} / "
                  f"{t_['step_us_p10']:.0f} / {t_['step_us_median']:.0f} us ({res['k12_overhead_us_min']:+.0f} us by the "
                  f"minima, {res['k12_overhead_us_p10']:+.0f} by the 10th percentiles vs off); eager kernels {t_['kernels']}, "
                  f"compensator kernels {t_['comp_kernels']} = {t_['comp_kernel_us']:.0f} us of device time; graph == eager "
                  f"{t_['graph_equals_eager']}", flush=True)
        visits = 48
        print(f"SPEED B={B} ctx {context}: step (graph replay, min / p10 / median of {samples}) with compensators (K1, K2) "
              f"{w_['step_us_min']:.0f} / {w_['step_us_p10']:.0f} / {w_['step_us_median']:.0f} us, off {o_['step_us_min']:.0f} / "
              f"{o_['step_us_p10']:.0f} / {o_['step_us_median']:.0f} us -> overhead {res['overhead_us_min']:+.0f} us "
              f"({res['overhead_pct_min']:+.2f} %) by the minima, {res['overhead_us_p10']:+.0f} us "
              f"({res['overhead_pct_p10']:+.2f} %) by the 10th percentiles; eager step kernels {w_['kernels']} vs "
              f"{o_['kernels']} (+{(w_['kernels'] - o_['kernels']) / visits:.2f} per layer visit); compensator kernels "
              f"{w_['comp_kernels']} per step, {w_['comp_kernel_us']:.0f} us of device time "
              f"({w_['comp_kernel_us'] / max(1, w_['comp_kernels']):.2f} us each), the eager step's device time "
              f"{w_['kernel_us']:.0f} vs {o_['kernel_us']:.0f} us; graph == eager: with {w_['graph_equals_eager']} (rel "
              f"{w_['graph_vs_eager_rel']:.1e}; eager twice equal: {w_['eager_equals_eager']}), off {o_['graph_equals_eager']} "
              f"(rel {o_['graph_vs_eager_rel']:.1e}; eager twice equal: {o_['eager_equals_eager']})", flush=True)
        for name, (cnt, us) in w_["comp_by_kernel"].items():
            print(f"    {cnt:4d} x {us / cnt:6.2f} us  {name}", flush=True)
        del graphs
    return out


def prefill_profile(run, state, seq, rounds=5):
    """One prefill of `seq` (one chunk), with the compensators and with them off, interleaved: kernels and the sum of
    the kernels' device time per step (profiler), wall time; medians over the rounds."""
    from torch.profiler import ProfilerActivity, profile
    acc = {"with": [], "off": []}
    rid = 9000
    for i in range(rounds + 1):
        for tag in (("with", "off") if i % 2 == 0 else ("off", "with")):
            state["off"] = tag == "off"
            rid += 1
            torch.cuda.synchronize(); t = time.perf_counter()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                run.step([(rid, seq, 0, True)], logits_rows=[len(seq) - 1])
                torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e6
            run.release(rid)
            ev = [e for e in prof.key_averages()
                  if (getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0)) > 0]
            dev = sum(getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0) for e in ev)
            if i:                                         # round 0 warms both arms
                acc[tag].append((int(sum(e.count for e in ev)), float(dev), wall))
    state["off"] = False
    out = {"tokens": len(seq), "rounds": rounds}
    for tag, v in acc.items():
        out[tag] = {"kernels": int(np.median([x[0] for x in v])), "device_us": float(np.median([x[1] for x in v])),
                    "wall_us": float(np.median([x[2] for x in v]))}
    out["device_overhead_pct"] = 100 * (out["with"]["device_us"] / out["off"]["device_us"] - 1)
    out["wall_overhead_pct"] = 100 * (out["with"]["wall_us"] / out["off"]["wall_us"] - 1)
    print(f"SPEED prefill {len(seq)} tokens (one chunk, eager, medians of {rounds} interleaved rounds): kernels "
          f"{out['with']['kernels']} with vs {out['off']['kernels']} off (+{(out['with']['kernels'] - out['off']['kernels']) / 48:.2f} "
          f"per layer visit); kernels' device time {out['with']['device_us']:.0f} vs {out['off']['device_us']:.0f} us "
          f"({out['device_overhead_pct']:+.2f} %); wall {out['with']['wall_us'] / 1e3:.1f} vs {out['off']['wall_us'] / 1e3:.1f} ms "
          f"({out['wall_overhead_pct']:+.2f} %)", flush=True)
    return out


def file_tensors(path, device):
    """{name: float64 tensor (PyTorch order)} of the file's compensator tensors, read with gguf-py (not comp.py)."""
    import gguf
    out = {}
    for t in gguf.GGUFReader(str(path)).tensors:
        if ".ffn_comp_" in t.name or ".ffn_pass_" in t.name:
            assert t.tensor_type == gguf.GGMLQuantizationType.BF16, (t.name, t.tensor_type)
            a = gguf.quants.dequantize(t.data, t.tensor_type).reshape(tuple(reversed([int(x) for x in t.shape])))
            out[t.name] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device).double()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--decode", type=int, default=16, help="decode steps after a 256-token prefill")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--gpu-mem", type=float, default=0.15)
    ap.add_argument("--blocks", type=int, default=224)
    ap.add_argument("--speed", type=int, nargs="*", default=[1, 8], help="decode batch sizes for the speed section")
    ap.add_argument("--context", type=int, default=16, help="context tokens per request in the speed section")
    ap.add_argument("--speed-only", action="store_true", help="skip the accuracy sections 1-3")
    ap.add_argument("--samples", type=int, default=120)
    ap.add_argument("--timeline", action="store_true",
                    help="speed section: also the matmul-path arm, and per arm the GPU timeline of one graph replay "
                         "(idle gaps and durations by kernel family, the kernels around a compensator call)")
    ap.add_argument("--prefill-profile", type=int, nargs="*", default=[],
                    help="prompt lengths: one-chunk prefill with / without the compensators (profiler device time)")
    ap.add_argument("--k12", action="store_true", help="speed section: also the one-launch kernel K12 (grid barrier)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    from vllm.plugins import load_general_plugins
    load_general_plugins()
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized, init_distributed_environment
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.platforms import current_platform
    from inkling_runner import Runner
    from vllm_gguf_plugin.inkling import comp as C

    # compilation mode 0, as kaiLLM's launcher passes it: the sm_120 product environment (VLLM_GGUF_NATIVE_SM120_B1)
    # refuses any other mode at config creation.  The model has no torch.compile wrapper and this script drives it
    # through tests/inkling_runner.py, so the mode changes nothing else here.
    try:
        from vllm.config import CompilationConfig
        compilation = CompilationConfig(mode=0)
    except Exception:  # pragma: no cover
        compilation = {"mode": 0}
    ea = EngineArgs(model=str(a.gguf), dtype=a.dtype, enforce_eager=True, max_model_len=4096,
                    max_num_batched_tokens=4096, max_num_seqs=max([8] + list(a.speed)), enable_prefix_caching=False,
                    kv_cache_dtype=a.kv_dtype, gpu_memory_utilization=a.gpu_mem, compilation_config=compilation)
    vc = ea.create_engine_config()
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 1000}")
    torch.cuda.set_device(0)
    res = {"file": str(a.gguf), "file_bytes": a.gguf.stat().st_size}
    ok = True

    def check(flag, msg):
        nonlocal ok
        ok &= bool(flag)
        print(("PASS " if flag else "FAIL ") + msg, flush=True)

    t0 = time.time()
    with set_current_vllm_config(vc), torch.inference_mode():
        ensure_model_parallel_initialized(1, 1)
        model = get_model_loader(vc.load_config).load_model(vllm_config=vc, model_config=vc.model_config)
        current_platform.update_block_size_for_backend(vc)
        torch.cuda.synchronize()
        res["weights_gpu_bytes"] = torch.cuda.memory_allocated()
        res["weights_over_file"] = res["weights_gpu_bytes"] / res["file_bytes"]
        run = Runner(vc, model, num_blocks=a.blocks, device="cuda")
        layers = model.model.layers
        comps = [getattr(layer, "comp", None) for layer in layers]
        c = model.config
        n_pass = sum(x is not None and x.pa is not None for x in comps)
        res.update(layers_with_comp=sum(x is not None for x in comps), layers_with_pass_adapters=n_pass,
                   comp_gpu_bytes=sum(x.nbytes for x in comps if x is not None))
        print(f"loaded in {time.time() - t0:.0f} s; weights {res['weights_gpu_bytes'] / 2 ** 30:.3f} GiB = "
              f"x{res['weights_over_file']:.4f} of the file; compensators on {res['layers_with_comp']} layers "
              f"({n_pass} with pass adapters), {res['comp_gpu_bytes']:,} B on the GPU (BF16 + the pass masks)", flush=True)
        check(all(x is not None for x in comps) and n_pass == c.loop_end - c.loop_start,
              f"every layer holds a compensator, the {c.loop_end - c.loop_start} loop layers with pass adapters")
        W = file_tensors(a.gguf, "cuda")
        res["file_comp_tensors"] = len(W)
        res["file_comp_bytes"] = sum(t.numel() * 2 for t in W.values())
        same = True
        for il, x in enumerate(comps):                       # the device copies are the file's BF16 values
            same &= torch.equal(x.a.double(), W[f"blk.{il}.ffn_comp_a.weight"])
            same &= torch.equal(x.b.double(), W[f"blk.{il}.ffn_comp_b.weight"])
            if x.pa is not None:
                same &= torch.equal(x.pa.double(), W[f"blk.{il}.ffn_pass_a.weight"])
                same &= torch.equal(x.pb.double(), W[f"blk.{il}.ffn_pass_b.weight"])
        check(same, f"the device tensors equal the file's BF16 values ({len(W)} tensors, {res['file_comp_bytes']:,} B "
                    f"in the file)")

        state = {"off": False, "sink": None}
        for il, layer in enumerate(layers):
            layer.comp = Recorder(comps[il], il, state)

        vocab = c.vocab_size_unpadded
        toks = np.fromfile(a.corpus / "tokens.bin", dtype="<i4")
        wins = json.loads((a.corpus / "windows.json").read_text())
        w = wins[a.window]
        seq = toks[w["start"]: w["start"] + w["length"]].tolist()
        off = sum(x["length"] - 1 for x in wins[: a.window])
        P = len(seq) - 1
        refs = np.fromfile(str(a.ref) + ".top10", dtype="<i4").reshape(-1, 20)[off:off + P]
        rlse = torch.from_numpy(np.fromfile(str(a.ref) + ".lse", dtype="<f4")[off:off + P].copy()).cuda()
        rid = torch.from_numpy(refs[:, :10].astype(np.int64)).cuda()
        rlog = torch.from_numpy(refs[:, 10:].copy().view(np.float32)).cuda()
        nxt = torch.tensor(seq[1:], dtype=torch.long, device="cuda")

        def accuracy():
            # 1. real inputs, every visit: kaiLLM vs the float64 definition
            stats, visits = [], []

            def sink(il, p, h, y, out, inner):
                wa, wb = W[f"blk.{il}.ffn_comp_a.weight"], W[f"blk.{il}.ffn_comp_b.weight"]
                wpa, wpb = W.get(f"blk.{il}.ffn_pass_a.weight"), W.get(f"blk.{il}.ffn_pass_b.weight")
                assert h.dtype == torch.float32 and y.dtype == torch.float32 and out.dtype == torch.float32
                d_ref = C.reference_delta(h, wa, wb, wpa, wpb, p, torch.float64)
                ref = y.double() + d_ref
                stats.append({"layer": il, "pass": p, "tokens": int(h.shape[0]),
                              "out_err_max": float((out.double() - ref).abs().max()),
                              "out_max": float(ref.abs().max()),
                              "delta_max": float(d_ref.abs().max()),
                              "delta_rms": float(d_ref.pow(2).mean().sqrt()),
                              "experts_rms": float(y.double().pow(2).mean().sqrt()),
                              "pass_rms": 0.0 if wpa is None else float(
                                  C.reference_delta(h, None, None, wpa, wpb, p, torch.float64).pow(2).mean().sqrt())})
                visits.append((il, p))

            def summarize(label):
                rel_out = max(s["out_err_max"] / s["out_max"] for s in stats)
                rel_delta = max(s["out_err_max"] / s["delta_max"] for s in stats)
                ratio = [s["delta_rms"] / s["experts_rms"] for s in stats]
                n = len(stats)
                seen = sorted(set(visits))
                want = sorted((il, p) for il in range(c.num_hidden_layers)
                              for p in (range(c.loop_count) if c.loop_start <= il < c.loop_end else (0,)))
                res[label] = {"records": n, "tokens": sorted({s["tokens"] for s in stats}),
                              "max_block_err_over_block_max": rel_out, "max_comp_err_over_comp_max": rel_delta,
                              "comp_rms_over_experts_rms_min_median_max": [float(np.min(ratio)), float(np.median(ratio)),
                                                                            float(np.max(ratio))],
                              "per_visit": list(stats)}
                check(seen == want and rel_out <= 2e-6 and rel_delta <= 1e-4,
                      f"1. {label}: {n} block calls over the {len(seen)} layer visits, tokens per call "
                      f"{res[label]['tokens']}: max |kaiLLM - float64 reference| = {rel_out:.2e} of the block output's max, "
                      f"{rel_delta:.2e} of the compensator term's max; compensator RMS / experts' RMS min "
                      f"{np.min(ratio):.3f} median {np.median(ratio):.3f} max {np.max(ratio):.3f}")
                stats.clear()
                visits.clear()

            state["sink"] = sink
            logits_on = run.step([(0, seq, 0, True)])[:P]
            run.release(0)
            summarize("prefill")
            run.step([(1, seq[:256], 0, True)], logits_rows=[255])
            for i in range(a.decode):
                run.step([(1, seq[256 + i:257 + i], 256 + i, False)])
            run.release(1)
            summarize("decode_1")
            run.step([(2, seq[:200], 0, True), (3, seq[100:250], 0, True)], logits_rows=[199])
            for i in range(4):
                run.step([(2, seq[200 + i:201 + i], 200 + i, False), (3, seq[250 + i:251 + i], 150 + i, False)])
            run.release(2)
            run.release(3)
            summarize("batched")

            # 2. experts untouched; the window with / without the compensators
            first = {}

            def keep(tag):
                def f(il, p, h, y, out, inner):
                    if il == 0:
                        first[tag] = (h.clone(), y.clone(), out.clone())
                return f

            state["sink"] = keep("on")
            lg_on = run.step([(4, seq, 0, True)])[:P]
            run.release(4)
            state.update(off=True, sink=keep("off"))
            logits_off = run.step([(5, seq, 0, True)])[:P]
            run.release(5)
            state.update(off=False, sink=None)
            check(torch.equal(lg_on, logits_on), "2. the window's logits repeat bit for bit (same prefill twice)")
            check(torch.equal(first["on"][0], first["off"][0]) and torch.equal(first["on"][1], first["off"][1])
                  and torch.equal(first["off"][1], first["off"][2]) and not torch.equal(first["on"][1], first["on"][2]),
                  "2. layer 0: the same h and the same experts' output with the compensators on and off (bit for bit); "
                  "off, the block returns the experts' output itself")
            kl = {}
            for tag, lg in (("with", logits_on), ("without", logits_off)):
                parts = [row_metrics(lg[c0:c0 + 128], rid[c0:c0 + 128], rlog[c0:c0 + 128], rlse[c0:c0 + 128],
                                     nxt[c0:c0 + 128], vocab) for c0 in range(0, P, 128)]
                kl[tag] = float(torch.cat([pt[1] for pt in parts]).mean())
            res["window_kl10"] = {"window": a.window, **kl}
            print(f"INFO window {a.window} ({P} positions): KL@10 with the compensators {kl['with']:.5f}, switched off "
                  f"{kl['without']:.5f}", flush=True)

            # 3. graph = eager, per compensator
            bad = []
            for il, x in enumerate(comps):
                for T in (1, 8):
                    for p in (range(c.loop_count) if x.pa is not None else (0,)):
                        y0 = torch.randn(T, c.hidden_size, device="cuda")
                        h0 = torch.randn(T, c.hidden_size, device="cuda")
                        s = torch.cuda.Stream()
                        s.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(s):
                            x(y0, h0, p)
                        torch.cuda.current_stream().wait_stream(s)
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            gout = x(y0, h0, p)
                        for _ in range(2):
                            g.replay()
                            torch.cuda.synchronize()
                            if not torch.equal(gout, x(y0, h0, p)):
                                bad.append((il, T, p))
                            y0.copy_(torch.randn(T, c.hidden_size))
                            h0.copy_(torch.randn(T, c.hidden_size))
                        del g
            res["comp_graph_mismatches"] = bad
            check(not bad, f"3. every layer's compensator in a CUDA graph (1 and 8 tokens, every pass, 2 input sets) replays "
                           f"equal to eager bit for bit ({len(bad)} mismatches)")

        if not a.speed_only:
            accuracy()
        if a.prefill_profile:
            res["prefill_profile"] = {str(n): prefill_profile(run, state, (seq * (1 + n // len(seq)))[:n])
                                      for n in a.prefill_profile}
        if a.speed:
            res["speed"] = speed(run, state, a.speed, a.context, a.samples, timeline=a.timeline, k12=a.k12)
            arms = ("two", "off", "with") if a.k12 else ("two", "off")
            geq = all(v[t]["graph_equals_eager"] for v in res["speed"].values() for t in arms)
            det = os.environ.get("KAILLM_HUMMING_DETERMINISTIC") == "1"
            msg = (f"3. whole-model decode step, CUDA graph replay == eager bit for bit, with the compensators "
                   f"({'one launch and ' if a.k12 else ''}two launches) and with them off, B = {a.speed}: {geq} "
                   f"(KAILLM_HUMMING_DETERMINISTIC=1: {det})")
            bits = all(all(v["same_bits"].values()) for v in res["speed"].values())
            msg2 = (f"3. the decode step's hidden states are the same bits with one launch (K12) and two launches, "
                    f"B = {a.speed}: {bits}")
            if det:
                check(geq, msg)
                if a.k12:
                    check(bits, msg2)
            else:                            # Humming's default schedules are not run-to-run reproducible
                print("INFO " + msg, flush=True)
                if a.k12:
                    print("INFO " + msg2, flush=True)
        res["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    res["ok"] = bool(ok)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    print(f"peak GPU memory {res['peak_gib']:.2f} GiB")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
