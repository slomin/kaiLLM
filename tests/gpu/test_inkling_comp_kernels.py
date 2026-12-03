# SPDX-License-Identifier: Apache-2.0
"""The compensator kernels (native/kernels/inkling_comp.cu through vllm_gguf_plugin/inkling/comp.py) on synthetic
compensators at Inkling's shapes (D 2304, rank 128, pass rank 16, 3 passes) and odd ones:
  - kernels vs the float64 definition, 1-64 tokens, every pass, a layer with and without pass adapters: max |diff|
    relative to the block output and to the compensator term;
  - the matmul path (prefill sizes, KAILLM_INKLING_COMP_KERNEL=0) vs the same reference, and vs the kernels;
  - batch invariance: a token's output inside a batch == the same token alone, bit for bit; K1's rows per warp
    (1 / 2 / 4) give the same bits;
  - shapes the kernels do not take (pass rank 4): they refuse, the matmul path answers, same reference;
  - CUDA graph replay == eager, bit for bit (1 / 8 / 32 tokens, 2 input sets);
  - the early launches of the overlap mode (inkling_comp_in_early, inkling_comp_out_early, then y + c) and its
    half-way form (early z, then K2): the same bits as K1 + K2, the recorded hash, graph replay == eager.  Each early
    kernel follows a plain launch (a stand-in for the expert GEMV), as in the model: the early kernels skip the wait at
    their start, so launched back to back the second could read z before the first has written it (the contract at
    the head of inkling_comp.cu; 2026-12-01).  --early-back-to-back also runs that sequence and prints its mismatches
    per mode (INFO, no verdict).  (Run beside a real expert GEMV: tests/gpu/test_itq_moe_lowrate.py and
    tests/gpu/inkling_comp_check.py.)
--bench: microseconds per layer visit and per decode step (48 visits: 12 layers x 1 + 12 loop layers x 3 passes) in a
CUDA graph, 1 / 8 / 32 / 64 tokens: the two kernels, the matmul path, and the first version's seven torch kernels
(float32 copies); weights of 4 different model copies cycled inside one graph so that every visit reads weights
that left the caches; then eager timings at prefill sizes (128-4096 tokens) for the kernel / matmul crossover.

    $PY tests/gpu/test_inkling_comp_kernels.py [--bench] [--json out.json] [--no-fused]

--no-fused: no one-launch kernel (K12, a device-side grid barrier) anywhere: for a GPU that drives a display.  The
"one launch" lines then run K1 + K2 and the barrier stress test is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def make(D, r, rp, P, gen, scale=0.05):
    parts = {}
    if r:
        parts["a"] = (torch.randn(r, D, generator=gen) / D ** 0.5).to(torch.bfloat16)
        parts["b"] = (torch.randn(D, r, generator=gen) * scale / r ** 0.5).to(torch.bfloat16)
    if rp:
        parts["pa"] = (torch.randn(P, rp, D, generator=gen) / D ** 0.5).to(torch.bfloat16)
        parts["pb"] = (torch.randn(P, D, rp, generator=gen) * scale / rp ** 0.5).to(torch.bfloat16)
    return parts


def reference(C, parts, y, h, p):
    f = lambda k: None if k not in parts else parts[k].to(h.device)                    # noqa: E731
    d = C.reference_delta(h, f("a"), f("b"), f("pa"), f("pb"), p, torch.float64)
    return y.double() + d, d


def naive7(y, h, w, p):
    """The first version: s6c's torch ops on float32 copies (7 kernels with pass adapters, 4 without)."""
    d = F.linear(F.silu(F.linear(h, w["a"])), w["b"])
    if "pa" in w:
        d = d + F.linear(F.linear(h, w["pa"][p]), w["pb"][p])
    return y + d


def timed(fn, samples=200):
    """(min, 10th percentile, median) microseconds of one call, each call timed alone on the device (CUDA events):
    on a GPU shared with another process the minimum is the uninterrupted time."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(samples):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1000)
    out.sort()
    return out[0], out[len(out) // 10], out[len(out) // 2]


def kernel_times(fn, calls=60):
    """{kernel: (calls, min, median microseconds)} of every kernel of eager calls (profiler, per-event durations)."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            fn()
            torch.cuda.synchronize()
    by = {}
    for e in prof.events():
        us = getattr(e, "device_time", None) or getattr(e, "cuda_time", 0.0)
        if us and us > 0:
            name = e.name
            for tag in ("comp_in_kernel", "comp_out_kernel", "comp_fused_kernel"):
                if tag in name:
                    name = tag
            by.setdefault(name[:48], []).append(float(us))
    return {k: (len(v), min(v), sorted(v)[len(v) // 2]) for k, v in by.items()}


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--golden", default="", help="sha256 of the kernels' outputs for the fixed inputs (regression)")
    ap.add_argument("--early-back-to-back", action="store_true",
                    help="diagnostic: also launch the early kernels back to back (no GEMV stand-in), mismatches per mode")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--no-fused", action="store_true", help="never launch K12 (grid barrier): display GPUs")
    a = ap.parse_args()
    K12 = not a.no_fused
    from vllm_gguf_plugin.inkling import comp as C
    dev = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator().manual_seed(7)
    ok = True
    log = {"checks": []}

    def report(label, good):
        nonlocal ok
        ok &= bool(good)
        log["checks"].append({"check": label, "ok": bool(good)})
        print(f"{label} {'ok' if good else 'FAIL'}", flush=True)

    D, r, rp, P = 2304, 128, 16, 3
    specs = {"loop": make(D, r, rp, P, gen), "plain": make(D, r, 0, 0, gen), "pass-only": make(D, 0, rp, P, gen),
             "small": make(256, 16, 8, 3, gen), "odd": make(256, 16, 4, 3, gen)}
    comps = {k: C.LayerCompensator(v, dev) for k, v in specs.items()}
    C.KERNEL, C.KERNEL_MAX_T, C.FUSED, C.FUSED_MAX_T = True, 1 << 30, K12, 1 << 30      # K12 at every size here
    log["k12"] = K12

    def run(name, y, h, p, kernel=True, rows=0, fused=True):
        C.KERNEL, C.KERNEL_ROWS, C.FUSED = kernel, rows, fused and K12
        out = comps[name](y, h, p)
        C.KERNEL, C.KERNEL_ROWS, C.FUSED = True, 0, K12
        return out

    def gemv_standin():
        """A plain kernel launch where the model launches an expert GEMV (itq_moe_gemv_all is a plain launch): it
        starts after every earlier kernel has finished, and the early kernel launched right after it starts at the
        earliest when it ends (it never calls launch_dependents).  So K1 early never runs beside a kernel that still
        reads the memory of its z, and K2 early starts after K1 early has finished."""
        torch.cuda._sleep(2000)

    def run_early(name, y, h, p, stages=2, tiling=0, back_to_back=False):
        """The overlap mode's kernels without the experts around them: z early, c early (stages = 2) or K2 (1), y + c,
        each early kernel right after a GEMV stand-in (the model's order).  back_to_back: without the stand-ins (not
        the model's order: K2 early may start at K1 early's start, before z is written; diagnostic only).  tiling: the
        early first stage's blocks (0 = one token per block, 1 = the standard kernel's).  None when the mode does not
        take the call."""
        C.OVERLAP, C.EARLY_TILING = True, tiling
        v = comps[name].overlap(h, p)
        C.OVERLAP, C.EARLY_TILING = False, 0
        if v is None:
            return None
        if not back_to_back:
            gemv_standin()                                 # the gate_up GEMV
        v.after_gate_up()
        if stages == 2:
            if not back_to_back:
                gemv_standin()                             # the down GEMV
            v.after_down()
        out = v.finish(y)
        return out if v.stage == stages else None

    worst = {}
    for name, parts in specs.items():
        Dn = parts["a"].shape[1] if "a" in parts else parts["pa"].shape[2]
        passes = range(P) if "pa" in parts else (0,)
        w_out = w_comp = m_out = m_comp = km = 0.0
        same_bits = same_early = True
        early_calls = 0
        for T in (1, 2, 3, 4, 5, 8, 9, 31, 32, 33, 64):
            for p in passes:
                h = torch.randn(T, Dn, generator=gen).to(dev)
                y = (torch.randn(T, Dn, generator=gen) * 0.05).to(dev)
                ref, d = reference(C, parts, y, h, p)
                k = run(name, y, h, p)
                k2 = run(name, y, h, p, fused=False)
                same_bits = same_bits and torch.equal(k, k2)
                for stages, tiling in ((2, 0), (1, 0), (2, 1)):
                    ke = run_early(name, y, h, p, stages, tiling)
                    if ke is not None:
                        early_calls += 1
                        same_early = same_early and torch.equal(ke, k2)
                m = run(name, y, h, p, kernel=False)
                w_out = max(w_out, float((k.double() - ref).abs().max() / ref.abs().max()))
                w_comp = max(w_comp, float((k.double() - ref).abs().max() / d.abs().max()))
                m_out = max(m_out, float((m.double() - ref).abs().max() / ref.abs().max()))
                m_comp = max(m_comp, float((m.double() - ref).abs().max() / d.abs().max()))
                km = max(km, float((k - m).abs().max() / ref.abs().max()))
        took = comps[name]._kernels is not False
        worst[name] = (w_out, w_comp, m_out, m_comp, km, took)
        if name == "odd":
            report(f"{name}: the kernels refuse pass rank 4 (kernel path used: {took}); the matmul path vs float64: "
                   f"{m_out:.1e} of the block max, {m_comp:.1e} of the compensator max; the overlap mode does not take "
                   f"it either ({early_calls} early calls)", (not took) and m_comp <= 2e-5 and early_calls == 0)
        else:
            report(f"{name}: the early launches (z early + c early + y + c with both block tilings, and z early + K2) "
                   f"== K1 + K2 bit for bit, 1-64 tokens, every pass: {same_early} ({early_calls} calls)",
                   same_early and early_calls > 0)
            report(f"{name}: kernels vs float64, 1-64 tokens: {w_out:.1e} of the block output's max, {w_comp:.1e} of the "
                   f"compensator term's max; matmul path {m_out:.1e} / {m_comp:.1e}; kernels vs matmul {km:.1e}; one "
                   f"launch (K12) == two launches (K1, K2) bit for bit: {same_bits}",
                   took and w_comp <= 2e-5 and m_comp <= 2e-5 and same_bits)
    log["worst"] = {k: list(v) for k, v in worst.items()}

    # batch invariance, rows per block
    for name in ("loop", "plain", "small"):
        Dn = comps[name].D
        h = torch.randn(64, Dn, generator=gen).to(dev)
        y = (torch.randn(64, Dn, generator=gen) * 0.05).to(dev)
        p = 2 if comps[name].rp else 0
        full = run(name, y, h, p)
        same = all(torch.equal(full[t:t + 1], run(name, y[t:t + 1].contiguous(), h[t:t + 1].contiguous(), p))
                   for t in (0, 1, 7, 31, 32, 63))
        same &= all(torch.equal(full[:n], run(name, y[:n].contiguous(), h[:n].contiguous(), p)) for n in (3, 8, 33))
        rows = all(torch.equal(full, run(name, y, h, p, rows=rw, fused=False)) for rw in (1, 2, 4))
        took = comps[name]._kernels is not False
        report(f"{name}: a token inside a batch of 64 == the token alone / in batches of 3, 8, 33 (bit for bit): {same}; "
               f"K1 rows per warp 1 / 2 / 4 give the same bits: {rows}; the kernels ran: {took}", same and rows and took)

    # golden bits: the kernels' outputs for fixed inputs (a change of the summation order changes the hash; a pure
    # speed change of the kernels must not)
    import hashlib
    gg = torch.Generator().manual_seed(1234)
    hsh, hsh2, hsh3 = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    for name in ("loop", "plain"):
        for T in (1, 2, 5, 32, 64):
            for p in (range(P) if comps[name].rp else (0,)):
                h = torch.randn(T, D, generator=gg).to(dev)
                y = (torch.randn(T, D, generator=gg) * 0.05).to(dev)
                out = run(name, y, h, p)
                hsh.update(out.cpu().numpy().tobytes())
                hsh2.update(run(name, y, h, p, fused=False).cpu().numpy().tobytes())
                hsh3.update(run_early(name, y, h, p).cpu().numpy().tobytes())
    log["golden_sha256"], log["golden_sha256_two_launches"] = hsh.hexdigest(), hsh2.hexdigest()
    log["golden_sha256_early"] = hsh3.hexdigest()
    print(f"GOLDEN kernel outputs sha256 {log['golden_sha256']} (one launch), {log['golden_sha256_two_launches']} (two "
          f"launches), {log['golden_sha256_early']} (early launches) (expected {a.golden or 'not given'})", flush=True)
    if a.golden:
        report("the kernels' output bits equal the recorded ones (one launch, two launches, early launches)",
               log["golden_sha256"] == a.golden and log["golden_sha256_two_launches"] == a.golden
               and log["golden_sha256_early"] == a.golden)

    # the barrier of the one-launch kernel: many launches in a row, changing batch sizes (grids), eager and in a graph
    if not K12:
        print("INFO one-launch kernel (K12) not run (--no-fused): no barrier stress test", flush=True)
    cmp = comps["loop"]
    bad = 0
    ref_cache = {}
    for it in range(3000 if K12 else 0):
        T = (1, 2, 3, 5, 8, 9, 31, 32, 64)[it % 9]
        if T not in ref_cache:
            h = torch.randn(T, D, generator=gg).to(dev)
            y = (torch.randn(T, D, generator=gg) * 0.05).to(dev)
            ref_cache[T] = (h, y, run("loop", y, h, it % 3, fused=False), it % 3)
        h, y, want, p = ref_cache[T]
        bad += int(not torch.equal(cmp(y, h, p), want))
    torch.cuda.synchronize()
    word = int(cmp.barrier.cpu()[0]) & 0xFFFFFFFF
    if K12:
        report(f"one-launch kernel: 3,000 launches in a row over 9 batch sizes, {bad} outputs differ from the two-launch "
               f"result; barrier word low 31 bits {word & 0x7FFFFFFF} (0 = every barrier completed)",
               bad == 0 and (word & 0x7FFFFFFF) == 0)

    # CUDA graph replay == eager
    for name in ("loop", "plain"):
        bad = 0
        for T in (1, 8, 32):
            p = 1 if comps[name].rp else 0
            h = torch.randn(T, D, generator=gen).to(dev)
            y = (torch.randn(T, D, generator=gen) * 0.05).to(dev)
            g, gout = graph_of(lambda: comps[name](y, h, p))
            for _ in range(2):
                g.replay()
                torch.cuda.synchronize()
                bad += int(not torch.equal(gout, comps[name](y, h, p)))
                h.copy_(torch.randn(T, D, generator=gen))
                y.copy_(torch.randn(T, D, generator=gen) * 0.05)
            del g
        took = comps[name]._kernels is not False
        report(f"{name}: CUDA graph replay == eager, 1 / 8 / 32 tokens, 2 input sets ({bad} mismatches; the kernels ran: "
               f"{took})", bad == 0 and took)
        bad = 0
        for T in (1, 8, 32):                               # the early launches in a graph
            p = 1 if comps[name].rp else 0
            h = torch.randn(T, D, generator=gen).to(dev)
            y = (torch.randn(T, D, generator=gen) * 0.05).to(dev)
            g, gout = graph_of(lambda: run_early(name, y, h, p))
            for _ in range(2):
                g.replay()
                torch.cuda.synchronize()
                bad += int(not torch.equal(gout, run(name, y, h, p, fused=False)))
                h.copy_(torch.randn(T, D, generator=gen))
                y.copy_(torch.randn(T, D, generator=gen) * 0.05)
            del g
        report(f"{name}: the early launches in a CUDA graph: replay == K1 + K2 eager, 1 / 8 / 32 tokens, 2 input sets "
               f"({bad} mismatches)", bad == 0)

    if a.early_back_to_back:
        # the sequence of the run of 2026-12-01 06:21 UTC (no GEMV stand-ins), mismatching calls per mode; z early + K2
        # is the control (K2 waits at its start)
        for name in ("small", "loop", "plain"):
            Dn = comps[name].D
            bad = {m: [0, 0] for m in ((2, 0), (1, 0), (2, 1))}
            for T in (1, 2, 3, 4, 5, 8, 9, 31, 32, 33, 64):
                for p in (range(P) if comps[name].rp else (0,)):
                    h = torch.randn(T, Dn, generator=gen).to(dev)
                    y = (torch.randn(T, Dn, generator=gen) * 0.05).to(dev)
                    want = run(name, y, h, p, fused=False)
                    for (stages, tiling), cnt in bad.items():
                        ke = run_early(name, y, h, p, stages, tiling, back_to_back=True)
                        if ke is not None:
                            cnt[0] += int(not torch.equal(ke, want))
                            cnt[1] += 1
            print(f"INFO {name}: early launches back to back (no GEMV stand-in), calls that differ from K1 + K2: " +
                  ", ".join(f"{'z early + c early' if s == 2 else 'z early + K2'} (tiling {t}) {c[0]} of {c[1]}"
                            for (s, t), c in bad.items()), flush=True)
        for name in ("loop", "plain"):
            bad = runs = 0
            for T in (1, 8, 32):
                p = 1 if comps[name].rp else 0
                h = torch.randn(T, D, generator=gen).to(dev)
                y = (torch.randn(T, D, generator=gen) * 0.05).to(dev)
                g, gout = graph_of(lambda: run_early(name, y, h, p, back_to_back=True))
                for _ in range(2):
                    g.replay()
                    torch.cuda.synchronize()
                    bad += int(not torch.equal(gout, run(name, y, h, p, fused=False)))
                    runs += 1
                    h.copy_(torch.randn(T, D, generator=gen))
                    y.copy_(torch.randn(T, D, generator=gen) * 0.05)
                del g
            print(f"INFO {name}: early launches back to back in a CUDA graph: {bad} of {runs} replays differ from K1 + K2",
                  flush=True)

    if a.bench:
        # one decode step = 48 visits; 4 model copies of the compensators (4 x 33.6 MB BF16) cycled in the graph
        copies = 4
        models = []
        for _ in range(copies):
            layers = []
            for il in range(24):
                parts = make(D, r, rp if 6 <= il < 18 else 0, P if 6 <= il < 18 else 0, gen)
                f32 = {k: v.float().to(dev) for k, v in parts.items()}
                layers.append((C.LayerCompensator(parts, dev), f32))
            models.append(layers)
        visits = [(il, 0) for il in range(6)] + [(il, p) for p in range(3) for il in range(6, 18)] + \
                 [(il, 0) for il in range(18, 24)]
        res = {}
        for T in (1, 8, 32, 64):
            h = torch.randn(T, D, generator=gen).to(dev)
            y0 = (torch.randn(T, D, generator=gen) * 0.05).to(dev)
            line = {}
            for mode in (("fused",) if K12 else ()) + ("kernels", "matmul", "naive7"):
                def step():
                    y = y0
                    for layers in models:
                        for il, p in visits:
                            cmp, f32 = layers[il]
                            if mode == "naive7":
                                y = naive7(y, h, f32, p)
                            else:
                                y = cmp(y, h, p)
                    return y
                C.KERNEL, C.FUSED = mode in ("kernels", "fused"), mode == "fused"
                g, _ = graph_of(step)
                line[mode] = [v / copies for v in timed(g.replay)]
                C.KERNEL, C.FUSED = True, K12
                del g
            res[T] = line
            f = (lambda m: f"{line[m][0]:7.1f} / {line[m][1]:7.1f} us/step = {line[m][0] / 48:5.2f} us/visit"  # noqa: E731
                 if m in line else "not run")
            print(f"BENCH decode step (48 visits, graph replay, weights of {copies} model copies cycled), {T:2d} tokens, min / "
                  f"p10 of single replays: one launch per visit (K12) {f('fused')}; two launches (K1, K2) {f('kernels')}; "
                  f"matmul path (6 kernels per visit) {f('matmul')}; first version (7) {f('naive7')}", flush=True)
            cmp0 = models[0][8][0]
            kt = kernel_times(lambda: cmp0(y0, h, 1))
            print("      eager kernel durations (profiler, min / median us): " +
                  "; ".join(f"{k} {v[1]:.2f} / {v[2]:.2f} x {v[0]}" for k, v in kt.items()), flush=True)
        log["bench_decode_us_per_step"] = {str(k): v for k, v in res.items()}
        big = {}
        cmp, f32 = models[0][8]
        for T in (64, 128, 256, 512, 1024, 2048, 4096):
            h = torch.randn(T, D, generator=gen).to(dev)
            y = (torch.randn(T, D, generator=gen) * 0.05).to(dev)
            line = {}
            for mode in ("kernels", "matmul", "naive7"):
                C.KERNEL, C.FUSED = mode == "kernels", False
                fn = (lambda: naive7(y, h, f32, 1)) if mode == "naive7" else (lambda: cmp(y, h, 1))
                g, _ = graph_of(fn)
                line[mode] = list(timed(g.replay, 100))
                C.KERNEL, C.FUSED = True, K12
                del g
            big[T] = line
            print(f"BENCH one visit (graph replay, min / p10), {T:4d} tokens: kernels {line['kernels'][0]:7.1f} / "
                  f"{line['kernels'][1]:7.1f} us, matmul path {line['matmul'][0]:7.1f} / {line['matmul'][1]:7.1f} us, first "
                  f"version {line['naive7'][0]:7.1f} / {line['naive7'][1]:7.1f} us", flush=True)
        log["bench_visit_us"] = {str(k): v for k, v in big.items()}
    log["ok"] = bool(ok)
    if a.json:
        a.json.write_text(json.dumps(log, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
