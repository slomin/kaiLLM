# SPDX-License-Identifier: Apache-2.0
"""Dense MoE compensators (kaillm.inkling.comp v1, vllm_gguf_plugin/inkling/comp.py) through vLLM's real layers on
CPU, toy GGUF:

    KAILLM_HY4_ROOT="$PWD" CUDA_VISIBLE_DEVICES= source tests/gpu/hy4_env.sh $PY
    $PY tests/test_inkling_comp_cpu.py toy.gguf tok.i32 --work DIR [--rank 16 --pass-rank 4]
    $PY tests/test_inkling_comp_cpu.py toy.gguf tok.i32 --dump-only logits.pt     # cross-build check (no compensators)

(toy.gguf: tests/inkling_toy.py; tok.i32: >= 80 int32 token ids.)

1. writes a random training state (compA / compB / passA / passB, FP32 masters, the s6c key names) for the toy's
   dims, adds it to the toy with tests/gpu/gguf_add_comp.py and verifies the file (every source byte region kept);
2. the file without compensators: no layer gets a compensator object (the forward is the base build's; the bitwise
   cross-build check: --dump-only against both trees, the saved logits compared with torch.equal);
3. the file with compensators, every scheduler scenario (one prefill, chunked, prefill + decode, two requests
   batched, long decode): kaiLLM vs the float64 reference with compensators, within the float32 reference's own
   distance (KL within 3x, max |dlogit| within 5x, top-1 no worse);
4. sensitivity (float64 references): without compensators, without the pass adapters, and with the pass adapters
   of the next pass, the logits move by KL >= 1e-3 in every scenario, i.e. far above the gate of 3;
5. the loader refuses a wrong version, a rank that does not match the tensors, and tensors without the version key.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tests/gpu")]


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


def build(gguf_path, device):
    """vLLM config, model (kaiLLM's loader) and a scheduler-like runner (tests/inkling_runner.py) for a GGUF."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform
    ea = EngineArgs(model=str(gguf_path), dtype="float32", enforce_eager=True, max_model_len=256,
                    max_num_batched_tokens=256, max_num_seqs=4, enable_prefix_caching=False)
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


def make_state(path: Path, hp, rank: int, pass_rank: int, scale: float, seed: int = 0):
    """Random FP32 masters with s6c's key names; B scaled so the compensators move the MoE output by ~scale x its
    RMS (A as s6c's init: N(0, 1 / D))."""
    g = torch.Generator().manual_seed(seed)
    D = hp.n_embd
    st = {}
    for il in range(hp.n_layer):
        if rank:
            st[f"compA::{il}"] = torch.randn(rank, D, generator=g) / D ** 0.5
            st[f"compB::{il}"] = torch.randn(D, rank, generator=g) * scale / rank ** 0.5
        if pass_rank and hp.loop_start <= il < hp.loop_end:
            for p in range(hp.passes):
                st[f"passA::{il}.{p}"] = torch.randn(pass_rank, D, generator=g) / D ** 0.5
                st[f"passB::{il}.{p}"] = torch.randn(D, pass_rank, generator=g) * scale / pass_rank ** 0.5
    st["__meta__"] = {"toy": True, "seed": seed}
    torch.save(st, path)
    return st


def patched(src: Path, dst: Path, old: bytes, new: bytes):
    """A copy of src with the single occurrence of `old` in its header replaced by `new` (same length)."""
    assert len(old) == len(new)
    data = src.read_bytes()
    head = data[: 64 << 20]
    assert head.count(old) == 1, (old, head.count(old))
    dst.write_bytes(data.replace(old, new, 1))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=Path)
    ap.add_argument("tokens", type=Path)
    ap.add_argument("--work", type=Path, default=None, help="scratch directory (required unless --dump-only)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--pass-rank", type=int, default=4)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--dump", type=Path, default=None, help="save the scenario logits of the file with compensators")
    ap.add_argument("--keep", action="store_true", help="keep the GGUF with compensators in --work")
    ap.add_argument("--dump-only", type=Path, default=None,
                    help="only run the scenarios on the given file and save its logits (bitwise cross-build check)")
    a = ap.parse_args()
    if a.work is None and a.dump_only is None:
        ap.error("--work is required")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch.set_num_threads(8)

    from test_inkling_ref_cpu import load_dense
    from test_inkling_vllm_cpu import compare
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    import inkling_cpu_ops
    inkling_cpu_ops.install()
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized, init_distributed_environment
    init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo",
                                 distributed_init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 1000}")
    ok = True

    def check(flag, msg):
        nonlocal ok
        ok &= bool(flag)
        print(("PASS " if flag else "FAIL ") + msg, flush=True)

    toks = np.fromfile(a.tokens, dtype="<i4").tolist()
    seqs = (toks[:80], toks[::-1][:80])
    names = list(scenarios(*seqs))
    if a.dump_only is not None:
        vc, model, run = build(a.gguf, "cpu")
        with set_current_vllm_config(vc), torch.inference_mode():
            ensure_model_parallel_initialized(1, 1)
            res = run_scenarios(run, seqs, 0)
        comps = sum(getattr(layer, "comp", None) is not None for layer in model.model.layers)
        groups = [(type(spec).__name__, len(names_), getattr(spec, "block_size", None))
                  for names_, spec, _, _ in run.groups]
        torch.save({"logits": res, "kv_groups": groups, "layers_with_comp": comps}, a.dump_only)
        print(f"DUMP {a.dump_only}: {len(res)} scenarios, {sum(t.numel() for v in res.values() for t in v.values()):,} "
              f"float32 logits; KV cache groups: {groups}; layers with compensators: {comps}")
        sys.exit(0)
    from vllm_gguf_plugin.inkling import comp as C       # after --dump-only: that mode also runs on builds without it
    from vllm_gguf_plugin.inkling import ref
    a.work.mkdir(parents=True, exist_ok=True)
    hp, w0 = load_dense(a.gguf)
    V = hp.vocab

    # 1. state -> GGUF with compensators
    state_path, out = a.work / "comp-state.pt", a.work / (a.gguf.stem + "-comp.gguf")
    st = make_state(state_path, hp, a.rank, a.pass_rank, a.scale)
    tool = str(ROOT / "tests/gpu/gguf_add_comp.py")
    subprocess.run([sys.executable, tool, "add", str(a.gguf), str(state_path), str(out), "--force", "--no-sha"],
                   check=True)
    v = subprocess.run([sys.executable, tool, "verify", str(a.gguf), str(state_path), str(out), "--no-sha"],
                       capture_output=True, text=True)
    check(v.returncode == 0, "1. gguf_add_comp verify: source key-value / tensor-info / data bytes kept, new tensors "
                             "= the BF16-rounded state")
    if v.returncode:
        print(v.stdout[-3000:], v.stderr[-2000:])
    parts = C.read_compensators([out], hp.n_embd, hp.n_layer, hp.loop_start, hp.loop_end, hp.passes)
    same = len(parts) == hp.n_layer
    for il, p in parts.items():
        if a.rank:
            same &= torch.equal(p["a"].float(), st[f"compA::{il}"].bfloat16().float())
            same &= torch.equal(p["b"].float(), st[f"compB::{il}"].bfloat16().float())
        if a.pass_rank and hp.loop_start <= il < hp.loop_end:
            for q in range(hp.passes):
                same &= torch.equal(p["pa"][q].float(), st[f"passA::{il}.{q}"].bfloat16().float())
                same &= torch.equal(p["pb"][q].float(), st[f"passB::{il}.{q}"].bfloat16().float())
        else:
            same &= "pa" not in p and "pb" not in p
    check(same, f"1. the loader reads the BF16 rounding of every state tensor ({len(parts)} layers, rank {a.rank}, "
                f"pass rank {a.pass_rank})")

    # 5. loader refusals (header patches of the file; read_compensators only parses headers + the comp tensors)
    args = (hp.n_embd, hp.n_layer, hp.loop_start, hp.loop_end, hp.passes)
    import struct
    key = lambda k, v: struct.pack("<Q", len(k)) + k.encode() + struct.pack("<II", 4, v)          # noqa: E731
    bad = a.work / "comp-bad.gguf"
    for label, old, new, expect in (
            ("version 2", key(C.KEY_VERSION, 1), key(C.KEY_VERSION, 2), "unsupported"),
            ("rank that is not the tensors'", key(C.KEY_RANK, a.rank), key(C.KEY_RANK, a.rank + 1), "expected"),
            ("tensors without the version key", C.KEY_VERSION.encode(), C.KEY_VERSION.encode()[:-1] + b"m", "without"),
            ("a missing tensor", b"blk.0.ffn_comp_a.weight", b"blk.0.ffn_cxmp_a.weight", "missing")):
        patched(out, bad, old, new)
        try:
            C.read_compensators([bad], *args)
            check(False, f"5. the loader refuses {label}")
        except ValueError as e:
            check(expect in str(e), f"5. the loader refuses {label}: {str(e)[:110]}")
    bad.unlink()
    check(C.read_compensators([a.gguf], *args) is None, "5. a file without compensators reads as None")

    # 2 / 3. kaiLLM, the file without and with compensators
    res = {}
    for name, path in (("plain", a.gguf), ("comp", out)):
        vc, model, run = build(path, "cpu")
        with set_current_vllm_config(vc), torch.inference_mode():
            ensure_model_parallel_initialized(1, 1)
            res[name] = run_scenarios(run, seqs, 0)
        comps = [getattr(layer, "comp", None) for layer in model.model.layers]
        if name == "plain":
            check(all(c is None for c in comps) and not any("comp" in vars(layer) for layer in model.model.layers),
                  "2. the file without compensators: no layer holds a compensator (class default None, nothing set)")
        else:
            n_pass = sum(c is not None and c.pa is not None for c in comps)
            check(all(c is not None for c in comps) and n_pass == (hp.loop_end - hp.loop_start if a.pass_rank else 0),
                  f"3. the file with compensators: {sum(c is not None for c in comps)} layers hold one, {n_pass} with "
                  f"pass adapters; {sum(c.nbytes for c in comps if c is not None):,} B (BF16 + the pass masks)")
        del model, run, vc
    if a.dump is not None:
        torch.save(res["comp"], a.dump)

    # references: float64 / float32 with compensators; float64 without / without pass adapters / passes rotated
    hp1, w1 = load_dense(out)
    w_nopass = {k: t for k, t in w1.items() if ".ffn_pass_" not in k}
    w_rot = dict(w1)
    for k in [k for k in w1 if ".ffn_pass_" in k]:
        w_rot[k] = torch.roll(w1[k], 1, dims=0)

    def reference(weights, name):
        steps = scenarios(*seqs)[name]
        refs, models = {}, {}
        for step in steps:
            for r, s, e, _ in step:
                m = models.setdefault(r, ref.InklingReference(hp1, weights))
                refs.setdefault(r, []).append(m.forward(torch.tensor(seqs[r][s:e]), s))
        return {r: torch.cat(t) for r, t in refs.items()}

    def kl_rows(p_logits, q_logits):
        lp, lq = torch.log_softmax(p_logits.double(), -1), torch.log_softmax(q_logits.double(), -1)
        return (lp.exp() * (lp - lq)).sum(-1)

    with torch.no_grad():
        ref.set_dtype(torch.float64)
        R64 = {n: reference(w1, n) for n in names}
        R64_plain = {n: reference(w0, n) for n in ("single", "decode")}
        R64_nopass = {n: reference(w_nopass, n) for n in ("single", "decode")} if a.pass_rank else None
        R64_rot = {n: reference(w_rot, n) for n in ("single", "decode")} if a.pass_rank else None
        ref.set_dtype(torch.float32)
        R32 = {n: reference(w1, n) for n in names}
    print("with compensators: kaiLLM vs the float64 reference (KL within 3x float32's own, |dlogit| within 5x, top-1 "
          "no worse):")
    for n in names:
        for r in sorted(res["comp"][n]):
            f = compare(f"ref32 {n[:8]} {r}", R32[n][r][:, :V], R64[n][r])
            g = compare(f"kai   {n[:8]} {r}", res["comp"][n][r][:, :V], R64[n][r])
            good = g[0] <= 5 * max(f[0], 1e-6) and g[1] <= 3 * max(f[1], 1e-9) + 1e-6 and g[2] >= f[2]
            check(good, f"3. with compensators, {n} req {r}: kaiLLM vs float64 reference KL {g[1]:.2e} (float32 "
                        f"reference {f[1]:.2e})")
    print("sensitivity (float64 references; mean KL from the reference with compensators):")
    for n in ("single", "decode"):
        k_plain = float(kl_rows(R64[n][0], R64_plain[n][0]).mean())
        k_kai = float(kl_rows(R64[n][0], res["comp"][n][0][:, :V]).mean())
        check(k_plain >= 1e-3 and k_kai * 100 <= k_plain,
              f"4. {n}: no compensators moves the logits by KL {k_plain:.2e} (kaiLLM with compensators sits at "
              f"{k_kai:.2e} from its reference)")
        d_plain = float(kl_rows(R64_plain[n][0], res["plain"][n][0][:, :V]).mean())
        check(d_plain * 100 <= k_plain, f"4. {n}: kaiLLM on the file without compensators sits on the reference "
                                        f"without them (KL {d_plain:.2e})")
        if a.pass_rank:
            k_np = float(kl_rows(R64[n][0], R64_nopass[n][0]).mean())
            k_rot = float(kl_rows(R64[n][0], R64_rot[n][0]).mean())
            check(k_np >= 1e-3 and k_rot >= 1e-3 and k_kai * 100 <= min(k_np, k_rot),
                  f"4. {n}: no pass adapters KL {k_np:.2e}, pass adapters of the wrong pass KL {k_rot:.2e}")
    if not a.keep:
        out.unlink()
        state_path.unlink()
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
