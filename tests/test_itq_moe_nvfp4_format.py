# SPDX-License-Identifier: Apache-2.0
"""Hybrid itq-moe tensors (version 2: ITQ experts + native NVFP4 experts) on CPU: GGUF -> kaiLLM's manifest reader /
component loader / oracle.  NVFP4 experts == wscale x gguf-py's NVFP4 dequantization (x post / pass output scales, no
input scale), ITQ experts == the version-1 oracle of the same codes (rates 1.0-4.0 bits per weight, as in the Inkling
2 Mini files), the CPU stage path == a float64 reference, version-1 descriptors unchanged, malformed descriptors refused.

    PYTHONPATH=runtime-source:runtime-source/gguf-reader python tests/test_itq_moe_nvfp4_format.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "runtime-source"), str(ROOT / "runtime-source/gguf-reader"), str(ROOT / "tests")]

import gguf  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402
from itq_moe_hybrid import make_hybrid, nvfp4_rows  # noqa: E402
from vllm_gguf_plugin import yaqa_gguf as yg  # noqa: E402
from vllm_gguf_plugin.inkling.ggml_types import NVFP4, dequantize  # noqa: E402

E, M, N, BASE = 8, 64, 128, "blk.3.ffn_gate_up_exps"
# V4 1.0 / 1.25 / 2.0 / 2.75 / 3.0 and V2 2.5 / 3.0 / 4.0 bits per weight
FORMATS = [(4, 4), (4, 5), (2, 5), (4, 8), (4, 11), (2, 8), (4, 12), (2, 6)]
NV = [1, 4, 7]


def build_v1(rng):
    desc = {"codec": "itq-moe", "version": 1, "shape": [E, M, N], "L": 16, "hash": "mul",
            "layout": "tile16-rowmajor-steps-lsb", "V": [V for V, _ in FORMATS], "bps": [b for _, b in FORMATS],
            "rotation_in": "fwht", "rotation_out": "fwht", "components": {}}
    total = yg.itq_moe_offsets(desc)[-1]
    tab = {V: np.clip(np.round(rng.normal(0, 40, size=(1 << yg.ITQ_TABLE_BITS[V], V))), -127, 127).astype(np.int8)
           for V in (4, 2)}
    comps = {"stream": rng.integers(-128, 128, size=total, dtype=np.int8),
             "su": (rng.integers(0, 2, size=N) * 2 - 1).astype(np.int8),
             "sv": (rng.integers(0, 2, size=M) * 2 - 1).astype(np.int8),
             "wscale": rng.uniform(0.5, 2.0, size=E).astype(np.float32),
             "post_output_scale": rng.uniform(0.8, 1.2, size=(E, M)).astype(np.float32),
             "post_input_scale": rng.uniform(0.5, 2.0, size=(N,)).astype(np.float32),
             "pass_output_scale": rng.uniform(0.9, 1.1, size=(3, E, M)).astype(np.float32),
             "table_v4": tab[4], "table_v2": tab[2]}
    for k in comps:
        desc["components"][k] = (f"itq.table.v{k[-1]}t{yg.ITQ_TABLE_BITS[int(k[-1])]}" if k.startswith("table_v")
                                 else f"{BASE}.itq.{k}")
    return desc, comps


def write_gguf(path, desc, comps):
    w = gguf.GGUFWriter(str(path), "inkling2_loop")
    w.add_string(yg.MANIFEST_KEY, json.dumps({"version": 1, "tensors": {BASE + ".weight": desc}}))
    for field, name in desc["components"].items():
        w.add_tensor(name, np.ascontiguousarray(comps[field]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def tt(c):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in c.items()}


def refused(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    rng = np.random.default_rng(5)
    desc, comps = build_v1(rng)
    # version 1 is unchanged: no NVFP4 experts, the same stream layout as before version 2
    assert yg.itq_moe_nvfp4_experts(desc) == []
    assert yg.itq_moe_offsets(desc)[-1] == sum((M * N // 256) * (32 * b // V) for V, b in FORMATS)
    yg.validate_yaqa_descriptor(desc)
    nv_bytes = nvfp4_rows(rng, E, M, N)
    nv_scale = rng.uniform(0.01, 0.1, size=E).astype(np.float32)
    ref_rows = {e: gguf_dequantize(nv_bytes[e], gguf.GGMLQuantizationType.NVFP4).reshape(M, N) for e in NV}
    for e in NV:
        assert np.array_equal(dequantize(torch.from_numpy(nv_bytes[e]), NVFP4).numpy(), ref_rows[e]), e
    print("NVFP4 dequantization: kaiLLM == gguf-py, bit for bit")
    d2, c2 = make_hybrid(desc, comps, NV, nv_bytes, nv_scale, base=BASE)
    assert d2["version"] == 2 and yg.itq_moe_nvfp4_experts(d2) == NV
    assert yg.itq_moe_formats(d2) == [(0, 0) if e in NV else FORMATS[e] for e in range(E)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hybrid.gguf"
        write_gguf(path, d2, c2)
        r = gguf.GGUFReader(str(path))
        dd = yg.read_yaqa_manifest(r)[BASE + ".weight"]
        cc = yg.load_yaqa_components(r, dd)
    assert cc["stream"].numel() == yg.itq_moe_offsets(dd)[-1] == sum(
        (M * N // 256) * (32 * b // V) for e, (V, b) in enumerate(FORMATS) if e not in NV)
    ref1 = yg.reconstruct_itq_moe(desc, tt(comps), pass_index=1)
    got = yg.reconstruct_itq_moe(dd, cc, pass_index=1)
    for e in range(E):
        if e in NV:
            w = ref_rows[e].astype(np.float64) * float(nv_scale[e])
            w = (w * comps["post_output_scale"][e].astype(np.float64)[:, None]).astype(np.float32)
            w = torch.from_numpy(w) * torch.from_numpy(comps["pass_output_scale"][1, e])[:, None]
            assert torch.equal(got[e], w), e
        else:
            assert torch.equal(got[e], ref1[e]), e
    print(f"GGUF round trip: NVFP4 experts {NV} == wscale x dequant x post / pass scales; ITQ experts "
          f"{sorted(set(FORMATS))} == the version-1 oracle, bit for bit")
    # CPU stage path (the oracle) vs a float64 reference: input scale on ITQ experts only
    from vllm_gguf_plugin.inkling.itq_moe import ITQExpertStage
    st = ITQExpertStage(dd, {k: v.clone() for k, v in cc.items()}, "cpu")
    assert st.nv_experts == NV and st.present == sorted({(b if V == 4 else 32 + b, V) for e, (V, b) in
                                                         enumerate(FORMATS) if e not in NV})
    ids = torch.tensor([[1, 0, 4], [2, 4, 5], [1, 3, 0], [7, 6, 4]])
    x = torch.randn(4, N, dtype=torch.float32)
    y = st.run(x, ids, True, pass_index=1).double()
    # the oracle's ITQ experts hold pis in their columns, its NVFP4 experts do not (they read x unscaled)
    W = yg.reconstruct_itq_moe(dd, cc, pass_index=1).double()
    ref = torch.stack([W[int(e)] @ x[r // 3].double() for r, e in enumerate(ids.reshape(-1))])
    err = float((y - ref).abs().max() / ref.abs().max())
    assert err < 1e-5, err
    print(f"CPU stage path vs float64 reference: max rel {err:.1e}")
    # refusals
    checks = {}
    bad = copy.deepcopy(d2)
    bad["V"][1] = 4
    checks["V != 0 on an NVFP4 expert"] = lambda: yg.validate_yaqa_descriptor(bad)
    zero = copy.deepcopy(desc)
    zero["V"][2], zero["bps"][2] = 0, 0
    checks["V = 0 without nvfp4_experts"] = lambda: yg.validate_yaqa_descriptor(zero)
    v1 = copy.deepcopy(d2)
    v1["version"] = 1
    checks["nvfp4_experts in version 1"] = lambda: yg.validate_yaqa_descriptor(v1)
    v3 = copy.deepcopy(d2)
    v3["version"] = 3
    checks["version 3"] = lambda: yg.validate_yaqa_descriptor(v3)
    unsorted = copy.deepcopy(d2)
    unsorted["nvfp4_experts"] = [4, 1, 7]
    checks["unsorted nvfp4_experts"] = lambda: yg.validate_yaqa_descriptor(unsorted)
    out_of_range = copy.deepcopy(d2)
    out_of_range["nvfp4_experts"] = [1, 4, E]
    checks["expert id out of range"] = lambda: yg.validate_yaqa_descriptor(out_of_range)
    missing = copy.deepcopy(d2)
    missing["components"].pop("nvfp4")
    checks["no nvfp4 component"] = lambda: yg.validate_yaqa_descriptor(missing)
    narrow = copy.deepcopy(d2)
    narrow["shape"] = [E, M, 96]
    narrow["rotation_in"] = "block32"
    checks["n % 64 != 0"] = lambda: yg.validate_yaqa_descriptor(narrow)
    short = tt(c2)
    short["nvfp4"] = short["nvfp4"][:-36]
    checks["short nvfp4 bytes"] = lambda: yg.check_itq_moe_components(d2, short)
    wide = tt(c2)
    wide["nvfp4"] = wide["nvfp4"].to(torch.int16)
    checks["nvfp4 not int8"] = lambda: yg.check_itq_moe_components(d2, wide)
    checks["oracle of an NVFP4 expert as ITQ"] = lambda: yg.itq_moe_expert(dd, cc, NV[0])
    for what, fn in checks.items():
        assert refused(fn), what
    print(f"refusals OK ({len(checks)}): {', '.join(checks)}")
    print("PASS")


if __name__ == "__main__":
    main()
