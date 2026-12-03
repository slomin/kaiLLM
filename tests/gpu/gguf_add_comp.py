# SPDX-License-Identifier: Apache-2.0
"""Add the dense MoE compensators of a training state to an Inkling GGUF (kaillm.inkling.comp.version = 1; runtime:
vllm_gguf_plugin/inkling/comp.py), keeping every existing byte region identical:

    python3 gguf_add_comp.py add    SRC.gguf STATE.pt OUT.gguf
    python3 gguf_add_comp.py verify SRC.gguf STATE.pt OUT.gguf [--json v.json]
    python3 gguf_add_comp.py info   FILE.gguf

STATE.pt (torch.save of a dict, itq-forge research-D/itqd/s6c.py state_dict): FP32 masters
    compA::{il} [r, D], compB::{il} [D, r]              every layer il
    passA::{il}.{p} [rp, D], passB::{il}.{p} [D, rp]    loop layers il, loop pass p
rounded here to BF16 (round to nearest even, as s6c's Comp.round_bf16).  Other keys of the state are ignored (its
scales / pis / routers go into the GGUF with `python -m itqd.s6 export` BEFORE this tool).

OUT = SRC with, appended at the END of the key-value section, of the tensor infos and of the tensor data:
    keys (UINT32)   kaillm.inkling.comp.version = 1, kaillm.inkling.comp.rank = r, kaillm.inkling.comp.pass_rank = rp
    tensors (BF16)  blk.{il}.ffn_comp_a.weight [r, D], blk.{il}.ffn_comp_b.weight [D, r] (every layer),
                    blk.{il}.ffn_pass_a.weight [P, rp, D], blk.{il}.ffn_pass_b.weight [P, D, rp] (loop layers)
                    (PyTorch [out, in] order; the GGUF dims are reversed)
The source's key-value bytes, tensor-info bytes (names, shapes, types, offsets) and whole data region are copied as
raw bytes; only the two counts of the header change.  verify recomputes all of it from SRC and STATE.
Needs torch and numpy (to read the state); the GGUF side is the standard library (gguf_swap_tensor.py's parser).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_swap_tensor import copy_range, parse, sha_range  # noqa: E402

VERSION = 1
KEYS = ("kaillm.inkling.comp.version", "kaillm.inkling.comp.rank", "kaillm.inkling.comp.pass_rank")
ARCH = "inkling2_loop"
BF16, U32 = 30, 4


def arch_of(h):
    kv = h["kv"]
    if kv.get("general.architecture") != ARCH:
        sys.exit(f"{h['path']}: not an {ARCH} GGUF")
    g = lambda k: int(kv[f"{ARCH}.{k}"])                               # noqa: E731
    return {"n_layer": g("block_count"), "hidden": g("embedding_length"), "loop_start": g("loop.start"),
            "loop_end": g("loop.end"), "passes": g("loop.count")}


def comp_tensors(state_path, arch):
    """(rank, pass_rank, [(name, shape (PyTorch order), bytes)]) from the state: BF16-rounded, file order."""
    import numpy as np
    import torch
    st = torch.load(state_path, map_location="cpu")
    L, D, P = arch["n_layer"], arch["hidden"], arch["passes"]
    loop = range(arch["loop_start"], arch["loop_end"])
    fam = {k.split("::", 1)[0] for k in st if "::" in str(k)}
    has_comp, has_pass = "compA" in fam or "compB" in fam, "passA" in fam or "passB" in fam
    if not (has_comp or has_pass):
        sys.exit(f"{state_path}: no compA / compB / passA / passB keys")

    def get(key, shape):
        if key not in st:
            sys.exit(f"{state_path}: missing {key}")
        t = st[key].detach()
        if tuple(t.shape) != shape or not t.is_floating_point():
            sys.exit(f"{state_path}: {key} is {tuple(t.shape)} {t.dtype}, expected float {shape}")
        t = t.float()
        r = t.to(torch.bfloat16)                                         # round to nearest even
        if not bool(torch.isfinite(r.float()).all()):
            sys.exit(f"{state_path}: {key} is not finite in BF16")
        return r

    rank = int(st["compA::0"].shape[0]) if has_comp else 0
    pass_rank = int(st[f"passA::{loop[0]}.0"].shape[0]) if has_pass else 0
    want = set()
    if has_comp:
        want |= {f"comp{s}::{il}" for s in "AB" for il in range(L)}
    if has_pass:
        want |= {f"pass{s}::{il}.{p}" for s in "AB" for il in loop for p in range(P)}
    have = {k for k in st if str(k).split("::", 1)[0] in ("compA", "compB", "passA", "passB")}
    if have != want:
        sys.exit(f"{state_path}: compensator keys do not cover the model: missing {sorted(want - have)[:4]}, "
                 f"unexpected {sorted(have - want)[:4]}")
    out = []
    for il in range(L):
        if has_comp:
            out.append((f"blk.{il}.ffn_comp_a.weight", (rank, D), get(f"compA::{il}", (rank, D))))
            out.append((f"blk.{il}.ffn_comp_b.weight", (D, rank), get(f"compB::{il}", (D, rank))))
        if has_pass and il in loop:
            a = torch.stack([get(f"passA::{il}.{p}", (pass_rank, D)) for p in range(P)])
            b = torch.stack([get(f"passB::{il}.{p}", (D, pass_rank)) for p in range(P)])
            out.append((f"blk.{il}.ffn_pass_a.weight", (P, pass_rank, D), a))
            out.append((f"blk.{il}.ffn_pass_b.weight", (P, D, pass_rank), b))
    res = []
    for name, shape, t in out:
        assert tuple(t.shape) == shape and t.dtype == torch.bfloat16
        res.append((name, shape, t.contiguous().view(torch.int16).numpy().astype("<i2").tobytes()))
    return rank, pass_rank, res


def gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def new_sections(h, rank, pass_rank, tensors):
    """(kv bytes, tensor-info bytes, [data offset of each new tensor], data bytes after the new tensors)."""
    al = h["align"]
    up = lambda n: (n + al - 1) // al * al                               # noqa: E731
    kv = b"".join(gstr(k) + struct.pack("<II", U32, v) for k, v in zip(KEYS, (VERSION, rank, pass_rank)))
    pos = up(h["size"] - h["data_start"])                                # the source's data region, padded
    info, offs = b"", []
    for name, shape, data in tensors:
        dims = tuple(reversed(shape))
        info += gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", BF16, pos)
        offs.append(pos)
        pos = up(pos + len(data))
    return kv, info, offs, pos


def sha_file(path):
    return sha_range(path, 0, os.path.getsize(path))


def cmd_add(a):
    h = parse(a.src)
    arch = arch_of(h)
    if any(k in h["kv"] for k in KEYS) or any(".ffn_comp_" in t["name"] or ".ffn_pass_" in t["name"]
                                              for t in h["tensors"]):
        sys.exit(f"{a.src}: already has compensators")
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} exists (use --force)")
    rank, pass_rank, tensors = comp_tensors(a.state, arch)
    kv, info, offs, data_len = new_sections(h, rank, pass_rank, tensors)
    al = h["align"]
    src_data = h["size"] - h["data_start"]
    tmp = a.out + ".part"
    with open(a.src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(b"GGUF" + struct.pack("<IQQ", h["version"], len(h["tensors"]) + len(tensors), len(h["kv"]) + 3))
        copy_range(fi, fo, h["kv_start"], h["kv_end"] - h["kv_start"])           # the source's keys, as bytes
        fo.write(kv)
        copy_range(fi, fo, h["kv_end"], h["info_end"] - h["kv_end"])             # the source's tensor infos
        fo.write(info)
        data_start = (fo.tell() + al - 1) // al * al
        fo.write(b"\0" * (data_start - fo.tell()))
        copy_range(fi, fo, h["data_start"], src_data)                            # the source's whole data region
        for (name, shape, data), off in zip(tensors, offs):
            fo.write(b"\0" * (data_start + off - fo.tell()))
            fo.write(data)
        fo.write(b"\0" * (data_start + data_len - fo.tell()))
    os.replace(tmp, a.out)
    n = sum(len(d) for _, _, d in tensors)
    print(f"wrote {a.out}: {os.path.getsize(a.out):,} B (source {h['size']:,} B, {os.path.getsize(a.out) - h['size']:+,} "
          f"B); {len(tensors)} BF16 tensors, {n:,} B; rank {rank}, pass_rank {pass_rank}; layers {arch['n_layer']}, "
          f"loop [{arch['loop_start']}, {arch['loop_end']}) x {arch['passes']}")
    if not a.no_sha:
        print(f"sha256 {sha_file(a.out)}  {a.out}")


def cmd_verify(a):
    s, o = parse(a.src), parse(a.out)
    arch = arch_of(s)
    rank, pass_rank, tensors = comp_tensors(a.state, arch)
    kv, info, offs, data_len = new_sections(s, rank, pass_rank, tensors)
    c = {}

    def rd(path, start, n):
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(n)

    nkv, ninfo = s["kv_end"] - s["kv_start"], s["info_end"] - s["kv_end"]
    c["header_counts"] = (o["version"], len(o["tensors"]), len(o["kv"])) == \
        (s["version"], len(s["tensors"]) + len(tensors), len(s["kv"]) + 3)
    c["source_kv_bytes_identical"] = rd(a.src, s["kv_start"], nkv) == rd(a.out, o["kv_start"], nkv)
    c["new_kv_bytes_as_specified"] = rd(a.out, o["kv_start"] + nkv, o["kv_end"] - o["kv_start"] - nkv) == kv
    c["new_keys"] = {k: o["kv"].get(k) for k in KEYS}
    c["source_tensor_info_bytes_identical"] = rd(a.src, s["kv_end"], ninfo) == rd(a.out, o["kv_end"], ninfo)
    c["new_tensor_info_bytes_as_specified"] = rd(a.out, o["kv_end"] + ninfo, o["info_end"] - o["kv_end"] - ninfo) == info
    c["alignment_identical"] = s["align"] == o["align"]
    src_data = s["size"] - s["data_start"]
    c["source_data_bytes"] = src_data
    c["source_data_region_identical"] = (o["size"] - o["data_start"] >= src_data and
                                         sha_range(a.src, s["data_start"], src_data)
                                         == sha_range(a.out, o["data_start"], src_data))
    c["output_size_as_specified"] = o["size"] == o["data_start"] + data_len
    by_name = {t["name"]: t for t in o["tensors"]}
    c["tensor_names_unique"] = len(by_name) == len(o["tensors"])
    bad, gap_ok, pos = [], True, src_data
    for (name, shape, data), off in zip(tensors, offs):
        t = by_name.get(name)
        if t is None or t["type"] != BF16 or tuple(t["dims"]) != tuple(reversed(shape)) or t["offset"] != off \
                or rd(a.out, o["data_start"] + off, len(data)) != data:
            bad.append(name)
        gap_ok &= rd(a.out, o["data_start"] + pos, off - pos) == b"\0" * (off - pos)       # padding before it
        pos = off + len(data)
    gap_ok &= rd(a.out, o["data_start"] + pos, data_len - pos) == b"\0" * (data_len - pos)
    c["new_tensors"] = len(tensors)
    c["new_tensor_bytes"] = sum(len(d) for _, _, d in tensors)
    c["new_tensors_differing_from_bf16_state"] = bad
    c["padding_zero"] = bool(gap_ok)
    c["new_tensors_sha256"] = hashlib.sha256(b"".join(d for _, _, d in tensors)).hexdigest()
    ok = all(c[k] for k in ("header_counts", "source_kv_bytes_identical", "new_kv_bytes_as_specified",
                            "source_tensor_info_bytes_identical", "new_tensor_info_bytes_as_specified",
                            "alignment_identical", "source_data_region_identical", "output_size_as_specified",
                            "tensor_names_unique", "padding_zero")) and not bad
    res = {"src": a.src, "state": a.state, "out": a.out, "src_bytes": s["size"], "out_bytes": o["size"],
           "rank": rank, "pass_rank": pass_rank, "checks": c, "ok": bool(ok)}
    if not a.no_sha:
        res["out_sha256"] = sha_file(a.out)
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


def cmd_info(a):
    h = parse(a.file)
    comp = [t for t in h["tensors"] if ".ffn_comp_" in t["name"] or ".ffn_pass_" in t["name"]]
    print(f"{a.file}: {h['size']:,} B, {len(h['tensors'])} tensors, {len(h['kv'])} keys; compensator keys "
          f"{ {k: h['kv'].get(k) for k in KEYS} }; {len(comp)} compensator tensors, "
          f"{sum(t['region'] for t in comp):,} B (regions)")
    for t in comp[:4] + comp[-2:]:
        print(f"  {t['name']}: dims {t['dims']} type {t['type']} offset {t['offset']:,}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add")
    p.add_argument("src")
    p.add_argument("state")
    p.add_argument("out")
    p.add_argument("--force", action="store_true", help="overwrite OUT")
    p.add_argument("--no-sha", action="store_true", help="skip the sha256 of OUT")
    p = sub.add_parser("verify")
    p.add_argument("src")
    p.add_argument("state")
    p.add_argument("out")
    p.add_argument("--json")
    p.add_argument("--no-sha", action="store_true")
    p = sub.add_parser("info")
    p.add_argument("file")
    a = ap.parse_args()
    {"add": cmd_add, "verify": cmd_verify, "info": cmd_info}[a.cmd](a)


if __name__ == "__main__":
    main()
