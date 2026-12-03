# SPDX-License-Identifier: Apache-2.0
"""Replace one tensor of a GGUF with the same-named tensor of a donor GGUF, byte for byte, and keep everything else
byte-identical: the key-value metadata section, the tensor order, every other tensor's bytes (including custom /
unknown tensor types such as the ITQ codes: tensors are copied as raw byte regions between header offsets, never
decoded). Only the swapped tensor's type and the data offsets after it change. Standard library only, streaming.

    python3 gguf_swap_tensor.py info FILE.gguf [--tensor token_embd.weight]
    python3 gguf_swap_tensor.py swap SRC.gguf DONOR.gguf OUT.gguf [--tensor token_embd.weight]
    python3 gguf_swap_tensor.py verify SRC.gguf DONOR.gguf OUT.gguf [--tensor token_embd.weight] [--json v.json]

verify: the KV section bytes equal the source's; the tensor names, order and shapes equal; every untouched tensor's
byte region (sha256) equals the source's; the swapped tensor's bytes equal the donor's (and its padding is zero);
its type equals the donor's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

# ggml types with a fixed size per block: (block elements, bytes per block); others are measured from the offsets
SIZES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8)}
NAMES = {0: "F32", 1: "F16", 30: "BF16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K", 23: "IQ4_XS", 10: "Q2_K",
         11: "Q3_K", 13: "Q5_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 29: "IQ1_M", 39: "MXFP4"}
CHUNK = 64 << 20


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def string(self):
        n = self.u64()
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, t):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t in fmt:
            s = struct.calcsize(fmt[t])
            return struct.unpack(fmt[t], self.f.read(s))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et in fmt:                       # skip numeric arrays fast
                self.f.seek(struct.calcsize(fmt[et]) * n, 1)
                return f"<array {n}>"
            vals = [self.value(et) for _ in range(n)]          # strings: read them all to move past them
            return vals if n <= 16 else f"<array {n}>"
        raise ValueError(f"unknown GGUF value type {t}")


def parse(path):
    """Header facts: kv section byte range, tensors [{name, dims, type, offset, info_pos}], alignment, data start."""
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF")
        version, nt, nkv = r.u32(), r.u64(), r.u64()
        kv_start = f.tell()
        align = 32
        kv = {}
        for _ in range(nkv):
            k = r.string()
            t = r.u32()
            v = r.value(t)
            kv[k] = v
            if k == "general.alignment":
                align = int(v)
        kv_end = f.tell()
        tensors = []
        for _ in range(nt):
            pos = f.tell()
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            typ = r.u32()
            off = r.u64()
            tensors.append({"name": name, "dims": dims, "type": typ, "offset": off, "info_pos": pos,
                            "type_pos": f.tell() - 12})
        info_end = f.tell()
        data_start = (info_end + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for j, i in enumerate(order):                # byte region of each tensor = up to the next tensor (or EOF)
        end = tensors[order[j + 1]]["offset"] if j + 1 < len(order) else size - data_start
        tensors[i]["region"] = end - tensors[i]["offset"]
    return {"path": path, "version": version, "kv_start": kv_start, "kv_end": kv_end, "info_end": info_end,
            "align": align, "data_start": data_start, "tensors": tensors, "kv": kv, "size": size, "order": order}


def nbytes(t):
    """Exact data bytes of a fixed-size type (None for block / custom types: measured from offsets instead)."""
    if t["type"] not in SIZES:
        return None
    n = 1
    for d in t["dims"]:
        n *= d
    be, bb = SIZES[t["type"]]
    return n // be * bb


def find(h, name):
    m = [t for t in h["tensors"] if t["name"] == name]
    if len(m) != 1:
        raise KeyError(f"{h['path']}: {len(m)} tensors named {name}")
    return m[0]


def copy_range(fi, fo, start, n, sha=None):
    fi.seek(start)
    while n > 0:
        b = fi.read(min(CHUNK, n))
        if not b:
            raise IOError("short read")
        fo.write(b)
        if sha is not None:
            sha.update(b)
        n -= len(b)


def sha_range(path, start, n):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        while n > 0:
            b = f.read(min(CHUNK, n))
            h.update(b)
            n -= len(b)
    return h.hexdigest()


def cmd_info(a):
    h = parse(a.file)
    print(f"{a.file}: GGUF v{h['version']}, {len(h['tensors'])} tensors, {len(h['kv'])} keys, alignment {h['align']}, "
          f"data at {h['data_start']}, {h['size']:,} B")
    types = {}
    for t in h["tensors"]:
        types[NAMES.get(t["type"], t["type"])] = types.get(NAMES.get(t["type"], t["type"]), 0) + 1
    print("types:", types)
    for name in a.tensor:
        try:
            t = find(h, name)
            print(f"  {name}: dims {t['dims']} type {NAMES.get(t['type'], t['type'])} offset {t['offset']:,} "
                  f"region {t['region']:,} B (exact {nbytes(t)})")
        except KeyError as e:
            print(" ", e)
    print("  tensor order == data order:", h["order"] == list(range(len(h["tensors"]))))


def cmd_swap(a):
    s, d = parse(a.src), parse(a.donor)
    ts, td = find(s, a.tensor), find(d, a.tensor)
    if ts["dims"] != td["dims"]:
        sys.exit(f"shape mismatch: {ts['dims']} vs {td['dims']}")
    dn = nbytes(td)
    if dn is None or dn > td["region"]:
        sys.exit(f"donor tensor type {td['type']} has no fixed size")
    al = s["align"]
    new_region = (dn + al - 1) // al * al
    # new offsets in the source's data order
    new_off, pos = {}, 0
    for i in s["order"]:
        new_off[i] = pos
        pos += new_region if s["tensors"][i]["name"] == a.tensor else s["tensors"][i]["region"]
    tmp = a.out + ".part"
    with open(a.src, "rb") as fi, open(a.donor, "rb") as fd, open(tmp, "wb") as fo:
        copy_range(fi, fo, 0, s["info_end"])                      # header + kv + tensor infos (patched below)
        fo.write(b"\0" * (s["data_start"] - s["info_end"]))
        for i in s["order"]:
            t = s["tensors"][i]
            assert fo.tell() == s["data_start"] + new_off[i]
            if t["name"] == a.tensor:
                copy_range(fd, fo, d["data_start"] + td["offset"], dn)
                fo.write(b"\0" * (new_region - dn))
            else:
                copy_range(fi, fo, s["data_start"] + t["offset"], t["region"])
        for i, t in enumerate(s["tensors"]):                    # patch types / offsets in the tensor infos
            fo.seek(t["type_pos"])
            fo.write(struct.pack("<I", td["type"] if t["name"] == a.tensor else t["type"]))
            fo.write(struct.pack("<Q", new_off[i]))
    os.replace(tmp, a.out)
    print(f"wrote {a.out}: {os.path.getsize(a.out):,} B (source {s['size']:,} B, "
          f"{os.path.getsize(a.out) - s['size']:+,} B); {a.tensor} {NAMES.get(ts['type'], ts['type'])} "
          f"{ts['region']:,} B -> {NAMES.get(td['type'], td['type'])} {dn:,} B")


def cmd_verify(a):
    s, d, o = parse(a.src), parse(a.donor), parse(a.out)
    res = {"src": a.src, "donor": a.donor, "out": a.out, "out_bytes": o["size"], "src_bytes": s["size"],
           "checks": {}}
    c = res["checks"]
    c["kv_section_identical"] = (sha_range(a.src, s["kv_start"], s["kv_end"] - s["kv_start"])
                                 == sha_range(a.out, o["kv_start"], o["kv_end"] - o["kv_start"]))
    c["header_counts_identical"] = (s["version"], len(s["tensors"]), len(s["kv"])) == \
        (o["version"], len(o["tensors"]), len(o["kv"]))
    c["names_order_shapes_identical"] = [(t["name"], t["dims"]) for t in s["tensors"]] == \
        [(t["name"], t["dims"]) for t in o["tensors"]]
    bad, n = [], 0
    for ts, to in zip(s["tensors"], o["tensors"]):
        if ts["name"] == a.tensor:
            continue
        n += 1
        if ts["type"] != to["type"] or ts["region"] != to["region"] or \
                sha_range(a.src, s["data_start"] + ts["offset"], ts["region"]) != \
                sha_range(a.out, o["data_start"] + to["offset"], to["region"]):
            bad.append(ts["name"])
    c["untouched_tensors"] = n
    c["untouched_tensors_differing"] = bad
    ts, td, to = find(s, a.tensor), find(d, a.tensor), find(o, a.tensor)
    dn = nbytes(td)
    c["swapped_type"] = NAMES.get(to["type"], to["type"])
    c["swapped_type_equals_donor"] = to["type"] == td["type"]
    c["swapped_dims"] = to["dims"]
    c["swapped_dims_equal_source_and_donor"] = to["dims"] == ts["dims"] == td["dims"]
    c["swapped_bytes"] = dn
    c["swapped_sha256"] = sha_range(a.out, o["data_start"] + to["offset"], dn)
    c["swapped_bytes_equal_donor"] = c["swapped_sha256"] == sha_range(a.donor, d["data_start"] + td["offset"], dn)
    pad = to["region"] - dn
    with open(a.out, "rb") as f:
        f.seek(o["data_start"] + to["offset"] + dn)
        c["swapped_padding_zero"] = f.read(pad) == b"\0" * pad
    c["source_tensor"] = {"type": NAMES.get(ts["type"], ts["type"]), "region_bytes": ts["region"]}
    res["ok"] = (c["kv_section_identical"] and c["header_counts_identical"] and c["names_order_shapes_identical"]
                 and not bad and c["swapped_type_equals_donor"] and c["swapped_dims_equal_source_and_donor"]
                 and c["swapped_bytes_equal_donor"] and c["swapped_padding_zero"])
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(0 if res["ok"] else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info")
    p.add_argument("file")
    p.add_argument("--tensor", nargs="*", default=["token_embd.weight", "output.weight", "token_embd_norm.weight"])
    p = sub.add_parser("swap")
    p.add_argument("src")
    p.add_argument("donor")
    p.add_argument("out")
    p.add_argument("--tensor", default="token_embd.weight")
    p = sub.add_parser("verify")
    p.add_argument("src")
    p.add_argument("donor")
    p.add_argument("out")
    p.add_argument("--tensor", default="token_embd.weight")
    p.add_argument("--json")
    a = ap.parse_args()
    {"info": cmd_info, "swap": cmd_swap, "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    main()
