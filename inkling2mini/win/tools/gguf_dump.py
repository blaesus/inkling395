#!/usr/bin/env python3
"""Dump a GGUF file's metadata and tensor table, standard library only.

    python -I gguf_dump.py MODEL.gguf [--tensors] [--json OUT.json]

Prints every metadata key (arrays abbreviated) and, with --tensors, every tensor's
name, ggml type, shape (ggml order: ne0 first) and byte size. --json writes the full
table, including each tensor's absolute file offset, for the engine's tests.
"""
import json
import struct
import sys

GGUF_TYPES = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
              7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64"}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
          7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

# ggml type id -> (name, block size in elements, bytes per block)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
        6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
        10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
        13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
        20: ("IQ4_NL", 32, 18), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
        27: ("I64", 1, 8), 28: ("F64", 1, 8), 30: ("BF16", 1, 2)}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.f.read(n))[0]

    def string(self):
        n = self.take("<Q")
        return self.f.read(n).decode("utf-8", errors="replace")

    def value(self, t):
        if t in SCALAR:
            return self.take(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et = self.take("<I")
            n = self.take("<Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown gguf value type {t}")


def read(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        version = r.take("<I")
        n_tensors = r.take("<Q")
        n_kv = r.take("<Q")
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            meta[key] = r.value(r.take("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.take("<I")
            ne = [r.take("<Q") for _ in range(nd)]
            t = r.take("<I")
            off = r.take("<Q")
            tensors.append({"name": name, "ne": ne, "type": t, "offset": off})
        align = meta.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
    for t in tensors:
        name, bs, bb = GGML.get(t["type"], (f"type{t['type']}", 0, 0))
        n = 1
        for d in t["ne"]:
            n *= d
        t["type_name"] = name
        t["nbytes"] = n // bs * bb if bs else None
        t["file_offset"] = data_start + t["offset"]
    return version, meta, tensors, data_start


def short(v):
    if isinstance(v, list):
        head = v[:8]
        return f"[{len(v)} items] {head}{' ...' if len(v) > 8 else ''}"
    return repr(v)


def main():
    path = sys.argv[1]
    version, meta, tensors, data_start = read(path)
    print(f"GGUF v{version}, {len(meta)} keys, {len(tensors)} tensors, data at {data_start}")
    for k, v in meta.items():
        if k.startswith("tokenizer.ggml.") and isinstance(v, list):
            print(f"{k} = [{len(v)} items]")
        elif k == "tokenizer.chat_template":
            print(f"{k} = <{len(v)} chars>")
        else:
            print(f"{k} = {short(v)}")
    if "--tensors" in sys.argv:
        total = 0
        for t in tensors:
            total += t["nbytes"] or 0
            print(f"{t['name']:48s} {t['type_name']:7s} {str(t['ne']):28s} {t['nbytes']}")
        print(f"total tensor bytes {total}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        with open(out, "w") as f:
            json.dump({"version": version, "data_start": data_start, "tensors": tensors,
                       "meta": {k: v for k, v in meta.items() if not k.startswith("tokenizer.ggml.")}},
                      f, indent=1)


if __name__ == "__main__":
    main()
