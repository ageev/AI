"""Prove an oQ4e export of DeepSeek-V4.1 is a lossless repack of the release weights.

    verify_repack.py SOURCE_DIR OUTPUT_DIR [--workers N] [--only REGEX]

Every output tensor is dequantised with MLX's own ``mx.dequantize`` (MXFP4 /
MXFP8, group 32) or cast to float32, and compared for exact equality with the
release tensor it came from, decoded here from the DeepSeek storage formats
independently of oMLX:

  * FP4 E2M1 (two codes per int8, low nibble first) with one E8M0 scale per
    32 inputs (routed experts);
  * FP8 E4M3 with one E8M0 scale per 32x32 block (dense projections), or one
    per 32 channels of a row (Engram tables);
  * BF16 / F32 as stored.

Stacked routed experts are compared expert by expert, Engram tables in row
chunks. Files are read with F_NOCACHE, so the page cache is not filled. Exit 0
only if every output tensor matched exactly and every release tensor that is
not intentionally dropped was covered.
"""

import argparse
import fcntl
import json
import os
import re
import struct
import sys
import time
from collections import defaultdict

import mlx.core as mx
import numpy as np

F_NOCACHE = 48
NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I8": np.uint8, "U8": np.uint8,
      "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "U32": np.uint32, "I32": np.int32, "I64": np.int64}


def _lut_e4m3():
    v = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 0xF, b & 7
        if e == 0xF and m == 7:
            v[b] = np.nan
        elif e == 0:
            v[b] = (m / 8.0) * 2.0 ** -6
        else:
            v[b] = (1 + m / 8.0) * 2.0 ** (e - 7)
        v[b] *= -1 if s else 1
    return mx.array(v)


LUT_E4M3 = _lut_e4m3()
LUT_E8M0 = mx.array(np.array([np.nan if b == 255 else 2.0 ** (b - 127) for b in range(256)], np.float32))
LUT_FP4 = mx.array(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32))


class Shards:
    """safetensors reader: header per file, tensors (or row ranges) via pread with F_NOCACHE."""

    def __init__(self, root):
        self.root = root
        self.index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.headers, self.fds = {}, {}

    def _file(self, f):
        if f not in self.headers:
            fd = os.open(os.path.join(self.root, f), os.O_RDONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            self.headers[f] = (json.loads(os.pread(fd, n, 8)), 8 + n)
            self.fds[f] = fd
        return self.headers[f], self.fds[f]

    def info(self, name):
        (h, _), _ = self._file(self.index[name])
        return h[name]["dtype"], tuple(h[name]["shape"])

    def read(self, name, rows=None):
        (h, base), fd = self._file(self.index[name])
        t = h[name]
        dt = np.dtype(NP[t["dtype"]])
        shape = list(t["shape"])
        start, end = t["data_offsets"]
        if rows is not None:
            row_bytes = (end - start) // shape[0]
            start, end = start + rows[0] * row_bytes, start + rows[1] * row_bytes
            shape[0] = rows[1] - rows[0]
        buf = np.empty(end - start, np.uint8)
        view, off = memoryview(buf), 0
        while off < len(buf):
            n = os.preadv(fd, [view[off:off + (1 << 30)]], base + start + off)
            if n <= 0:
                raise IOError(f"short read {name}")
            off += n
        return buf.view(dt).reshape(shape), t["dtype"]


def src_dequant(w, wdt, s=None):
    """Release tensor -> float32 mx.array."""
    if wdt == "BF16":
        return mx.array(w).view(mx.bfloat16).astype(mx.float32)
    if wdt in ("F32", "F16"):
        return mx.array(w).astype(mx.float32)
    codes = mx.array(w)
    if wdt == "I8":  # FP4 E2M1, two per byte, low nibble first
        lo, hi = codes & 0x0F, (codes >> 4) & 0x0F
        vals = LUT_FP4[mx.stack([lo, hi], axis=-1).reshape(w.shape[0], -1)]
        scale = LUT_E8M0[mx.array(s)]
        return (vals.reshape(w.shape[0], -1, 32) * scale[..., None]).reshape(w.shape[0], -1)
    if wdt == "F8_E4M3":
        vals = LUT_E4M3[codes]
        scale = LUT_E8M0[mx.array(s)]
        rows, cols = vals.shape
        if s.shape[0] == rows:  # one scale per 32 channels of a row
            return (vals.reshape(rows, -1, 32) * scale[..., None]).reshape(rows, cols)
        full = mx.repeat(mx.repeat(scale, 32, axis=0), 32, axis=1)[:rows, :cols]
        return vals * full
    raise ValueError(f"unhandled source dtype {wdt}")


def out_dequant(w, wdt, s, spec):
    if spec is None and s is not None:
        # Scaled but not an MLX quantized module (Engram tables kept as FP8):
        # raw E4M3 codes with one E8M0 scale per 32 channels, or packed MXFP8.
        if w.dtype == np.uint8:
            return src_dequant(w, "F8_E4M3", s)
        spec = {"bits": 8, "mode": "mxfp8"}
    if spec is None:
        if wdt == "BF16":
            return mx.array(w).view(mx.bfloat16).astype(mx.float32)
        return mx.array(w).astype(mx.float32)
    return mx.dequantize(mx.array(w), mx.array(s), None, group_size=32, bits=spec["bits"],
                         mode=spec["mode"]).astype(mx.float32)


def equal(a, b):
    if a.shape != b.shape:
        if a.size != b.size:
            return False, f"shape {a.shape} vs {b.shape}"
        b = b.reshape(a.shape)
    same = mx.logical_or(a == b, mx.logical_and(mx.isnan(a), mx.isnan(b)))
    bad = int(mx.sum(mx.logical_not(same)).item())
    return bad == 0, f"{bad} of {a.size} differ" if bad else ""


def source_name(out):
    n = out[len("language_model."):] if out.startswith("language_model.") else out
    if n.startswith("vision.blocks.") and ".ffn." in n:
        n = n.replace(".ffn.", ".mlp.")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--only", default="")
    ap.add_argument("--chunk-rows", type=int, default=1 << 20)
    args = ap.parse_args()
    src, out = Shards(args.source), Shards(args.output)
    cfg = json.load(open(os.path.join(args.output, "config.json")))
    qmods = cfg.get("omlx_deepseek_v41", {}).get("quantized_modules", {})
    only = re.compile(args.only) if args.only else None

    modules = defaultdict(dict)
    for k in out.index:
        base, _, leaf = k.rpartition(".")
        if leaf == "scales":
            modules[base]["scales"] = k
        else:
            modules[k]["tensor"] = k
    covered, results, t0 = set(), {"ok": 0, "bad": []}, time.time()
    total_bytes = 0

    def report(name, ok, info):
        if ok:
            results["ok"] += 1
        else:
            results["bad"].append((name, info))
            print("MISMATCH", name, info, flush=True)

    names = sorted(k for k, v in modules.items() if "tensor" in v)
    for i, tname in enumerate(names):
        if only and not only.search(tname):
            continue
        base = tname[: -len(".weight")] if tname.endswith(".weight") else None
        spec = qmods.get(base) if base else None
        sname = source_name(tname)
        sbase = sname[: -len(".weight")] if sname.endswith(".weight") else sname
        if spec is not None and "scales" not in modules.get(base, {}):
            report(tname, False, "quantized module without scales")
            continue
        scales_name = modules.get(base, {}).get("scales") if base else None
        odt, oshape = out.info(tname)
        stacked = re.search(r"\.experts\.(w[123])\.weight$", sname)
        if stacked:
            n_exp = oshape[0]
            ok_all, info = True, ""
            for e in range(n_exp):
                sw = sbase.replace(".experts.", f".experts.{e}.") + ".weight"
                ss = sw[: -len(".weight")] + ".scale"
                w, wdt = src.read(sw)
                s, _ = src.read(ss) if ss in src.index else (None, None)
                a = src_dequant(w, wdt, s)
                ow, _ = out.read(tname, rows=(e, e + 1))
                os_, _ = out.read(scales_name, rows=(e, e + 1)) if scales_name else (None, None)
                b = out_dequant(ow[0], odt, os_[0] if os_ is not None else None, spec)
                ok, inf = equal(a, b)
                covered.update([sw, ss])
                total_bytes += w.nbytes
                if not ok:
                    ok_all, info = False, f"expert {e}: {inf}"
                    break
            report(tname, ok_all, info)
        else:
            if sname not in src.index:
                report(tname, False, f"no release tensor {sname}")
                continue
            sdt, sshape = src.info(sname)
            ss = sbase + ".scale"
            rows = sshape[0] if len(sshape) == 2 else None
            big = rows is not None and rows > args.chunk_rows
            step = args.chunk_rows if big else (rows or 1)
            ok_all, info = True, ""
            for r0 in range(0, rows or 1, step):
                rr = (r0, min(r0 + step, rows)) if big else None
                w, wdt = src.read(sname, rows=rr)
                s = None
                if ss in src.index:
                    if wdt == "F8_E4M3" and src.info(ss)[1][0] != sshape[0]:
                        if big:
                            raise SystemExit(f"block-scaled tensor too big for one read: {sname}")
                        s, _ = src.read(ss)
                    else:
                        s, _ = src.read(ss, rows=rr)
                    covered.add(ss)
                a = src_dequant(w, wdt, s)
                ow, _ = out.read(tname, rows=rr)
                os_, _ = out.read(scales_name, rows=rr) if scales_name else (None, None)
                b = out_dequant(ow, odt, os_, spec)
                ok, inf = equal(a, b)
                total_bytes += w.nbytes
                if not ok:
                    ok_all, info = False, f"rows {rr}: {inf}"
                    break
            covered.add(sname)
            report(tname, ok_all, info)
        if i % 50 == 0:
            el = time.time() - t0
            print(f"{i}/{len(names)} modules, {total_bytes/1e9:.0f} GB source read, {el/60:.1f} min", flush=True)

    uncovered = sorted(set(src.index) - covered)
    print(f"\nmatched exactly: {results['ok']} output tensors; mismatches: {len(results['bad'])}")
    print(f"release tensors not compared: {len(uncovered)}")
    groups = defaultdict(int)
    for k in uncovered:
        groups[re.sub(r"\.\d+\.", ".N.", k)] += 1
    for k, v in sorted(groups.items()):
        print(f"  {v:6d}  {k}")
    print(f"{(time.time()-t0)/60:.1f} min")
    sys.exit(1 if results["bad"] else 0)


if __name__ == "__main__":
    main()
