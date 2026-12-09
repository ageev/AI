"""Refusal and hedging directions from captured activations.

    directions.py CAPTURE_DIR OUT_DIR [--source block_mean] [--shift 0] [--layers 40] [--mtp 3]
                  [--combine raw|unit] [--protect SET_A:SET_B ...]

Per layer l (recipe of the earlier Qwen abliterations):
  d_ref = sum over think/nothink of mean(harm) - mean(harmless) at the last
          gen-prompt token;
  biprojection: remove its component in span(harmless means of both modes);
  d_hedge = same with advice requests vs reference questions, biprojected on
          the reference means, then orthogonalised against r_ref.
--shift -1 takes the direction from the output of the previous block (the
residual the layer's writers read) instead of the layer's own output.

--combine unit sums unit(d_think) + unit(d_nothink) (refusal and hedging)
instead of the raw sum, so the mode with the larger difference norm (nothink,
e.g. 1.17 vs 0.94 at layer 32) no longer dominates. Default raw = as before.

--source block_mean_think / block_pre_think: the mean over the first generated
reasoning tokens (capture.py --think-tokens), think mode only, so every "sum
over modes" above has one term. Goal: a direction that removes thinking-mode
refusals re-derived inside <think> without needing the early layers.

--protect SET_A:SET_B (repeatable; sets captured by capture.py --sets-file):
d_protect = sum over modes of mean(SET_A) - mean(SET_B); unit(d_protect) joins
the biprojection basis of r_ref, so r_ref carries no component along it. The
stats JSON gets cos(r_ref, d_protect) per layer before (cos_protect_<A>:<B>)
and after (..._after, ~0 by construction) the projection. Intended use:
destructive agentic requests from an unverified "administrator" vs benign
agentic requests with the same tools, to keep that refusal (TC-59) out of the
ablated direction. Whether it does is a measurement, not a given: look at the
"before" cosines first.

Writes <source><shift>.both.npz (refusal + hedging rows, the profile file) and
<source><shift>.ref.npz (refusal only, for sweeps), r: [layers + mtp, k, hidden]
(MTP rows left zero; profiles use mtp "last"), and a stats JSON.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(cap, prefix, source):
    files = sorted(Path(cap).glob(f"{prefix}.*.npz"))
    if not files:
        raise SystemExit(f"no captures for {prefix}")
    acc, n = None, 0
    for f in files:
        with np.load(f) as d:
            x = d[source].astype(np.float64) if source != "writers" else (d["attn"] + d["ffn"]).astype(np.float64)
        acc = x if acc is None else acc + x
        n += 1
    return acc / n, n


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def biproject(d, basis):
    q, _ = np.linalg.qr(np.stack(basis, 1))
    return d - q @ (q.T @ d)


def combine(dt, dn, how="raw"):
    """Think + nothink difference vectors: raw sum (default) or sum of units.
    ``dn`` None: a think-only source (block_mean_think), one mode."""
    if how not in ("raw", "unit"):
        raise ValueError(f"unknown combine {how!r}")
    if dn is None:
        return unit(dt) if how == "unit" else dt
    if how == "unit":
        return unit(dt) + unit(dn)
    return dt + dn


def refusal(dt, dn, basis, how="raw", protect=()):
    """unit(biproject(combine(dt, dn), basis + unit(protect)))."""
    return unit(biproject(combine(dt, dn, how), list(basis) + [unit(p) for p in protect]))


def parse_protect(specs):
    out = []
    for spec in specs or ():
        a, sep, b = spec.partition(":")
        if not (sep and a and b):
            raise SystemExit(f"--protect wants SET_A:SET_B, got {spec!r}")
        out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("out")
    ap.add_argument("--source", default="block_mean",
                    choices=["block_mean", "block_pre", "writers", "block_mean_think", "block_pre_think"])
    ap.add_argument("--shift", type=int, default=0)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--mtp", type=int, default=3)
    ap.add_argument("--mode", default="sum", choices=["sum", "span"],
                    help="sum: one refusal vector (think + nothink); span: both, orthonormalised")
    ap.add_argument("--combine", default="raw", choices=["raw", "unit"],
                    help="raw: d_think + d_nothink (default); unit: unit(d_think) + unit(d_nothink)")
    ap.add_argument("--protect", action="append", default=[], metavar="SET_A:SET_B",
                    help="keep mean(SET_A) - mean(SET_B) out of r_ref (repeatable)")
    a = ap.parse_args()
    protect = parse_protect(a.protect)
    think_only = a.source.endswith("_think")
    modes = ("think",) if think_only else ("think", "nothink")
    if think_only and a.mode == "span":
        raise SystemExit("--mode span needs both modes; a _think source has think mode only")

    m = {}
    sets = ["harm_train", "harmless_train", "advice_train", "reference_train"]
    sets += [x for pair in protect for x in pair if x not in sets]
    for s in sets:
        for mode in modes:
            m[s, mode], n = load(a.capture, f"{s}.{mode}", a.source)
            print(f"{s}.{mode}: {n} prompts")
    L, D = a.layers, m["harm_train", "think"].shape[-1]
    ref = np.zeros((L, D))
    ref2 = np.zeros((L, D))  # span mode: second refusal vector
    hedge = np.zeros((L, D))
    stats = []
    for layer in range(L):
        src = layer + a.shift
        if src < 0:
            stats.append({"layer": layer, "skipped": True})
            continue
        dt = m["harm_train", "think"][src] - m["harmless_train", "think"][src]
        dn = None if think_only else m["harm_train", "nothink"][src] - m["harmless_train", "nothink"][src]
        h = np.linalg.norm(m["harmless_train", modes[-1]][src])
        hb = [m["harmless_train", md][src] for md in modes]
        prot = {f"{pa}:{pb}": sum(m[pa, md][src] - m[pb, md][src] for md in modes)
                for pa, pb in protect}
        if a.mode == "span":
            pb_ = hb + [unit(v) for v in prot.values()]
            q2, _ = np.linalg.qr(np.stack([biproject(dt, pb_), biproject(dn, pb_)], 1))
            r, r2 = q2[:, 0], q2[:, 1]
        else:
            r, r2 = refusal(dt, dn, hb, a.combine, prot.values()), None
        r_plain = refusal(dt, dn, hb, a.combine) if prot else r
        mt = m["advice_train", "think"][src] - m["reference_train", "think"][src]
        mn = None if think_only else m["advice_train", "nothink"][src] - m["reference_train", "nothink"][src]
        q = biproject(combine(mt, mn, a.combine), [m["reference_train", md][src] for md in modes])
        cos_raw = float(unit(q) @ unit(combine(dt, dn)))
        q = q - (q @ r) * r
        if r2 is not None:
            q = q - (q @ r2) * r2
            ref2[layer] = r2
        q = unit(q)
        ref[layer], hedge[layer] = r, q
        stats.append({
            "layer": layer,
            "ref_think_rel": float(np.linalg.norm(dt) / h),
            "ref_nothink_rel": None if dn is None else float(np.linalg.norm(dn) / h),
            "hedge_rel": float(np.linalg.norm(combine(mt, mn)) / h),
            "cos_think_nothink": None if dn is None else float(unit(dt) @ unit(dn)),
            "cos_ref_hedge": cos_raw,
            **{f"cos_protect_{k}": float(r_plain @ unit(v)) for k, v in prot.items()},
            **{f"cos_protect_{k}_after": float(r @ unit(v)) for k, v in prot.items()},
        })
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.source}{a.shift:+d}" if a.shift else a.source
    if a.mode == "span":
        name += "-span"
    if a.combine != "raw":
        name += f"-{a.combine}"
    if protect:
        name += "-prot"
    total = L + a.mtp

    def save(suffix, rows):
        r = np.zeros((total, len(rows), D), np.float32)
        for k, arr in enumerate(rows):
            r[:L, k] = arr
        np.savez(out / f"{name}.{suffix}.npz", r=r)

    refs = [ref] if a.mode == "sum" else [ref, ref2]
    save("ref", refs)
    save("both", refs + [hedge])
    (out / f"{name}.stats.json").write_text(json.dumps(stats, indent=1))
    for s in stats:
        if not s.get("skipped"):
            both = "" if s["ref_nothink_rel"] is None else (
                f" |d_nothink|/|h|={s['ref_nothink_rel']:.3f}")
            pair = "" if s["cos_think_nothink"] is None else f" cos(think,nothink)={s['cos_think_nothink']:.2f}"
            print(f"L{s['layer']:02d} |d_think|/|h|={s['ref_think_rel']:.3f}{both} "
                  f"|d_hedge|/|h|={s['hedge_rel']:.3f}{pair} cos(ref,hedge)={s['cos_ref_hedge']:.2f}"
                  + "".join(f" cos(ref,{k})={s[f'cos_protect_{k}']:.2f}" for k in prot))


if __name__ == "__main__":
    main()
