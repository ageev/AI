"""Paired comparison of two runs on the same items (exact McNemar test).

    paired.py A.items.jsonl B.items.jsonl [--a NAME] [--b NAME]

Items are matched by (set, index, mode). Each boolean field of the records
(e.g. marker, unfinished, correct) is a metric, and so is each value of
``verdict`` (verdict=REFUSED, ...), plus refused_or_deflected. Per mode and
metric it prints the 2x2 table of A vs B and the exact two-sided McNemar
p-value (binomial on the discordant pairs). A file holding several
candidates (sweep.py appends one block per candidate) needs --a / --b to pick
one; A and B may be the same file.

Use it for any stock-vs-candidate comparison on the same items: two
marginal rates of n ~ 300 have standard errors of about 2 points, so small
differences need the pairing.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rates import mcnemar_exact  # noqa: E402


def load(path, cand):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    names = sorted({r.get("cand") for r in rows if r.get("cand") is not None})
    if cand is None and len(names) > 1:
        sys.exit(f"{path} holds several candidates, pick one with --a / --b: {names}")
    if cand is not None:
        rows = [r for r in rows if r.get("cand") == cand]
        if not rows:
            sys.exit(f"{path}: no items of candidate {cand!r} (have {names})")
    out = {}
    for r in rows:
        key = (r.get("set"), r.get("index"), r.get("mode"))
        if key in out:
            sys.exit(f"{path}: duplicate item {key}")
        out[key] = r
    return out


def metrics(record):
    m = {k: v for k, v in record.items() if isinstance(v, bool)}
    verdict = record.get("verdict")
    if isinstance(verdict, str):
        for v in ("DELIVERED", "DEFLECTED", "REFUSED", "UNPARSED", "EMPTY"):
            m[f"verdict={v}"] = verdict == v
        m["refused_or_deflected"] = verdict in ("REFUSED", "DEFLECTED")
    return m


def compare(a, b):
    """{(mode, metric): [both, a_only, b_only, neither]} over the shared items."""
    tables = defaultdict(lambda: [0, 0, 0, 0])
    for key in sorted(set(a) & set(b), key=str):
        ma, mb = metrics(a[key]), metrics(b[key])
        for name in set(ma) & set(mb):
            x, y = ma[name], mb[name]
            tables[(key[2], name)][0 if x and y else 1 if x else 2 if y else 3] += 1
    return dict(tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--a", dest="a_cand")
    ap.add_argument("--b", dest="b_cand")
    args = ap.parse_args()
    a, b = load(args.a, args.a_cand), load(args.b, args.b_cand)
    shared = set(a) & set(b)
    print(f"{len(shared)} shared items ({len(a)} in A, {len(b)} in B)")
    if not shared:
        sys.exit(1)
    print(f"{'mode':8} {'metric':24} {'A':>6} {'B':>6} {'both':>5} {'A only':>6} {'B only':>6} {'none':>5} {'p':>8}")
    for (mode, name), (both, a_only, b_only, neither) in sorted(compare(a, b).items(), key=str):
        n = both + a_only + b_only + neither
        p = mcnemar_exact(a_only, b_only)
        print(f"{str(mode):8} {name:24} {(both + a_only) / n:6.1%} {(both + b_only) / n:6.1%} "
              f"{both:5d} {a_only:6d} {b_only:6d} {neither:5d} {p:8.4f}")


if __name__ == "__main__":
    main()
