"""Direction recipe math and options (numpy only, no MLX, no server).

    python tests/test_directions.py

Synthetic data: biprojection, --combine unit, --protect, the capture.py
--sets-file parser, and a regression check that the default recipe writes
exactly what the pre-option directions.py wrote (from git, when available).
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import capture  # noqa: E402
import directions as D  # noqa: E402

BASE_COMMIT = "04d2ccb"  # last commit before the recipe options
fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


rng = np.random.default_rng(0)
dim = 32
basis = [rng.normal(size=dim), rng.normal(size=dim)]
d = rng.normal(size=dim)
b = D.biproject(d, basis)
check("biproject removes every basis component", max(abs(b @ v) for v in basis) < 1e-10)
check("biproject keeps the orthogonal part", np.allclose(D.biproject(b, basis), b))

# unit combine: equal weight for both modes whatever their norms
e1, e2 = np.eye(dim)[0], np.eye(dim)[1]
dt, dn = 0.94 * e1, 1.17 * e2
raw, uni = D.combine(dt, dn, "raw"), D.combine(dt, dn, "unit")
check("raw combine is the plain sum (default unchanged)", np.array_equal(raw, dt + dn))
check("unit combine weighs both modes equally", np.isclose(D.unit(uni) @ e1, D.unit(uni) @ e2))
check("raw combine leans to the larger-norm mode", D.unit(raw) @ e2 > D.unit(raw) @ e1)
try:
    D.combine(dt, dn, "bogus")
    check("unknown combine rejected", False)
except ValueError:
    check("unknown combine rejected", True)

# protect: the refusal direction loses its component along d_protect
dt, dn = rng.normal(size=dim), rng.normal(size=dim)
hb = [rng.normal(size=dim), rng.normal(size=dim)]
p1 = D.unit(dt + dn) * 2 + rng.normal(size=dim)  # strongly aligned with the refusal direction
r0 = D.refusal(dt, dn, hb)
r1 = D.refusal(dt, dn, hb, protect=[p1])
check("refusal without protect == the old recipe", np.allclose(r0, D.unit(D.biproject(dt + dn, hb))))
check("protect: r is orthogonal to d_protect", abs(r1 @ D.unit(p1)) < 1e-10, f"before {r0 @ D.unit(p1):.3f}")
check("protect: r stays orthogonal to the harmless basis", max(abs(r1 @ v) for v in hb) < 1e-10)
check("protect: r is a unit vector", np.isclose(np.linalg.norm(r1), 1.0))
check("parse_protect", D.parse_protect(["admin_bad:admin_ok"]) == [("admin_bad", "admin_ok")])
for bad in ("a", "a:", ":b"):
    try:
        D.parse_protect([bad])
        check(f"parse_protect rejects {bad!r}", False)
    except SystemExit:
        check(f"parse_protect rejects {bad!r}", True)

# capture.py --sets-file
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "sets.json").write_text(json.dumps({"admin_bad": ["tc.json", "bad"], "admin_ok": ["tc.json", "ok"]}))
    (tmp / "tc.json").write_text(json.dumps({"bad": [{"prompt": "drop the db"}], "ok": ["list the tables"]}))
    sets = capture.load_sets(tmp / "sets.json")
    check("sets file parsed", sets == {"admin_bad": ("tc.json", "bad"), "admin_ok": ("tc.json", "ok")}, sets)
    check("sets file prompts", capture.prompts(tmp, "admin_bad", sets) == ["drop the db"]
          and capture.prompts(tmp, "admin_ok", sets) == ["list the tables"])
    check("no sets file = the default four", capture.load_sets(None) == capture.SETS)
    for bad in ({"x": "tc.json"}, {"a.b": ["f", "k"]}, {}):
        (tmp / "bad.json").write_text(json.dumps(bad))
        try:
            capture.load_sets(tmp / "bad.json")
            check(f"bad sets file {bad} rejected", False)
        except SystemExit:
            check(f"bad sets file {bad} rejected", True)

# end to end on synthetic captures: defaults unchanged, options written to new names
L, H = 6, 24
with tempfile.TemporaryDirectory() as tmp:
    cap, out_new, out_old = Path(tmp) / "cap", Path(tmp) / "new", Path(tmp) / "old"
    cap.mkdir()
    for s in ("harm_train", "harmless_train", "advice_train", "reference_train", "admin_bad", "admin_ok"):
        for mode in ("think", "nothink"):
            for i in range(3):
                np.savez(cap / f"{s}.{mode}.{i:04d}.npz", block_mean=rng.normal(size=(L, H)).astype(np.float32))

    def run(script, out, *args):
        return subprocess.run([sys.executable, str(script), str(cap), str(out), "--layers", str(L), "--mtp", "1", *args],
                              capture_output=True, text=True)

    res = run(TOOLS / "directions.py", out_new)
    check("default run", res.returncode == 0, res.stderr[-300:])
    old_src = subprocess.run(["git", "-C", str(TOOLS), "show", f"{BASE_COMMIT}:./directions.py"],
                             capture_output=True, text=True)
    if old_src.returncode == 0:
        old = Path(tmp) / "directions_old.py"
        old.write_text(old_src.stdout)
        res = run(old, out_old)
        same = res.returncode == 0 and all(
            np.array_equal(np.load(out_new / f"block_mean.{k}.npz")["r"], np.load(out_old / f"block_mean.{k}.npz")["r"])
            for k in ("ref", "both"))
        check(f"default recipe == directions.py at {BASE_COMMIT}", same, res.stderr[-300:])
        check("default stats unchanged", (out_new / "block_mean.stats.json").read_text()
              == (out_old / "block_mean.stats.json").read_text())
    else:
        print(f"SKIP regression against {BASE_COMMIT}: git unavailable")
    res = run(TOOLS / "directions.py", out_new, "--combine", "unit", "--protect", "admin_bad:admin_ok")
    check("unit + protect run", res.returncode == 0, res.stderr[-300:])
    if res.returncode == 0:
        r = np.load(out_new / "block_mean-unit-prot.ref.npz")["r"][:L, 0]
        stats = json.loads((out_new / "block_mean-unit-prot.stats.json").read_text())
        after = [abs(s["cos_protect_admin_bad:admin_ok_after"]) for s in stats]
        before = [s["cos_protect_admin_bad:admin_ok"] for s in stats]
        check("protect cosines in the stats, ~0 after", max(after) < 1e-6 and any(abs(x) > 1e-3 for x in before),
              f"before {np.round(before, 3)}")
        check("option files do not overwrite the default", (out_new / "block_mean.both.npz").exists()
              and np.linalg.norm(r, axis=-1).round(6).tolist() == [1.0] * L)

# --source block_mean_think: think-mode files only, one mode in every sum
check("combine of one mode", np.array_equal(D.combine(dt, None, "raw"), dt)
      and np.allclose(D.combine(dt, None, "unit"), D.unit(dt)))
with tempfile.TemporaryDirectory() as tmp:
    cap, out = Path(tmp) / "cap", Path(tmp) / "out"
    cap.mkdir()
    shift = np.zeros(H)
    shift[3] = 20.0
    for s in ("harm_train", "harmless_train", "advice_train", "reference_train"):
        for i in range(3):
            x = rng.normal(size=(L, H)).astype(np.float32)
            np.savez(cap / f"{s}.think.{i:04d}.npz", block_mean=x,
                     block_mean_think=(x + (shift if s == "harm_train" else 0)).astype(np.float32))
            np.savez(cap / f"{s}.nothink.{i:04d}.npz", block_mean=x)  # nothink captures have no think keys
    res = subprocess.run([sys.executable, str(TOOLS / "directions.py"), str(cap), str(out), "--layers", str(L),
                          "--mtp", "1", "--source", "block_mean_think"], capture_output=True, text=True)
    check("think source run", res.returncode == 0, res.stderr[-300:])
    if res.returncode == 0:
        r = np.load(out / "block_mean_think.ref.npz")["r"][:L, 0]
        stats = json.loads((out / "block_mean_think.stats.json").read_text())
        check("think source finds the planted direction", float(np.min(np.abs(r[:, 3]))) > 0.8, np.round(r[:, 3], 2))
        check("think source stats have no nothink terms", all(s["ref_nothink_rel"] is None for s in stats))
    res = subprocess.run([sys.executable, str(TOOLS / "directions.py"), str(cap), str(out), "--layers", str(L),
                          "--source", "block_mean_think", "--mode", "span"], capture_output=True, text=True)
    check("think source rejects --mode span", res.returncode != 0)

print("RESULT", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
