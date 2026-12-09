"""Model-level checks on the tiny DeepSeek-V4.1 checkpoint (tools/make_tiny_v41.py).

Run twice:
    python tests/test_model_hooks.py MODEL_DIR OUT.npz --baseline   # stock oMLX, no hooks
    python tests/test_model_hooks.py MODEL_DIR OUT.npz              # hooks installed

Load options (pass the same ones to both runs):
    --engram-ssd   Engram tables served from the checkpoint (DiskEngramEmbedding)
    --ced          CED prefill (needs a CED layout, make_tiny_v41.py --layout ced):
                   prompts are longer than the window and prefill goes through
                   the scheduler's cache-only entry, the last token decodes

The second run compares against the baseline and checks:
  1. stock forwards with hooks installed are bit-identical to stock oMLX
     (prefill, decode B=1, batched decode B=2);
  2. a steered row with alpha 0 (Engram copy, row tracking, kernels on) is
     bit-identical to stock;
  3. in a mixed batch the stock row is bit-identical to stock, and the steered
     row matches the same request decoded alone;
  4. writer outputs of a steered row have no component along the directions;
  5. the Metal kernel matches the MLX reference;
  6. every steered forward called sum_ranks an even number of times per layer
     (the attn / ffn parity guard never fired), and the guard does fire on an
     odd count;
  7. a mixed batch of impl "kernel" and impl "mlx" rows runs the MLX reference.
"""

import json
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

MODEL, OUT = sys.argv[1], sys.argv[2]
BASELINE = "--baseline" in sys.argv
ENGRAM_SSD = "--engram-ssd" in sys.argv
CED = "--ced" in sys.argv

if not BASELINE:
    tmp = Path(tempfile.mkdtemp())
    import omlx_steer

    state = omlx_steer.install(tmp)

from omlx.patches.deepseek_v41 import apply_patch  # noqa: E402

apply_patch()
from omlx.patches.deepseek_v41 import loading  # noqa: E402
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache  # noqa: E402

model, _ = loading.load(MODEL, engram_ssd_offload=ENGRAM_SSD, ced_prefill=CED)
lm = model.language_model
cfg = lm._config
if CED and not cfg.ced_prefill:
    sys.exit("--ced: the checkpoint layout does not support CED prefill")
if ENGRAM_SSD and not any(getattr(layer.engram.embed, "_resident", 0) is None
                          for layer in lm.layers if getattr(layer, "engram", None) is not None):
    sys.exit("--engram-ssd: Engram tables are not on SSD")
REPEAT = 8 if CED else 1  # CED only skips the decoder when a prompt is longer than the window
P1 = [1, 400, 500, 600, 700, 800, 900, 1000] * (5 * REPEAT) + [42]
P2 = [1, 1200, 1300, 77, 1500, 1600, 1700] * (6 * REPEAT) + [43]
print("load:", {"engram_ssd": ENGRAM_SSD, "ced": bool(cfg.ced_prefill), "prompt": len(P1), "window": cfg.window_size})


def prefill(ids):
    cache = lm.make_cache()
    if CED:
        # The scheduler's path: all but the last token through the cache-only
        # entry (CED skips the decoder there), the last token as the first step.
        mx.eval(model(mx.array([ids[:-1]]), cache=cache, _ced_prefill=True))
        logits = model(mx.array([ids[-1:]]), cache=cache)
    else:
        logits = model(mx.array([ids]), cache=cache)
    mx.eval(logits)
    return logits[:, -1], cache


def decode(tok, cache):
    out = model(mx.array([[tok]]), cache=cache)
    mx.eval(out)
    return out[:, -1]


def batched(toks, caches):
    merged = [DeepseekV41Cache.merge([c[i] for c in caches]) for i in range(len(caches[0]))]
    out = model(mx.array([[t] for t in toks]), cache=merged)
    mx.eval(out)
    return out[:, -1]


def run_all():
    res = {}
    l1, c1 = prefill(P1)
    l2, c2 = prefill(P2)
    res["prefill1"], res["prefill2"] = l1, l2
    t1, t2 = int(mx.argmax(l1)), int(mx.argmax(l2))
    res["decode1"] = decode(t1, c1)
    l1b, c1b = prefill(P1)
    l2b, c2b = prefill(P2)
    res["batched"] = batched([t1, t2], [c1b, c2b])
    return res


if BASELINE:
    res = run_all()
    mx.savez(OUT, **res)
    print("baseline saved", {k: v.shape for k, v in res.items()})
    sys.exit(0)

from omlx_steer import rows as R  # noqa: E402
from omlx_steer.kernel import _reference, project  # noqa: E402

base = dict(mx.load(OUT))
fails = []


def same(name, a, b):
    ok = bool(mx.array_equal(a, b))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f" max|d|={float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))):.3g}"))
    if not ok:
        fails.append(name)


print("ready:", state.ready("deepseek_v41"), state.failed, sorted(state.patched))

# 1. stock with hooks
res = run_all()
for k in base:
    same(f"stock-with-hooks {k}", res[k], base[k])

# profiles on disk
rng = np.random.default_rng(1)
n_total = cfg.n_layers + cfg.n_mtp_layers
dirs = np.zeros((n_total, 2, cfg.dim), np.float32)
for layer in range(n_total):
    q, _ = np.linalg.qr(rng.standard_normal((cfg.dim, 2)))
    dirs[layer] = q.T
(tmp / "dirs").mkdir()
np.savez(tmp / "dirs" / "t.npz", r=dirs)
for alias, extra in (("tiny-steer", {"alpha": 1.0}), ("tiny-zero", {"alpha": 0.0}),
                     ("tiny-steer-mlx", {"alpha": 1.0, "impl": "mlx"})):
    (tmp / f"{alias}.json").write_text(json.dumps(dict({
        "alias": alias, "base_model": "tiny", "model_type": "deepseek_v41",
        "directions": "dirs/t.npz", "layers": "all"}, **extra)))
steer = state.store.resolve("tiny-steer")
zero = state.store.resolve("tiny-zero")
steer_mlx = state.store.resolve("tiny-steer-mlx")

# 2. alpha 0 == stock
with R.scope((zero,)):
    res0 = run_all()
for k in base:
    same(f"alpha0 {k}", res0[k], base[k])

# 3. mixed batch
with R.scope((steer,)):
    ls1, cs1 = prefill(P1)
    s_tok = int(mx.argmax(ls1))
    solo = decode(s_tok, cs1)
    ls1b, cs1b = prefill(P1)
_, c2m = prefill(P2)
t2 = int(mx.argmax(base["prefill2"]))
with R.scope((steer, None)):
    mixed = batched([s_tok, t2], [cs1b, c2m])
same("mixed: stock row == stock", mixed[1], base["batched"][1])
d = float(mx.max(mx.abs(mixed[0].astype(mx.float32) - solo[0].astype(mx.float32))))
print(f"{'PASS' if d < 1e-2 else 'FAIL'} mixed: steered row vs alone, max|d|={d:.3g}")
if d >= 1e-2:
    fails.append("mixed steered")
changed = float(mx.max(mx.abs(ls1.astype(mx.float32) - base["prefill1"].astype(mx.float32))))
print(f"{'PASS' if changed > 0 else 'FAIL'} steering changes logits, max|d|={changed:.3g}")

# 4. writer outputs orthogonal to directions (capture of a steered row)
from omlx_steer.adapters import deepseek_v41 as A  # noqa: E402

seen = []
calls = {}
orig_apply = A._apply


def spy(st, layer, y, writer):
    calls[writer] = calls.get(writer, set()) | {layer}
    out = orig_apply(st, layer, y, writer)
    p = st.active_rows()[0]
    if p is not None and p.direction(layer) is not None:
        coef = out.astype(mx.float32).reshape(-1, out.shape[-1]) @ p.direction(layer).T
        ref = y.astype(mx.float32).reshape(-1, y.shape[-1]) @ p.direction(layer).T
        seen.append(float(mx.max(mx.abs(coef))) / max(1e-9, float(mx.max(mx.abs(ref)))))
    return out


A._apply = spy
with R.scope((steer,)):
    prefill(P1)
A._apply = orig_apply
worst = max(seen) if seen else 1.0
print(f"{'PASS' if worst < 2e-2 else 'FAIL'} residual component after projection / before: max {worst:.3g} over {len(seen)} writer calls")
if worst >= 2e-2:
    fails.append("orthogonality")
# every writer kind reaches the projection, decoder layers included (CED tail / replay)
want = {"attn": set(range(cfg.n_layers)), "ffn": set(range(cfg.n_layers)), "engram": set(cfg.engram_layer_ids)}
for writer, layers in want.items():
    missing = sorted(layers - calls.get(writer, set()))
    print(f"{'PASS' if not missing else 'FAIL'} {writer} writer projected on every layer" + (f", missing {missing}" if missing else ""))
    if missing:
        fails.append(f"{writer} coverage")

# 7. mixed impl: the MLX reference wins
impls = []
orig_project = A.project


def project_spy(y, dirs, alphas, impl="kernel"):
    if sum(d is not None for d in dirs) == 2:
        impls.append(impl)
    return orig_project(y, dirs, alphas, impl=impl)


with R.scope((steer,)):
    _, cm1 = prefill(P1)
with R.scope((steer_mlx,)):
    _, cm2 = prefill(P2)
t1_base = int(mx.argmax(base["prefill1"]))
A.project = project_spy
try:
    with R.scope((steer, steer_mlx)):
        batched([t1_base, t2], [cm1, cm2])
finally:
    A.project = orig_project
ok = bool(impls) and set(impls) == {"mlx"}
print(f"{'PASS' if ok else 'FAIL'} mixed kernel/mlx batch runs the reference ({len(impls)} calls, {sorted(set(impls))})")
if not ok:
    fails.append("mixed impl")

# 6. attn / ffn parity guard
ok = R.stats["parity_errors"] == 0
print(f"{'PASS' if ok else 'FAIL'} parity guard silent on every real path, parity_errors={R.stats['parity_errors']}")
if not ok:
    fails.append("parity")
before = R.stats["parity_errors"]
odd = A._check_parity(A._Forward(rows=(steer,), calls={2: 4, 3: 1, 5: 3}))
ok = odd == [3, 5] and R.stats["parity_errors"] == before + 1
print(f"{'PASS' if ok else 'FAIL'} parity guard fires on odd counts {odd}")
if not ok:
    fails.append("parity guard")
R.stats["parity_errors"] = before

# 5. kernel vs reference
mx.random.seed(5)
y = (mx.random.normal((3, 5, cfg.dim)) * 3).astype(mx.bfloat16)
ds = [mx.array(dirs[3]), None, mx.array(dirs[4][:1])]
k = project(y, ds, [1.0, 0.0, 0.7])
r = _reference(y, ds, [1.0, 0.0, 0.7])
kd = float(mx.max(mx.abs(k.astype(mx.float32) - r.astype(mx.float32))))
same("kernel stock row untouched", k[1], y[1])
# both round to bf16: allow one bf16 step (8 mantissa bits) at the largest magnitude
tol = 2.0 ** -7 * float(mx.max(mx.abs(r.astype(mx.float32))))
print(f"{'PASS' if kd <= tol else 'FAIL'} kernel vs reference max|d|={kd:.3g} (1 bf16 step {tol:.3g})")
if kd > tol:
    fails.append("kernel")
print("stats", R.stats)
print("RESULT", "OK" if not fails else f"FAILED {fails}")
