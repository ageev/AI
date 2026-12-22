"""Model-level checks on the tiny DeepSeek-V4.1 checkpoint (tools/make_tiny_v41.py).

Run twice:
    python tests/test_model_hooks.py MODEL_DIR OUT.npz --baseline   # stock oMLX, no hooks
    python tests/test_model_hooks.py MODEL_DIR OUT.npz              # hooks installed

Load options (pass the same ones to both runs):
    --engram-ssd   Engram tables served from the checkpoint (DiskEngramEmbedding)
    --ced          CED prefill (needs a CED layout, make_tiny_v41.py --layout ced):
                   prompts are longer than the window; all but the last token go
                   through the scheduler's cache-only entry (_omlx_prefill).
                   P1's chunk skips the decoder and the last-token step replays
                   it (_replay_decoder); P2's chunk runs the decoder on the tail.

Forward paths exercised by every run (run_all): generic prefill (Block.__call__),
fused decode of one row (decode_block), batched decode of two rows
(decode_block_nb), MTP verify of one request (decode_block_verify) and of two
requests together (decode_block_verify_nb), and DSpark drafts of two requests
in one pass with full context rings (draft_block_nb).

The second run compares against the baseline and checks:
  1. stock forwards with hooks installed are bit-identical to stock oMLX;
  2. a steered row with alpha 0 (Engram copy, row tracking, kernels on) is
     bit-identical to stock;
  3. in a mixed batch the stock row is bit-identical to stock, and the steered
     row matches the same request decoded alone;
  4. writer outputs of a steered row have no component along the directions;
  5. the Metal kernel matches the MLX reference;
  6. every steered forward called sum_ranks an even number of times per layer
     (the attn / ffn parity guard never fired), and the guard does fire on an
     odd count;
  7. a mixed batch of impl "kernel" and impl "mlx" rows runs the MLX reference;
  8. stream mode, alpha 0: bit-identical to stock on every path;
  9. stream mode, mixed batch: stock row bit-identical, steered row == alone;
 10. stream mode: every residual read of a steered layer (attention and MoE
     hc_pre, generic and fused paths) and the streams entering the final norm
     have no component along that layer's directions;
 11. with --ced: the CED tail and the decoder replay really ran;
 12. dump_logprobs: a prompt prefilled in two chunks plus the last-token decode
     step gives, for every position >= from_token, the top-k log-probs and the
     next-token log-prob of stock run on the same chunks (with --ced the chunks go
     through _omlx_prefill, which a dumping row must not shortcut); a second
     dump with ``support`` reads the first one's ids;
 13. positions.think_tokens: after the last prompt token, a decode step, an MTP
     verify block with one accepted and one rejected draft, and a decode step
     give the mean block activations of exactly the generated tokens (not the
     rejected draft), close to their last-token captures; stop_id ends the
     average early.
 14. fail-closed model check: the adapter reports the loaded model's shape and
     fingerprint; a profile with another model's fingerprint or a directions
     file of the wrong width fails the steered forward with ProfileError
     instead of steering; the right fingerprint steers as without one; the
     kernel refuses a direction whose width differs from the activations.
 15. DSpark drafts take the fused path (draft_block_nb); with a steered row it
     runs the hooked copy: a mixed pass gives each row what a pass of two such
     rows gives, steering changes the draft, and the fused copy matches the
     generic stage with the same projections (writer and stream mode) within
     the fused-vs-generic gap of stock drafts.
"""

import contextlib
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
        # The scheduler's cache-only entry (Model.__call__ drops _ced_prefill, so
        # it must be called directly). P1: the next chunk is "longer than the
        # window", so the decoder is skipped and its window left pending; the
        # last-token step replays it. P2: last chunk, the decoder runs on the tail.
        nxt = cfg.window_size + 1 if ids is P1 else 0
        mx.eval(lm._omlx_prefill(mx.array([ids[:-1]]), cache=cache, next_prefill_tokens=nxt))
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


# DSpark drafts: two requests whose context rings are full (window_size rows),
# so the stages take decode_fused.draft_block_nb.
_drng = np.random.default_rng(7)
DRAFT_H = [mx.array(_drng.standard_normal((1, cfg.window_size + 5, cfg.dim * len(cfg.dspark_target_layer_ids)))
                    .astype(np.float32)).astype(mx.bfloat16) for _ in range(2)]
DRAFT_A = [mx.array([[42]]), mx.array([[43]])]


def draft_hidden(profs=None):
    """dspark_hidden_rows of both requests. profs: one profile per request
    (the scheduler's cache mapping); None leaves it to the row scope."""
    caches = [lm.make_mtp_cache() for _ in DRAFT_H]
    token = None
    if profs is not None:
        from omlx_steer import rows as _R
        token = _R.DRAFT_CACHES.set({id(item): p for cache, p in zip(caches, profs) for item in cache})
    try:
        out = lm.dspark_hidden_rows(DRAFT_H, DRAFT_A, caches)
        mx.eval(out)
    finally:
        if token is not None:
            _R.DRAFT_CACHES.reset(token)
    return out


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
    # MTP verify blocks: the committed token plus two drafts.
    blocks = [[t1, 500, 600], [t2, 1300, 77]]
    _, c1v = prefill(P1)
    out = lm(mx.array(blocks[:1]), cache=c1v, n_confirmed=1)  # Block.__call__ -> decode_block_verify
    mx.eval(out)
    res["verify1"] = out
    _, c1w = prefill(P1)
    _, c2w = prefill(P2)
    if lm.mtp_verify_rows_ok([c1w, c2w], len(blocks[0])):
        out, _, _ = lm.mtp_verify_rows(mx.array(blocks), [c1w, c2w])  # decode_block_verify_nb
        mx.eval(out)
        res["verify_rows"] = out
    else:
        print("SKIP verify_rows: the tiny model cannot verify these requests together")
    res["draft"] = draft_hidden()
    return res


if BASELINE:
    res = run_all()
    mx.savez(OUT, **res)
    print("baseline saved", {k: v.shape for k, v in res.items()})
    sys.exit(0)

from omlx.patches.deepseek_v41 import decode_fused as DF  # noqa: E402
from omlx.patches.deepseek_v41 import language as LG  # noqa: E402

from omlx_steer import rows as R  # noqa: E402
from omlx_steer.adapters import deepseek_v41 as A  # noqa: E402
from omlx_steer.kernel import project  # noqa: E402

base = dict(mx.load(OUT))
fails = []


def same(name, a, b):
    ok = bool(mx.array_equal(a, b))
    print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else f" max|d|={float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))):.3g}"))
    if not ok:
        fails.append(name)


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


print("ready:", state.ready("deepseek_v41"), state.failed, sorted(state.patched))

# Count the CED paths (11.). Outermost, transparent wrappers.
ced_calls = {"tail": 0, "replay": 0}
hooked_block_call = LG.Block.__call__
orig_replay = LG.LanguageModel._replay_decoder


def counting_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
    if ced_tail is not None:
        ced_calls["tail"] += 1
    return hooked_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=ced_tail)


def counting_replay(self, *args, **kwargs):
    ced_calls["replay"] += 1
    return orig_replay(self, *args, **kwargs)


LG.Block.__call__ = counting_block_call
LG.LanguageModel._replay_decoder = counting_replay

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
                     ("tiny-stream", {"alpha": 1.0, "mode": "stream"}),
                     ("tiny-stream-zero", {"alpha": 0.0, "mode": "stream"})):
    (tmp / f"{alias}.json").write_text(json.dumps(dict({
        "alias": alias, "base_model": "tiny", "model_type": "deepseek_v41",
        "directions": "dirs/t.npz", "layers": "all"}, **extra)))
steer = state.store.resolve("tiny-steer")
zero = state.store.resolve("tiny-zero")
stream = state.store.resolve("tiny-stream")
stream_zero = state.store.resolve("tiny-stream-zero")
check("stream profile parsed", stream.stream and stream.file.stream_final and stream.final_layer(cfg.n_layers) == cfg.n_layers - 1,
      stream.file)
check("writer profile unchanged by the new keys", not steer.stream and steer.final_layer(cfg.n_layers) is None)

# 2. alpha 0 == stock
with R.scope((zero,)):
    res0 = run_all()
for k in base:
    same(f"alpha0 {k}", res0[k], base[k])


def mixed_batch(name, prof):
    """Steered row next to a stock row: stock bit-identical, steered == alone."""
    with R.scope((prof,)):
        ls1, cs1 = prefill(P1)
        s_tok = int(mx.argmax(ls1))
        solo = decode(s_tok, cs1)
        _, cs1b = prefill(P1)
    _, c2m = prefill(P2)
    t2 = int(mx.argmax(base["prefill2"]))
    with R.scope((prof, None)):
        mixed = batched([s_tok, t2], [cs1b, c2m])
    same(f"{name} mixed: stock row == stock", mixed[1], base["batched"][1])
    d = float(mx.max(mx.abs(mixed[0].astype(mx.float32) - solo[0].astype(mx.float32))))
    check(f"{name} mixed: steered row vs alone", d < 1e-2, f"max|d|={d:.3g}")
    changed = float(mx.max(mx.abs(ls1.astype(mx.float32) - base["prefill1"].astype(mx.float32))))
    check(f"{name} steering changes logits", changed > 0, f"max|d|={changed:.3g}")


# 3. mixed batch
mixed_batch("writer", steer)

# 4. writer outputs orthogonal to directions (capture of a steered row)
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
check("residual component after projection / before", worst < 2e-2, f"max {worst:.3g} over {len(seen)} writer calls")
# every writer kind reaches the projection, decoder layers included (CED tail / replay)
want = {"attn": set(range(cfg.n_layers)), "ffn": set(range(cfg.n_layers)), "engram": set(cfg.engram_layer_ids)}
for writer, layers in want.items():
    missing = sorted(layers - calls.get(writer, set()))
    check(f"{writer} writer projected on every layer", not missing, f"missing {missing}" if missing else "")

orig_project = A.project

# 8. stream mode, alpha 0 == stock on every path
with R.scope((stream_zero,)):
    res0 = run_all()
for k in base:
    same(f"stream alpha0 {k}", res0[k], base[k])

# 9. stream mode, mixed batch
mixed_batch("stream", stream)

# 10. stream mode: the residual every steered layer reads is clean.
# Reads are observed where the kernels take them: hc_pre_norm in the generic
# Block.__call__ (attention and MoE inputs, CED included), mix_nb in the fused
# paths (its 4th output is the streams the kernel mixed: the block input for
# "attn", the streams after attention's hc_post for "ffn"), and _stage_output
# for the final norm. Tolerance: the projection runs in fp32 and is stored in
# bf16 (unit roundoff u = 2^-8). Rounding error e uncorrelated with the k = 2
# unit directions gives |R e| ~ u / sqrt(3) * |h| * sqrt(k / D), about 1.0e-4 * |h|
# at D = 1024; 1e-3 leaves a 10x margin and is still below the adversarial bound
# u * |h| = 3.9e-3 * |h|. An unprojected random residual has
# |R h| / |h| ~ sqrt(k / D) = 0.044, so the check cannot pass by accident.
reads = {}
cur = [None]


def note(layer, where, x):
    # DSpark stages (fused drafts) use the profile's stage directions
    d = stream.direction(layer) if layer < cfg.n_layers else stream.mtp_direction(cfg.n_layers, layer - cfg.n_layers)
    if d is None:
        return
    f = x.astype(mx.float32).reshape(-1, cfg.dim)
    coef = mx.sqrt(mx.sum(mx.square(f @ d.T), axis=-1))
    norm = mx.sqrt(mx.sum(mx.square(f), axis=-1))
    r = float(mx.max(coef / mx.maximum(norm, 1e-6)))
    reads[(layer, where)] = max(reads.get((layer, where), 0.0), r)


orig_hpn, orig_mix_nb, orig_stage_output = LG.hc_pre_norm, DF.mix_nb, LG.LanguageModel._stage_output
outer_block_call = LG.Block.__call__


def hpn_spy(x, pre, weight, eps):
    if cur[0] is not None:
        note(cur[0], "generic", x)
    return orig_hpn(x, pre, weight, eps)


def mix_nb_spy(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    out = orig_mix_nb(blk, kind, c, res, pre_in, sub, post, comb)
    note(blk.attn._layer, f"fused-{kind}", out[3])
    return out


def layer_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
    prev, cur[0] = cur[0], self.attn._layer
    try:
        return outer_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=ced_tail)
    finally:
        cur[0] = prev


def stage_output_spy(self, h, pre, skip_logits):
    note(stream.final_layer(cfg.n_layers), "final", h)
    return orig_stage_output(self, h, pre, skip_logits)


LG.hc_pre_norm, DF.mix_nb = hpn_spy, mix_nb_spy
LG.Block.__call__, LG.LanguageModel._stage_output = layer_block_call, stage_output_spy
try:
    with R.scope((stream,)):
        run_all()
finally:
    LG.hc_pre_norm, DF.mix_nb = orig_hpn, orig_mix_nb
    LG.Block.__call__, LG.LanguageModel._stage_output = outer_block_call, orig_stage_output
worst = max(reads.values()) if reads else 1.0
check("stream: every steered read has no component along R_l", worst < 1e-3,
      f"max |R_l h_j| / |h_j| = {worst:.3g} over {len(reads)} (layer, site) pairs")
for where in ("generic", "fused-attn", "fused-ffn"):
    missing = sorted(set(range(cfg.n_layers)) - {layer for layer, w in reads if w == where})
    check(f"stream: {where} reads seen on every layer", not missing, f"missing {missing}" if missing else "")
check("stream: final norm input seen", (cfg.n_layers - 1, "final") in reads)
if stream.mtp_direction(cfg.n_layers, 0) is not None:
    missing = sorted(set(range(cfg.n_layers, n_total)) - {layer for layer, w in reads if w == "fused-attn"})
    check("stream: fused draft reads seen on every DSpark stage", not missing, f"missing {missing}" if missing else "")
if (cfg.n_layers - 1, "final") in reads:
    print("  worst per site:", {w: f"{max(v for (layer, s), v in reads.items() if s == w):.2g}"
                                for w in sorted({s for _, s in reads})})

# 6. attn / ffn parity guard (after all steered forwards above)
check("parity guard silent on every real path", R.stats["parity_errors"] == 0, f"parity_errors={R.stats['parity_errors']}")
before = R.stats["parity_errors"]
odd = A._check_parity(A._Forward(rows=(steer,), calls={2: 4, 3: 1, 5: 3}))
check("parity guard fires on odd counts", odd == [3, 5] and R.stats["parity_errors"] == before + 1, odd)
R.stats["parity_errors"] = before

# 11. the CED paths really ran
if CED:
    check("ced: decoder tail ran", ced_calls["tail"] > 0, ced_calls)
    check("ced: decoder replay ran", ced_calls["replay"] > 0, ced_calls)
LG.Block.__call__, LG.LanguageModel._replay_decoder = hooked_block_call, orig_replay

# 12. dump_logprobs
F, K = 5, 8
for alias, extra in (("dump-ref", {"tag": "ref", "dump_logprobs": {"from_token": F, "topk": K}}),
                     ("dump-sup", {"tag": "sup", "dump_logprobs": {"from_token": F, "topk": K, "support": "ref"}})):
    (tmp / f"{alias}.json").write_text(json.dumps(dict({
        "alias": alias, "base_model": "tiny", "model_type": "deepseek_v41", "alpha": 0.0,
        "capture": {"dir": "cap"}}, **extra)))


def dump_run(prof, ids):
    split = len(ids) * 2 // 3
    cache = lm.make_cache()
    with R.scope((prof,), "prefill"):
        for chunk, nxt in ((ids[:split], cfg.window_size + 1), (ids[split:-1], 0)):
            if CED:
                mx.eval(lm._omlx_prefill(mx.array([chunk]), cache=cache, next_prefill_tokens=nxt))
            else:
                mx.eval(model(mx.array([chunk]), cache=cache))
    with R.scope((prof,), "decode"):
        mx.eval(model(mx.array([ids[-1:]]), cache=cache))
    path = prof.capture_path
    return dict(np.load(path)) if path.exists() else {}


def stock_chunked(ids):
    """Stock logits of the same chunks a dumping row runs (full decoder prefill:
    a dumping row never takes the CED shortcut), plus the last-token step."""
    split = len(ids) * 2 // 3
    cache = lm.make_cache()
    outs = [model(mx.array([c]), cache=cache) for c in (ids[:split], ids[split:-1], ids[-1:])]
    x = mx.concatenate(outs, axis=1).astype(mx.float32)
    return np.array(x - mx.logsumexp(x, axis=-1, keepdims=True))[0]


ref_lp = stock_chunked(P1)
full = model(mx.array([P1])).astype(mx.float32)
full_lp = np.array(full - mx.logsumexp(full, axis=-1, keepdims=True))[0]
print("  stock chunked vs one full forward (upstream numerics, not checked): max|d| =",
      f"{float(np.max(np.abs(ref_lp - full_lp)[F:])):.3g}")
d1 = dump_run(state.store.resolve("dump-ref"), P1)
check("dump: file written with lp_* arrays", {"lp_pos", "lp_top_ids", "lp_top", "lp_next", "lp_next_id"} <= set(d1),
      sorted(d1))
if "lp_pos" in d1:
    pos = d1["lp_pos"]
    check("dump: every position from from_token to the last prompt token",
          np.array_equal(pos, np.arange(F, len(P1))), (pos[:3], pos[-3:], len(pos)))
    nid = d1["lp_next_id"]
    check("dump: next ids are the prompt", np.array_equal(nid[:-1], np.array(P1[F + 1:])) and nid[-1] == -1)
    want = ref_lp[np.arange(F, len(P1) - 1), np.array(P1[F + 1:])]
    dn = float(np.max(np.abs(d1["lp_next"][:-1] - want)))
    check("dump: next-token log-probs == stock", dn < 1e-4 and np.isnan(d1["lp_next"][-1]), f"max|d|={dn:.3g}")
    rows = np.arange(len(pos))[:, None]
    dt = float(np.max(np.abs(d1["lp_top"] - ref_lp[pos][rows, d1["lp_top_ids"]])))
    best = float(np.max(np.abs(d1["lp_top"][:, 0] - ref_lp[pos].max(-1))))
    check("dump: top-k log-probs == stock", dt < 1e-4 and best < 1e-4, f"max|d|={dt:.3g}, top1 {best:.3g}")
    check("dump: top-k sorted", bool(np.all(np.diff(d1["lp_top"], axis=-1) <= 0)))
    d2 = dump_run(state.store.resolve("dump-sup"), P1)
    ok = "lp_support" in d2 and np.array_equal(d2["lp_support_ids"], d1["lp_top_ids"])
    ds = float(np.max(np.abs(d2["lp_support"] - d1["lp_top"]))) if ok else float("nan")
    check("dump: support = the reference's ids, same log-probs", ok and ds < 1e-3, f"max|d|={ds:.3g}")
check("dump: no request state left behind", not A._DUMPS, list(A._DUMPS))

# 13. positions.think_tokens
for alias, extra in (("think3", {"tag": "think3", "positions": {"think_tokens": 3}}),):
    (tmp / f"{alias}.json").write_text(json.dumps(dict({
        "alias": alias, "base_model": "tiny", "model_type": "deepseek_v41", "alpha": 0.0,
        "capture": {"dir": "cap"}}, **extra)))


def scoped_prefill(prof, ids):
    cache = lm.make_cache()
    with R.scope((prof,), "prefill"):
        if CED:
            mx.eval(lm._omlx_prefill(mx.array([ids[:-1]]), cache=cache, next_prefill_tokens=0))
        else:
            mx.eval(model(mx.array([ids[:-1]]), cache=cache))
    return cache


def last_capture(ids, tag):
    """block_mean of the last token of ids, through an ordinary capture."""
    (tmp / f"cap-{tag}.json").write_text(json.dumps({
        "alias": f"cap-{tag}", "base_model": "tiny", "model_type": "deepseek_v41", "alpha": 0.0, "tag": tag,
        "capture": {"dir": "cap"}}))
    prof = state.store.resolve(f"cap-{tag}")
    cache = scoped_prefill(prof, ids)
    with R.scope((prof,), "decode"):
        mx.eval(model(mx.array([ids[-1:]]), cache=cache))
    return np.load(tmp / "cap" / f"{tag}.npz")["block_mean"]


# greedy continuation from stock: g1, g2, g3
_, cs = prefill(P1)
g = [int(mx.argmax(base["prefill1"]))]
for _ in range(2):
    g.append(int(mx.argmax(decode(g[-1], cs))))


def think_run(prof, stop_step=False):
    cache = scoped_prefill(prof, P1)
    with R.scope((prof,), "decode"):
        l0 = model(mx.array([P1[-1:]]), cache=cache)  # last prompt token: the ordinary capture
        mx.eval(l0)
        wrong = (g[2] + 1) % cfg.vocab_size
        lv = lm(mx.array([[g[0], g[1], wrong]]), cache=cache, n_confirmed=1)  # g2 accepted, wrong rejected
        mx.eval(lv)
        accepted = int(mx.argmax(lv[0, 0])) == g[1] and int(mx.argmax(lv[0, 1])) != wrong
        if not stop_step:
            # the scheduler rolls the rejected draft back; the next step decodes g3
            # (a fresh cache replays the accepted prefix: activations only depend on it)
            cache = scoped_prefill(prof, P1 + g[:2] + [0])
            mx.eval(model(mx.array([[g[2]]]), cache=cache))
    return accepted


think3 = state.store.resolve("think3")
check("positions parsed", think3.file.positions.think_tokens == 3, think3.file.positions)
accepted = think_run(think3)
f3 = tmp / "cap" / "think3.npz"
if not accepted:
    print("SKIP positions: the verify block did not accept g2 (tiny model verify != decode argmax)")
elif not f3.exists():
    check("positions: capture written after 3 generated tokens", False, sorted(A._THINK))
else:
    z = dict(np.load(f3))
    check("positions: keys", {"block_mean_think", "block_pre_think", "think_count", "block_mean"} <= set(z), sorted(z))
    check("positions: 3 tokens counted", int(z["think_count"]) == 3, int(z["think_count"]))
    refs = [last_capture(P1 + g[:i + 1], f"ref{i}") for i in range(3)]
    want = np.mean(refs, axis=0)
    rel = float(np.max(np.linalg.norm(z["block_mean_think"] - want, axis=-1) / np.linalg.norm(want, axis=-1)))
    wrong_mean = np.mean([refs[0], refs[1], last_capture(P1 + g[:2] + [(g[2] + 1) % cfg.vocab_size], "refw")], axis=0)
    rel_w = float(np.max(np.linalg.norm(z["block_mean_think"] - wrong_mean, axis=-1) / np.linalg.norm(want, axis=-1)))
    # The references come from prefill + one decode step, the run from decode and
    # verify steps: on the random tiny model those paths differ by a few percent.
    check("positions: mean of the generated tokens, not the rejected draft", rel < 0.15 and rel < rel_w / 4,
          f"rel err {rel:.3g} (mean with the rejected draft instead: {rel_w:.3g})")
    check("positions: last-token capture unchanged", np.allclose(z["block_mean"], last_capture(P1, "ref-last"), atol=1e-2))
(tmp / "think-stop.json").write_text(json.dumps({
    "alias": "think-stop", "base_model": "tiny", "model_type": "deepseek_v41", "alpha": 0.0, "tag": "think-stop",
    "capture": {"dir": "cap"}, "positions": {"think_tokens": 8, "stop_id": g[1]}}))
if think_run(state.store.resolve("think-stop"), stop_step=True):
    fs = tmp / "cap" / "think-stop.npz"
    check("positions: stop_id ends the average (g1 only)", fs.exists() and int(np.load(fs)["think_count"]) == 1)
check("positions: no request state left behind", not A._THINK, list(A._THINK))

# 5. kernel vs the same projection in MLX ops
def reference(y, dirs, alphas):
    out = []
    for row, d, a in zip(y, dirs, alphas):
        x = row.astype(mx.float32)
        out.append(row if d is None else (x - a * ((x @ d.T) @ d)).astype(y.dtype))
    return mx.stack(out)


try:
    project(mx.zeros((7, cfg.dim)), [mx.array(dirs[3]), None], [1.0, 0.0])
    check("kernel refuses tokens that do not split into rows", False)
except ValueError as exc:
    check("kernel refuses tokens that do not split into rows", True, exc)
mx.random.seed(5)
y = (mx.random.normal((3, 5, cfg.dim)) * 3).astype(mx.bfloat16)
ds = [mx.array(dirs[3]), None, mx.array(dirs[4][:1])]
k = project(y, ds, [1.0, 0.0, 0.7])
r = reference(y, ds, [1.0, 0.0, 0.7])
kd = float(mx.max(mx.abs(k.astype(mx.float32) - r.astype(mx.float32))))
same("kernel stock row untouched", k[1], y[1])
# both round to bf16: allow one bf16 step (8 mantissa bits) at the largest magnitude
tol = 2.0 ** -7 * float(mx.max(mx.abs(r.astype(mx.float32))))
check("kernel vs reference", kd <= tol, f"max|d|={kd:.3g} (1 bf16 step {tol:.3g})")
# streams layout: [rows, T, hc, D] with one direction set per row (verify blocks: [B, R, hc, D])
h4 = (mx.random.normal((2, 3, 4, cfg.dim)) * 3).astype(mx.bfloat16)
ds2 = [mx.array(dirs[1]), mx.array(dirs[2])]
k4 = project(h4, ds2, [1.0, 1.0])
r4 = reference(h4, ds2, [1.0, 1.0])
kd4 = float(mx.max(mx.abs(k4.astype(mx.float32) - r4.astype(mx.float32))))
tol4 = 2.0 ** -7 * float(mx.max(mx.abs(r4.astype(mx.float32))))
check("kernel per-row grouping on [B, R, hc, D] streams", kd4 <= tol4, f"max|d|={kd4:.3g}")

# 15. DSpark drafts: the fused path and its hooked copy
fused_calls = []
orig_wabq = DF.window_attention_bq


def wabq_spy(*args, **kwargs):
    fused_calls.append(1)
    return orig_wabq(*args, **kwargs)


def generic_stages(fn):
    """fn() with every DSpark stage on the generic path (upstream's fallback)."""
    saved = [getattr(st, "_fused_decode_ok", None) for st in lm.mtp]
    for st in lm.mtp:
        object.__setattr__(st, "_fused_decode_ok", False)
    try:
        return fn()
    finally:
        for st, ok in zip(lm.mtp, saved):
            object.__setattr__(st, "_fused_decode_ok", ok)


def gap(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


DF.window_attention_bq = wabq_spy
try:
    stock_d = draft_hidden((None, None))
    n_stock = len(fused_calls)
    steer_d = draft_hidden((steer, steer))
    n_steer = len(fused_calls) - n_stock
finally:
    DF.window_attention_bq = orig_wabq
check("drafts: stock takes draft_block_nb", n_stock == cfg.n_mtp_layers, f"{n_stock} fused stage calls")
check("drafts: steered takes the fused copy", n_steer == cfg.n_mtp_layers, f"{n_steer} fused stage calls")
same("drafts: stock pass with hooks == stock", stock_d, base["draft"])
mixed_d = draft_hidden((steer, None))
same("drafts: mixed, stock row == stock pair", mixed_d[1], stock_d[1])
same("drafts: mixed, steered row == steered pair", mixed_d[0], steer_d[0])
check("drafts: steering changes the draft", gap(steer_d[0], stock_d[0]) > 0, f"max|d|={gap(steer_d[0], stock_d[0]):.3g}")
# The fused and generic stages differ in rounding (FP8 activations), which a
# random tiny model amplifies, so the copy is compared by its steering effect:
# the same projection sites (count of projecting calls per stage) and the same
# change against stock (cosine of the two deltas).
stock_g = generic_stages(lambda: draft_hidden((None, None)))


def projecting(fn):
    sites = []

    def spy(y, dirs, alphas):
        if any(d is not None and a != 0.0 for d, a in zip(dirs, alphas)):
            sites.append(tuple(y.shape[1:]) if y.ndim > 2 else ("rows", y.shape[-1]))
        return orig_project(y, dirs, alphas)

    A.project = spy
    try:
        return fn(), sites
    finally:
        A.project = orig_project


def cos(a, b):
    a, b = a.astype(mx.float32).reshape(-1), b.astype(mx.float32).reshape(-1)
    return float(mx.sum(a * b) / mx.maximum(mx.sqrt(mx.sum(a * a) * mx.sum(b * b)), 1e-12))


deltas = {}
for name, prof in (("writer", steer), ("stream", stream)):
    fz, f_sites = projecting(lambda: draft_hidden((prof, prof)))
    gz, g_sites = projecting(lambda: generic_stages(lambda: draft_hidden((prof, prof))))
    check(f"drafts: {name} fused copy projects as many sites as the generic stage",
          len(f_sites) == len(g_sites) > 0, f"{len(f_sites)} vs {len(g_sites)}")
    deltas[name] = (fz - stock_d, gz - stock_g)
# Calibration: the same mode on both paths must agree far better than the two
# modes do with each other (different projection sites, same directions).
for name, other in (("writer", "stream"), ("stream", "writer")):
    c_same = cos(deltas[name][0], deltas[name][1])
    c_cross = cos(deltas[name][0], deltas[other][1])
    print(f"  drafts {name}: cos fused/generic {c_same:.3f}, vs generic {other} {c_cross:.3f}")
    check(f"drafts: {name} fused copy steers like the generic stage",
          c_same > 0.8 and c_same > c_cross + 0.1, f"cos {c_same:.3f} vs {other} {c_cross:.3f}")

# 14. fail-closed model check
from omlx_steer.profiles import ProfileError  # noqa: E402

info = R.models.get("deepseek_v41") or {}
check("adapter reports the loaded model", info.get("n_layers") == cfg.n_layers and info.get("hidden") == cfg.dim
      and info.get("n_mtp") == cfg.n_mtp_layers and len(info.get("fingerprint") or "") == 16, info)
check("fingerprint is stable", A.model_fingerprint(lm) == info.get("fingerprint"))
wide = np.zeros((n_total, 2, cfg.dim * 2), np.float32)
for layer in range(n_total):
    wide[layer] = np.linalg.qr(rng.standard_normal((cfg.dim * 2, 2)))[0].T
np.savez(tmp / "dirs" / "wide.npz", r=wide)
base_spec = {"base_model": "tiny", "model_type": "deepseek_v41", "directions": "dirs/t.npz", "layers": "all", "alpha": 1.0}
for alias, extra in (("tiny-fp-ok", {"model_fingerprint": info.get("fingerprint")}),
                     ("tiny-fp-other", {"model_fingerprint": "ffffffffffffffff"}),
                     ("tiny-wide", {"directions": "dirs/wide.npz"})):
    (tmp / f"{alias}.json").write_text(json.dumps(dict(base_spec, alias=alias, **extra)))
for alias, needle in (("tiny-fp-other", "loaded model is"), ("tiny-wide", "hidden size")):
    try:
        with R.scope((state.store.resolve(alias),)):
            prefill(P1)
        check(f"{alias}: steered forward refused", False)
    except ProfileError as exc:
        check(f"{alias}: steered forward refused", needle in str(exc), str(exc))
with R.scope((state.store.resolve("tiny-fp-ok"),)):
    l_ok, _ = prefill(P1)
with R.scope((steer,)):
    l_plain, _ = prefill(P1)
same("right fingerprint steers like no fingerprint", l_ok, l_plain)
try:
    project(y, [mx.array(wide[3]), None, None], [1.0, 0.0, 0.0])
    check("kernel refuses a direction of another width", False)
except ValueError as exc:
    check("kernel refuses a direction of another width", "width" in str(exc), str(exc))

# -- a forward that cannot be matched to requests must not run stock -------------
from omlx.patches.mlx_lm_mtp.batch_generator import _MtpStepFallback  # noqa: E402

with R.scope(()):
    caches = [prefill(P1)[1] for _ in range(4)]
R._bound(lm)[7] = steer
for name, rows_scope, n in (("outside of any scope", None, 1), ("in a scope of other rows", (steer, None), 3)):
    try:
        with contextlib.nullcontext() if rows_scope is None else R.scope(rows_scope):
            batched([3] * n, [caches.pop() for _ in range(n)])
        check(f"forward {name} refused", False)
    except _MtpStepFallback as exc:
        check(f"forward {name} refused", True, exc)
R.unbind_model(lm)
check("both counted", R.stats["ambiguous_main"] == 2, R.stats)

print("stats", R.stats)
print("RESULT", "OK" if not fails else f"FAILED {fails}")
