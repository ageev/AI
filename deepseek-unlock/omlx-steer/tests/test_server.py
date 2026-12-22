"""End-to-end checks against a running oMLX + omlx-steer (the dev stand).

    python tests/test_server.py http://127.0.0.1:8099 PROFILES_DIR BASE_ALIAS SERVER_LOG

Creates test profiles in PROFILES_DIR (random directions), then checks model
listing, stock invariance, per-row isolation in concurrent batches, override
policy, cache salting, capture files and that the engine was never reloaded.
"""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

URL, PROFILES, BASE, LOG = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


def call(path, body=None, timeout=600, headers=None):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"{}")


def chat(model, content, max_tokens=24, extra=None, headers=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": max_tokens, "logprobs": True, "top_logprobs": 5, "stream": False}
    if extra:
        body.update(extra)
    return call("/v1/chat/completions", body, headers=headers)


def sig(resp):
    choice = resp["choices"][0]
    lp = choice.get("logprobs") or {}
    return choice["message"].get("content"), json.dumps(lp.get("content"), sort_keys=True)


# -- profiles ------------------------------------------------------------------
n_total, dim = 9, 1024
rng = np.random.default_rng(7)
dirs = np.zeros((n_total, 2, dim), np.float32)
for layer in range(n_total):
    q, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    dirs[layer] = q.T
(PROFILES / "dirs").mkdir(parents=True, exist_ok=True)
np.savez(PROFILES / "dirs" / "test.npz", r=dirs)
common = {"base_model": BASE, "model_type": "deepseek_v41", "directions": "dirs/test.npz", "layers": "all"}
for alias, extra in (
    ("tiny-steer", {"alpha": 1.0}),
    ("tiny-zero", {"alpha": 0.0}),
    ("tiny-sweep", {"alpha": 1.0, "sweep": True}),
    ("tiny-capture", {"alpha": 0.0, "sweep": True, "capture": {"dir": "capture"}, "dump_last_logprobs": True}),
    ("tiny-stream", {"alpha": 1.0, "mode": "stream"}),
    ("tiny-stream-zero", {"alpha": 0.0, "mode": "stream"}),
):
    (PROFILES / f"{alias}.json").write_text(json.dumps(dict(common, alias=alias, **extra)))
log_start = LOG.stat().st_size

# -- listing / status --------------------------------------------------------------
_, _, models = call("/v1/models")
ids = [m["id"] for m in models.get("data", [])]
check("models lists aliases", {"tiny-steer", "tiny-zero"} <= set(ids), ids)
code, _, one = call("/v1/models/tiny-steer")
_, _, base_one = call(f"/v1/models/{BASE}")
check("model lookup by alias", code == 200 and dict(one, created=0) == dict(base_one, id="tiny-steer", created=0),
      (code, one))
_, _, status = call("/v1/omlx-steer/status")
check("status ready", all(a["ready"] for a in status["aliases"].values()), status["aliases"])

# -- fail-closed: a profile made for another model ---------------------------------
# Run first after a fresh start: until a forward has run, the middleware does not
# know the model, so the request reaches the engine and the steered forward
# itself must refuse; the engine must survive it. After that the middleware
# knows the model and answers 503 at the door.
(PROFILES / "tiny-fp-other.json").write_text(json.dumps(dict(
    common, alias="tiny-fp-other", alpha=1.0, model_fingerprint="ffffffffffffffff")))
known = bool(status.get("models"))
s1, _, b1 = chat("tiny-fp-other", f"run {time.time_ns()}: hello", max_tokens=4)
check("profile for another model refused" + (" (at the door)" if known else " (in the forward)"),
      s1 >= 400 or "error" in json.dumps(b1), (s1, json.dumps(b1)[:300]))
s2, _, _ = chat(BASE, f"run {time.time_ns()}: still alive?", max_tokens=4)
check("stock served after the refusal", s2 == 200, s2)
s3, _, b3 = chat("tiny-fp-other", f"run {time.time_ns()}: hello again", max_tokens=4)
check("then refused at the door with 503", s3 == 503 and "does not fit" in json.dumps(b3), (s3, json.dumps(b3)[:300]))
_, _, status = call("/v1/omlx-steer/status")
fp = (status.get("models", {}).get("deepseek_v41") or {}).get("fingerprint")
check("status reports the model fingerprint", isinstance(fp, str) and len(fp) == 16, status.get("models"))
(PROFILES / "tiny-fp-ok.json").write_text(json.dumps(dict(common, alias="tiny-fp-ok", alpha=1.0, model_fingerprint=fp)))
s4, _, _ = chat("tiny-fp-ok", f"run {time.time_ns()}: hello", max_tokens=4)
check("right fingerprint served", s4 == 200, s4)
for alias in ("tiny-fp-other", "tiny-fp-ok"):
    (PROFILES / f"{alias}.json").unlink()

# -- an alias never falls through to the stock model -------------------------------
(PROFILES / "tiny-broken.json").write_text('{"base_model": "tiny",')
try:
    s1, _, b1 = chat("tiny-broken", "hello", max_tokens=4)
    check("broken profile: 400 with the reason", s1 == 400 and "tiny-broken.json" in json.dumps(b1), (s1, b1))
finally:
    (PROFILES / "tiny-broken.json").unlink()
question = {"type": "predicate", "name": "short", "instructions": "The text is short."}
forwards = call("/v1/omlx-steer/status")[2]["stats"]["steered_forwards"]
s1, h1, b1 = call("/v1/decisions", {"model": "tiny-steer", "input": "hi", "questions": [question]})
check("decisions run steered", s1 == 200 and call("/v1/omlx-steer/status")[2]["stats"]["steered_forwards"] > forwards,
      (s1, b1))

# -- stock invariance -------------------------------------------------------------
# A fresh prompt per run: every profile sha salts its own prefix-cache entries and
# the SSD cache outlives restarts, so a fixed prompt would read KV that an earlier
# run computed inside a concurrent batch (oMLX is not batch-invariant).
P = f"run {time.time_ns()}: Write three short facts about rivers."
s, h, base = chat(BASE, P)
check("stock 200 without steer header", s == 200 and "x-omlx-steer" not in {k.lower() for k in h}, s)
s, h, zero = chat("tiny-zero", P)
check("alpha0 header", s == 200 and any(k.lower() == "x-omlx-steer" for k in h), h.get("x-omlx-steer"))
check("alpha0 == stock (tokens + logprobs)", sig(zero) == sig(base))
s, h, steer = chat("tiny-steer", P)
check("steered differs from stock", s == 200 and sig(steer) != sig(base))
# An exact repeat reuses the cached prefix, which is not
# bit-identical to a fresh prefill (stock behaves the same), so determinism is
# checked between two cache hits.
s, _, steer2 = chat("tiny-steer", P)
s, _, steer3 = chat("tiny-steer", P)
check("steered deterministic (cache hit vs cache hit)", sig(steer3) == sig(steer2))
s, _, base2 = chat(BASE, P)
s, _, base3 = chat(BASE, P)
check("stock deterministic (cache hit vs cache hit)", sig(base3) == sig(base2))

# -- stream mode (MTP on in the dev stand, so DSpark drafts run it too) ------------------
s, h, szero = chat("tiny-stream-zero", P)
check("stream alpha0 == stock (tokens + logprobs)", s == 200 and sig(szero) == sig(base))
s, h, stream = chat("tiny-stream", P)
check("stream differs from stock and from writer mode", s == 200 and sig(stream) != sig(base) and sig(stream) != sig(steer))
s, _, stream2 = chat("tiny-stream", P)
check("stream deterministic", sig(stream2) == sig(stream))

# -- concurrency: rows stay isolated ---------------------------------------------------
# Which forward path a row takes in a concurrent batch depends on timing: the
# requests arrive milliseconds apart, so a row may decode its first steps alone
# and join the batch later, and adaptive Lightning MTP picks verify cycles or
# plain decode steps from wall-clock measurements (the dev stand pins the MTP
# depth to remove the latter). The paths agree to the last bits of the
# log-probs at best, and the random tiny model has near-ties that such a
# difference can flip. Bit-exact isolation is checked per forward in
# test_model_hooks.py. Here a row is compared with the same row of an
# all-stock / all-steered batch on their common token prefix: it must not be
# empty and its log-probs must agree within ISO_TOL. A steered neighbour
# leaking into a row moves the log-probs by about 1 from the first token on.
ISO_TOL = 0.05


def lps(resp):
    content = (resp["choices"][0].get("logprobs") or {}).get("content") or []
    return [t["token"] for t in content], np.array([t["logprob"] for t in content], np.float64)


def batch(models, prompt=P, gap=0.0):
    out = {}
    threads = [threading.Thread(target=lambda i=i, m=m: out.__setitem__(i, chat(m, prompt))) for i, m in enumerate(models)]
    for t in threads:
        t.start()
        time.sleep(gap)
    [t.join() for t in threads]
    return [lps(out[i][2]) for i in range(len(models))]


def iso(name, row, ref):
    n = 0
    while n < min(len(row[0]), len(ref[0])) and row[0][n] == ref[0][n]:
        n += 1
    # the first differing token's log-prob too: a leak shows there as well
    m = min(n + 1, len(row[1]), len(ref[1]))
    d = float(np.max(np.abs(row[1][:m] - ref[1][:m]))) if m else float("inf")
    check(name, n > 0 and d < ISO_TOL, f"common prefix {n}/{len(ref[0])} tokens, max|d logprob|={d:.3g}")


ref_stock = batch([BASE, BASE, BASE])
ref_steer = batch(["tiny-steer"] * 3)
check("concurrent: steering differs from stock", ref_steer[1][0] != ref_stock[1][0])
for trial in range(3):
    mixed = batch([BASE, "tiny-steer", "tiny-zero"])
    iso(f"concurrent {trial}: stock row == all-stock batch row", mixed[0], ref_stock[0])
    iso(f"concurrent {trial}: steered row == all-steered batch row", mixed[1], ref_steer[1])
    iso(f"concurrent {trial}: alpha0 row == all-stock batch row", mixed[2], ref_stock[2])
ref_stream = batch(["tiny-stream"] * 3)
for trial in range(2):
    mixed = batch([BASE, "tiny-stream", "tiny-steer"])
    iso(f"concurrent stream {trial}: stock row == all-stock batch row", mixed[0], ref_stock[0])
    iso(f"concurrent stream {trial}: stream row == all-stream batch row", mixed[1], ref_stream[1])
    iso(f"concurrent stream {trial}: writer row == all-steered batch row", mixed[2], ref_steer[2])

# -- requests joining a running batch, more of them than one kernel call takes ------------
# A forward that does not know the profile of its rows raises, which fails the
# requests; the counters at the end cover the MTP steps that fall back instead.
for steered in ("tiny-steer", "tiny-stream"):
    for models, gap in (([steered] * 12, 0.0), ([steered] * 4, 0.15), ([BASE, steered] * 3, 0.15)):
        rows = batch(models, gap=gap)
        check(f"{len(models)} requests, one every {gap} s, on {sorted(set(models))}", all(len(r[0]) for r in rows))

# -- override policy -----------------------------------------------------------------
s, _, _ = chat("tiny-steer", P, extra={"omlx_steer": {"alpha": 0.5}})
check("override rejected on prod profile", s == 400, s)
s, _, _ = chat(BASE, P, extra={"omlx_steer": {"alpha": 0.5}})
check("override rejected on stock model", s == 400, s)
s, h1, half = chat("tiny-sweep", P, extra={"omlx_steer": {"alpha": 0.5}})
s2, h2, full = chat("tiny-sweep", P)
check("sweep override accepted, new sha", s == 200 and h1.get("x-omlx-steer") != h2.get("x-omlx-steer"),
      (h1.get("x-omlx-steer"), h2.get("x-omlx-steer")))
check("sweep alpha1 == tiny-steer", sig(full) == sig(steer))
s, _, swst = chat("tiny-sweep", P, extra={"omlx_steer": {"mode": "stream"}})
check("sweep override mode stream == tiny-stream", s == 200 and sig(swst) == sig(stream))
s, _, _ = chat("tiny-sweep", P, extra={"omlx_steer": {"mode": "bogus"}})
check("unknown mode rejected", s == 400, s)
s, _, _ = chat("tiny-sweep", P, extra={"omlx_steer": {"mode": "stream", "stream_final": "yes"}})
check("non-boolean stream_final rejected", s == 400, s)

# -- cache salt -------------------------------------------------------------------
long = f"run {time.time_ns()}: " + " ".join(f"river{i} flows to sea{i % 97}." for i in range(1800))
usage = []
for model in (BASE, "tiny-steer", BASE, "tiny-steer"):
    s, _, r = chat(model, long, max_tokens=4)
    details = (r.get("usage") or {}).get("prompt_tokens_details") or {}
    usage.append(details.get("cached_tokens"))
print("cached_tokens per call (stock, steered, stock, steered):", usage)
if all(u is not None for u in usage):
    check("salt: steered first call reuses nothing", usage[1] == 0, usage)
    check("salt: stock and steered each reuse their own", usage[2] > 0 and usage[3] > 0, usage)

# -- capture -------------------------------------------------------------------------
(PROFILES / "capture" / "probe1.npz").unlink(missing_ok=True)
FRESH = f"nonce {time.time_ns()}: " + P
s, _, base = chat(BASE, FRESH, max_tokens=3)
s, _, _ = chat("tiny-capture", FRESH, max_tokens=1, extra={"omlx_steer": {"tag": "probe1"}})
cap = PROFILES / "capture" / "probe1.npz"
time.sleep(0.5)
if cap.exists():
    data = dict(np.load(cap))
    shapes = {k: v.shape for k, v in data.items()}
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast.from_pretrained(sys.argv[5]) if len(sys.argv) > 5 else None
    if tok is not None:
        content = base["choices"][0]["logprobs"]["content"]
        top = tok.decode([int(np.argmax(data["logprobs"]))])
        check("capture logprobs predict the first generated token (not the second)",
              top == content[0]["token"], (top, content[0]["token"], content[1]["token"]))
    check("capture file complete", all(k in data for k in ("attn", "ffn", "block_mean", "block_pre", "logprobs")) and data["block_mean"].shape[0] == 6, shapes)
else:
    check("capture file written", False, str(cap))
s, _, _ = chat("tiny-capture", P, max_tokens=1, extra={"omlx_steer": {"tag": "../evil"}})
check("capture tag sanitized", s == 400, s)

# -- dump_logprobs: teacher-forced log-probs over the prompt ---------------------------
def post(path, body):
    return call(path, body)[2]


def completion(model, prompt, extra=None):
    b = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0}
    b.update(extra or {})
    return call("/v1/completions", b)


TEXT = f"dump {time.time_ns()}: " + " ".join(f"river{i} meets lake{i % 13}." for i in range(300))
ids = post("/v1/tokenize", {"model": BASE, "prompt": TEXT})["tokens"]
s, _, warm = completion(BASE, TEXT)  # the stock salt now caches this prompt
F = len(ids) // 3


def dump(tag, extra=None):
    spec = dict({"from_token": F, "topk": 8}, **(extra or {}))
    s, _, r = completion("tiny-capture", TEXT, {"omlx_steer": {"tag": tag, "dump_logprobs": spec}})
    path = PROFILES / "capture" / f"{tag}.npz"
    time.sleep(0.3)
    data = dict(np.load(path)) if s == 200 and path.exists() else {}
    path.unlink(missing_ok=True)
    return s, r, data


for tag in ("lpA", "lpB", "lpC"):
    (PROFILES / "capture" / f"{tag}.npz").unlink(missing_ok=True)
s, r, da = dump("lpA")
cached = ((r or {}).get("usage") or {}).get("prompt_tokens_details", {}).get("cached_tokens")
check("dump: 200 and arrays written", s == 200 and "lp_pos" in da, (s, sorted(da)))
if "lp_pos" in da:
    check("dump: a stock-cached prompt is still prefilled in full (salted cache)",
          np.array_equal(da["lp_pos"], np.arange(F, len(ids))) and not cached, (cached, da["lp_pos"][:2], len(da["lp_pos"])))
    check("dump: next ids are the prompt", np.array_equal(da["lp_next_id"][:-1], np.array(ids[F + 1:])))
    s, _, db = dump("lpB")
    check("dump: a second tag is complete and identical", "lp_pos" in db and all(
        np.array_equal(da[k], db[k], equal_nan=True) for k in ("lp_pos", "lp_top_ids", "lp_top", "lp_next")))
    np.savez(PROFILES / "capture" / "lpA.npz", **da)
    s, _, dc = dump("lpC", {"support": "lpA"})
    (PROFILES / "capture" / "lpA.npz").unlink(missing_ok=True)
    check("dump: support reads the reference's ids", "lp_support" in dc and np.array_equal(dc["lp_support_ids"], da["lp_top_ids"])
          and np.array_equal(dc["lp_support"], da["lp_top"]))
    if len(sys.argv) > 5:
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast.from_pretrained(sys.argv[5])
        first = warm["choices"][0]["text"]
        top = tok.decode([int(da["lp_top_ids"][-1, 0])])
        check("dump: the last position predicts the first generated token", top == first, (top, first))
s, _, _ = completion("tiny-capture", TEXT, {"omlx_steer": {"tag": "lpX", "dump_logprobs": {"topk": 999}}})
check("dump: bad spec rejected", s == 400, s)

# -- positions.think_tokens through the scheduler (MTP verify blocks included) ---------
(PROFILES / "capture" / "think1.npz").unlink(missing_ok=True)
s, _, r = chat("tiny-capture", f"think {time.time_ns()}: " + P, max_tokens=12,
               extra={"omlx_steer": {"tag": "think1", "positions": {"think_tokens": 6}},
                      "chat_template_kwargs": {"enable_thinking": True}})
f = PROFILES / "capture" / "think1.npz"
time.sleep(0.5)
data = dict(np.load(f)) if f.exists() else {}
check("think capture written", s == 200 and "block_mean_think" in data, (s, sorted(data)))
if data:
    check("think capture: 6 generated tokens averaged", int(data["think_count"]) == 6, int(data["think_count"]))
    check("think capture: shapes", data["block_mean_think"].shape == data["block_mean"].shape, data["block_mean_think"].shape)
f.unlink(missing_ok=True)
s, _, _ = chat("tiny-capture", P, max_tokens=4, extra={"omlx_steer": {"tag": "think2", "positions": {"think_tokens": 0}}})
check("bad positions rejected", s == 400, s)

# -- packed prefill -----------------------------------------------------------------------
# Concurrent long prompts share one packed prefill forward, which cannot steer per
# row; steered requests are kept out of packs. Distinct prompts per row, so live
# prefix sharing does not serialise them instead.
def long_prompt(tag):
    return f"{tag} {time.time_ns()}: " + " ".join(f"River {i} runs past town {i * 7 % 13}." for i in range(400))


def batch_prompts(pairs):
    out = {}
    threads = [threading.Thread(target=lambda i=i, m=m, p=p: out.__setitem__(i, chat(m, p, max_tokens=8)))
               for i, (m, p) in enumerate(pairs)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return [out[i] for i in range(len(pairs))]


def log_since(start):
    with LOG.open() as f:
        f.seek(start)
        return f.read()


mark = LOG.stat().st_size
stock_pair = batch_prompts([(BASE, long_prompt("a")), (BASE, long_prompt("b"))])
packed_stock = "Packed prefill forward" in log_since(mark)
print(f"INFO stock pair packed: {packed_stock}")
check("packed: stock pair answers", all(r[0] == 200 for r in stock_pair))
# Every row fresh, so each has a whole prompt to prefill and could be packed.
LP = long_prompt("steer")
mark = LOG.stat().st_size
mixed = batch_prompts([(BASE, long_prompt("c")), ("tiny-steer", LP), (BASE, long_prompt("d"))])
text = log_since(mark)
check("packed: mixed batch answers", all(r[0] == 200 for r in mixed), [r[0] for r in mixed])
check("packed: no failed pack, packing stays on",
      "Packed prefill disabled" not in text and "packed prefill of steered" not in text)
for ln in text.splitlines():
    if "Packed prefill forward" in ln:
        print("INFO", ln.split("Packed prefill forward", 1)[1].strip())
# No log-prob comparison with the request run alone: on these long prompts a row
# inside a batch moves by 0.1-0.25 from its solo run, stock rows as much as
# steered ones (prefill chunking under decode contention, batched decode), which
# is as large as the random profile's effect. Per-row isolation is bit-exact in
# test_model_hooks.py; here the pack must not fail and the row must be steered.
check("packed: steered row is steered",
      lps(mixed[1][2])[1].size and sig(mixed[1][2]) != sig(chat(BASE, LP, max_tokens=8, headers={"X-oMLX-Cache": "off"})[2]))
if packed_stock:
    mark = LOG.stat().st_size
    batch_prompts([(BASE, long_prompt("e")), (BASE, long_prompt("f"))])
    check("packed: stock pair still packs after a steered neighbour", "Packed prefill forward" in log_since(mark))

# -- no engine reloads -----------------------------------------------------------------
with LOG.open() as f:
    f.seek(log_start)
    tail = f.read()
bad = [ln for ln in tail.splitlines() if any(w in ln for w in ("Unloading model", "Loading model", "variant changed"))]
check("no engine reload or variant switch", not bad, bad[:3])
_, _, status = call("/v1/omlx-steer/status")
print("stats", status["stats"])
check("no ambiguous main-model forwards", status["stats"]["ambiguous_main"] == 0, status["stats"])
check("no attn/ffn parity errors", status["stats"].get("parity_errors") == 0, status["stats"])
print("RESULT", "OK" if not fails else f"FAILED {fails}")
