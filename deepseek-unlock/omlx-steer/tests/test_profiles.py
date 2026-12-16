"""Profile parsing and validation (numpy only, no MLX, no server).

    python tests/test_profiles.py
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omlx_steer.profiles import ProfileError, ProfileStore  # noqa: E402

fails = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        fails.append(name)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "dirs").mkdir()
    dirs = np.zeros((9, 2, 16), np.float32)
    dirs[:, 0, 0] = 1.0
    dirs[:, 1, 1] = 1.0
    np.savez(root / "dirs" / "t.npz", r=dirs)
    common = {"base_model": "tiny", "model_type": "deepseek_v41", "directions": "dirs/t.npz", "layers": ["2-5"]}

    def write(alias, **extra):
        (root / f"{alias}.json").write_text(json.dumps(dict(common, alias=alias, **extra)))

    write("w", alpha=1.25)
    write("s", alpha=1.0, mode="stream")
    write("s-nofinal", alpha=1.0, mode="stream", stream_final=False)
    write("s-all", alpha=1.0, mode="stream", layers="all")
    write("bad-mode", mode="bogus")
    write("bad-final", mode="stream", stream_final="yes")
    write("sweep", alpha=1.0, sweep=True)
    store = ProfileStore(root, sweep_enabled=True)

    w = store.resolve("w")
    check("writer is the default mode", w.mode == "writer" and not w.stream and not w.stream_final)
    check("writer has no final layer", w.final_layer(6) is None)
    # The sha of a profile without the new keys is computed exactly as before
    # (canonical JSON of the file + directions sha): published profiles keep their cache keys.
    raw = json.loads((root / "w.json").read_text())
    dsha = hashlib.sha256((root / "dirs" / "t.npz").read_bytes()).hexdigest()
    old = hashlib.sha256((json.dumps(raw, sort_keys=True) + dsha).encode()).hexdigest()[:16]
    check("writer profile sha unchanged", w.sha == old, (w.sha, old))

    s = store.resolve("s")
    check("stream mode parsed, stream_final defaults to true", s.stream and s.stream_final)
    check("stream final layer = last steered backbone layer", s.final_layer(6) == 5, s.final_layer(6))
    check("stream_final false honoured", store.resolve("s-nofinal").final_layer(6) is None)
    s_all = store.resolve("s-all")
    check("final layer skips the DSpark rows of 'all'", s_all.final_layer(6) == 5 and max(s_all.layers) == 8)
    check("stream and writer profiles have different shas", s.sha != w.sha)

    for alias in ("bad-mode", "bad-final"):
        try:
            store.resolve(alias)
            check(f"{alias} rejected", False)
        except ProfileError as exc:
            check(f"{alias} rejected", True, str(exc))

    ov = store.resolve("sweep", {"mode": "stream", "stream_final": False})
    check("mode / stream_final are sweep overrides", ov.stream and not ov.stream_final)
    check("override changes the sha", ov.sha != store.resolve("sweep").sha)
    try:
        store.resolve("sweep", {"mode": "nope"})
        check("bad override mode rejected", False)
    except ProfileError:
        check("bad override mode rejected", True)

    # dump_logprobs (teacher-forced KL)
    write("cap", alpha=0.0, sweep=True, capture={"dir": "kl"})
    d = store.resolve("cap", {"tag": "t1", "dump_logprobs": {"from_token": 40}})
    check("dump_logprobs parsed with topk default 16", d.dump_logprobs == {"from_token": 40, "topk": 16}, d.dump_logprobs)
    check("profiles without dump_logprobs have none", w.dump_logprobs is None and store.resolve("cap").dump_logprobs is None)
    d2 = store.resolve("cap", {"tag": "t1", "dump_logprobs": {"from_token": 41}})
    check("dump spec is part of the sha (cache salt)", d.sha != d2.sha)
    check("the capture tag is part of the sha (cache salt)",
          store.resolve("cap", {"tag": "t2", "dump_logprobs": {"from_token": 40}}).sha != d.sha)
    sup = store.resolve("cap", {"tag": "c", "dump_logprobs": {"from_token": 3, "topk": 4, "support": "kl.stock.0"}})
    check("dump support tag kept", sup.dump_logprobs["support"] == "kl.stock.0")
    for bad in ({"from_token": -1}, {"from_token": True}, {"topk": 0}, {"topk": 257}, {"topk": 2.5},
                {"support": "../x"}, {"support": ".hidden"}, {"extra": 1}, []):
        try:
            store.resolve("cap", {"dump_logprobs": bad})
            check(f"bad dump_logprobs {bad} rejected", False)
        except ProfileError as exc:
            check(f"bad dump_logprobs {bad} rejected", True, str(exc))
    try:
        store.resolve("sweep", {"dump_logprobs": {"from_token": 0}})
        check("dump_logprobs without capture rejected", False)
    except ProfileError as exc:
        check("dump_logprobs without capture rejected", True, str(exc))

    # positions (in-think capture)
    t = store.resolve("cap", {"tag": "t", "positions": {"think_tokens": 64, "stop_id": 128822}})
    check("positions parsed", t.positions == {"think_tokens": 64, "stop_id": 128822}, t.positions)
    check("positions are part of the sha", t.sha != store.resolve("cap", {"tag": "t"}).sha)
    check("profiles without positions have none", w.positions is None)
    for bad in ({}, {"think_tokens": 0}, {"think_tokens": 5000}, {"think_tokens": "8"},
                {"think_tokens": 8, "stop_id": -1}, {"think_tokens": 8, "stop_id": True}, {"think_tokens": 8, "x": 1}):
        try:
            store.resolve("cap", {"positions": bad})
            check(f"bad positions {bad} rejected", False)
        except ProfileError as exc:
            check(f"bad positions {bad} rejected", True, str(exc))
    try:
        store.resolve("sweep", {"positions": {"think_tokens": 8}})
        check("positions without capture rejected", False)
    except ProfileError as exc:
        check("positions without capture rejected", True, str(exc))

# -- fail-closed checks of the directions file and of the model ---------------
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "dirs").mkdir()
    rng = np.random.default_rng(3)
    good = np.zeros((9, 2, 16), np.float32)
    for layer in range(6):  # rows 6-8 (MTP) stay zero
        good[layer] = np.linalg.qr(rng.standard_normal((16, 2)))[0].T
    variants = {"good": good}
    v = good.copy(); v[3, 0, 5] = np.nan; variants["nan"] = v
    v = good.copy(); v[2, 1] *= 1.01; variants["long"] = v
    v = good.copy(); v[4, 1] = (good[4, 0] + good[4, 1]) / np.sqrt(2); variants["skew"] = v
    variants["k5"] = np.zeros((9, 5, 16), np.float32)
    for name, arr in variants.items():
        np.savez(root / "dirs" / f"{name}.npz", r=arr)
    np.savez(root / "dirs" / "int.npz", r=np.zeros((9, 2, 16), np.int32))
    np.savez(root / "dirs" / "noR.npz", x=good)

    def prof(alias, directions, **extra):
        spec = {"alias": alias, "base_model": "tiny", "model_type": "deepseek_v41",
                "directions": f"dirs/{directions}.npz", **extra}
        (root / f"{alias}.json").write_text(json.dumps(spec))

    prof("ok", "good", layers=["1-5"])
    prof("all", "good", layers="all")
    for name in ("nan", "long", "skew", "k5", "int", "noR"):
        prof(name, name, layers=["1-5"])
    prof("gap", "good", layers=["4-7"])
    prof("neg", "good", layers=[-1])
    prof("own", "good", layers=["1-5"], mtp="own")
    prof("fp", "good", layers=["1-5"], model_fingerprint="0123456789abcdef")
    prof("fp-bad", "good", layers=["1-5"], model_fingerprint="0123")
    store = ProfileStore(root)

    def refused(alias, needle):
        try:
            store.resolve(alias)
            check(f"{alias}: refused", False)
        except ProfileError as exc:
            check(f"{alias}: refused ({needle})", needle in str(exc), str(exc))

    refused("nan", "not finite at layers 3")
    refused("long", "not unit norm at layers 2")
    refused("skew", "not orthogonal at layers 4")
    refused("k5", "at most 4")
    refused("int", "floating point")
    refused("noR", "no 'r' array")
    refused("gap", "without directions: 6-7")
    refused("neg", "without directions: -1")
    refused("fp-bad", "16 lowercase hex")
    ok = store.resolve("ok")
    check("valid file resolves", ok.projects and ok.layers == frozenset(range(1, 6)))
    check("layers 'all' tolerates zero rows", store.resolve("all").projects)

    model = dict(n_layers=6, n_mtp=3, hidden=16, fingerprint="0123456789abcdef")
    check("fitting model: no error", ok.model_error(**model) is None)
    check("hidden size mismatch", "hidden size is 32" in (ok.model_error(**dict(model, hidden=32)) or ""))
    check("too few layers in the file", "the model has 12" in (ok.model_error(**dict(model, n_layers=12)) or ""))
    check("explicit layer beyond the model",
          "steers layer 5" in (ok.model_error(**dict(model, n_layers=4, n_mtp=1)) or ""),
          ok.model_error(**dict(model, n_layers=4, n_mtp=1)))
    check("mtp 'own' without MTP rows", "MTP rows [6, 7, 8]" in (store.resolve("own").model_error(**model) or ""))
    fp = store.resolve("fp")
    check("fingerprint match", fp.model_error(**model) is None)
    check("fingerprint mismatch", "loaded model is ffffffffffffffff" in
          (fp.model_error(**dict(model, fingerprint="ffffffffffffffff")) or ""))
    check("profiles without a fingerprint accept any model",
          ok.model_error(**dict(model, fingerprint="ffffffffffffffff")) is None)
    check("fingerprint is part of the sha", fp.sha != ok.sha)

print("RESULT", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
