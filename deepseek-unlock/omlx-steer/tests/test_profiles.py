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

print("RESULT", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
