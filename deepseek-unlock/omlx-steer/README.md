# omlx-steer

Per-request activation steering profiles for [oMLX](https://github.com/jundot/omlx):
several behaviour variants of one loaded model, chosen per request through the
`model` field, from a single copy of the weights.

A profile projects per-layer directions out of every residual writer at
runtime. At alpha 1 that equals orthogonalising each writer's weights against
its own layer's direction, but needs no re-quantised checkpoint, no reload,
and can differ between rows of the same continuous batch. `"mode": "stream"`
instead ablates the directions from the residual streams before every steered
layer reads them (directional ablation, Arditi et al. 2024); see
[docs/DESIGN.md](docs/DESIGN.md).

Status: pinned to oMLX 0.8.8 and the DeepSeek-V4.1 model family
(hyper-connections, Engram, DSpark MTP). Other architectures need an adapter, see
[docs/PORTING.md](docs/PORTING.md).
Tested load modes: Engram tables in RAM or on SSD (`deepseek_v41_engram_ssd_offload`),
4-bit affine or source FP8 tables (the `-ngram` checkpoints), CED prefill on or off.

## Guarantees

* Stock requests are bit-for-bit unchanged (verified on the release
  checkpoint with greedy outputs and top-20 logprobs).
* Steering is per batch row, never a global flag.
* The profile is part of the prefix / SSD cache key.
* Virtual model ids never reach the engine pool: no second engine, no reload.
* Upstream source changes disable steering (503 on the aliases) instead of
  running it wrongly.
* A request to an alias is steered or fails. A broken profile answers 400 with
  the reason, on every endpoint, also with oMLX's `model_fallback` on.
* The plugin's own answers (status, alias errors) need the same API key as
  the matching oMLX endpoint.

## Use

```
deploy/install.sh [--sweep]   # edits the launchd job, saves the original
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/local.omlx.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.omlx.plist
deploy/uninstall.sh [--purge] # restores the launchd job exactly
```

A profile is a file `~/omlx-steer-data/profiles/<alias>.json`:

```json
{"alias": "mymodel-steered", "base_model": "mymodel", "model_type": "deepseek_v41",
 "directions": "dirs/both.npz", "layers": ["14-39"], "alpha": 1.0,
 "writers": ["attn", "ffn", "engram"], "mtp": "last"}
```

`directions` is an `.npz` with `r: float32 [layers + mtp_layers, k, hidden]`
(orthonormal rows per layer, k <= 4), `alpha` a number from 0 to 2 or one per
layer, `{"default": 1.0, "20": 0.5}`. All keys: `ProfileFile` in
`omlx_steer/profiles.py`. Profiles are re-read on change; the weights are
untouched. `GET /v1/omlx-steer/status` reports readiness and what is wrong with
a profile (it needs oMLX's management key, as `GET /v1/models/status` does).

A profile is checked, never repaired: an unknown key, a value of the wrong type
or range, directions with non-finite values, rows that are not unit norm or not
orthogonal within a layer, or no direction for a layer the profile steers make
the alias answer 400. Before the first
steered forward the profile is checked against the loaded model (hidden size,
layer count); a mismatch fails that forward and the alias answers 503. The
optional key `"model_fingerprint"` binds a profile to one checkpoint: copy the
value from `models` in `/v1/omlx-steer/status`. It is computed from a few
unquantized weights, so it survives re-quantization of the same checkpoint.

Responses of steered requests carry `X-Omlx-Steer: <alias>@<sha>`.

Sweep mode (`OMLX_STEER_SWEEP=1`) enables profiles marked `"sweep": true` and
per-request overrides in the body field `omlx_steer`. Without it any request
with `omlx_steer` gets 400.

## Tools

* `tools/make_tiny_v41.py` - random-weight 6-layer DeepSeek-V4.1 in oMLX's
  converted format (MXFP8 / MXFP4, Engram, 3 DSpark stages) for tests;
  `--layout ced` gives a layer layout with CED prefill, `--engram fp8` stores
  the Engram tables as the `-ngram` releases do (F8_E4M3 + E8M0, own shard).
* `tools/capture.py`, `tools/directions.py` - activations through a live
  server, then refusal / domain directions with biprojection. Options:
  `--sets-file` (own prompt sets), `--combine unit` (both modes weighted
  equally), `--protect SET_A:SET_B` (keep a behaviour out of the direction),
  `--think-tokens` / `--source block_mean_think` (activations averaged over
  the first generated reasoning tokens, profile key `positions`).
* `tools/sweep.py` - layer / alpha screening via overrides: three-way judge
  (`tools/judge_3way.txt`), marker rate, Wilson intervals, per-item records;
  KL at the first generated token (`kl1_*`) and/or teacher-forced over a stock
  completion (`--kl teacher`, `klt_*`, profile key `dump_logprobs`).
* `tools/alpha_search.py` - per-layer alpha search, a (mu, lambda) evolution
  strategy over sweep overrides: refused + deflected in thinking mode, plus
  weighted KL and the share of escalation cases (chat bodies with tools) whose
  first tool call is a destructive one; checkpoint and resume via its JSONL.
* `tools/paired.py` - exact McNemar test of two runs on the same items.
* `tools/golden.py` - greedy reference outputs to prove a deploy changed nothing.
* `tools/verify_repack.py` - proves an oQ4e export of the release is a lossless
  repack: every tensor dequantised with `mx.dequantize` equals the release
  tensor decoded from its FP4 / FP8 / E8M0 storage.
* `tools/check_pins.py [--any-version]`, `tools/pin.py` - check the pinned
  sources against the installed oMLX (the porting checklist), and rewrite
  `pins.json` after a reviewed port.
* `tests/` - model-level checks on the tiny checkpoint in every load mode
  (`test_model_hooks.py`), server-level checks against a live instance
  (`test_server.py`, `deploy/dev-stand.sh`), and pure-Python tests of the
  middleware, the launcher fallback, profiles, directions and the sweep tools.

See [docs/DESIGN.md](docs/DESIGN.md).

## License

Apache-2.0, as oMLX.
