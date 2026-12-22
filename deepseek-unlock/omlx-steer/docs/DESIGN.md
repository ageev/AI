# omlx-steer design

## Goal

Serve several behaviour variants of one model from a single copy of its
weights. A variant is a *steering profile*: per-layer directions that are
projected out of the residual writers at runtime (directional ablation), with
a per-layer strength. Clients pick a variant through the OpenAI `model` field.
Weights in memory never change, the stock model stays bit-for-bit stock, and
requests of different variants share one continuous batch.

Directional ablation of a writer `W` (`W' = (I - r rᵀ) W`) gives the output
`W'x = Wx - r (rᵀ W x)`. Projecting the writer's output at runtime is
mathematically the same operation as orthogonalising its weights, without
requantising a 4-bit checkpoint, and the projection can differ per request.

That equivalence is per writer and needs care:

* It holds at `alpha = 1` with the writer's own layer direction. With
  `alpha != 1` the component along `r` after the writer is `(1 - alpha) c`;
  at 1.25 that is a sign-flipped `-0.25 c`, added by every one of the 65
  steered writers. That is overshoot, not ablation.
* With per-layer directions, a writer at layer `l` is cleared of `r_l` only.
  Its component along `r_l'` for a later layer `l'` survives, and the
  embeddings and the unsteered layers (0-7 in the published profile) are not
  projected at all. The residual a later layer reads therefore still carries
  a refusal component; alpha > 1 compensates for it by overshooting.

Profiles therefore have two modes (`"mode"`, default `"writer"`):

* `writer`: project the outputs of the listed writers (the published
  behaviour, unchanged).
* `stream`: directional ablation of the residual itself, as in Arditi et al.
  2024: every hyper-connection stream is projected,
  `h_j <- h_j - alpha_l R_l^T (R_l h_j)`, before steered layer `l` reads it,
  and once more after the last block (`"stream_final"`, default true in
  stream mode). See "Stream mode" below.

## Request path

```
HTTP body {"model": "<alias>"}            middleware.py
  -> profile resolved (file on disk, sha)  profiles.py
  -> body rewritten to base model id; profile in request context
  -> oMLX resolves / leases the loaded engine exactly as for the base model
  -> Request.__init__ pins the profile      integration.patch_request
  -> scheduler binds request -> uid         integration.patch_priming (bind_uid)
  -> every forward runs in a row scope      rows.py
       prefill: the request being prefilled
       decode: GenerationBatch.uids, also for a checkpoint without draft heads
       MTP helpers: their own row batch / subset
  -> model hooks read the row profiles      adapters/deepseek_v41.py
```

Because the engine pool only ever sees the base model id, there is no second
engine entry, no memory accounting change, no reload and no eviction. oMLX's
own exposed profiles are deliberately not used: they carry engine-construction
settings and a signature change unloads and reloads the model.

## Per-row semantics

A forward's rows come from a scope listing one profile (or `None`) per row.

* All rows stock: every hook calls straight through; output is bit-identical.
* All rows one profile: the profile applies to the whole tensor.
* Mixed: batched paths use a positional per-row mask (`[B]`, or `[B*R]` for
  MTP verify blocks); the generic per-row path learns the current row from
  `DeepseekV41Cache.extract(idx)`. Stock rows inside a mixed batch are copied
  untouched by the kernel.
* A forward outside of any scope while requests are steered, or in a mixed
  scope whose length does not match its rows, raises `_MtpStepFallback`: an
  MTP step falls back to the standard step, anything else fails the request.
  It never silently runs stock. DSpark drafts of shared draft jobs are matched to
  their request through the request's own draft cache; when several requests
  draft in one pass, each row is matched through its own cache.

oMLX itself is not batch-invariant (a request alone and in a batch can differ
slightly), so isolation is defined against a batch of the same composition.

## Prefix / SSD cache

A steered KV differs from the first token on. The profile sha (file content +
directions file sha + any sweep override) is appended to the request's cache
`extra_keys` from token 0, through the same `Request` properties that carry
VLM image hashes, so prefix cache, paged SSD cache, boundary snapshots and MTP
priming sidecars are all keyed by it. Stock requests produce exactly the keys
they produced before.

## Hook points (DeepSeek-V4.1, oMLX 0.8.8)

The residual is `hc_mult = 4` hyper-connection streams. Each writer produces
one `[dim]` vector per token and `hc_post` adds `post_j * x` to stream `j`;
projecting `x` before `hc_post` equals orthogonalising that writer's weights
(at alpha 1) regardless of stream mixing.

| Writer | Where | Hook |
|---|---|---|
| attention (`wo_a` grouped + `wo_b`) | generic, fused decode, batched decode, MTP verify | `Block.sum_ranks` (1st call) |
| MoE (shared + routed) | same four paths | `Block.sum_ranks` (2nd call) |
| Engram value | `Engram.__call__` | copy with one inserted line |
| DSpark stages 40-42 | `DSparkBlock.__call__`, `decode_fused.draft_block_nb` | copies with projections |

All four main-model paths pass both writer outputs through `blk.sum_ranks`
(a no-op without tensor parallelism) right before they enter the streams.
The hook tells them apart by call parity per layer (even = attention, odd =
MoE). Explicit tagging is not possible without new pins: the fused decode
paths never call `blk.attn` / `blk.ffn` through `__call__` (`gemv_fp8_nb` on
`att.wo_b`, `fused_decode_moe` on `blk.ffn`). A guard checks the assumption
after every steered forward: a layer with an odd `sum_ranks` count is logged
once at ERROR and counted in `stats.parity_errors` of
`GET /v1/omlx-steer/status`.

CED prefill (decoder half on the trailing window only, plus the replay of a
skipped window) runs the decoder layers through `Block.__call__` with
`ced_tail`, so the same `sum_ranks` hook covers it; the midpoint layer's global
KV is projected from encoder-final states that the steered encoder layers
already wrote. Engram SSD offload swaps only `Engram.embed` for
`DiskEngramEmbedding` (rows read from the checkpoint, FP8 or affine), and the
hooked `Engram.__call__` is unchanged. `tests/test_model_hooks.py --ced
--engram-ssd` checks stock bit-identity and that every writer of every layer is
projected in these modes.

Other paths and how they relate to the hooks:

* M5 tensor-unit (NAX) kernels (`decode_nax.py`) and the oQh trellis
  variants (`_qa_kv_nb`, `_q_nb`, `_out_nb`, `_ffn_nb`) replace matmuls
  inside a writer, not the writer boundary: both outputs still pass through
  `sum_ranks`.
* `Engram.__call__` takes a `verify` flag (MTP verify blocks of one request
  project row by row); the hooked copy follows it.
* The DSpark depth controller (`_next_draft_depth`, `ConfidenceCut`) changes
  how many draft tokens are proposed, not which rows they belong to; the row
  scoping around `_dspark_draft_jobs` and `_advance_group` wraps whole calls.
* Packed prefill (`LanguageModel._forward_packed`): concurrent prefill chunks
  run as one sequence, and `_packed_block` calls `hc_post` without
  `sum_ranks`, so per-row steering is impossible there. The `Request` hook
  sets oMLX's own `packed_prefill_excluded` on steered requests, which
  `Scheduler._plan_prefill_rows` (pinned) reads to keep them out of every
  pack, as head and as companion; they take the one-request prefill path and
  stock requests keep packing. The scheduler wrapper still refuses a pack
  that holds a steered row.
* A prefill helper Mac runs the first layers without the hooks, so
  `Scheduler._start_helper_prefill` (pinned) refuses steered requests and they
  prefill on this Mac. A model served by a cluster runs in other processes,
  which the plugin does not patch: do not point a profile at one.
* Shared live prefixes between concurrent requests (`_publish_live_prefix`)
  compare the cache keys of both requests from token 0
  (`_common_key_prefix_len`), so the profile salt keeps stock and steered
  prefixes apart, as it does in the stored cache.
* DSpark draft stages take a fused kernel (`decode_fused.draft_block_nb`) from
  inside `DSparkBlock.__call__` once every request's context ring is full. The
  hooked call keeps that branch: steered rows run a pinned copy of
  `draft_block_nb` with the generic stage's projections at the same points
  (streams in, attention output, MoE output, stage output); stock rows call
  the upstream method. On the generic stage instead, unlocked decoded at about
  91% of stock rather than 95%. `tests/test_model_hooks.py` (15.) checks that
  both paths take the fused kernel, that a mixed pass gives each row its own
  result, and that the copy projects the same sites and steers in the same
  direction as the generic stage.
* Batched DSpark activation (`_forward_decode_batched(..., capture=True)`)
  returns the target hidden too; the wrapper passes `capture` through. Its
  hidden is taken before the steered layer entry, as in the per-row path.
* CED prefill keeps the decoder context across chunks (exact tail) and can
  restore a deferred decoder replay from an SSD snapshot (`_restore_pending`):
  both run through the hooked `_forward` / `Block.__call__` of the same row.
* The 1214 BOS-sink routing guard (`Gate._sink_penalty`) changes expert choice
  inside the MoE writer, not the writer boundary.
* An exact repeat of a prompt reuses its cached prefix, which is not
  bit-identical to a fresh prefill (stock and steered alike), so determinism
  is tested between two cache hits.

## Stream mode

`h_j <- h_j - alpha_l R_l^T (R_l h_j)` for each stream `j` acts on the hidden
dimension; `comb` and `post` act on the stream index, so the projection
commutes with the stream mixing, and at alpha 1 it is idempotent. Residual
reads of a steered layer `l` and what keeps each one clean:

| Read | Path | Hook |
|---|---|---|
| Engram gate (layers with Engram; runs in the model loop before the block) | all | streams projected at `Engram.__call__` input, Engram value projected too |
| attention `hc_mixes` + `hc_pre` | generic, CED tail / replay, fused decode, verify | streams projected at `Block.__call__`, `decode_block_nb`, `decode_block_verify_nb` entry |
| MoE `hc_mixes` + `hc_pre` (after attention's `hc_post`) | all | attention output projected with `R_l` (`sum_ranks`, 1st call) |
| final norm / head | all | streams projected after the last block with the last steered layer's directions |
| DSpark stage | drafts | stage input streams, attention output, last stage output |

Engram: with `P_l = I - alpha R_l^T R_l` linear, `P_l h_j + g_j P_l v =
P_l (h_j + g_j v)`, so the block receives exactly one application of `P_l` to
the Engram-updated residual, for any alpha; the gate `g` is computed from the
projected streams (the ablated model's read). The Engram output is marked as
clean for its layer so the block entry does not project it twice; the same
mark keeps `Block.__call__` -> `decode_block_verify` -> `decode_block_verify_nb`
from projecting twice. `decode_block` and `decode_block_verify` are reached
only through `Block.__call__`, so they need no wrapper. The MoE writer is not
projected: the next layer's entry projection or the final projection cleans
it. The `writers` key is not used in stream mode.

The Metal kernel handles the streams unchanged: `[B, T, hc, D]` is `B` groups
of `T * hc` vectors (verify blocks: `[B, R, hc, D]`, groups of `R * hc`).
A stream profile with alpha > 1 is allowed (sweeps need it) and logged once.

Not covered: the DSpark target hidden that the main model hands to the
drafts is taken before the target layers' entry projection. It only affects
draft acceptance, never the verified tokens.

`tests/test_model_hooks.py` checks, on every forward path and with
`--ced` / `--engram-ssd`, that an alpha-0 stream profile is bit-identical to
stock, that stock rows of a mixed batch are untouched, and that every read
above has `max_j |R_l h_j| / |h_j| < 1e-3` (the fp32 projection stored in
bf16 leaves about 1e-4).

## Fail-closed upstream drift

`pins.json` holds the sha256 of the source of every upstream function the
hooks rely on, and `SUPPORTED_OMLX` the one oMLX version they were reviewed
for. A module is patched only on that version and only if all its pins
match; any mismatch, or a patch that fails, keeps the stock path and makes
every steering alias answer 503. All modules are checked when the model loads,
also those oMLX imports later. `deploy/launch.py` starts stock oMLX with the
same 503 guard if the plugin cannot even be imported.

## Aliases never fall through

With oMLX's `model_fallback` on, a model id oMLX does not know is answered by
the default model. The middleware therefore takes every JSON `POST` under
`/v1/` that names an alias, not only the chat endpoints, and every
`<alias>.json` in the profiles directory stays an alias even when its profile
cannot be used: a file that does not parse, an unknown key, a value out of
range, directions that are missing or broken, or a sweep profile while sweep
mode is off all answer 400 with the reason. The status lists the reason under
`error`.

## Authentication

The plugin's own answers (`GET /v1/omlx-steer/status`, and the 400 / 503
errors of an alias) are given only to a caller that oMLX would let through:
the middleware first sends the request's headers to `GET /v1/models/status`
(management key) for the status, or `GET /v1/models` (inference key) for an
error, and returns oMLX's answer unchanged if it is not 200. The plugin thus
follows oMLX's key settings (sub keys, unauthenticated inference, loopback
without a key) without reading them. Steered inference itself is an ordinary
oMLX request after the body rewrite and goes through oMLX's own checks.

## Kernel

`kernel.py` does `y - alpha * Rᵀ (R y)` for one token per threadgroup in one
dispatch, `R` up to 4 orthonormal rows in fp32, alpha per row (0 = untouched
copy). It matches the same projection in MLX ops within one bf16 step. The
number of tokens per row is an input, not a template argument: Metal would
otherwise compile the kernel again for every new prompt length (about 40 ms).

## Capture

A capture profile records, at the last processed token of each forward, the
attention and MoE outputs, the mean of the four streams after each block and
`hc_pre(h, pre)`, plus optionally the full next-token log-probabilities.
Captures run through the ordinary scheduler (`max_tokens 1`), so no second
model instance is needed.

### Teacher-forced log-probs (`dump_logprobs`)

`"dump_logprobs": {"from_token": N, "topk": K, "support": TAG}` (needs
`capture`) adds, for every prompt position p >= N, the top-K token ids and
log-probs (`lp_top_ids`, `lp_top`), the log-prob of the actual next prompt
token (`lp_next_id`, `lp_next`; -1 / nan at the last position), and with
`support` the log-probs at the top ids of an earlier dump `TAG.npz` in the same
capture dir (`lp_support_ids`, `lp_support`). `lp_pos` lists the positions.

* oMLX prefills tokens 0..N-2 in chunks and feeds token N-1 to the first
  decode forward. Every forward of a dumping request appends its positions
  (the start is the request cache's size before the forward); the last
  position of a chunk waits for the first token of the next forward to get
  its next-token log-prob. The first decode forward closes the dump, and
  `_finish_capture` writes it with the capture record.
* A CED chunk runs the decoder on its last `window_size` tokens only, so its
  logits before the tail are not real. A dumping request therefore prefills
  with the full decoder (`_ced_prefill` dropped for that request only: one
  request per prefill chunk). The cache state it leaves is the non-CED one, a
  supported mode.
* No prefix-cache hit can skip positions: the dump spec and the tag are part
  of the profile sha, hence of the cache salt, and capture requests never
  store their KV (`skip_cache_store`). The server test sends the prompt to
  stock first and checks that the dump still starts at `from_token`.
* The values are those of the server's own chunking. Chunked prefill and one
  full forward of the same tokens do not agree bit for bit (on the random
  tiny model by up to 1-2 in log-prob); stock and candidate dumps of one
  token sequence get the same chunks, which is what a KL needs. The model
  test compares a dump with stock run on the same chunks: bit-identical.
* A request with the same tag as an existing file writes nothing (as for
  activation captures); two concurrent requests with one tag share a buffer.
  Use one tag per request.

`tools/sweep.py --kl teacher` builds on it: a stock greedy completion per
prompt, then stock and candidate dumps of prompt + completion through
`/v1/completions`, KL on the stock top-k support plus a tail bucket
(`tools/teacher_kl.py`).

### In-think positions (`positions`)

`"positions": {"think_tokens": N, "stop_id": T}` (needs `capture`) also
averages `block_mean` and `block_pre` over the first N generated tokens
(`block_mean_think`, `block_pre_think`, `think_count`), stopping early at
`stop_id` (the `</think>` token, excluded). The ordinary last-prompt-token
record is kept and the file is written once the average is complete; a
request that ends first writes nothing (`capture.py` reports it).

* The first decode forward processes the last prompt token; every later
  decode forward starts with a newly committed token. During the decode
  phase the block wrappers keep every position of these rows (`_Forward.seq`).
* An MTP verify forward `[committed, draft_1, ...]` also carries drafts, and
  an accepted draft is never processed again, so it must be counted from
  this forward. With greedy decoding (what `capture.py` sends) draft i is
  accepted iff the earlier drafts were and the target argmax at position
  i - 1 equals it, which the forward's own logits tell; rejected drafts are
  left out. Sampling would break that rule: use temperature 0.
* The model test runs a verify block with one accepted and one rejected
  draft and compares the average with last-token captures of the same
  tokens; the server test runs it through the scheduler with MTP on.
