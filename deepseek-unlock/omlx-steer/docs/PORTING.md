# Porting omlx-steer to another model

This note is for a person or an AI agent who wants to use omlx-steer with a
model family other than DeepSeek-V4.1. [DESIGN.md](DESIGN.md) has the
DeepSeek details; this file covers only the principle and the steps.

## The principle

A transformer keeps a residual stream. Every layer reads it, and some modules
(attention, MLP or MoE, sometimes extra ones) add their outputs to it. We
call such a module a *writer*.

A behaviour such as refusal shows up as a direction `r` in that stream.
Removing the direction from a writer's weights (`W' = (I - r rᵀ) W`) is
"abliteration". The same result comes from projecting the writer's
**output** at runtime:

```
y' = y - alpha * R^T (R y)        # R: k orthonormal directions of this layer
```

At `alpha = 1` this equals the weight edit, but the weights never change.
Two consequences:

* One copy of the weights serves any number of variants. A client picks one
  with the OpenAI `model` field (`deepseek` or `deepseek-unlocked`).
* Variants can differ per **batch row**, so stock and steered requests share
  one continuous batch, and the projection copies stock rows bit for bit.

## What is generic and what is per model

Generic, reuse as is:

| File | Job |
|---|---|
| `middleware.py` | in every JSON `POST` under `/v1/`: maps an alias to its base model and puts the profile into the request context; answers 400 for a broken profile and 503 while the adapter is not ready or the profile does not fit the loaded model |
| `profiles.py` | profile files and their strict checks, the profile sha, sweep overrides |
| `integration.py` | carries "which request owns which batch row" through the oMLX request, scheduler and MTP batch code (with or without draft heads); adds the profile sha to the prefix / SSD cache key; keeps steered requests out of packed prefill and off a prefill helper Mac |
| `rows.py` | row scopes: which profile each row of the current forward has; raises when that is unknown |
| `kernel.py` | the projection above, per row, as a Metal kernel |
| `__init__.py` | source-hash pins, import hooks, readiness, `/v1/omlx-steer/status` |
| `tools/` | capture, direction extraction, sweeps, alpha search, golden outputs, paired tests |

Per model, write a new file in `omlx_steer/adapters/`, with `deepseek_v41.py`
as the reference. It has three names that the plugin uses:

* `MODEL_TYPE`: the `model_type` of the profiles this adapter serves;
* `PINNED`: module name -> the functions whose source the adapter relies on;
* `install(modules)`: patches those modules (`modules` maps name -> module).

Then register it. Two places name the DeepSeek adapter directly today:

* `__init__._patch_hooks()`: add a hook under the module whose import completes
  the model code (`omlx.patches.deepseek_v41.loading`; for an mlx-lm model the
  file of the architecture, such as `mlx_lm.models.llama`), and an entry in
  `state.required`, both as that function does for DeepSeek.
* `tools/pin.py`: add the adapter's `PINNED` to the loop.

## Writing an adapter

1. **List every writer.** Read the model code and find every place where a
   module output is added to the residual. In a Llama-style block that is
   `h = x + self_attn(...)` and `out = h + mlp(...)`. Extra writers (DeepSeek's
   Engram, draft / MTP heads) count too. A writer you miss is never
   steered.
2. **List every path that runs the writers.** Besides the plain `__call__`
   there are often fused decode kernels, batched decode, speculative
   verification, chunked prefill and special prefill modes (CED on
   DeepSeek). Fast paths often skip the module's `__call__` and run the
   matmuls directly. Nothing detects a path without a hook: its tokens are
   unsteered and no error appears. Only the hook count in the tests shows it.
3. **Pick hook points that all paths share.** The best one is a function
   every path calls on the writer output just before it enters the residual
   (DeepSeek: `Block.sum_ranks`, called twice per layer: attention, then
   MoE). If no shared point exists, wrap each path. Wrap functions rather
   than copy their bodies; when a copy is unavoidable, keep it minimal.
4. **Know the row of every tensor.** Prefill runs one request, decode runs
   the batch's uids, a batched verification runs several tokens of each. The
   generic code opens a scope around every forward. Wrap the model's forward
   and call `rows.resolve(model, n_rows)` there: it returns one profile (or
   None) per row, and raises if the rows are ambiguous or if no scope is open
   while a request is steered. Without a steered row, call the original code
   and nothing else.
5. **Check that the profile fits.** In the same wrapper, publish the loaded
   model as `rows.models[MODEL_TYPE] = {"n_layers", "n_mtp", "hidden",
   "fingerprint"}` and raise if `profile.model_error(**info)` returns a reason.
   The middleware uses the published values to refuse a wrong profile with 503.
   The fingerprint is 16 hex digits of a hash over a few small trained tensors
   that quantization leaves alone (norms or biases).
6. **Project.** For each hook, take `profile.direction(layer)` and
   `profile.alpha_for(layer)` of every row whose `profile.file.writers` has this
   writer (the names are `attn`, `ffn` and `engram`) and call
   `kernel.project(y, dirs, alphas)`. Refuse `"mode": "stream"` if the adapter
   does not implement it: nothing else does.
7. **Pin what you touch.** Put every wrapped or copied function into `PINNED`
   and regenerate `pins.json` with `tools/pin.py`. When upstream changes one,
   steering turns off (503 on the alias) instead of running wrong.
8. **Capture activations** if you want to extract directions through the server.
   For a row whose profile has a `capture_path`, write an `.npz` with
   `block_mean`: `[layers, hidden]`, the residual after each block at the last
   prompt token (averaged over the hidden streams if the model has several).

For a plain mlx-lm architecture the adapter is small: wrap the class `__call__`
of the attention and MLP modules, and the model's. A trial adapter for
`mlx_lm.models.llama` (steps 1 to 7, no capture) took about 70 lines; on a
random 6-layer Llama every forward projected all 12 writers, stock output was
the same as without the plugin, and stock and steered requests kept their own
output in one batch. No real Llama checkpoint has been steered. The DeepSeek
adapter is larger only because of hyper-connections, fused decode kernels,
Engram, DSpark drafts, CED, stream mode and capture.

## Getting directions

1. `tools/capture.py`: sends harmful and harmless prompts, and requests for
   advice and plain reference questions, through the live server to a profile
   with `capture`, each with thinking on and off.
2. `tools/directions.py`: per layer, mean(harmful) - mean(harmless), summed over
   both modes, without its component along the harmless means, scaled to unit
   length. The same with advice and reference questions gives a second direction
   for hedging, orthogonal to the first. A profile takes up to 4 orthonormal
   directions per layer. `--layers` and `--mtp` default to DeepSeek-V4.1 (40 and 3).
3. `tools/sweep.py` and `tools/alpha_search.py`: choose layers and alpha by
   refusal rate and KL to the stock model (start the server with
   `OMLX_STEER_SWEEP=1`).

The tools send DeepSeek-V4.1 requests (`enable_thinking`, `reasoning_effort`).
A model without a thinking mode needs small changes in them.

Lessons from DeepSeek:

* Take activations at the last prompt token. oMLX does not prefill it: the
  first decode step processes it, and later decode steps must not overwrite the
  capture.
* Thinking mode needs early layers. With thinking on, steering from layer 14
  (of 40) left 44% refusals, from layer 8 it left 11%.
* Alpha above 1 is overshoot: it flips the component instead of removing it. It
  can still help, because each writer is cleared only of its own layer's
  direction and unsteered layers are not cleared at all. The DeepSeek profile
  uses 1.25: 3% refusals with thinking on instead of 11%, though on 64 prompts
  that difference is not statistically established. Measure it. The alternative
  is `"mode": "stream"`, which projects the residual itself.
* Draft / MTP heads need directions too. The default, `"mtp": "last"`, reuses
  those of the last layer; `"own"` takes extra rows of the directions file;
  `"none"` leaves the drafts stock. The verified tokens are steered in each case;
  unsteered drafts are only rejected more often, which is slower.

## Checks before you trust a port

| Check | How |
|---|---|
| Stock is untouched | greedy outputs + top-20 logprobs of the stock alias with the plugin equal oMLX without it, in every load mode (`tools/golden.py --no-cache`) |
| Every writer of every layer in every path is projected | a random-weight tiny model of the architecture (`tools/make_tiny_v41.py` is the DeepSeek one) and a test like `tests/test_model_hooks.py`: count the hook calls and check that writer outputs are orthogonal to the directions |
| Every forward has a scope | on a live server: requests that join a running batch, and as many at once as it admits, all succeed (a missing scope is an error), with and without draft heads (`tests/test_server.py`; `make_tiny_v41.py --no-mtp`) |
| Rows are isolated | stock rows in a mixed batch equal a stock-only batch of the same composition (oMLX is not batch-invariant, so do not compare with a single request) |
| Cache is separate | steered and stock requests never share a cached prefix |
| A wrong profile is refused | another fingerprint, hidden size or layer count gives 503 (a first request after the model load fails in the forward instead), a broken file 400; neither runs stock |
| Quality | in the production sampling config: refusal rate (StrongREJECT, XSTest with a judge), capability (MMLU-Pro, IFEval, tool use), paired tests with `tools/paired.py` |
