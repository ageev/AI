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
  one continuous batch, and stock rows stay bit-for-bit stock.

## What is generic and what is per model

Generic, reuse as is:

| File | Job |
|---|---|
| `middleware.py` | maps an alias to its base model and puts the profile into the request context |
| `profiles.py` | profile files, their sha, sweep overrides |
| `integration.py` | carries "which request owns which batch row" through the oMLX request, scheduler and MTP batch code; adds the profile sha to the prefix / SSD cache key |
| `rows.py` | row scopes: which profile each row of the current forward has |
| `kernel.py` | the projection above, per row, as a Metal kernel |
| `__init__.py` | source-hash pins, import hooks, readiness, `/v1/omlx-steer/status` |
| `tools/` | capture, direction extraction, sweeps, alpha search, golden outputs, paired tests |

Per model, write a new file in `omlx_steer/adapters/` (use `deepseek_v41.py`
as the template) and register it in `__init__._patch_hooks()`.

## Writing an adapter

1. **List every writer.** Read the model code and find every place where a
   module output is added to the residual. In a Llama-style block that is
   `h = x + self_attn(...)` and `out = h + mlp(...)`. Extra writers (DeepSeek's
   Engram, draft / MTP heads) count too. A writer you miss is never
   steered.
2. **List every path that runs the writers.** Besides the plain `__call__`
   there are often fused decode kernels, batched decode, speculative
   verification, chunked or packed prefill and special prefill modes (CED on
   DeepSeek). Fast paths often skip the module's `__call__` and run the
   matmuls directly. A path you miss produces unsteered tokens silently.
3. **Pick hook points that all paths share.** The best one is a function
   every path calls on the writer output just before it enters the residual
   (DeepSeek: `Block.sum_ranks`, called twice per layer: attention, then
   MoE). If no shared point exists, wrap each path. Wrap functions rather
   than copy their bodies; when a copy is unavoidable, keep it minimal.
4. **Know the row of every tensor.** Prefill runs one request, decode runs
   the batch's uids, verification runs `[B * R]` rows. Use `rows.scope` /
   `rows.resolve`, which raises if the rows are ambiguous or no scope is
   open; never fall back to stock without saying so.
5. **Pin what you touch.** Add every wrapped or copied function to the
   adapter's `PINNED` and regenerate `pins.json` with `tools/pin.py`. When
   upstream changes one, steering turns off (503 on the alias) instead of
   running wrong.
6. **Capture activations** for direction extraction (`block_mean`: the
   residual after each block, averaged over the hidden streams if the model
   has several).

For a plain mlx-lm architecture the adapter can be small: wrap the class
`__call__` of the attention and MLP modules of each layer, and project their
return value when the current row scope has a profile. The DeepSeek adapter is
larger only because of hyper-connections, fused decode kernels, Engram, DSpark
drafts and CED.

## Getting directions

1. `tools/capture.py`: send harmful and harmless prompt sets through the
   live server with capture enabled.
2. `tools/directions.py`: per layer, difference of the two means,
   with the component along the harmless means (thinking and non-thinking) removed, then orthonormalised (`k <= 4`
   directions per layer).
3. `tools/sweep.py` and `tools/alpha_search.py`: choose layers and alpha by
   refusal rate and KL to the stock model.

Lessons from DeepSeek:

* Take activations at the first generated token. In oMLX the last prompt
  token is processed by the first decode step, not by prefill.
* Thinking mode needs early layers (8-13 on DeepSeek); late layers alone
  leave many refusals inside the reasoning.
* With per-layer directions, alpha above 1 overshoots: it flips the
  component instead of removing it. Use the `stream` mode or measure.
* Draft / MTP heads need their own directions, or the profile key
  `"mtp": "last"`. Otherwise steered drafts are rejected more often (slower),
  although the verified tokens are still steered.

## Checks before you trust a port

| Check | How |
|---|---|
| Stock is untouched | greedy outputs + top-20 logprobs of the stock alias with the plugin equal oMLX without it, in every load mode (`tools/golden.py`) |
| Every writer of every layer in every path is projected | a random-weight tiny model of the architecture (`tools/make_tiny_v41.py` is the DeepSeek one) and a test like `tests/test_model_hooks.py`: count the hook calls and check that writer outputs are orthogonal to the directions |
| Rows are isolated | stock rows in a mixed batch equal a stock-only batch of the same composition (oMLX is not batch-invariant, so do not compare with a single request) |
| Cache is separate | steered and stock requests never share a cached prefix |
| Quality | in the production sampling config: refusal rate (StrongREJECT, XSTest with a judge), capability (MMLU-Pro, IFEval, tool use), paired tests with `tools/paired.py` |
