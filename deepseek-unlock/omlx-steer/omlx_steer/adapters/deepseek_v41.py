"""DeepSeek-V4.1 adapter: project steering directions out of every residual writer.

V4.1 carries the residual as hc_mult = 4 hyper-connection streams. Each writer
(attention, the whole MoE block, Engram) produces one [dim] vector per token
that ``hc_post`` adds into all four streams with weights ``post_j``. Projecting
that vector before ``hc_post`` is exactly equivalent to orthogonalising the
writer's output weights, independent of the stream mixing.

Hook points (oMLX 0.8.7, ``omlx/patches/deepseek_v41``):
  * ``Block.sum_ranks`` - every path (generic, fused decode, batched decode,
    MTP verify) passes the attention output and the MoE output through it,
    in that order, right before they enter the streams.
  * ``Engram.__call__`` - adds ``gate_s * value`` to each stream; ``value`` is
    projected (copy of the upstream body with one inserted line).
  * ``DSparkBlock.__call__`` - the three draft (MTP) stages call ``hc_post``
    directly; copy of the upstream body with projections inserted, and of its
    fused branch ``decode_fused.draft_block_nb`` (oMLX 0.8.7) likewise.
  * ``LanguageModel._forward`` / ``_forward_decode_batched`` /
    ``_forward_verify_batched`` and ``DeepseekV41Cache.extract`` - track which
    batch row the current tensors belong to.

With no steered row in a forward, every hook calls straight through to the
upstream code: stock output is bit for bit unchanged.

Stream mode (profile ``"mode": "stream"``) is directional ablation of the
residual itself (Arditi et al. 2024): every hyper-connection stream is
projected, h_j <- h_j - alpha_l R_l^T (R_l h_j), before steered layer l reads
it. The projection acts on the hidden dimension and ``comb`` / ``post`` act
on the stream index, so it commutes with the stream mixing. Reads of the
residual by layer l, in execution order, and what keeps each one clean:

  1. Engram (layers with one): runs in the model loop *before* the block and
     reads h for its gate. The streams are projected at Engram's input, and
     its value (the only thing it adds) is projected too. Linearity of P_l =
     I - alpha R_l^T R_l gives P_l h_j + g_j P_l v = P_l (h_j + g_j v): the
     block receives exactly one application of P_l to the Engram-updated
     residual, for any alpha; only the gate g is computed from the projected
     streams, which is the ablated model's read. The Engram output is marked,
     so the block entry does not project it a second time.
  2. Attention (hc_mixes + hc_pre at the block entry): streams projected at
     the block entry (``Block.__call__``, ``decode_block_nb``,
     ``decode_block_verify_nb``; ``decode_block`` / ``decode_block_verify``
     are only reached through ``Block.__call__``, whose projected input they
     receive, so they need no wrapper of their own).
  3. MoE (hc_mixes + hc_pre after attention's hc_post): attention of the same
     layer has written into the streams in between. Its output is projected
     with R_l (``sum_ranks``, first call), so R_l (post_j x' + sum_i comb_ij
     h_i) = 0 at alpha 1. This writer projection is part of stream mode; the
     MoE output is not projected (the next layer's entry or the final
     projection cleans it).
  4. Final norm / head: after the last block the streams are projected with
     the last steered layer's directions (``stream_final``, default true).

DSpark stages get the same treatment with their own stage directions (input
streams, attention output, and the last stage's output with stream_final).
Not covered: the DSpark target hidden that the main model hands to the
drafts is captured before the target layers' entry projection; it only
affects draft acceptance, never the verified tokens.

Packed prefill (``LanguageModel._forward_packed``, oMLX 0.8.7) bypasses
``sum_ranks``; steered requests are kept out of packs by the scheduler
integration (``Request.packed_prefill_excluded``).
"""

from __future__ import annotations

import contextvars
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from .. import rows as R
from ..kernel import project
from ..profiles import ProfileError

logger = logging.getLogger("omlx_steer")

MODEL_TYPE = "deepseek_v41"

# Functions whose source is pinned (see pins.json). The copies below mirror
# Engram.__call__ and DSparkBlock.__call__ of this exact source.
PINNED = {
    "omlx.patches.deepseek_v41.language": [
        "Block.__call__",
        "Block.sum_ranks",
        "LanguageModel._forward",
        "LanguageModel._forward_decode_batched",
        "LanguageModel._forward_verify_batched",
        "hc_post",
    ],
    "omlx.patches.deepseek_v41.decode_fused": [
        "decode_block",
        "decode_block_nb",
        "decode_block_verify",
        "decode_block_verify_nb",
        "draft_block_nb",
    ],
    "omlx.patches.deepseek_v41.engram": ["Engram.__call__"],
    "omlx.patches.deepseek_v41.dspark": ["DSparkBlock.__call__", "proposal_hidden"],
    "omlx.patches.deepseek_v41.cache": ["DeepseekV41Cache.extract"],
}

FWD: contextvars.ContextVar = contextvars.ContextVar("omlx_steer_fwd", default=None)


@dataclass
class _Forward:
    rows: tuple
    mode: str = "rows"  # "rows": one row at a time; "positional": [n, ...] tensors
    current: int = 0
    offset: int = 0
    n: int = 1
    cursor: int = 0
    calls: dict = field(default_factory=dict)
    capture: dict = field(default_factory=dict)
    seq: dict = field(default_factory=dict)  # decode phase, "positions" rows: every position
    # Stream mode: (layer, h) of the latest streams already projected for that
    # layer (one slot only: holding every layer's input would pin a prefill's
    # activations), and the last block output already given the final projection.
    mark: tuple = (None, None)
    final: object = None

    def active_rows(self):
        if self.mode == "rows":
            return (self.rows[self.current],)
        return self.rows[self.offset : self.offset + self.n]


def _impl(profiles, dirs) -> str:
    """One implementation per projection call: the MLX reference if any
    projecting row asks for it ("mlx" is the reference), else the kernel."""
    if any(d is not None and p.impl == "mlx" for p, d in zip(profiles, dirs)):
        return "mlx"
    return "kernel"


def _apply(st: _Forward, layer: int, y, writer: str):
    rows = st.active_rows()
    dirs, alphas = [], []
    for p in rows:
        d = None
        if p is not None and (writer in _STREAM_WRITERS if p.stream else writer in p.writers):
            d = p.direction(layer)
        dirs.append(d)
        alphas.append(p.alpha_for(layer) if d is not None else 0.0)
    if all(d is None for d in dirs):
        return y
    return project(y, dirs, alphas, impl=_impl(rows, dirs))


# Writers projected in stream mode (the profile's "writers" list is not used
# there): attention, read by the MoE of the same layer, and the Engram value.
_STREAM_WRITERS = ("attn", "engram")


def _stream_dirs(rows, layer_of):
    """Per-row directions / alphas of stream-mode rows; ``layer_of(p)`` -> layer or None."""
    dirs, alphas = [], []
    for p in rows:
        d, layer = None, None
        if p is not None and p.stream:
            layer = layer_of(p)
            d = None if layer is None else p.direction(layer)
        dirs.append(d)
        alphas.append(p.alpha_for(layer) if d is not None else 0.0)
    return dirs, alphas


def _stream_in(st: _Forward, layer: int, h):
    """Streams ``h`` [rows, T, hc, D] as steered layer ``layer`` must read them."""
    if st.mark[0] == layer and st.mark[1] is h:
        return h  # already projected for this layer (Engram output, outer wrapper)
    rows = st.active_rows()
    dirs, alphas = _stream_dirs(rows, lambda p: layer)
    if all(d is None for d in dirs):
        return h
    out = project(h, dirs, alphas, impl=_impl(rows, dirs))
    st.mark = (layer, out)
    return out


def _stream_out(st: _Forward, layer: int, n_layers: int, out):
    """After the last block: project the streams that reach the final norm."""
    h = out[0]
    if layer != n_layers - 1 or h is st.final:
        return out
    rows = st.active_rows()
    dirs, alphas = _stream_dirs(rows, lambda p: p.final_layer(n_layers))
    if all(d is None for d in dirs):
        return out
    h = project(h, dirs, alphas, impl=_impl(rows, dirs))
    st.final = h
    return (h, *out[1:])


def model_fingerprint(model) -> str:
    """16 hex digits identifying a checkpoint: sha256 of the hyper-connection
    bias vectors of the first and last block (small, unquantized, trained),
    so a re-quantization of the same checkpoint keeps its fingerprint."""
    parts = [model.layers[0].hc_attn_base, model.layers[-1].hc_ffn_base]
    data = b"".join(np.asarray(x.astype(mx.float32)).tobytes() for x in parts)
    return hashlib.sha256(data).hexdigest()[:16]


def _model_info(model) -> dict:
    info = getattr(model, "_steer_info", None)
    if info is None:
        c = model._config
        info = {"n_layers": c.n_layers, "n_mtp": int(getattr(c, "n_mtp_layers", 0) or 0),
                "hidden": c.dim, "fingerprint": model_fingerprint(model)}
        object.__setattr__(model, "_steer_info", info)
    R.models[MODEL_TYPE] = info
    return info


_parity_logged = [False]


def _check_parity(st: _Forward) -> list:
    """Layers whose ``sum_ranks`` count in this forward is odd.

    The attn / ffn split relies on every path calling ``sum_ranks`` exactly
    twice per layer and row, attention first. The writer cannot be tagged
    explicitly without new pins: the fused decode paths never call
    ``blk.attn`` / ``blk.ffn`` through ``__call__`` (they run ``gemv_fp8_nb``
    on ``att.wo_b`` and ``fused_decode_moe`` on ``blk.ffn`` directly).
    """
    odd = sorted(layer for layer, count in st.calls.items() if count % 2)
    if odd:
        R.stats["parity_errors"] += 1
        if not _parity_logged[0]:
            _parity_logged[0] = True
            logger.error("omlx-steer: odd sum_ranks count in a steered forward, layers %s: the attn/ffn "
                         "split is wrong for this path (counted in stats.parity_errors)", odd)
    return odd


def _capture_targets(st: _Forward):
    """(local row, global row, profile) of capture-profile rows among the active rows."""
    if st.mode == "rows":
        p = st.rows[st.current]
        return [(0, st.current, p)] if p is not None and p.capture is not None else []
    return [
        (i, st.offset + i, p)
        for i, p in enumerate(st.rows[st.offset : st.offset + st.n])
        if p is not None and p.capture is not None
    ]


def _record(st: _Forward, key: str, layer: int, y) -> None:
    targets = _capture_targets(st)
    if not targets:
        return
    n = 1 if st.mode == "rows" else st.n
    view = y.reshape(n, -1, y.shape[-1])
    decode = R.PHASE.get() == "decode"
    for local, glob, p in targets:
        st.capture.setdefault(glob, {}).setdefault(key, {})[layer] = view[local, -1].astype(mx.float32)
        if decode and p.positions is not None and key in _THINK_KEYS:
            st.seq.setdefault(glob, {}).setdefault(key, {})[layer] = view[local].astype(mx.float32)


def install(modules) -> None:
    """Patch the vendor modules. ``modules`` maps module name -> module object."""
    language = modules["omlx.patches.deepseek_v41.language"]
    engram_mod = modules["omlx.patches.deepseek_v41.engram"]
    dspark_mod = modules["omlx.patches.deepseek_v41.dspark"]
    cache_mod = modules["omlx.patches.deepseek_v41.cache"]
    try:
        from omlx.patches.mlx_lm_mtp.batch_generator import _MtpStepFallback
    except Exception:  # pragma: no cover - MTP package missing
        _MtpStepFallback = RuntimeError

    Block = language.Block
    LanguageModel = language.LanguageModel
    hc_post = language.hc_post
    hc_pre = language.hc_pre
    hc_mixes = language.hc_mixes

    # -- Block.sum_ranks: attention and MoE outputs of every path ------------
    orig_sum_ranks = Block.sum_ranks

    def sum_ranks(self, x):
        y = orig_sum_ranks(self, x)
        st = FWD.get()
        if st is None:
            return y
        layer = self.attn._layer
        count = st.calls.get(layer, 0)
        st.calls[layer] = count + 1
        writer = "attn" if count % 2 == 0 else "ffn"
        _record(st, writer, layer, y)
        return _apply(st, layer, y, writer)

    Block.sum_ranks = sum_ranks

    # -- Block.__call__: stream-mode entry / final projection, capture -------
    orig_block_call = Block.__call__

    def block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
        st = FWD.get()
        if st is None:
            return orig_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=ced_tail)
        layer = self.attn._layer
        h = _stream_in(st, layer, h)
        out = orig_block_call(self, h, pre, cache, shared, start, image_mask, ced_tail=ced_tail)
        if _capture_targets(st):
            _record_block(st, layer, *out)
        return _stream_out(st, layer, self._config.n_layers, out)

    Block.__call__ = block_call

    def _record_block(st, layer, h2, fp):
        _record(st, "block_mean", layer, mx.mean(h2.astype(mx.float32), axis=-2))
        _record(st, "block_pre", layer, hc_pre(h2, fp))

    # The batched paths call the fused block functions directly, not Block.__call__.
    fused = modules["omlx.patches.deepseek_v41.decode_fused"]
    for name in ("decode_block_nb", "decode_block_verify_nb"):
        original = getattr(fused, name)

        def wrapped(blk, h, pre, *args, _original=original, **kwargs):
            st = FWD.get()
            if st is None:
                return _original(blk, h, pre, *args, **kwargs)
            layer = blk.attn._layer
            h = _stream_in(st, layer, h)
            out = _original(blk, h, pre, *args, **kwargs)
            if _capture_targets(st):
                _record_block(st, layer, *out)
            return _stream_out(st, layer, blk._config.n_layers, out)

        wrapped.__wrapped__ = original
        setattr(fused, name, wrapped)

    # -- Engram: project the value written into every stream -----------------
    _engram_call = _make_engram_call(engram_mod)
    orig_engram_call = engram_mod.Engram.__call__

    def engram_call(self, h, ids, image_mask=None, verify=False):
        st = FWD.get()
        if st is None or all(p is None for p in st.active_rows()):
            return orig_engram_call(self, h, ids, image_mask, verify=verify)
        layer = getattr(self, "_steer_layer", None)
        if layer is None:
            raise RuntimeError("omlx-steer: Engram layer id unknown")
        h = _stream_in(st, layer, h)  # stream mode: the gate reads the ablated residual
        out = _engram_call(self, h, ids, image_mask, verify, lambda v: _apply(st, layer, v, "engram"))
        if any(p is not None and p.stream and p.direction(layer) is not None for p in st.active_rows()):
            st.mark = (layer, out)  # P_l h + g P_l v = P_l (h + g v): clean for the block
        return out

    engram_mod.Engram.__call__ = engram_call

    # -- DSpark draft stages ---------------------------------------------------
    DSparkBlock = dspark_mod.DSparkBlock
    orig_dspark_call = DSparkBlock.__call__

    def dspark_call(self, h, pre, cache):
        rows = R.resolve_draft(h.shape[0], cache)
        if all(p is None for p in rows):
            return orig_dspark_call(self, h, pre, cache)
        c = self._config
        stage = self.attn._layer - c.n_layers
        last = stage == c.n_mtp_layers - 1

        def use(p, kind):
            if not p.stream:
                return kind in p.writers  # "attn" / "ffn" writer outputs
            # stream mode: input streams, attention output, last stage's output
            return kind in ("in", "attn") or (kind == "out" and last and p.stream_final)

        def proj(y, kind):
            dirs, alphas = [], []
            for p in rows:
                d = p.mtp_direction(c.n_layers, stage) if p is not None and use(p, kind) else None
                dirs.append(d)
                alphas.append(p.alpha_for(c.n_layers + stage) if d is not None else 0.0)
            return project(y, dirs, alphas, impl=_impl(rows, dirs))

        # Upstream DSparkBlock.__call__ with the writer outputs projected (writer
        # mode) or the streams ablated (stream mode); proj returns its input
        # unchanged where no row projects. Its fused branch (draft_block_nb,
        # oMLX 0.8.7) runs the hooked copy below.
        items = cache if isinstance(cache, list) else [cache]
        if (
            h.shape[0] * h.shape[1] <= fused.MAX_BATCH
            and all(item.keys is not None and item.keys.shape[2] == c.window_size for item in items)
            and fused.supported(self, c)
        ):
            return _draft_block_nb(self, h, pre, items, c, proj)
        h = proj(h, "in")
        ap, ao, ac = hc_mixes(h, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self._config)
        h = hc_post(proj(self.attn(self.attn_norm(hc_pre(h, pre)), cache), "attn"), h, ao, ac)
        fp, fo, fc = hc_mixes(h, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self._config)
        h = hc_post(proj(self.ffn(self.ffn_norm(hc_pre(h, ap)), None), "ffn"), h, fo, fc)
        return proj(h, "out"), fp

    DSparkBlock.__call__ = dspark_call

    def _draft_block_nb(blk, h, pre, items, c, proj):
        """decode_fused.draft_block_nb (pinned) with the same projections as the
        generic stage: streams in, attention output ``a``, MoE output ``f``, and
        the stage output. Rows are request-major ([B, R] flattened), so one
        direction per request covers its R block rows."""
        h = proj(h, "in")
        b_n, r_n = h.shape[0], h.shape[1]
        t_n = b_n * r_n
        hc, dim, w = c.hc_mult, c.dim, c.window_size
        att = blk.attn
        hf = h.reshape(t_n, hc * dim)
        coef_a, x, xq, _ = fused.mix_nb(blk, "attn", c, hf, pre.reshape(t_n, hc))
        ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
        mma = fused.DM.use_mma(t_n)
        qa, kv_in = fused.gemv_fp8_nb(xq, att.wq_a, att.wkv, mma=mma)
        cos, sin = fused._cos_sin_nb(c, False, [item.offset + j for item in items for j in range(r_n)])
        _, qrq, packed = fused.attn_mid_nb(att, qa, kv_in, cos, sin, c)
        q = fused.wqb_rope_nb(att, qrq, cos, sin, c, mma)
        block = packed.reshape(b_n, r_n, -1)
        win = mx.concatenate(
            [part for b, item in enumerate(items) for part in (fused.pack_activation(item.keys[0, 0]), block[b])]
        )
        span = w + r_n
        oq = fused.window_attention_bq(att, q, win, None, {}, cos, sin, c,
                                       win_offs=[b * span for b in range(b_n) for _ in range(r_n)], window=span)
        a = proj(fused.gemv_fp8_nb(fused.woa_nb(att, oq, c, mma), att.wo_b, mma=mma)[0], "attn")
        coef_f, x2, _, h2 = fused.mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
        fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
        f = proj(fused.DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=mma)[0], "ffn")
        h3 = fused.hc_post_nb(f, h2, fo, fc, c)
        return proj(h3.reshape(b_n, r_n, hc, dim), "out"), fp.reshape(b_n, r_n, hc)

    # -- row tracking -----------------------------------------------------------
    Cache = cache_mod.DeepseekV41Cache
    orig_extract = Cache.extract

    def extract(self, idx):
        st = FWD.get()
        if st is not None and st.mode == "rows":
            st.current = idx % len(st.rows) if idx < 0 else idx
        return orig_extract(self, idx)

    Cache.extract = extract

    orig_forward = LanguageModel._forward

    def _forward(self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs):
        if FWD.get() is not None:  # nested (e.g. replay): keep the outer state
            return orig_forward(self, input_ids, cache, inputs_embeds, token_types, **kwargs)
        info = _model_info(self)
        try:
            rows = R.resolve(int(input_ids.shape[0]))
        except R.AmbiguousRows as exc:
            raise _MtpStepFallback(str(exc)) from exc
        if all(p is None for p in rows):
            return orig_forward(self, input_ids, cache, inputs_embeds, token_types, **kwargs)
        for p in rows:
            err = None if p is None else p.model_error(**info)
            if err:
                # Fail the forward rather than steer with directions made for
                # another model; the middleware answers 503 from now on.
                raise ProfileError(f"steering profile {p.alias}@{p.sha} does not fit the loaded model: {err}")
        R.stats["steered_forwards"] += 1
        if not getattr(self, "_steer_engram_ids", False):
            for i, layer in enumerate(self.layers):
                if "engram" in layer:
                    object.__setattr__(layer.engram, "_steer_layer", i)
            object.__setattr__(self, "_steer_engram_ids", True)
        dumps = [(i, p) for i, p in enumerate(rows) if p is not None and p.dump_logprobs]
        start = None
        if dumps:
            # Real logits at every prompt position: a CED chunk runs the decoder
            # on its tail only (zeros, or garbage, elsewhere), so a dumping
            # request prefills the full decoder. Opt-in rows only.
            if kwargs.get("_ced_prefill"):
                kwargs = dict(kwargs, _ced_prefill=False)
            # Prefill chunks skip the vocabulary projection (skip_lm_head);
            # a dump needs it at every prompt position.
            if kwargs.get("skip_logits"):
                kwargs = dict(kwargs, skip_logits=False)
            start = _cache_size(cache)
        st = _Forward(rows=rows)
        token = FWD.set(st)
        try:
            out = orig_forward(self, input_ids, cache, inputs_embeds, token_types, **kwargs)
        finally:
            FWD.reset(token)
        _check_parity(st)
        if dumps:
            _dump_logprobs(dumps, input_ids, out, self._config.vocab_size, start)
        _finish_capture(st, out, self._config.vocab_size)
        if st.seq:
            _think_capture(st, input_ids, out, self._config.vocab_size)
        return out

    LanguageModel._forward = _forward

    orig_fdb = LanguageModel._forward_decode_batched

    def _forward_decode_batched(self, input_ids, cache, skip_logits=False, capture=False):
        st = FWD.get()
        if st is None:
            return orig_fdb(self, input_ids, cache, skip_logits, capture)
        b = int(input_ids.shape[0])
        if st.mode == "positional":  # a MAX_BATCH chunk of an outer batched call
            off = st.cursor
            st.cursor += b
        else:
            off = 0
        saved = (st.mode, st.offset, st.n, st.cursor)
        st.mode, st.offset, st.n, st.cursor = "positional", off, b, off
        try:
            return orig_fdb(self, input_ids, cache, skip_logits, capture)
        finally:
            st.mode, st.offset, st.n, st.cursor = saved

    LanguageModel._forward_decode_batched = _forward_decode_batched

    orig_fvb = LanguageModel._forward_verify_batched

    def _forward_verify_batched(self, input_ids, cache, verify_states, capture, skip_logits=False):
        st = FWD.get()
        if st is None:
            return orig_fvb(self, input_ids, cache, verify_states, capture, skip_logits)
        saved = (st.mode, st.offset, st.n, st.cursor)
        st.mode, st.offset, st.n, st.cursor = "positional", 0, int(input_ids.shape[0]), 0
        try:
            return orig_fvb(self, input_ids, cache, verify_states, capture, skip_logits)
        finally:
            st.mode, st.offset, st.n, st.cursor = saved

    LanguageModel._forward_verify_batched = _forward_verify_batched
    logger.info("omlx-steer: deepseek_v41 hooks installed")


def _make_engram_call(engram_mod):
    """Engram.__call__ of oMLX 0.8.5 to 0.8.7 (unchanged) with ``value`` passed through ``proj``."""
    import math

    import numpy as np

    _project_each = engram_mod._project_each
    dedupe_tuple_ids = engram_mod.dedupe_tuple_ids
    DECODE_ROWS = engram_mod.DECODE_ROWS

    def call(self, h, ids, image_mask, verify, proj):
        c = self._config
        ids_np = np.asarray(ids, dtype=np.int64)
        ids_host, inverse = dedupe_tuple_ids(ids_np, verify)
        rows = self.embed(mx.array(ids_host)).flatten(-2)
        count = math.prod(ids_np.shape[:-1]) if ids_np.ndim >= 2 else 1
        requests = ids_np.shape[0] if ids_np.ndim >= 2 else 1
        if 1 < count <= 8 or ((requests > 1 or verify) and count <= DECODE_ROWS):
            kv = _project_each(self.wkv, rows.reshape(count, -1))
            if kv is None:
                flat = rows.reshape(count, 1, -1)
                kv = mx.concatenate([self.wkv(flat[r : r + 1]) for r in range(count)])
            kv = kv.reshape(*rows.shape[:2], -1)
        else:
            kv = self.wkv(rows)
        if inverse is not None:
            kv = kv[mx.array(inverse, dtype=mx.int32)]
        key, value = mx.split(kv, [c.dim * c.hc_mult], axis=-1)
        value = proj(value)  # omlx-steer: the only change
        key = key.astype(mx.float32).reshape(*h.shape)
        x = h.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x * x, -1) + c.norm_eps) * mx.rsqrt(mx.mean(key * key, -1) + c.norm_eps)
        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        dot = mx.sum(x * weight * key, -1) * inv * c.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
        if image_mask is not None:
            gate = mx.where(image_mask[..., None], 0, gate)
        return (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(h.dtype)

    return call


def _capture_path(p) -> Path:
    return Path(p.capture["dir"]) / f"{p.capture.get('tag') or p.sha}.npz"


def _cache_size(cache):
    try:
        return int(cache[0].size())
    except Exception:  # no cache / not a V4.1 cache: position unknown
        return None


# -- dump_logprobs: teacher-forced log-probs over prompt positions -------------
# oMLX prefills prompt tokens 0..N-2 in chunks and feeds token N-1 to the first
# decode forward. Each forward of a dumping request appends its positions; the
# last position of a chunk waits for the first token of the next forward to
# get its "next prompt token" log-prob. The first decode forward closes the
# dump and _finish_capture writes it with the capture record.
_DUMPS: dict = {}  # capture path -> _Dump, insertion ordered
_MAX_DUMPS = 64  # requests aborted mid-prefill must not pile up


@dataclass
class _Dump:
    next_pos: object = None
    pending: object = None  # log-probs [V] of the last position seen
    parts: list = field(default_factory=list)
    support: object = None  # (positions -> row, top ids) of the reference dump
    closed: bool = False


def _dump_support(spec, target: Path, d: _Dump):
    if d.support is None:
        tag = spec.get("support")
        d.support = False
        if tag:
            import numpy as np

            ref = target.with_name(f"{tag}.npz")
            if ref.exists():
                with np.load(ref) as z:
                    d.support = ({int(q): i for i, q in enumerate(z["lp_pos"])}, z["lp_top_ids"])
            else:
                logger.error("omlx-steer: dump_logprobs support %s not found", ref.name)
    return d.support


def _dump_logprobs(dumps, input_ids, out, vocab: int, start) -> None:
    import numpy as np

    phase = R.PHASE.get()
    logits = out[0] if isinstance(out, tuple) else out
    if phase not in ("prefill", "decode") or logits is None or logits.ndim != 3 or logits.shape[-1] != vocab:
        return
    for glob, p in dumps:
        spec = p.dump_logprobs
        target = _capture_path(p)
        key = str(target)
        if target.exists():
            continue
        d = _DUMPS.get(key)
        if d is None or d.closed:
            if phase != "prefill" or start is None:
                continue  # no prefill seen (fully cached prompt): nothing to align
            d = _DUMPS[key] = _Dump(next_pos=start)
            while len(_DUMPS) > _MAX_DUMPS:
                _DUMPS.pop(next(iter(_DUMPS)))
        n = int(logits.shape[1]) if phase == "prefill" else 1  # decode: the last prompt token only
        ids = np.asarray(input_ids[glob, :n]).astype(np.int64)
        if d.pending is not None:
            last = d.parts[-1]
            last["next_id"][-1] = ids[0]
            last["next"][-1] = float(d.pending[int(ids[0])])
            d.pending = None
        lo = max(0, spec["from_token"] - d.next_pos)
        if lo < n:
            x = logits[glob, lo:n].astype(mx.float32)
            lp = x - mx.logsumexp(x, axis=-1, keepdims=True)
            k = spec["topk"]
            top_ids = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]
            top = mx.take_along_axis(lp, top_ids, axis=-1)
            order = mx.argsort(-top, axis=-1)
            top_ids, top = mx.take_along_axis(top_ids, order, -1), mx.take_along_axis(top, order, -1)
            nxt = mx.array(ids[lo + 1 : n].astype(np.int32))
            nxt_lp = mx.take_along_axis(lp[:-1], nxt[:, None], axis=-1)[:, 0] if n - lo > 1 else mx.zeros((0,))
            pos = np.arange(d.next_pos + lo, d.next_pos + n, dtype=np.int32)
            part = {"pos": pos}
            sup = _dump_support(spec, target, d)
            arrays = [top_ids, top, nxt_lp, lp[-1]]
            if sup:
                rows_of, ref_ids = sup
                idx = np.array([rows_of.get(int(q), -1) for q in pos])
                sid = np.where(idx[:, None] >= 0, ref_ids[np.maximum(idx, 0)], 0).astype(np.int32)
                arrays.append(mx.take_along_axis(lp, mx.array(sid), axis=-1))
            mx.eval(arrays)
            part["top_ids"], part["top"] = np.array(arrays[0], np.int32), np.array(arrays[1], np.float32)
            part["next_id"] = np.concatenate([ids[lo + 1 : n], [-1]]).astype(np.int32)
            part["next"] = np.concatenate([np.array(arrays[2], np.float32), [np.nan]]).astype(np.float32)
            if sup:
                part["support_ids"] = sid
                part["support"] = np.where(idx[:, None] >= 0, np.array(arrays[4], np.float32), np.nan)
            d.parts.append(part)
            d.pending = np.array(arrays[3], np.float32) if phase == "prefill" else None
        d.next_pos += n
        if phase == "decode":
            d.closed = True


def _dump_record(target: Path) -> dict:
    """The closed dump for ``target`` as capture-record arrays (lp_*), or {}."""
    import numpy as np

    d = _DUMPS.get(str(target))
    if d is None or not d.closed:
        return {}
    _DUMPS.pop(str(target))
    names = ("pos", "top_ids", "top", "next_id", "next", "support_ids", "support")
    out = {}
    for name in names:
        chunks = [part[name] for part in d.parts if name in part]
        if chunks:
            out["lp_" + name] = mx.array(np.concatenate(chunks))
    if "lp_pos" not in out:
        out["lp_pos"] = mx.zeros((0,), mx.int32)
    return out


# -- positions.think_tokens: block activations over the first generated tokens ---
# The first decode forward processes the last prompt token (the ordinary
# capture); every later decode forward starts with a newly committed token.
# An MTP verify forward [committed, draft_1, ...] also carries drafts: with
# greedy decoding, draft i is accepted iff all earlier ones were and the target
# argmax at position i - 1 equals it, which the forward's own logits tell.
# Accepted drafts are never processed again, so they are counted here.
_THINK_KEYS = ("block_mean", "block_pre")
_THINK: dict = {}  # capture path -> _Think, insertion ordered
_MAX_THINK = 64


@dataclass
class _Think:
    record: dict  # the ordinary capture record, written once the average is complete
    first: bool = True
    count: int = 0
    sums: dict = field(default_factory=dict)  # key -> layer -> mx [D]
    done: bool = False


def _accepted(ids, logits_row) -> int:
    """Leading drafts (ids[1:]) the target's greedy argmax accepts."""
    import numpy as np

    if len(ids) < 2 or logits_row is None:
        return 0
    am = np.asarray(mx.argmax(logits_row[: len(ids) - 1], axis=-1)).astype(np.int64)
    k = 0
    while k < len(ids) - 1 and am[k] == ids[k + 1]:
        k += 1
    return k


def _think_capture(st: _Forward, input_ids, out, vocab: int) -> None:
    import numpy as np

    if R.PHASE.get() != "decode":
        return
    logits = out[0] if isinstance(out, tuple) else out
    real = logits is not None and logits.ndim == 3 and logits.shape[-1] == vocab
    for glob, keys in st.seq.items():
        p = st.rows[glob]
        target = _capture_path(p)
        t = _THINK.get(str(target))
        if t is None or t.done:
            continue
        ids = np.asarray(input_ids[glob]).astype(np.int64)
        k = _accepted(ids, logits[glob] if real else None)
        n, stop = p.positions["think_tokens"], p.positions.get("stop_id")
        take = []
        for i in range(1 if t.first else 0, k + 1):
            if stop is not None and ids[i] == stop:
                t.done = True
                break
            take.append(i)
            if t.count + len(take) >= n:
                t.done = True
                break
        t.first = False
        if take:
            sel = mx.array(np.array(take, np.int32))
            for key, layers in keys.items():
                acc = t.sums.setdefault(key, {})
                for layer, arr in layers.items():
                    part = mx.sum(arr[sel], axis=0)
                    acc[layer] = part if layer not in acc else acc[layer] + part
            mx.eval([v for layers in t.sums.values() for v in layers.values()])
            t.count += len(take)
        if t.done:
            _THINK.pop(str(target))
            record = dict(t.record)
            for key, layers in t.sums.items():
                order = sorted(layers)
                record[key + "_think"] = mx.stack([layers[i] for i in order]) / max(t.count, 1)
                record[key + "_think_layers"] = mx.array(order, mx.int32)
            record["think_count"] = mx.array(t.count, mx.int32)
            _write_record(target, record)


def _write_record(target: Path, record: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    mx.eval(list(record.values()))
    tmp = target.with_name(target.stem + ".tmp.npz")
    mx.savez(str(tmp), **record)
    tmp.replace(target)


def _finish_capture(st: _Forward, out, vocab: int) -> None:
    """Write each capture row once, from its first decode-phase forward.

    oMLX prefills prompt tokens 0..N-2 and hands the last prompt token to the
    first generation step, so the first forward of the decode phase is the one
    at the last gen-prompt token. Later decode forwards (the generated token,
    MTP warm-up) must not overwrite it.
    """
    if not st.capture or R.PHASE.get() != "decode":
        return
    logits = out[0] if isinstance(out, tuple) else out
    has_logits = logits is not None and logits.ndim == 3 and logits.shape[-1] == vocab
    for glob, keys in st.capture.items():
        p = st.rows[glob]
        target = _capture_path(p)
        if target.exists() or str(target) in _THINK:
            continue
        record = {}
        for key, layers in keys.items():
            order = sorted(layers)
            record[key] = mx.stack([layers[i] for i in order])
            record[key + "_layers"] = mx.array(order, mx.int32)
        if p.dump_last_logprobs and has_logits:
            last = logits[glob, -1].astype(mx.float32)
            record["logprobs"] = (last - mx.logsumexp(last)).astype(mx.float16)
        if p.dump_logprobs:
            record.update(_dump_record(target))
        if p.positions is not None:  # written once the think average is complete
            mx.eval(list(record.values()))
            _THINK[str(target)] = _Think(record=record)
            while len(_THINK) > _MAX_THINK:
                _THINK.pop(next(iter(_THINK)))
            continue
        _write_record(target, record)
