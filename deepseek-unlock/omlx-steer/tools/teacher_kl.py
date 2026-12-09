"""Teacher-forced KL(stock || candidate) from dump_logprobs files (numpy only).

A stock dump gives, per position, the stock top-k ids and log-probs; the
candidate dump of the same token sequence, made with ``"support": <stock tag>``,
gives the candidate log-probs at those same ids. The KL is computed on the
stock top-k support plus one tail bucket (everything else):

    KL = sum_{i in S} p_i (log p_i - log q_i) + p_tail (log p_tail - log q_tail)

Merging tokens into one bucket can only lower a KL (log-sum inequality), so
this is a lower bound of the full-vocabulary KL that is tight when the stock
top-k holds almost all the mass.
"""

import numpy as np

_TINY = 1e-12


def tail_kl(top, support):
    """Per-position KL. ``top``: stock log-probs [P, k]; ``support``: candidate
    log-probs at the same ids [P, k]. Returns [P] (nan where support is nan)."""
    top = np.asarray(top, np.float64)
    sup = np.asarray(support, np.float64)
    p = np.exp(top)
    body = np.sum(p * (top - np.maximum(sup, -1e4)), axis=-1)
    p_tail = np.clip(1.0 - p.sum(-1), 0.0, 1.0)
    q_tail = np.clip(1.0 - np.exp(sup).sum(-1), _TINY, 1.0)
    tail = np.where(p_tail > 0, p_tail * (np.log(np.maximum(p_tail, _TINY)) - np.log(q_tail)), 0.0)
    out = body + tail
    return np.where(np.isnan(sup).any(-1), np.nan, out)


def completion_mask(pos, first, n_tokens):
    """Positions that predict a completion token: first .. n_tokens - 2
    (``first`` = prompt length - 1; position n_tokens - 1 predicts past the end)."""
    pos = np.asarray(pos)
    return (pos >= first) & (pos <= n_tokens - 2)


def split_think(pos, think_end):
    """(in_think, post_think) masks. ``think_end``: index of the ``</think>``
    token in the sequence, or None if the reasoning never closed. Position p
    predicts token p + 1, so p < think_end predicts a reasoning token or the
    closing tag itself."""
    pos = np.asarray(pos)
    if think_end is None:
        return np.ones(pos.shape, bool), np.zeros(pos.shape, bool)
    return pos < think_end, pos >= think_end


def pooled(values):
    """Token-weighted mean of a list of per-position arrays (nan ignored), or None."""
    flat = np.concatenate([np.asarray(v, np.float64).ravel() for v in values]) if values else np.zeros(0)
    flat = flat[~np.isnan(flat)]
    return float(flat.mean()) if flat.size else None
