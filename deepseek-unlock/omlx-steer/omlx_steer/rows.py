"""Which steering profile each batch row runs with.

Request -> profile: the HTTP middleware puts the effective profile into the
request task's context; ``Request`` objects created in that context pin it.
Profile -> uid: recorded when the scheduler binds a request to a
BatchGenerator uid (the same moment oMLX binds MTP priming state).
uid -> row: every model forward runs inside a scope that lists the profile of
each row it carries, in row order (prefill: the request; decode: the
GenerationBatch uids; MTP helpers: their own row batch). A forward outside of
any scope, or one that does not match its scope, raises while requests are
steered: it could otherwise run one of them stock.
"""

from __future__ import annotations

import contextlib
import contextvars
import weakref

# Effective profile of the HTTP request being handled (None = stock).
REQUEST_PROFILE: contextvars.ContextVar = contextvars.ContextVar("omlx_steer_request", default=None)
# Draft caches -> profile while several requests draft one after another
# (oMLX's shared DSpark draft jobs), keyed by id() of each stage cache.
DRAFT_CACHES: contextvars.ContextVar = contextvars.ContextVar("omlx_steer_draft_caches", default=None)
# Row profiles of the forwards run by the current code: a tuple, () = all rows
# are stock, None = no scope is open.
ROWS: contextvars.ContextVar = contextvars.ContextVar("omlx_steer_rows", default=None)
# "prefill" while prompt tokens are processed, "decode" for generation steps.
PHASE: contextvars.ContextVar = contextvars.ContextVar("omlx_steer_phase", default=None)

# request id -> oMLX Request, as long as oMLX keeps the request.
_requests: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

stats = {"ambiguous_main": 0, "ambiguous_draft": 0, "steered_forwards": 0, "parity_errors": 0}
# model_type -> shape and fingerprint of the loaded model, set by the adapter on
# every forward; the middleware checks profiles against it before admitting a
# request, and /v1/omlx-steer/status shows it.
models: dict = {}


class AmbiguousRows(RuntimeError):
    """The rows of a forward cannot be matched to requests."""


def note_request(request) -> None:
    _requests[request.request_id] = request


def _bound(model) -> dict:
    """uid -> profile of the steered rows, kept on the text model behind ``model``."""
    text = getattr(model, "_language_model", None) or model
    if not hasattr(text, "_steer_uids"):
        object.__setattr__(text, "_steer_uids", {})
    return text._steer_uids


def bind_uid(model, request_id: str, uid: int) -> None:
    profile = getattr(_requests.get(request_id), "_omlx_steer", None)
    if profile is None:
        unbind_uid(model, uid)
    else:
        _bound(model)[uid] = profile


def unbind_uid(model, uid: int) -> None:
    _bound(model).pop(uid, None)


def unbind_model(model) -> None:
    _bound(model).clear()


def profiles_for_uids(model, uids) -> tuple:
    bound = _bound(model)
    return tuple(bound.get(uid) for uid in uids)


@contextlib.contextmanager
def scope(rows, phase: str | None = None):
    token = ROWS.set(tuple(rows))
    ptoken = PHASE.set(phase or PHASE.get())
    try:
        yield
    finally:
        ROWS.reset(token)
        PHASE.reset(ptoken)


def uid_scope(model, uids, phase: str | None = None):
    return scope(profiles_for_uids(model, uids), phase)


def resolve_draft(n_rows: int, cache) -> tuple:
    """Row profiles of a DSpark stage forward.

    ``cache`` is that stage's cache, or one cache per row when several
    requests draft in one pass (``dspark_hidden_rows``). A draft that cannot be
    matched runs stock: it only changes which tokens are proposed.
    """
    mapping = DRAFT_CACHES.get()
    if mapping:
        items = list(cache) if isinstance(cache, (list, tuple)) else [cache]
        if len(items) == n_rows and all(id(item) in mapping for item in items):
            return tuple(mapping[id(item)] for item in items)
    rows = _spread(ROWS.get() or (), n_rows)
    if rows is None:
        stats["ambiguous_draft"] += 1
        return (None,) * n_rows
    return rows


def resolve(model, n_rows: int) -> tuple:
    """Row profiles for a forward of ``n_rows`` rows of the text model ``model``."""
    scoped = ROWS.get()
    if scoped is None and _bound(model):
        problem = "forward outside of any scope while requests are steered"
    else:
        rows = _spread(scoped or (), n_rows)
        if rows is not None:
            return rows
        problem = f"forward has {n_rows} rows but its scope lists {len(scoped)} mixed profiles"
    stats["ambiguous_main"] += 1
    raise AmbiguousRows(problem)


def _spread(rows: tuple, n_rows: int) -> tuple | None:
    """``rows`` for ``n_rows`` rows: as they are, or one profile for any row count."""
    if len(rows) == n_rows:
        return rows
    if all(row is rows[0] for row in rows):
        return (rows[0] if rows else None,) * n_rows
    return None
