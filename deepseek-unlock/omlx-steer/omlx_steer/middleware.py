"""ASGI middleware: virtual model ids on top of one loaded model.

* JSON POST bodies under ``/v1/`` whose ``model`` is a steering alias are
  rewritten to the base model, and the effective profile is put into the request
  task's context. The engine pool therefore sees an ordinary request for the
  loaded model: no second engine entry, no reload, no eviction.
* ``omlx_steer`` in a body is a sweep override. It is accepted only when sweep
  mode is on and only for sweep profiles; otherwise the request gets 400,
  never a silent ignore.
* Steered responses carry ``X-Omlx-Steer: <alias>@<sha>``.
* An alias never falls through to oMLX, whose ``model_fallback`` would serve the
  stock model under the alias name. One with a broken or disabled profile
  answers 400 with the reason. One whose adapter is not ready, or whose profile
  does not fit the loaded model (hidden size, layer count,
  ``model_fingerprint``), answers 503; before the adapter has seen the model,
  the first steered forward performs the same check and fails.
* ``GET /v1/models`` lists the usable aliases; ``GET /v1/models/{alias}``
  answers with the base model's entry under the alias id.
* Answers the plugin gives itself pass oMLX's own authentication first:
  ``GET /v1/omlx-steer/status`` that of ``GET /v1/models/status`` (management
  key), an error for an alias that of ``GET /v1/models`` (inference key). The
  request's headers go to that endpoint unchanged and anything but 200 is
  returned as oMLX answered it, so the plugin follows oMLX's key settings
  (sub keys, unauthenticated inference, loopback without a key).
"""

from __future__ import annotations

import json
from urllib.parse import quote, unquote

from . import rows as R
from .profiles import ProfileError

_MODEL_PREFIX = "/v1/models/"
_AUTH_MANAGEMENT = "/v1/models/status"
_AUTH_INFERENCE = "/v1/models"


class Refused(Exception):
    """An answer of the plugin's own instead of the request."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status


class SteerMiddleware:
    def __init__(self, app, *, state):
        self.app = app
        self.state = state  # omlx_steer.State

    async def __call__(self, scope, receive, send):
        path, method = scope.get("path", ""), scope.get("method")
        if method == "GET" and path == "/v1/omlx-steer/status":
            denied = await self._probe(scope, _AUTH_MANAGEMENT)
            return await _send_all(send, denied or _json(200, self.state.status()))
        try:
            if method == "GET" and path == "/v1/models":
                return await self._models(scope, receive, send)
            if method == "GET" and path.startswith(_MODEL_PREFIX):
                return await self._model(scope, receive, send, unquote(path[len(_MODEL_PREFIX):]))
            if method == "POST" and path.startswith("/v1/") and _is_json(scope):
                return await self._post(scope, receive, send)
        except Refused as exc:
            denied = await self._probe(scope, _AUTH_INFERENCE)
            error = {"error": {"message": str(exc), "type": "omlx_steer"}}
            return await _send_all(send, denied or _json(exc.status, error))
        return await self.app(scope, receive, send)

    async def _probe(self, scope, path):
        """oMLX's answer to GET ``path`` with this request's headers: None if it
        is 200 (the caller may see the plugin's own answer), else its messages."""
        probe = dict(scope, method="GET", path=path, raw_path=path.encode(), query_string=b"")
        sent = await self._collect(probe, _replay({"type": "http.request", "body": b"", "more_body": False}))
        return None if sent[0]["status"] == 200 else sent

    async def _collect(self, scope, receive) -> list:
        sent = []

        async def capture(message):
            sent.append(message)

        await self.app(scope, receive, capture)
        return sent

    def _usable(self, alias, entry):
        """The profile ``entry`` of ``alias``, or Refused."""
        if isinstance(entry, ProfileError):
            raise Refused(400, f"steering profile error: {entry}")
        if not self.state.ready(entry.file.model_type):
            raise Refused(503, f"steering model '{alias}' is not available: {self.state.reason}")
        return entry

    # -- POST -------------------------------------------------------------
    async def _post(self, scope, receive, send):
        messages = [await receive()]
        while messages[-1].get("more_body", False):
            messages.append(await receive())
        try:
            data = json.loads(b"".join(message.get("body", b"") for message in messages))
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return await self.app(scope, _replay(*messages, then=receive), send)
        override = data.pop("omlx_steer", None)
        alias = data.get("model")
        entry = self.state.store.entries().get(alias) if isinstance(alias, str) else None
        if entry is None:
            if override is not None:
                raise Refused(400, "omlx_steer is only accepted for steering models")
            return await self.app(scope, _replay(*messages, then=receive), send)
        profile = self._usable(alias, entry)
        if override is not None:
            try:
                profile = self.state.store.resolve(alias, override)
            except ProfileError as exc:
                raise Refused(400, f"steering profile error: {exc}") from None
        info = R.models.get(profile.file.model_type)
        misfit = profile.model_error(**info) if info else None
        if misfit:
            raise Refused(503, f"steering model '{alias}' does not fit the loaded model: {misfit}")

        body = json.dumps({**data, "model": profile.file.base_model}).encode()
        scope = dict(scope, headers=_with_length(scope["headers"], body))
        tag = (b"x-omlx-steer", f"{profile.alias}@{profile.sha}".encode())

        async def tagged_send(message):
            if message["type"] == "http.response.start":
                message = dict(message, headers=[*message.get("headers", ()), tag])
            await send(message)

        token = R.REQUEST_PROFILE.set(profile)
        try:
            replay = _replay({"type": "http.request", "body": body, "more_body": False}, then=receive)
            return await self.app(scope, replay, tagged_send)
        finally:
            R.REQUEST_PROFILE.reset(token)

    # -- GET /v1/models ----------------------------------------------------
    async def _models(self, scope, receive, send):
        def add_aliases(data):
            listed = {model["id"]: model for model in data["data"]}
            for alias, entry in self.state.store.entries().items():
                if isinstance(entry, ProfileError) or alias in listed:
                    continue
                file = entry.file
                if file.listed and file.base_model in listed and self.state.ready(file.model_type):
                    data["data"].append({**listed[file.base_model], "id": alias})
            return data

        await _send_all(send, _edited(await self._collect(scope, receive), add_aliases))

    # -- GET /v1/models/{id} -----------------------------------------------
    async def _model(self, scope, receive, send, alias):
        entry = self.state.store.entries().get(alias)
        if entry is None:
            return await self.app(scope, receive, send)
        path = _MODEL_PREFIX + self._usable(alias, entry).file.base_model
        scope = dict(scope, path=path, raw_path=quote(path).encode())
        await _send_all(send, _edited(await self._collect(scope, receive), lambda data: {**data, "id": alias}))


def _is_json(scope) -> bool:
    """Whether oMLX can read the body as JSON, i.e. it is not an upload."""
    kind = dict(scope["headers"]).get(b"content-type", b"application/json").split(b";")[0].strip().lower()
    return kind == b"application/json" or kind.endswith(b"+json")


def _replay(*messages, then=None):
    """A ``receive`` that returns ``messages`` first, then what ``then`` returns."""
    queue = list(messages)

    async def receive():
        if queue:
            return queue.pop(0)
        return await then() if then else {"type": "http.disconnect"}

    return receive


def _edited(messages: list, edit) -> list:
    """A collected JSON response with ``edit`` applied to its body if it is a 200."""
    start = messages[0]
    if start["status"] != 200:
        return messages
    body = json.dumps(edit(json.loads(b"".join(m.get("body", b"") for m in messages[1:])))).encode()
    return [dict(start, headers=_with_length(start["headers"], body)), {"type": "http.response.body", "body": body}]


def _with_length(headers, body: bytes) -> list:
    kept = [(key, value) for key, value in headers if key.lower() != b"content-length"]
    return [*kept, (b"content-length", str(len(body)).encode())]


async def _send_all(send, messages):
    for message in messages:
        await send(message)


def _json(status: int, payload) -> list:
    body = json.dumps(payload).encode()
    headers = _with_length([(b"content-type", b"application/json")], body)
    return [
        {"type": "http.response.start", "status": status, "headers": headers},
        {"type": "http.response.body", "body": body},
    ]
