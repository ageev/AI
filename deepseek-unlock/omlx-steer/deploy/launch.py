"""Start oMLX with omlx-steer installed: ``launch.py <omlx-cli args>``.

Equivalent to ``omlx-cli <args>`` plus the steering hooks. Environment:
  OMLX_STEER_PROFILES  profiles directory (default ~/omlx-steer-data/profiles)
  OMLX_STEER_SWEEP=1   enable sweep profiles and request overrides

If the plugin cannot be imported or installed (renamed module, changed Python
layout in a new oMLX bundle, a bug), the traceback is logged at ERROR and
stock oMLX starts anyway, with every hook removed. A small guard written in
this file alone (so it survives a broken plugin) then answers
503 for every profile alias and for GET /v1/omlx-steer/status. Without it an
alias would be an unknown model to oMLX: 404, or, with oMLX's model_fallback
on, a silent answer from the stock model under the alias name. Like the
plugin's own answers, these pass oMLX's authentication first (that of
GET /v1/models/status for the status, of GET /v1/models for an alias).
"""
import importlib.abc
import importlib.util
import json
import logging
import os
import runpy
import sys
from pathlib import Path

# Own handler: oMLX configures the root logger later; propagating would print
# every steering line twice.
_handler = logging.StreamHandler(sys.stderr)
_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
_log = logging.getLogger("omlx_steer")
_log.addHandler(_handler)
_log.setLevel(logging.INFO)
_log.propagate = False


def _profiles_dir():
    return Path(os.environ.get("OMLX_STEER_PROFILES") or Path.home() / "omlx-steer-data" / "profiles")


class _Guard:
    """ASGI middleware: 503 for steering aliases while the plugin is not installed."""

    def __init__(self, app, *, reason, root):
        self.app, self.reason, self.root = app, reason, root

    def _aliases(self):
        return {p.stem for p in self.root.glob("*.json")} if self.root.is_dir() else set()

    async def _send_json(self, send, status, payload):
        body = json.dumps(payload).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    def _error(self, model):
        return {"error": {"message": f"steering model '{model}' is not available: omlx-steer failed to load "
                                     f"({self.reason})", "type": "omlx_steer"}}

    async def _denied(self, scope, path):
        """oMLX's answer to GET ``path`` with this request's headers unless it is 200."""
        probe = dict(scope, method="GET", path=path, raw_path=path.encode(), query_string=b"")
        sent, messages = [], [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            return messages.pop(0) if messages else {"type": "http.disconnect"}

        async def capture(message):
            sent.append(message)

        await self.app(probe, receive, capture)
        status = next((m.get("status") for m in sent if m["type"] == "http.response.start"), 500)
        return None if status == 200 else sent

    async def _answer(self, scope, send, auth_path, status, payload):
        denied = await self._denied(scope, auth_path)
        if denied:
            for message in denied:
                await send(message)
            return
        await self._send_json(send, status, payload)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope.get("path", ""), scope.get("method", "")
        if method == "GET" and path == "/v1/omlx-steer/status":
            return await self._answer(scope, send, "/v1/models/status", 503,
                                      {"failed": {"launch": self.reason}, "aliases": {}})
        if method == "GET" and path.startswith("/v1/models/") and path[len("/v1/models/"):] in self._aliases():
            return await self._answer(scope, send, "/v1/models", 503, self._error(path[len("/v1/models/"):]))
        kind = dict(scope["headers"]).get(b"content-type", b"application/json").split(b";")[0].strip().lower()
        if method != "POST" or not path.startswith("/v1/") or not kind.endswith(b"json"):
            return await self.app(scope, receive, send)
        messages = [await receive()]
        while messages[-1].get("more_body", False):
            messages.append(await receive())
        try:
            model = json.loads(b"".join(message.get("body", b"") for message in messages))["model"]
        except (ValueError, TypeError, KeyError):
            model = None
        if isinstance(model, str) and model in self._aliases():
            return await self._answer(scope, send, "/v1/models", 503, self._error(model))

        async def replay():
            return messages.pop(0) if messages else await receive()

        return await self.app(scope, replay, send)


class _ServerHook(importlib.abc.MetaPathFinder):
    """Adds the guard to omlx.server.app right after that module is imported."""

    def __init__(self, reason):
        self.reason, self.busy = reason, False

    def find_spec(self, fullname, path, target=None):
        if fullname != "omlx.server" or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            try:
                from starlette.middleware import Middleware

                # Innermost, as the plugin's own middleware (see omlx_steer/__init__.py).
                module.app.user_middleware.append(Middleware(_Guard, reason=self.reason, root=_profiles_dir()))
                _log.error("omlx-steer: plugin not loaded; steering aliases answer 503")
            except Exception:
                _log.exception("omlx-steer: 503 guard not installed; aliases are unknown models to oMLX")

        spec.loader.exec_module = exec_module
        return spec


def _install_plugin():
    saved = list(sys.meta_path)
    try:
        import omlx_steer

        omlx_steer.install()
    except Exception as exc:
        _log.exception("omlx-steer: install failed, starting stock oMLX without steering")
        sys.meta_path[:] = saved  # drop any half-installed import hooks
        sys.meta_path.insert(0, _ServerHook(f"{type(exc).__name__}: {exc}"[:300]))


_install_plugin()
sys.argv = ["omlx.cli", *sys.argv[1:]]
runpy.run_module("omlx.cli", run_name="__main__", alter_sys=True)
