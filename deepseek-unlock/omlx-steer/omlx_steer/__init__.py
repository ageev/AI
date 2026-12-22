"""omlx-steer: per-request activation steering profiles for oMLX.

``install()`` registers post-import hooks: each oMLX module is patched right
after it is first imported, and only if the sources of the functions the
patch relies on match the pinned hashes (pins.json). A mismatch or a patch that
fails turns steering off: the aliases answer 503 and the stock model keeps
working exactly as before.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import logging
import os
import sys
import threading
from pathlib import Path

from . import rows
from .profiles import ProfileError, ProfileStore

__version__ = "0.1.0"
logger = logging.getLogger("omlx_steer")

SUPPORTED_OMLX = ("0.8.8",)
PINS_FILE = Path(__file__).with_name("pins.json")


def _resolve_attr(module, qualname):
    obj = module
    for part in qualname.split("."):
        obj = inspect.getattr_static(obj, part) if inspect.isclass(obj) else getattr(obj, part)
    if isinstance(obj, (staticmethod, classmethod)):
        obj = obj.__func__
    if isinstance(obj, property):
        obj = obj.fget
    return obj


def source_hash(module, qualname) -> str:
    return hashlib.sha256(inspect.getsource(_resolve_attr(module, qualname)).encode()).hexdigest()


class State:
    """Patch bookkeeping shared with the middleware."""

    def __init__(self, store):
        self.store = store
        self.reason = "model code not loaded yet"
        self._lock = threading.Lock()
        self.patched: set[str] = set()
        self.failed: dict[str, str] = {}
        self.required: dict[str, set[str]] = {}

    def fail(self, name: str, reason: str) -> None:
        self.failed[name] = self.reason = reason

    def ready(self, model_type) -> bool:
        if self.failed:
            return False
        need = self.required.get(model_type)
        if need is None:
            self.reason = f"no steering adapter for model type {model_type!r}"
            return False
        missing = need - self.patched
        if missing:
            self.reason = "model code not loaded yet"
            return False
        return True

    def status(self) -> dict:
        aliases = {}
        for alias, entry in self.store.entries().items():
            if isinstance(entry, ProfileError):
                aliases[alias] = {"ready": False, "error": str(entry)}
            else:
                aliases[alias] = {"base_model": entry.file.base_model, "ready": self.ready(entry.file.model_type)}
        return {
            "version": __version__,
            "sweep": self.store.sweep_enabled,
            "failed": self.failed,
            "patched": sorted(self.patched),
            "aliases": aliases,
            "stats": dict(rows.stats),
            "models": {k: dict(v) for k, v in rows.models.items()},
        }


def _check_pins(module, names, pins) -> str | None:
    expected = pins.get(module.__name__, {})
    for name in names:
        want = expected.get(name)
        if want is None:
            return f"no pin for {module.__name__}:{name}"
        try:
            got = source_hash(module, name)
        except Exception as exc:
            return f"{module.__name__}:{name} not found ({exc})"
        if got != want:
            return f"{module.__name__}:{name} changed upstream"
    return None


def _patch(state, pins, name, pinned, patch):
    """Check the pins of ``pinned`` (module name -> functions), then patch those modules.

    Runs inside an import of oMLX, so nothing may escape: oMLX has to start.
    """
    try:
        modules = {module: importlib.import_module(module) for module in pinned}
        for module, names in pinned.items():
            err = _check_pins(modules[module], names, pins)
            if err:
                raise RuntimeError(err)
        patch(modules)
    except Exception as exc:
        state.fail(name, str(exc))
        logger.exception("omlx-steer: %s not patched, steering disabled", name)
    else:
        state.patched.update(pinned)
        logger.info("omlx-steer: patched %s", name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self.hooks = hooks  # module name -> callable()
        self._busy = set()

    def find_spec(self, fullname, path, target=None):
        hook = self.hooks.get(fullname)
        if hook is None or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        original = loader.exec_module

        def exec_module(module, _original=original):
            _original(module)
            hook()

        loader.exec_module = exec_module
        return spec


def install(profiles_dir: str | os.PathLike | None = None, *, sweep: bool | None = None) -> State:
    """Install hooks; call before ``omlx`` modules are imported."""
    root = Path(profiles_dir or os.environ.get("OMLX_STEER_PROFILES", Path.home() / "omlx-steer-data" / "profiles"))
    if sweep is None:
        sweep = os.environ.get("OMLX_STEER_SWEEP", "") == "1"
    state = State(ProfileStore(root, sweep_enabled=sweep))

    from omlx._version import __version__ as omlx_version

    hooks = {"omlx.server": lambda: _add_middleware(state)}
    if omlx_version in SUPPORTED_OMLX:
        hooks |= _patch_hooks(state)
    else:
        state.fail("omlx", f"oMLX {omlx_version} is not supported (pinned {SUPPORTED_OMLX})")
        logger.error("omlx-steer: %s; steering disabled", state.reason)
    for name in [name for name in hooks if name in sys.modules]:
        hooks.pop(name)()
    sys.meta_path.insert(0, _Finder(hooks))
    logger.info("omlx-steer %s: profiles in %s, sweep %s", __version__, root, "on" if sweep else "off")
    return state


def _patch_hooks(state) -> dict:
    """Module name -> patch to apply right after that module is first imported."""
    from . import integration
    from .adapters import deepseek_v41

    pins = json.loads(PINS_FILE.read_text())
    hooks = {
        name: functools.partial(_patch, state, pins, name, {name: names}, lambda m, n=name: integration.PATCHES[n](m[n]))
        for name, names in integration.PINNED.items()
    }

    # The vendor package is imported as a whole at model load, "loading" last. The
    # integration modules oMLX has not imported by then (fused_batch waits for the
    # first shared MTP verify) are imported too: a changed one must not turn up
    # in the middle of a request.
    adapter = {**dict.fromkeys(integration.PINNED, ()), **deepseek_v41.PINNED}
    hooks["omlx.patches.deepseek_v41.loading"] = functools.partial(
        _patch, state, pins, deepseek_v41.MODEL_TYPE, adapter, deepseek_v41.install)
    state.required[deepseek_v41.MODEL_TYPE] = {*integration.PINNED, *deepseek_v41.PINNED}
    return hooks


def _add_middleware(state):
    from starlette.middleware import Middleware

    from .middleware import SteerMiddleware

    # Innermost: oMLX's body size limit and CORS headers then cover the plugin too.
    sys.modules["omlx.server"].app.user_middleware.append(Middleware(SteerMiddleware, state=state))
    logger.info("omlx-steer: middleware installed")
