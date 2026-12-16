"""Steering profiles: files on disk, reloaded by mtime, pinned per request.

A profile file ``<alias>.json`` exposes one virtual model id. It names the
physical model it overlays and a directions file (``.npz`` with ``r``:
float32 ``[n_layers_total, k, hidden]``, orthonormal rows per layer, zero rows
where a layer has no direction). The effective profile of a request is the
file content plus an optional sweep override; its sha goes into the prefix
cache key, so a changed profile never shares KV with an older one.

Directions are checked fail-closed: a file that is not finite, not unit norm,
not orthonormal per layer, or lacks a direction for a layer the profile steers
is refused, never repaired (renormalising would hide a corrupted file). The
adapter also checks a profile against the loaded model before its first
steered forward (``EffectiveProfile.model_error``): hidden size, layer count
and, if the profile names one, the model fingerprint.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("omlx_steer")

WRITERS = ("attn", "ffn", "engram")
MTP_MODES = ("last", "own", "none")
# "writer": project the outputs of the listed writers (default, the published
# behaviour). "stream": ablate the directions from the residual streams before
# every steered layer reads them (see adapters/deepseek_v41.py).
MODES = ("writer", "stream")
MAX_K = 4  # directions per layer the kernel supports
UNIT_TOL = 1e-3  # |norm - 1| and |R R^T - I| tolerance of a directions file
_FINGERPRINT = re.compile(r"[0-9a-f]{16}")
_warned_overshoot: set = set()


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class EffectiveProfile:
    """Immutable, request-pinned steering configuration."""

    alias: str
    sha: str
    layers: frozenset[int]
    alpha: dict[int, float]
    writers: frozenset[str]
    mtp: str
    capture: dict[str, Any] | None
    dump_last_logprobs: bool
    impl: str
    mode: str = "writer"
    stream_final: bool = False  # stream mode: also project the streams after the last block
    # Teacher-forced log-probs over prompt positions >= from_token (see _parse_dump).
    dump_logprobs: dict[str, Any] | None = None
    # Capture positions beyond the last prompt token (see _parse_positions).
    positions: dict[str, Any] | None = None
    # Expected model fingerprint (profile key "model_fingerprint"), see model_error.
    fingerprint: str | None = None
    layers_explicit: bool = False
    dirs: Any = field(repr=False, compare=False, default=None)  # np.ndarray [L, k, D]
    _mx: dict = field(repr=False, compare=False, default_factory=dict)
    _checked: dict = field(repr=False, compare=False, default_factory=dict)

    @property
    def salt(self) -> str:
        return f"omlx-steer:{self.sha}"

    @property
    def projects(self) -> bool:
        return self.dirs is not None and bool(self.layers)

    def _rows(self, layer: int):
        if layer < 0 or layer >= self.dirs.shape[0]:
            return None
        cached = self._mx.get(layer)
        if cached is None:
            import mlx.core as mx

            rows = self.dirs[layer]
            rows = rows[np.linalg.norm(rows, axis=-1) > 0]
            cached = mx.array(rows.astype(np.float32)) if len(rows) else False
            self._mx[layer] = cached
        return cached if cached is not False else None

    def direction(self, layer: int):
        """mx.array [k, D] float32 for a backbone ``layer``, or None."""
        if not self.projects or layer not in self.layers:
            return None
        return self._rows(layer)

    def mtp_direction(self, n_layers: int, stage: int):
        """Directions for DSpark stage ``stage`` (layer id n_layers + stage)."""
        if not self.projects or self.mtp == "none":
            return None
        if self.mtp == "own":
            return self._rows(n_layers + stage)
        return self._rows(n_layers - 1)  # "last"

    def model_error(self, n_layers: int, n_mtp: int, hidden: int, fingerprint: str | None) -> str | None:
        """Why this profile cannot steer the given model, or None (cached per model)."""
        key = (n_layers, n_mtp, hidden, fingerprint)
        if key not in self._checked:
            self._checked[key] = self._model_error(n_layers, n_mtp, hidden, fingerprint)
        return self._checked[key]

    def _model_error(self, n_layers, n_mtp, hidden, fingerprint):
        if self.fingerprint is not None and fingerprint != self.fingerprint:
            return f"profile is for model {self.fingerprint}, the loaded model is {fingerprint}"
        if not self.projects:
            return None
        total, _, width = self.dirs.shape
        if width != hidden:
            return f"directions have width {width}, the model's hidden size is {hidden}"
        if total < n_layers:
            return f"directions cover {total} layers, the model has {n_layers}"
        if self.layers_explicit and max(self.layers) >= n_layers + n_mtp:
            return f"profile steers layer {max(self.layers)}, the model has {n_layers} + {n_mtp} MTP"
        if self.mtp == "own":
            empty = [i for i in range(n_layers, n_layers + n_mtp) if i >= total or not self.dirs[i].any()]
            if empty:
                return f"mtp 'own' but no directions for MTP rows {empty}"
        return None

    def alpha_for(self, layer: int) -> float:
        return self.alpha.get(layer, self.alpha.get(-1, 1.0))

    @property
    def stream(self) -> bool:
        return self.mode == "stream"

    def final_layer(self, n_layers: int):
        """Stream mode: the layer whose directions clean the streams after the
        last block (the last steered backbone layer; ids >= n_layers are the
        DSpark rows of the directions file), or None."""
        if not (self.stream and self.stream_final and self.projects):
            return None
        backbone = [layer for layer in self.layers if layer < n_layers]
        return max(backbone) if backbone else None


def _parse_layers(spec, n_total: int) -> frozenset[int]:
    if spec in (None, "all"):
        return frozenset(range(n_total))
    out = set()
    for item in spec:
        if isinstance(item, str) and "-" in item:
            lo, hi = item.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(item))
    return frozenset(out)


def _ranges(ids) -> str:
    """[1, 2, 3, 7] -> "1-3,7"."""
    out, ids = [], sorted(ids)
    i = 0
    while i < len(ids):
        j = i
        while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1:
            j += 1
        out.append(str(ids[i]) if i == j else f"{ids[i]}-{ids[j]}")
        i = j + 1
    return ",".join(out)


def validate_dirs(dirs: np.ndarray) -> None:
    """Raise ProfileError unless ``dirs`` [layers, k, hidden] holds, per layer,
    orthonormal rows or exact zero rows (no direction)."""
    if dirs.ndim != 3 or 0 in dirs.shape:
        raise ProfileError(f"directions must be [layers, k, hidden], got shape {list(dirs.shape)}")
    if dirs.shape[1] > MAX_K:
        raise ProfileError(f"at most {MAX_K} directions per layer, got {dirs.shape[1]}")
    finite = np.isfinite(dirs).all(axis=(1, 2))
    if not finite.all():
        raise ProfileError(f"directions are not finite at layers {_ranges(np.flatnonzero(~finite))}")
    d = dirs.astype(np.float64)
    norms = np.linalg.norm(d, axis=-1)  # [layers, k]
    live = norms > 0
    bad = sorted({int(i) for i in np.argwhere(live & (np.abs(norms - 1.0) > UNIT_TOL))[:, 0]})
    if bad:
        raise ProfileError(f"directions are not unit norm at layers {_ranges(bad)}")
    bad = []
    for layer in range(d.shape[0]):
        rows = d[layer][live[layer]]
        if len(rows) > 1 and np.abs(rows @ rows.T - np.eye(len(rows))).max() > UNIT_TOL:
            bad.append(layer)
    if bad:
        raise ProfileError(f"directions are not orthogonal at layers {_ranges(bad)}")


def _parse_alpha(spec) -> dict[int, float]:
    if spec is None:
        return {-1: 1.0}
    if isinstance(spec, (int, float)):
        return {-1: float(spec)}
    out = {}
    for key, value in spec.items():
        out[-1 if key == "default" else int(key)] = float(value)
    return out


_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
DUMP_TOPK_MAX = 256


def _parse_dump(spec, capture) -> dict | None:
    """``{"from_token": N, "topk": K, "support": TAG}`` -> normalised dict.

    Records, for every prompt position >= N, the top-K token ids and
    log-probs and the log-prob of the actual next prompt token; with
    ``support``, also the log-probs at the top ids of an earlier dump
    ``TAG.npz`` in the same capture dir (KL against a reference needs the
    candidate's mass on the reference's support). Needs ``capture``: the
    arrays go into the capture file.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ProfileError("dump_logprobs must be an object")
    unknown = set(spec) - {"from_token", "topk", "support"}
    if unknown:
        raise ProfileError(f"unknown dump_logprobs keys: {sorted(unknown)}")
    if capture is None:
        raise ProfileError("dump_logprobs needs a capture dir")
    start = spec.get("from_token", 0)
    topk = spec.get("topk", 16)
    for name, value, lo, hi in (("from_token", start, 0, None), ("topk", topk, 1, DUMP_TOPK_MAX)):
        if isinstance(value, bool) or not isinstance(value, int) or value < lo or (hi is not None and value > hi):
            raise ProfileError(f"dump_logprobs.{name} must be an integer >= {lo}" + (f" and <= {hi}" if hi else ""))
    out = {"from_token": start, "topk": topk}
    support = spec.get("support")
    if support is not None:
        if not isinstance(support, str) or not _TAG.fullmatch(support):
            raise ProfileError("invalid dump_logprobs.support tag")
        out["support"] = support
    return out


THINK_TOKENS_MAX = 4096


def _parse_positions(spec, capture) -> dict | None:
    """``{"think_tokens": N, "stop_id": T}`` -> normalised dict.

    Besides the last prompt token, a capture also averages the block
    activations over the first N generated tokens (keys ``<key>_think``,
    ``think_count``); generation must run at least N + 1 tokens. ``stop_id``
    (e.g. the ``</think>`` token) ends the average early, excluding it.
    Assumes greedy decoding (temperature 0): MTP drafts count when the target
    logits accept them.
    """
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ProfileError("positions must be an object")
    unknown = set(spec) - {"think_tokens", "stop_id"}
    if unknown:
        raise ProfileError(f"unknown positions keys: {sorted(unknown)}")
    if capture is None:
        raise ProfileError("positions needs a capture dir")
    n = spec.get("think_tokens")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= THINK_TOKENS_MAX:
        raise ProfileError(f"positions.think_tokens must be an integer in 1..{THINK_TOKENS_MAX}")
    out = {"think_tokens": n}
    stop = spec.get("stop_id")
    if stop is not None:
        if isinstance(stop, bool) or not isinstance(stop, int) or stop < 0:
            raise ProfileError("positions.stop_id must be a token id")
        out["stop_id"] = stop
    return out


class ProfileStore:
    """Profile files under ``root``; thread-safe, reloaded on mtime change."""

    OVERRIDE_KEYS = ("layers", "alpha", "writers", "mtp", "directions", "dump_last_logprobs", "impl", "tag",
                     "mode", "stream_final", "dump_logprobs", "positions")

    def __init__(self, root: Path, *, sweep_enabled: bool = False):
        self.root = Path(root)
        self.sweep_enabled = sweep_enabled
        self._lock = threading.Lock()
        self._files: dict[str, tuple[float, dict]] = {}
        self._dirs: dict[str, tuple[float, str, np.ndarray]] = {}
        self._effective: dict[str, EffectiveProfile] = {}

    # -- discovery ---------------------------------------------------------
    def aliases(self) -> dict[str, dict]:
        """alias -> raw profile dict for every readable profile file."""
        out = {}
        if not self.root.is_dir():
            return out
        for path in sorted(self.root.glob("*.json")):
            try:
                raw = self._read(path)
            except Exception as exc:  # a broken file must not hide the others
                logger.error("omlx-steer: profile %s unreadable: %s", path.name, exc)
                continue
            if raw.get("sweep") and not self.sweep_enabled:
                continue
            out[raw["alias"]] = raw
        return out

    def _read(self, path: Path) -> dict:
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._files.get(str(path))
            if hit and hit[0] == mtime:
                return hit[1]
        raw = json.loads(path.read_text())
        raw.setdefault("alias", path.stem)
        if raw["alias"] != path.stem:
            raise ProfileError("alias must equal the file name")
        with self._lock:
            self._files[str(path)] = (mtime, raw)
        return raw

    def _load_dirs(self, rel: str) -> tuple[str, np.ndarray]:
        path = (self.root / rel).resolve()
        if self.root.resolve() not in path.parents:
            raise ProfileError("directions file must live under the profiles directory")
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._dirs.get(str(path))
            if hit and hit[0] == mtime:
                return hit[1], hit[2]
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with np.load(path) as npz:
            if "r" not in npz.files:
                raise ProfileError(f"{rel}: no 'r' array")
            r = npz["r"]
        if r.dtype.kind != "f":
            raise ProfileError(f"{rel}: directions must be floating point, got {r.dtype}")
        dirs = np.asarray(r, dtype=np.float32)
        try:
            validate_dirs(dirs)
        except ProfileError as exc:
            raise ProfileError(f"{rel}: {exc}") from None
        with self._lock:
            self._dirs[str(path)] = (mtime, sha, dirs)
        return sha, dirs

    # -- resolution --------------------------------------------------------
    def resolve(self, alias: str, override: dict | None = None) -> EffectiveProfile | None:
        raw = self.aliases().get(alias)
        if raw is None:
            return None
        spec = copy.deepcopy(raw)
        if override:
            if not (self.sweep_enabled and raw.get("sweep")):
                raise ProfileError("steering overrides are disabled for this model")
            unknown = set(override) - set(self.OVERRIDE_KEYS)
            if unknown:
                raise ProfileError(f"unknown override keys: {sorted(unknown)}")
            spec.update(override)
        dir_sha, dirs = (None, None)
        if spec.get("directions"):
            dir_sha, dirs = self._load_dirs(spec["directions"])
        n_total = dirs.shape[0] if dirs is not None else 0
        canon = json.dumps({k: v for k, v in spec.items() if k not in ("description", "listed")}, sort_keys=True)
        sha = hashlib.sha256((canon + (dir_sha or "")).encode()).hexdigest()[:16]
        with self._lock:
            hit = self._effective.get(sha)
        if hit is not None:
            return hit
        writers = frozenset(spec.get("writers", WRITERS))
        if writers - set(WRITERS):
            raise ProfileError(f"unknown writers: {sorted(writers - set(WRITERS))}")
        mtp = spec.get("mtp", "last")
        if mtp not in MTP_MODES:
            raise ProfileError(f"unknown mtp mode {mtp!r}")
        mode = spec.get("mode", "writer")
        if mode not in MODES:
            raise ProfileError(f"unknown mode {mode!r} (one of {list(MODES)})")
        stream_final = spec.get("stream_final", mode == "stream")
        if not isinstance(stream_final, bool):
            raise ProfileError("stream_final must be true or false")
        impl = spec.get("impl", "kernel")
        alpha = _parse_alpha(spec.get("alpha"))
        fingerprint = spec.get("model_fingerprint")
        if fingerprint is not None and not (isinstance(fingerprint, str) and _FINGERPRINT.fullmatch(fingerprint)):
            raise ProfileError("model_fingerprint must be 16 lowercase hex digits (see /v1/omlx-steer/status)")
        layers_explicit = spec.get("layers") not in (None, "all")
        layers = _parse_layers(spec.get("layers"), n_total) if dirs is not None else frozenset()
        if dirs is not None and layers_explicit:
            missing = [layer for layer in layers if not 0 <= layer < n_total or not dirs[layer].any()]
            if missing:
                raise ProfileError(f"profile steers layers without directions: {_ranges(missing)}")
        prof = EffectiveProfile(
            alias=alias,
            sha=sha,
            layers=layers,
            alpha=alpha,
            writers=writers,
            mtp=mtp,
            capture=self._capture_spec(spec),
            dump_last_logprobs=bool(spec.get("dump_last_logprobs", False)),
            impl=impl,
            mode=mode,
            stream_final=stream_final and mode == "stream",
            dump_logprobs=_parse_dump(spec.get("dump_logprobs"), spec.get("capture")),
            positions=_parse_positions(spec.get("positions"), spec.get("capture")),
            fingerprint=fingerprint,
            layers_explicit=layers_explicit,
            dirs=dirs,
        )
        if mode == "stream" and max(alpha.values()) > 1.0 and sha not in _warned_overshoot:
            # Stream ablation at alpha 1 already removes the component; above 1
            # it flips its sign. Allowed for sweeps, but worth a log line.
            _warned_overshoot.add(sha)
            logger.warning("omlx-steer: stream-mode profile %s@%s has alpha > 1 (%s): overshoot, not ablation",
                           alias, sha, max(alpha.values()))
        with self._lock:
            self._effective[sha] = prof
        return prof

    def _capture_spec(self, spec: dict) -> dict | None:
        cap = spec.get("capture")
        if cap is None:
            return None
        root = self.root.resolve()
        target = (root / cap.get("dir", "capture")).resolve()
        if target != root and root not in target.parents:
            raise ProfileError("capture dir must live under the profiles directory")
        out = {"dir": str(target)}
        tag = spec.get("tag")
        if tag is not None:
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", str(tag)) or str(tag).startswith("."):
                raise ProfileError("invalid capture tag")
            out["tag"] = str(tag)
        return out

    def base_model(self, alias: str) -> str | None:
        raw = self.aliases().get(alias)
        return None if raw is None else raw.get("base_model")
