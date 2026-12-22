"""Steering profiles: files on disk, reloaded when they change, pinned per request.

A profile file ``<alias>.json`` (``ProfileFile``) exposes one virtual model id.
It names the physical model it overlays and a directions file (``.npz`` with
``r``: float32 ``[n_layers_total, k, hidden]``, orthonormal rows per layer, zero
rows where a layer has no direction). The effective profile of a request is the
file content plus an optional sweep override; its sha goes into the prefix
cache key, so a changed profile never shares KV with an older one.

Everything is checked fail-closed: a file with an unknown key, a value of the
wrong type or range, or directions that are not finite, not unit norm, not
orthogonal within a layer, or missing for a layer the profile steers is refused,
never repaired. Its alias stays known and answers with the reason, so oMLX's
``model_fallback`` cannot serve the stock model under that name. The adapter
also checks a profile against the loaded model before its first steered forward
(``EffectiveProfile.model_error``): hidden size, layer count and, if the profile
names one, the model fingerprint.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import mlx.core as mx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_K = 4  # directions per layer
UNIT_TOL = 1e-3  # |norm - 1| and |R R^T - I| tolerance of a directions file
_EFFECTIVE_MAX = 32  # resolved profiles kept; a sweep makes one per override

# Past 2 the projected component comes out larger than it went in.
Alpha = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]
LayerRange = Annotated[str, Field(pattern=r"^\d+-\d+$")]
Tag = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}$")]


class ProfileError(ValueError):
    """A profile that cannot be used."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Capture(_Strict):
    """Write activations of steered requests to ``dir`` under the profiles directory."""

    dir: str = "capture"


class DumpLogprobs(_Strict):
    """For every prompt position >= ``from_token``: the ``topk`` token ids and
    log-probs, the log-prob of the actual next prompt token and, with ``support``,
    the log-probs at the top ids of the earlier dump ``support``.npz."""

    from_token: int = Field(default=0, ge=0)
    topk: int = Field(default=16, ge=1, le=256)
    support: Tag | None = None


class Positions(_Strict):
    """Also average the block activations over the first ``think_tokens`` generated
    tokens, ending early before ``stop_id`` (e.g. ``</think>``). Greedy decoding only."""

    think_tokens: int = Field(ge=1, le=4096)
    stop_id: int | None = Field(default=None, ge=0)


class ProfileFile(_Strict):
    """The contents of ``<alias>.json``; an override replaces the keys in ``OVERRIDES``."""

    alias: str
    base_model: str
    model_type: str
    description: str = ""
    listed: bool = True
    sweep: bool = False
    model_fingerprint: Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")] | None = None
    directions: str | None = None
    layers: Literal["all"] | list[Annotated[int, Field(ge=0)] | LayerRange] = "all"
    alpha: Alpha | dict[str, Alpha] = 1.0
    writers: frozenset[Literal["attn", "ffn", "engram"]] = frozenset({"attn", "ffn", "engram"})
    mtp: Literal["last", "own", "none"] = "last"
    # "writer": project the outputs of the listed writers. "stream": ablate the
    # directions from the residual streams before every steered layer reads them
    # and, with stream_final, after the last block (see adapters/deepseek_v41.py).
    mode: Literal["writer", "stream"] = "writer"
    stream_final: bool = True
    capture: Capture | None = None
    tag: Tag | None = None
    dump_last_logprobs: bool = False
    dump_logprobs: DumpLogprobs | None = None
    positions: Positions | None = None


OVERRIDES = {"layers", "alpha", "writers", "mtp", "directions", "mode", "stream_final", "tag",
             "dump_last_logprobs", "dump_logprobs", "positions"}


@dataclass(frozen=True, eq=False)
class EffectiveProfile:
    """Immutable, request-pinned steering configuration."""

    file: ProfileFile
    sha: str
    layers: frozenset[int]
    alpha: dict[int, float]  # per steered layer or draft row; others use ``default_alpha``
    default_alpha: float
    # Row of the directions file -> [k, D] mx.array, rows without directions left out.
    dirs: dict[int, mx.array] = field(repr=False)
    shape: tuple[int, int, int]  # of the directions file, (0, 0, 0) without one
    capture_path: Path | None
    _checked: dict = field(repr=False, default_factory=dict)

    @property
    def alias(self) -> str:
        return self.file.alias

    @property
    def salt(self) -> str:
        return f"omlx-steer:{self.sha}"

    @property
    def stream(self) -> bool:
        return self.file.mode == "stream"

    def direction(self, layer: int):
        """[k, D] float32 directions for a backbone ``layer``, or None."""
        return self.dirs.get(layer) if layer in self.layers else None

    def mtp_direction(self, n_layers: int, stage: int):
        """Directions for DSpark stage ``stage`` (layer id n_layers + stage)."""
        if self.file.mtp == "none" or not self.layers:
            return None
        return self.dirs.get(n_layers + stage if self.file.mtp == "own" else n_layers - 1)

    def alpha_for(self, layer: int) -> float:
        return self.alpha.get(layer, self.default_alpha)

    def final_layer(self, n_layers: int):
        """Stream mode: the layer whose directions clean the streams after the
        last block (the last steered backbone layer; ids >= n_layers are the
        DSpark rows of the directions file), or None."""
        if not (self.stream and self.file.stream_final):
            return None
        return max((layer for layer in self.layers if layer < n_layers), default=None)

    def model_error(self, n_layers: int, n_mtp: int, hidden: int, fingerprint: str) -> str | None:
        """Why this profile cannot steer the given model, or None (cached per model)."""
        key = (n_layers, n_mtp, hidden, fingerprint)
        if key not in self._checked:
            self._checked[key] = self._model_error(*key)
        return self._checked[key]

    def _model_error(self, n_layers, n_mtp, hidden, fingerprint):
        wanted = self.file.model_fingerprint
        if wanted not in (None, fingerprint):
            return f"profile is for model {wanted}, the loaded model is {fingerprint}"
        if not self.layers:
            return None
        total, _, width = self.shape
        if width != hidden:
            return f"directions have width {width}, the model's hidden size is {hidden}"
        if total < n_layers:
            return f"directions cover {total} layers, the model has {n_layers}"
        if self.file.layers != "all" and max(self.layers) >= n_layers + n_mtp:
            return f"profile steers layer {max(self.layers)}, the model has {n_layers} + {n_mtp} MTP"
        if self.file.mtp == "own":
            empty = [i for i in range(n_layers, n_layers + n_mtp) if i not in self.dirs]
            if empty:
                return f"mtp 'own' but no directions for MTP rows {empty}"
        return None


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


def _layer_ids(spec, total: int) -> frozenset[int]:
    if spec == "all":
        return frozenset(range(total))
    out = set()
    for item in spec:
        low, high = (item, item) if isinstance(item, int) else map(int, item.split("-"))
        if not low <= high < total:
            raise ProfileError(f"layers: {item!r} is not within the {total} rows of the directions")
        out.update(range(low, high + 1))
    return frozenset(out)


def _alphas(spec) -> tuple[dict[int, float], float]:
    """Alpha per layer id and the default for the others."""
    if not isinstance(spec, dict):
        return {}, spec
    layers = {key: value for key, value in spec.items() if key != "default"}
    if not all(key.isdecimal() for key in layers):
        raise ProfileError(f"alpha: keys must be layer ids or \"default\", got {sorted(layers)}")
    return {int(key): value for key, value in layers.items()}, spec.get("default", 1.0)


def validate_dirs(dirs: np.ndarray) -> None:
    """Raise ProfileError unless ``dirs`` [layers, k, hidden] holds, per layer,
    orthonormal rows or exact zero rows (no direction)."""
    if dirs.dtype.kind != "f":
        raise ProfileError(f"directions must be floating point, got {dirs.dtype}")
    if dirs.ndim != 3 or 0 in dirs.shape:
        raise ProfileError(f"directions must be [layers, k, hidden], got shape {list(dirs.shape)}")
    if dirs.shape[1] > MAX_K:
        raise ProfileError(f"at most {MAX_K} directions per layer, got {dirs.shape[1]}")
    finite = np.isfinite(dirs).all(axis=(1, 2))
    if not finite.all():
        raise ProfileError(f"directions are not finite at layers {_ranges(np.flatnonzero(~finite))}")
    wide = dirs.astype(np.float64)
    gram = wide @ wide.transpose(0, 2, 1)
    norms = np.sqrt(np.diagonal(gram, axis1=1, axis2=2))
    live = norms > 0
    bad = np.flatnonzero((live & (np.abs(norms - 1.0) > UNIT_TOL)).any(axis=1))
    if len(bad):
        raise ProfileError(f"directions are not unit norm at layers {_ranges(bad)}")
    bad = np.flatnonzero(np.abs(gram - np.eye(dirs.shape[1]) * live[:, :, None]).max(axis=(1, 2)) > 2 * UNIT_TOL)
    if len(bad):
        raise ProfileError(f"directions are not orthogonal at layers {_ranges(bad)}")


def _stamp(path: Path) -> tuple:
    info = path.stat()
    return info.st_mtime_ns, info.st_size, info.st_ino


class ProfileStore:
    """Profile files under ``root``; thread-safe, read again when a file changes."""

    def __init__(self, root: Path, *, sweep_enabled: bool = False):
        self.root = Path(root)
        self.sweep_enabled = sweep_enabled
        self._lock = threading.Lock()
        self._files: dict[Path, tuple[tuple, dict | ProfileError]] = {}
        self._dirs: dict[Path, tuple[tuple, str, np.ndarray]] = {}
        self._effective: OrderedDict[str, EffectiveProfile] = OrderedDict()

    # -- discovery ---------------------------------------------------------
    def entries(self) -> dict[str, EffectiveProfile | ProfileError]:
        """alias -> its profile, or why it cannot be used."""
        out = {}
        for path in sorted(self.root.glob("*.json")):
            try:
                out[path.stem] = self.resolve(path.stem)
            except ProfileError as exc:
                out[path.stem] = exc
        return out

    def _read(self, path: Path) -> dict:
        stamp = _stamp(path)
        with self._lock:
            hit = self._files.get(path)
        if hit is None or hit[0] != stamp:
            try:
                raw = json.loads(path.read_bytes())
                if not isinstance(raw, dict):
                    raise ValueError("not a JSON object")
            except (OSError, ValueError) as exc:
                raw = ProfileError(f"{path.name}: {exc}")
            hit = (stamp, raw)
            with self._lock:
                self._files[path] = hit
        if isinstance(hit[1], ProfileError):
            raise hit[1]
        return hit[1]

    @staticmethod
    def _parse(alias: str, raw: dict) -> ProfileFile:
        try:
            # Through JSON: strict mode then takes a list for a set, as in the file.
            file = ProfileFile.model_validate_json(json.dumps({"alias": alias, **raw}))
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            raise ProfileError(f"{alias}: {problems}") from None
        if file.alias != alias:
            raise ProfileError(f"{alias}: alias must equal the file name")
        return file

    def _load_dirs(self, rel: str) -> tuple[str, np.ndarray]:
        path = (self.root / rel).resolve()
        if self.root.resolve() not in path.parents:
            raise ProfileError("directions file must live under the profiles directory")
        try:
            stamp = _stamp(path)
            with self._lock:
                hit = self._dirs.get(path)
            if hit is not None and hit[0] == stamp:
                return hit[1:]
            data = path.read_bytes()
        except OSError as exc:
            raise ProfileError(f"{rel}: {exc.strerror}") from None
        try:
            with np.load(io.BytesIO(data)) as npz:
                dirs = npz["r"]
            validate_dirs(dirs)
        except KeyError:
            raise ProfileError(f"{rel}: no 'r' array") from None
        except (ValueError, EOFError, OSError, zipfile.BadZipFile) as exc:
            raise ProfileError(f"{rel}: {exc}") from None
        sha = hashlib.sha256(data).hexdigest()
        with self._lock:
            self._dirs[path] = (stamp, sha, dirs)
        return sha, dirs

    # -- resolution --------------------------------------------------------
    def resolve(self, alias: str, override: dict | None = None) -> EffectiveProfile:
        """The profile of ``alias``, with a sweep override; ProfileError if it cannot be used."""
        try:
            raw = self._read(self.root / f"{alias}.json")
        except FileNotFoundError:
            raise ProfileError(f"{alias}: the profile file is gone") from None
        file = self._parse(alias, raw)
        if file.sweep and not self.sweep_enabled:
            raise ProfileError(f"{alias}: sweep profiles are disabled")
        if override is not None:
            if not file.sweep:
                raise ProfileError("steering overrides are disabled for this model")
            if not isinstance(override, dict) or set(override) - OVERRIDES:
                raise ProfileError(f"an override is an object with keys from {sorted(OVERRIDES)}")
            raw = {**raw, **override}
            file = self._parse(alias, raw)
        dirs_sha, dirs = self._load_dirs(file.directions) if file.directions else ("", np.zeros((0, 0, 0)))
        # Of the file as written, so that adding an optional key to ProfileFile
        # does not change the cache salt of existing profiles.
        spec = {"alias": alias, **{k: v for k, v in raw.items() if k not in ("description", "listed")}}
        sha = hashlib.sha256((json.dumps(spec, sort_keys=True) + dirs_sha).encode()).hexdigest()[:16]
        with self._lock:
            profile = self._effective.get(sha)
        if profile is None:
            profile = self._build(file, sha, dirs)
        with self._lock:
            profile = self._effective.setdefault(sha, profile)
            self._effective.move_to_end(sha)
            if len(self._effective) > _EFFECTIVE_MAX:
                self._effective.popitem(last=False)
        return profile

    def _build(self, file: ProfileFile, sha: str, dirs: np.ndarray) -> EffectiveProfile:
        layers = _layer_ids(file.layers, len(dirs))
        live = {i: row[row.any(axis=-1)] for i, row in enumerate(dirs) if row.any()}
        if file.layers != "all" and layers - set(live):
            raise ProfileError(f"profile steers layers without directions: {_ranges(layers - set(live))}")
        if (file.dump_logprobs or file.positions) and file.capture is None:
            raise ProfileError("dump_logprobs and positions need a capture dir")
        alpha, default = _alphas(file.alpha)
        return EffectiveProfile(
            file=file,
            sha=sha,
            layers=layers,
            alpha=alpha,
            default_alpha=default,
            dirs={i: mx.array(rows.astype(np.float32)) for i, rows in live.items()},
            shape=dirs.shape,
            capture_path=self._capture_path(file, sha),
        )

    def _capture_path(self, file: ProfileFile, sha: str) -> Path | None:
        if file.capture is None:
            return None
        root = self.root.resolve()
        folder = (root / file.capture.dir).resolve()
        if root not in folder.parents:
            raise ProfileError("capture dir must live under the profiles directory")
        return folder / f"{file.tag or sha}.npz"
