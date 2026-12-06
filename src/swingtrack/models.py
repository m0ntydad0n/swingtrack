"""Model files: the manifest of released weights, the cache, download with a pinned SHA-256, and overrides.

Weights are not part of the package. A released model is a GitHub Release asset listed in the bundled manifest
(swingtrack/data/models.json) with its SHA-256; `swingtrack model download` fetches it once into the cache and
checks the hash, and everything after that runs offline.

Locations, in order of precedence:
  SWINGTRACK_MODEL   path to an .onnx file to use as-is (no download, no hash check)
  SWINGTRACK_CACHE   cache directory
  XDG_CACHE_HOME/swingtrack, else ~/.cache/swingtrack (LOCALAPPDATA on Windows)

No model has been released yet: every entry in the manifest has `released: false`, and asking for one raises
ModelNotReleased.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from importlib import resources
from pathlib import Path

MANIFEST_SCHEMA = "swingtrack/manifest.v1"
DEFAULT_MODEL = "clubhead-dtl"
MODEL_ENV = "SWINGTRACK_MODEL"
CACHE_ENV = "SWINGTRACK_CACHE"
NOT_RELEASED = "model not yet released"


class ModelNotReleased(FileNotFoundError):
    """The manifest has no released weights for this model yet."""


def load_manifest():
    with resources.files("swingtrack").joinpath("data/models.json").open("r", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"bundled manifest has schema {doc.get('schema')!r}, expected {MANIFEST_SCHEMA}")
    return doc


def model_entry(name=DEFAULT_MODEL, manifest=None):
    manifest = manifest or load_manifest()
    for m in manifest["models"]:
        if m["name"] == name:
            return m
    names = ", ".join(m["name"] for m in manifest["models"])
    raise ValueError(f"no model {name!r} in the manifest; known: {names}")


def cache_dir() -> Path:
    env = os.environ.get(CACHE_ENV)
    if env:
        return Path(env).expanduser()
    if sys.platform.startswith("win") and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "swingtrack"
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "swingtrack"


def model_path(name=DEFAULT_MODEL, manifest=None) -> Path:
    env = os.environ.get(MODEL_ENV)
    if env:
        return Path(env).expanduser()
    return cache_dir() / model_entry(name, manifest)["file"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_released(entry):
    if not entry.get("released") or not entry.get("url") or not entry.get("sha256"):
        raise ModelNotReleased(
            f"{NOT_RELEASED}: {entry['name']} has no published weights yet "
            f"(set {MODEL_ENV} to an .onnx file of your own to try the interface)"
        )


def download_model(name=DEFAULT_MODEL, dest=None, manifest=None, opener=None, quiet=False) -> Path:
    """Download a released model into the cache (or `dest`), check its SHA-256, move it into place atomically."""
    entry = model_entry(name, manifest)
    _require_released(entry)
    dest = Path(dest) if dest else cache_dir() / entry["file"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    opener = opener or urllib.request.urlopen
    if not quiet:
        print(f"downloading {entry['name']} {entry['version']} to {dest} ...", file=sys.stderr)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, opener(entry["url"]) as resp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        got = sha256_file(tmp)
        if got != entry["sha256"]:
            raise OSError(f"model checksum mismatch: expected {entry['sha256']}, got {got}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def ensure_model(name=DEFAULT_MODEL, download=True, manifest=None) -> Path:
    """Path to a usable model file: SWINGTRACK_MODEL, the cached file (hash re-checked), or a fresh download."""
    if os.environ.get(MODEL_ENV):
        p = Path(os.environ[MODEL_ENV]).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"{MODEL_ENV} points to a missing file: {p}")
        return p
    entry = model_entry(name, manifest)
    _require_released(entry)
    p = cache_dir() / entry["file"]
    if p.is_file():
        if sha256_file(p) == entry["sha256"]:
            return p
        if not download:
            raise OSError(f"model checksum mismatch for {p}; run `swingtrack model download --force`")
    if not download:
        raise FileNotFoundError(f"model not found at {p}; run `swingtrack model download`")
    return download_model(name, dest=p, manifest=manifest)


def model_status(name=DEFAULT_MODEL):
    """{name, version, released, path, cached, override} without touching the network."""
    entry = model_entry(name)
    override = os.environ.get(MODEL_ENV)
    path = model_path(name)
    return {
        "name": entry["name"],
        "version": entry["version"],
        "released": bool(entry.get("released")),
        "path": str(path),
        "cached": path.is_file(),
        "override": override,
        "message": None if entry.get("released") else f"{NOT_RELEASED}; the clubhead tracker cannot run yet",
    }
