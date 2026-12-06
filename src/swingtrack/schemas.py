"""The bundled JSON schemas (schemas/*.schema.json in the repository, swingtrack/schemas/ in the wheel)."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

NAMES = ("track.v1", "manifest.v1", "doctor.v1", "error.v1")


def _dir():
    node = resources.files("swingtrack").joinpath("schemas")
    if node.is_dir():
        return node
    return Path(__file__).resolve().parents[2] / "schemas"  # source checkout


def load_schema(name):
    key = name.split("/")[-1].removesuffix(".json").removesuffix(".schema")
    if key not in NAMES:
        raise ValueError(f"unknown schema {name!r}; bundled: {', '.join(NAMES)}")
    return json.loads(_dir().joinpath(f"{key}.schema.json").read_text(encoding="utf-8"))


def validate(doc, name):
    """Raise ValueError listing every problem if `doc` does not match the schema (needs jsonschema)."""
    try:
        import jsonschema
    except ImportError as exc:
        raise ImportError('schema validation needs jsonschema: pip install "swingtrack[validate]"') from exc
    v = jsonschema.Draft202012Validator(load_schema(name))
    errs = sorted(v.iter_errors(doc), key=lambda e: list(e.absolute_path))
    if name.startswith("track") and not errs:
        from .track import check_track

        extra = check_track(doc)
        if extra:
            raise ValueError(f"does not match {name}:\n  " + "\n  ".join(extra))
    if errs:
        lines = [f"{'/'.join(str(p) for p in e.absolute_path) or '(root)'}: {e.message}" for e in errs[:20]]
        raise ValueError(f"does not match {name}:\n  " + "\n  ".join(lines))
    return True
