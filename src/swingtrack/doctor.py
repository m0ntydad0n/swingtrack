"""`swingtrack doctor`: is this machine ready? ok / warn / fail per check, each with a one-line fix. No network.

While no model is released the model check is a warning, not a failure: the package installs and its format,
schemas and plumbing work; only tracking waits for weights.
"""

from __future__ import annotations

import platform
import sys

from . import __version__
from .errors import OK, SETUP

SCHEMA = "swingtrack/doctor.v1"


def _check(id, status, summary, fix=None, **details):
    return {"id": id, "status": status, "summary": summary, "fix": fix, "details": details}


def check_python():
    v = sys.version_info
    ver = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) >= (3, 10):
        return _check("python", "ok", f"Python {ver}", None, version=ver)
    return _check("python", "fail", f"Python {ver} is too old", "Install Python 3.10 or newer.", version=ver)


def check_numpy():
    try:
        import numpy

        return _check("numpy", "ok", f"NumPy {numpy.__version__}", None)
    except Exception as exc:  # noqa: BLE001
        return _check("numpy", "fail", f"NumPy does not import ({exc})", "pip install --force-reinstall swingtrack")


def check_manifest_and_schemas():
    from .models import load_manifest
    from .schemas import NAMES, load_schema

    try:
        m = load_manifest()
        for n in NAMES:
            load_schema(n)
    except Exception as exc:  # noqa: BLE001
        return _check(
            "package_data", "fail", f"bundled manifest or schemas unreadable ({exc})", "Reinstall swingtrack."
        )
    return _check("package_data", "ok", f"manifest ({len(m['models'])} model) and {len(NAMES)} schemas bundled", None)


def check_model():
    from .models import MODEL_ENV, model_status

    s = model_status()
    if s["override"]:
        if s["cached"]:
            return _check("model", "ok", f"{MODEL_ENV} = {s['override']}", None, **s)
        return _check("model", "fail", f"{MODEL_ENV} points to a missing file: {s['override']}",
                      f"Fix or unset {MODEL_ENV}.", **s)  # fmt: skip
    if not s["released"]:
        return _check("model", "warn", f"{s['name']}: model not yet released (tracking is unavailable)",
                      "Nothing to do yet; watch the project's releases.", **s)  # fmt: skip
    if s["cached"]:
        return _check("model", "ok", f"{s['name']} {s['version']} cached at {s['path']}", None, **s)
    return _check("model", "warn", f"{s['name']} {s['version']} not downloaded", "swingtrack model download", **s)


def check_onnxruntime():
    try:
        import onnxruntime as ort

        return _check("onnxruntime", "ok", f"ONNX Runtime {ort.__version__}", None, version=ort.__version__)
    except Exception:  # noqa: BLE001
        return _check("onnxruntime", "warn", "ONNX Runtime not installed (needed once a model is released)",
                      'pip install "swingtrack[onnx]"')  # fmt: skip


def run():
    checks = [check_python(), check_numpy(), check_manifest_and_schemas(), check_model(), check_onnxruntime()]
    ok = all(c["status"] != "fail" for c in checks)
    return {
        "schema": SCHEMA,
        "ok": ok,
        "exit_code": OK if ok else SETUP,
        "version": __version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "checks": checks,
    }


def format_text(doc) -> str:
    mark = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}
    lines = [f"swingtrack {doc['version']} on {doc['platform']}"]
    for c in doc["checks"]:
        lines.append(f"  [{mark[c['status']]}] {c['id']}: {c['summary']}")
        if c["fix"] and c["status"] != "ok":
            lines.append(f"         fix: {c['fix']}")
    lines.append("ready" if doc["ok"] else "not ready: fix the FAIL lines above")
    return "\n".join(lines)
