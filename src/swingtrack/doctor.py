"""`swingtrack doctor`: is this machine ready? ok / warn / fail per check, each with a one-line fix. No network.

Exit 0 means swingtrack is installed correctly. What tracking a video needs is reported per check (warn, not fail,
when only an optional piece is missing) and summed up in `can_track` (with your own pose track: ONNX Runtime +
OpenCV, the downloaded model and swingevents or your own events) and `can_track_video` (the same plus MediaPipe and the
pose model, for `swingtrack track VIDEO` with nothing else).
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
    from .models import MODEL_ENV, model_status, sha256_file

    s = model_status()
    if s["override"]:
        if s["cached"]:
            return _check("model", "ok", f"{MODEL_ENV} = {s['override']}", None, **s)
        return _check("model", "fail", f"{MODEL_ENV} points to a missing file: {s['override']}",
                      f"Fix or unset {MODEL_ENV}.", **s)  # fmt: skip
    if not s["released"]:
        return _check("model", "warn", f"{s['name']}: model not released", "Check the project's releases.", **s)
    if s["cached"]:
        if sha256_file(s["path"]) != s["sha256"]:
            return _check("model", "fail", f"{s['name']} at {s['path']} does not match its pinned SHA-256",
                          "swingtrack model download --force", **s)  # fmt: skip
        return _check("model", "ok", f"{s['name']} {s['version']} downloaded and verified", None, **s)
    return _check("model", "warn", f"{s['name']} {s['version']} not downloaded yet",
                  "swingtrack model download   (once; the only command that uses the network)", **s)  # fmt: skip


def check_runtime():
    missing = []
    vers = {}
    for mod in ("onnxruntime", "cv2"):
        try:
            m = __import__(mod)
            vers[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            missing.append(mod)
    if missing:
        return _check("runtime", "warn", f"not installed: {', '.join(missing)} (needed to track a video)",
                      'pip install "swingtrack[onnx]"', **vers)  # fmt: skip
    return _check("runtime", "ok", f"ONNX Runtime {vers['onnxruntime']}, OpenCV {vers['cv2']}", None, **vers)


def check_events():
    try:
        import swingevents

        return _check("swingevents", "ok", f"swingevents {swingevents.__version__} (P1-P10 rule detector)", None)
    except Exception:  # noqa: BLE001
        return _check("swingevents", "warn", "swingevents not installed (P1-P10 for tracking)",
                      "Install swingevents (README), or pass --events EVENTS.json", )  # fmt: skip


def check_pose():
    from .pose import POSE_MODEL_SHA256, pose_model_status

    s = pose_model_status()
    try:
        import mediapipe

        mp = getattr(mediapipe, "__version__", "?")
    except Exception:  # noqa: BLE001
        return _check("pose", "warn", "MediaPipe not installed (optional: needed only without --pose)",
                      'pip install "swingtrack[pose]"', **s)  # fmt: skip
    if not s["cached"]:
        return _check("pose", "warn", f"MediaPipe {mp}; pose model not downloaded", "swingtrack model download", **s)
    from .models import sha256_file

    if not s["override"] and sha256_file(s["path"]) != POSE_MODEL_SHA256:
        return _check(
            "pose", "fail", "pose model does not match its pinned SHA-256", "swingtrack model download --force", **s
        )
    return _check("pose", "ok", f"MediaPipe {mp}; pose model present", None, **s)


def run():
    checks = [check_python(), check_numpy(), check_manifest_and_schemas(), check_model(), check_runtime(),
              check_events(), check_pose()]  # fmt: skip
    st = {c["id"]: c["status"] for c in checks}
    ok = all(c["status"] != "fail" for c in checks)
    can_track = ok and st["model"] == "ok" and st["runtime"] == "ok"
    return {
        "schema": SCHEMA,
        "ok": ok,
        "exit_code": OK if ok else SETUP,
        "version": __version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "can_track": can_track,
        "can_track_video": can_track and st["swingevents"] == "ok" and st["pose"] == "ok",
        "checks": checks,
    }


def format_text(doc) -> str:
    mark = {"ok": "ok  ", "warn": "warn", "fail": "FAIL"}
    lines = [f"swingtrack {doc['version']} on {doc['platform']}"]
    for c in doc["checks"]:
        lines.append(f"  [{mark[c['status']]}] {c['id']}: {c['summary']}")
        if c["fix"] and c["status"] != "ok":
            lines.append(f"         fix: {c['fix']}")
    if not doc["ok"]:
        lines.append("not ready: fix the FAIL lines above")
    elif doc["can_track_video"]:
        lines.append("ready: swingtrack track VIDEO --out track.json")
    elif doc["can_track"]:
        lines.append("ready with your own pose track: swingtrack track VIDEO --pose POSE.json --out track.json")
    else:
        lines.append("installed; to track a video fix the warn lines above")
    return "\n".join(lines)
