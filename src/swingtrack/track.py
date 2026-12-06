"""The track document (schema swingtrack/track.v1): per-frame clubhead, grip, hands and shaft with a state each.

States:
    observed     seen in this frame
    inferred     filled in from neighbouring frames, no direct evidence in this one
    end_on       the shaft points at the camera, so the clubhead sits behind the hands (position when inferable)
    occluded     hidden by the body or something else
    unavailable  out of frame, or the model has no answer

observed and inferred points always have x, y; occluded and unavailable never do; end_on may. Uncertainty is a
1-sigma ellipse in pixels ({rx, ry, angle_deg}) or null.
"""

from __future__ import annotations

POINTS = ("clubhead", "grip", "hands", "shaft")
STATES = ("observed", "inferred", "end_on", "occluded", "unavailable")
TRACK_SCHEMA = "swingtrack/track.v1"


def empty_point():
    return {"state": "unavailable", "x": None, "y": None, "score": None, "uncertainty": None}


def empty_frame(t):
    shaft = {"state": "unavailable", "angle_deg": None, "length_px": None, "score": None, "uncertainty_deg": None}
    return {"t": int(t), "clubhead": empty_point(), "grip": empty_point(), "hands": empty_point(), "shaft": shaft}


def new_track(video, model=None, frames=None):
    """A track.v1 document. video = {name, stored_fps, frames, width, height[, capture_fps]}."""
    from . import __version__

    n = int(video["frames"])
    return {
        "schema": TRACK_SCHEMA,
        "tool": {"name": "swingtrack", "version": __version__},
        "model": model,
        "video": dict(video),
        "view": "down-the-line",
        "handedness": "right",
        "points": list(POINTS),
        "states": list(STATES),
        "frames": frames if frames is not None else [empty_frame(t) for t in range(n)],
    }


def check_track(doc):
    """Problems the schema cannot express (frame order and count). Returns a list of strings (empty = fine)."""
    bad = []
    frames = doc.get("frames") or []
    ts = [f.get("t") for f in frames]
    if ts != sorted(ts) or len(set(ts)) != len(ts):
        bad.append("frames must be in increasing t order without repeats")
    n = (doc.get("video") or {}).get("frames")
    if isinstance(n, int) and ts and max(ts) >= n:
        bad.append(f"frame t={max(ts)} is past the video's {n} frames")
    return bad


def summary(doc):
    """Counts of each state per point: {point: {state: n}}."""
    out = {p: dict.fromkeys(STATES, 0) for p in POINTS}
    for f in doc.get("frames") or []:
        for p in POINTS:
            out[p][f[p]["state"]] += 1
    return out
