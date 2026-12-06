"""Video (+ pose track + P1-P10) -> swingtrack/track.v1.

    doc = track_video("swing.mp4")                                   # pose via MediaPipe (swingtrack[pose])
    doc = track_video("swing.mp4", pose="swing.pose.json")           # your pose track (posetrack.v1 or .npz)
    doc = track_video("swing.mp4", pose=..., events="events.json")   # your P1-P10 (swingevents events.v1)

Steps per swing: P1-P10 from swingevents' rule detector (or the events you pass); a tracking window from 0.6 s
before P1 to 1.2 s after P10; hands-centred crops through the ONNX model (top-3 peaks per keypoint); the generic
gates (swingtrack.gate); Viterbi dots and solver states (swingtrack.tracker / solver); then track.v1 frames.
Frames outside every swing window are 'unavailable' (reason 'outside_window').

State mapping onto track.v1 (each point may carry a `reason`):
    observed                                   observed
    observed_blur (below 60 fps)               inferred, reason 'blur' (a blurred head the model half-sees)
    inferred / end_on / occluded               the same state, with the filled position and its uncertainty region
    unavailable                                unavailable, reason 'capture_policy' (below 60 fps, P5-P9) or 'gap'
    untracked (the gate rejected every peak)   unavailable, reason 'gate_rejected'
Uncertainty is a circle ({rx = ry = radius, angle_deg 0}) in pixels: R_OBS torso lengths for observed points, a
calibrated radius that grows with the gap for filled ones. Only observed points are measurements.
"""

from __future__ import annotations

import os

import numpy as np

from .solver import LOW_FPS, R_OBS, torso_T0
from .track import empty_frame, new_track

PRE_S = 0.6  # tracking window: seconds before P1
POST_S = 1.2  # ... and after P10
P_NAMES = ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10")
CLUBHEAD_STATE = {"observed": ("observed", None), "observed_blur": ("inferred", "blur"), "inferred": ("inferred", None),
                  "end_on": ("end_on", None), "occluded": ("occluded", None), "unavailable": ("unavailable", "gap"),
                  "untracked": ("unavailable", "gate_rejected")}  # fmt: skip


def trim_window(p1, p10, fps, n_frames, pre_s=PRE_S, post_s=POST_S):
    """Frames [start, end) tracked for one swing: P1 - pre_s .. P10 + post_s, clamped to the video."""
    start = max(0, int(p1 - pre_s * fps))
    end = min(n_frames, int(p10 + post_s * fps) + 1)
    return start, end


def load_events(events):
    """Swings with ten frames each from an events.v1 document / path, or a plain list of ten frames.
    Returns (capture_fps or None, [[f1..f10], ...])."""
    import json

    if isinstance(events, (str, os.PathLike)):
        with open(events, encoding="utf-8") as f:
            events = json.load(f)
    if isinstance(events, dict):
        swings = []
        for s in events.get("swings") or []:
            by = {e["p"]: int(round(e["frame"])) for e in s["events"]}
            swings.append([by[p] for p in P_NAMES])
        return events.get("capture_fps"), swings
    ev = [int(round(x)) for x in events]
    if len(ev) != 10:
        raise ValueError("events must be an events.v1 document or ten frames P1..P10")
    return None, [ev]


def detect_events(pose, capture_fps=None):
    """P1-P10 with swingevents' rule detector (the default detector) on a pose track dict."""
    import swingevents

    doc = swingevents.detect_events({k: pose[k] for k in pose if k in ("lm", "club", "motion", "size", "fps", "crop")},
                                    capture_fps=capture_fps)  # fmt: skip
    return doc


def _circle(r):
    if r is None or not np.isfinite(r):
        return None
    return {"rx": round(float(r), 2), "ry": round(float(r), 2), "angle_deg": 0.0}


def _pt(state, x=None, y=None, score=None, unc=None, reason=None):
    d = {
        "state": state,
        "x": None if x is None else round(float(x), 2),
        "y": None if y is None else round(float(y), 2),
        "score": None if score is None else round(float(min(max(score, 0.0), 1.0)), 3),
        "uncertainty": unc,
    }
    if reason:
        d["reason"] = reason
    return d


def frames_from_result(res, a, lm_win, size, fps, events_rel):
    """track.v1 frames for window frames a .. a + T - 1 from a track_candidates() result."""
    T = len(res["clubhead_state"])
    T0 = float(res["T0"])
    W, H = size
    P = np.asarray(lm_win, float)[:, :, :2] * [W, H]
    vis = np.asarray(lm_win, float)[:, :, 3] if np.asarray(lm_win).shape[2] > 3 else np.full(P.shape[:2], np.nan)
    out = []
    lo, hi = int(events_rel[4]), int(events_rel[8])
    for t in range(T):
        f = empty_frame(a + t)
        st = str(res["clubhead_state"][t])
        state, reason = CLUBHEAD_STATE[st]
        if st == "unavailable" and fps < LOW_FPS and lo <= t <= hi:
            reason = "capture_policy"
        x, y = res["clubhead_px"][t]
        has = np.isfinite(x) and np.isfinite(y) and state != "unavailable"
        score = float(res["clubhead_conf"][t]) if st in ("observed", "observed_blur") else None
        f["clubhead"] = _pt(state, x if has else None, y if has else None, score,
                            _circle(res["clubhead_radius"][t]) if has else None, reason)  # fmt: skip
        if state in ("observed", "inferred") and not has:  # cannot happen with the solver; keep the schema honest
            f["clubhead"] = _pt("unavailable", reason="gap")
        gx, gy = res["grip_px"][t]
        g_ok = str(res["grip_state"][t]) == "observed" and np.isfinite(gx)
        f["grip"] = (
            _pt("observed", gx, gy, float(res["grip_conf"][t]), _circle(R_OBS * T0)) if g_ok else _pt("unavailable")
        )
        wm = P[t, [15, 16]]
        if np.all(np.isfinite(wm)):
            hv = vis[t, [15, 16]]
            hx, hy = wm.mean(0)
            f["hands"] = _pt("observed", hx, hy, float(np.nanmean(hv)) if np.any(np.isfinite(hv)) else None)
        ch = f["clubhead"]
        if ch["x"] is not None and g_ok:
            dx, dy = ch["x"] - gx, ch["y"] - gy
            L = float(np.hypot(dx, dy))
            r = ch["uncertainty"]["rx"] if ch["uncertainty"] else None
            f["shaft"] = {
                "state": "observed" if ch["state"] == "observed" else ch["state"],
                "angle_deg": round(float(np.degrees(np.arctan2(-dy, dx))), 2),
                "length_px": round(L, 2),
                "score": ch["score"],
                "uncertainty_deg": round(float(np.degrees(np.arctan2(r, L))), 2) if r and L > 0 else None,
            }
        out.append(f)
    return out


def track_video(video, pose=None, events=None, model_path=None, capture_fps=None, model=None, progress=None):
    """Track the clubhead, grip, hands and shaft through a video. Returns a track.v1 document.

    pose: a pose track dict, or a path to posetrack.v1 JSON / .npz; None runs MediaPipe (`swingtrack[pose]`).
    events: an events.v1 document / path or ten frames; None runs swingevents' rule detector on the pose.
    capture_fps: the real capture rate when you know it (else from the events, else inferred by swingevents).
    model_path: an .onnx file (default SWINGTRACK_MODEL, else the downloaded model)."""
    from .gate import summary
    from .inference import ClubModel, hands_track
    from .pose import load_pose, track_pose
    from .tracker import track_candidates
    from .video import iter_frames, probe

    model = model or ClubModel(model_path)  # setup problems (no model, no ONNX Runtime) first
    info = probe(video)
    if pose is None:
        pose = track_pose(video, progress=progress)
    elif not isinstance(pose, dict):
        pose = load_pose(pose)
    lm = np.asarray(pose["lm"], float)
    size = tuple(int(v) for v in np.asarray(pose["size"]))
    n = len(lm)
    if events is None:
        ev_doc = detect_events(pose, capture_fps)
        fps_e, swings = load_events(ev_doc)
        ev_source = "swingevents rules"
    else:
        fps_e, swings = load_events(events)
        ev_source = "given"
    fps = float(capture_fps or fps_e or info.stored_fps)
    frames = [empty_frame(t) for t in range(n)]
    for f in frames:
        f["clubhead"]["reason"] = "outside_window"
    swing_docs = []
    for k, ev in enumerate(swings):
        a, b = trim_window(ev[0], ev[9], fps, n)
        if b - a < 3 or not (a <= ev[0] and ev[9] < b):
            continue
        lm_win = lm[a:b]
        T0 = torso_T0(lm_win, size)
        hands = hands_track(lm_win, size)
        cand, cs, vis = model.candidates((f for _, f in iter_frames(video, start=a, stop=b)), hands, T0)
        rel = [int(e) - a for e in ev]
        res = track_candidates(cand, cs, vis, T0, lm_win, size, fps, events=rel, view="dtl")
        for i, fr in enumerate(frames_from_result(res, a, lm_win, size, fps, rel)):
            frames[a + i] = fr
        swing_docs.append({"index": k + 1, "frame_range": [a, b - 1], "events": dict(zip(P_NAMES, map(int, ev))),
                           "torso_px": round(T0, 2), "gate": summary(res["gate_info"], res["untracked"]),
                           "policy": ("capture_fps < 60: clubhead P5-P9 unavailable; fills <= 70 ms" if fps < LOW_FPS
                                      else "capture_fps >= 60: fills <= 400 ms; end-on window +-25 ms")})  # fmt: skip
    vid = {"name": info.name, "stored_fps": float(info.stored_fps), "frames": n, "width": size[0], "height": size[1],
           "capture_fps": int(round(fps))}  # fmt: skip
    doc = new_track(vid, model=model.info(), frames=frames)
    doc["events_source"] = ev_source
    doc["swings"] = swing_docs
    return doc
