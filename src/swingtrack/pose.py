"""Pose track for a video (optional extra `swingtrack[pose]`: MediaPipe Pose Landmarker heavy + OpenCV).

The track is the swingevents `posetrack.v1` layout, so swingevents can place P1-P10 on it and swingtrack can run on
it without MediaPipe (`swingtrack track VIDEO --pose POSE.json`):

    lm      (T, 33, 4)  pose landmarks: x, y as fractions of the full frame, z, visibility (NaN = no golfer)
    club    (T, 5)      shaft from moving pixels: ray angle (deg, y up), ray strength, tip distance, tip dx, tip dy
                        (torso lengths from the grip, dy up positive); swingevents uses it for P2, P6 and P8
    motion  (T,)        mean frame difference near the hands
    crop    (4,)        golfer box x0, y0, x1, y1 in full-frame pixels
    size    (2,)        frame width, height
    fps     ()          container (stored) frame rate

Pose: MediaPipe Pose Landmarker (heavy) in VIDEO mode on a crop around the golfer, upscaled so its long side is 960
px. Club line: pixels that changed against both neighbouring frames, outside the person mask, around the grip.

The landmarker model is not bundled: `swingtrack model download` fetches it once from Google's MediaPipe model storage
and checks it against a pinned SHA-256 (POSE_MODEL_SHA256); `SWINGTRACK_POSE_MODEL` points at your own copy.
Model terms: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

POSE_MODEL_FILE = "pose_landmarker_heavy.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/"
    "pose_landmarker_heavy.task"
)
POSE_MODEL_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
POSE_MODEL_SIZE = 30664242
POSE_MODEL_TERMS = "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker"
POSE_ENV = "SWINGTRACK_POSE_MODEL"
CROP_LONG_SIDE = 960
MOTION_DIFF_THRESHOLD = 14


def pose_model_path() -> Path:
    from .models import cache_dir

    env = os.environ.get(POSE_ENV)
    if env:
        return Path(env).expanduser()
    return cache_dir() / POSE_MODEL_FILE


def pose_model_status():
    p = pose_model_path()
    return {
        "name": "pose-landmarker-heavy",
        "path": str(p),
        "cached": p.is_file(),
        "override": os.environ.get(POSE_ENV),
        "url": POSE_MODEL_URL,
        "sha256": POSE_MODEL_SHA256,
        "terms": POSE_MODEL_TERMS,
    }


def download_pose_model(dest=None, opener=None, quiet=False) -> Path:
    """Fetch the MediaPipe landmarker once into the cache, checking the pinned SHA-256 (the only network use)."""
    from .models import fetch_verified

    dest = Path(dest) if dest else pose_model_path()
    if not quiet:
        print(f"downloading the MediaPipe pose model to {dest} ... (terms: {POSE_MODEL_TERMS})", file=sys.stderr)
    return fetch_verified(POSE_MODEL_URL, dest, POSE_MODEL_SHA256, POSE_MODEL_SIZE, opener=opener)


def ensure_pose_model() -> Path:
    """The landmarker file: SWINGTRACK_POSE_MODEL, else the verified cached download. Never downloads."""
    from .models import sha256_file

    p = pose_model_path()
    if os.environ.get(POSE_ENV):
        if not p.is_file():
            raise FileNotFoundError(f"{POSE_ENV} points to a missing file: {p}")
        return p
    if not p.is_file():
        raise FileNotFoundError(f"pose model not found at {p}; run `swingtrack model download`")
    if sha256_file(p) != POSE_MODEL_SHA256:
        raise OSError(f"model checksum mismatch for {p}; run `swingtrack model download --force`")
    return p


def _require_pose():
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except ImportError as exc:
        raise ImportError('pose tracking needs MediaPipe and OpenCV: pip install "swingtrack[pose]"') from exc


def landmarker(model_path, mode, seg=False):
    from mediapipe.tasks.python import BaseOptions, vision

    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_poses=1,
            min_pose_detection_confidence=0.3,
            min_pose_presence_confidence=0.3,
            min_tracking_confidence=0.3,
            output_segmentation_masks=seg,
        )
    )


def box_from_points(xs, ys, W, H):
    x0, x1 = np.percentile(xs, 1), np.percentile(xs, 99)
    y0, y1 = np.percentile(ys, 1), np.percentile(ys, 99)
    h = y1 - y0
    cx = (x0 + x1) / 2
    hw = max(x1 - x0, h) * 0.95
    return (int(max(0, cx - hw)), int(max(0, y0 - 0.75 * h)), int(min(W, cx + hw)), int(min(H, y1 + 0.12 * h)))


def golfer_box(sample_frames, model_path):
    """Crop box around the golfer from pose detections on a few sample frames (generous above the head)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    lmk = landmarker(model_path, vision.RunningMode.IMAGE)
    H, W = sample_frames[0].shape[:2]
    xs, ys = [], []
    try:
        for f in sample_frames[::2]:
            r = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
            if r.pose_landmarks:
                for p in r.pose_landmarks[0]:
                    xs.append(p.x * W)
                    ys.append(p.y * H)
    finally:
        lmk.close()
    if not xs:
        return 0, 0, W, H
    return box_from_points(xs, ys, W, H)


def club_from_motion(prev, cur, nxt, person, g, T0, off):
    """Shaft direction from moving pixels around the grip `g` (full-frame px): pixels that changed against both
    neighbouring frames, outside the dilated person mask, 0.3-2.5 torso lengths from the grip; the dominant ray in a
    polar histogram is the shaft and its farthest pixels the tip. Frames are grey crops with top-left `off`.
    Returns [ray angle deg (y up), ray strength (px), tip dist, tip dx, tip dy] in torso units."""
    import cv2

    X0, Y0 = off
    d1 = cv2.absdiff(cur, prev)
    d2 = cv2.absdiff(nxt, cur)
    mov = (np.minimum(d1, d2) > MOTION_DIFF_THRESHOLD).astype(np.uint8)
    mov[cv2.dilate(person, np.ones((9, 9), np.uint8)) > 0] = 0
    ys, xs = np.nonzero(mov)
    if len(xs) == 0:
        return [np.nan, 0, np.nan, np.nan, np.nan]
    dx = (xs + X0 - g[0]) / T0
    dy = -(ys + Y0 - g[1]) / T0
    r = np.hypot(dx, dy)
    sel = (r > 0.3) & (r < 2.5)
    dx, dy, r = dx[sel], dy[sel], r[sel]
    if len(r) < 8:
        return [np.nan, int(len(r)), np.nan, np.nan, np.nan]
    th = np.degrees(np.arctan2(dy, dx))
    hist, edges = np.histogram(th, bins=180, range=(-180, 180), weights=np.sqrt(r))
    hs = hist + np.roll(hist, 1) + np.roll(hist, -1)
    k = int(np.argmax(hs))
    ang = (edges[k] + edges[k + 1]) / 2
    on = np.abs(((th - ang) + 180) % 360 - 180) <= 5
    if on.sum() < 6:
        return [ang, int(on.sum()), np.nan, np.nan, np.nan]
    far = r[on] >= np.percentile(r[on], 90)
    return [float(ang), int(on.sum()), float(r[on].max()), float(dx[on][far].mean()), float(dy[on][far].mean())]


def track_pose(path, model_path=None, crop=None, progress=None):
    """Pose + club line + motion through a whole video (posetrack.v1 arrays, see the module doc). Streams frames."""
    _require_pose()
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    from .video import iter_frames, probe

    model_path = model_path or ensure_pose_model()
    info = probe(path)
    samples = [f for _, f in iter_frames(path, step=8)]
    if not samples:
        raise OSError(f"no frames decoded from {path}")
    H, W = samples[0].shape[:2]
    X0, Y0, X1, Y1 = crop or golfer_box(samples[: max(4, len(samples) // 3)], model_path)
    del samples
    cw, ch = X1 - X0, Y1 - Y0
    scale = CROP_LONG_SIDE / max(cw, ch)
    lmk = landmarker(model_path, vision.RunningMode.VIDEO, seg=True)
    lms, clubs, motion = [], [], []
    T0 = None
    ring = []  # last three (grey crop, person mask, landmarks px)
    prev_full = None

    def club_for_middle():
        (g0, _, _), (g1, person, px), (g2, _, _) = ring
        if T0 is None or np.isnan(px[15, 0]):
            return [np.nan] * 5
        g = np.nanmean(px[[15, 16, 19, 20]], axis=0)
        return club_from_motion(g0, g1, g2, person, g, T0, (X0, Y0))

    try:
        for t, f in iter_frames(path):
            crop_img = cv2.resize(f[Y0:Y1, X0:X1], (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
            r = lmk.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)), int(t * 10)
            )
            lm = np.full((33, 4), np.nan, np.float32)
            person = np.zeros((ch, cw), np.uint8)
            if r.pose_landmarks:
                for j, p in enumerate(r.pose_landmarks[0]):
                    lm[j] = ((X0 + p.x * cw) / W, (Y0 + p.y * ch) / H, p.z, p.visibility)
                if r.segmentation_masks:
                    m = r.segmentation_masks[0].numpy_view()
                    person = cv2.resize((m > 0.4).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST)
            lms.append(lm)
            px = lm[:, :2] * [W, H]
            if T0 is None and not np.isnan(px[11, 0]):
                sh = (px[11] + px[12]) / 2
                hp = (px[23] + px[24]) / 2
                T0 = float(np.hypot(*(sh - hp)))
            gray_full = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            # motion energy in the hands -> clubhead zone
            if T0 and not np.isnan(px[15, 0]) and prev_full is not None:
                g = np.nanmean(px[[15, 16]], axis=0)
                zx0, zx1 = int(max(0, g[0] - 0.5 * T0)), int(min(W, g[0] + 2.2 * T0))
                zy0, zy1 = int(max(0, g[1] - 0.6 * T0)), int(min(H, g[1] + 2.2 * T0))
                if zx1 - zx0 >= 4 and zy1 - zy0 >= 4:
                    motion.append(float(cv2.absdiff(gray_full[zy0:zy1, zx0:zx1], prev_full[zy0:zy1, zx0:zx1]).mean()))
                else:
                    motion.append(np.nan)
            else:
                motion.append(np.nan if prev_full is not None else 0.0)
            prev_full = gray_full
            ring.append((gray_full[Y0:Y1, X0:X1].copy(), person, px))
            if len(ring) > 3:
                ring.pop(0)
            if len(ring) == 3:
                clubs.append(club_for_middle())  # club for frame t-1
            if progress and t % 30 == 0:
                progress(t, info.frames)
    finally:
        lmk.close()
    T = len(lms)
    club = np.full((T, 5), np.nan)
    if T >= 3:
        club[1 : T - 1] = np.array(clubs, float)
    return {"lm": np.array(lms), "club": club, "motion": np.array(motion, float), "crop": np.array([X0, Y0, X1, Y1]),
            "size": np.array([W, H]), "fps": float(info.stored_fps)}  # fmt: skip


POSETRACK_SCHEMA = "swingevents/posetrack.v1"


def _nan_to_none(a):
    a = np.asarray(a, float)
    out = a.astype(object)
    out[np.isnan(a)] = None
    return out.tolist()


def pose_to_doc(track, name=None):
    """A posetrack.v1 JSON document (the swingevents input format) for a pose track dict."""
    from . import __version__

    doc = {"schema": POSETRACK_SCHEMA, "name": name, "fps": float(track["fps"]),
           "size": [int(v) for v in np.asarray(track["size"])], "frames": len(track["lm"]),
           "lm": [_nan_to_none(f) for f in np.asarray(track["lm"], float)],
           "club": _nan_to_none(track["club"]) if track.get("club") is not None else None,
           "writer": f"swingtrack {__version__}"}  # fmt: skip
    if track.get("motion") is not None:
        doc["motion"] = [None if np.isnan(v) else float(v) for v in np.asarray(track["motion"], float)]
    if track.get("crop") is not None:
        doc["crop"] = [int(v) for v in np.asarray(track["crop"]).tolist()]
    return doc


def pose_from_doc(doc):
    """A pose track dict from a posetrack.v1 document (or a dict that already holds arrays)."""
    if not isinstance(doc, dict) or doc.get("schema") != POSETRACK_SCHEMA:
        raise ValueError(f"expected a pose track document (schema {POSETRACK_SCHEMA})")

    def arr(rows, tail):
        return (
            np.array([[np.nan if v is None else v for v in row] for row in rows], float)
            if rows
            else np.zeros((0, *tail))
        )

    lm = np.array([arr(f, (4,)) if f is not None else np.full((33, 4), np.nan) for f in doc["lm"]], float)
    if lm.ndim != 3 or lm.shape[1] != 33:
        raise ValueError(f"pose 'lm' must have shape (frames, 33, 4), got {lm.shape}")
    T = len(lm)
    club = doc.get("club")
    out = {
        "lm": lm,
        "size": np.array(doc["size"]),
        "fps": float(doc.get("fps") or 30.0),
        "club": np.full((T, 5), np.nan)
        if club is None
        else arr([c if c is not None else [None] * 5 for c in club], (5,)),
    }
    if doc.get("motion") is not None:
        out["motion"] = np.array([np.nan if v is None else v for v in doc["motion"]], float)
    if doc.get("crop") is not None:
        out["crop"] = np.array(doc["crop"])
    return out


def load_pose(path):
    """Read a pose track: posetrack.v1 JSON, or a .npz with the same arrays (swingpositions `track` output)."""
    import json

    path = os.fspath(path)
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return pose_from_doc(json.load(f))
    z = dict(np.load(path, allow_pickle=False))
    z["fps"] = float(z.get("fps", 30.0))
    if "club" not in z:
        z["club"] = np.full((len(z["lm"]), 5), np.nan)
    return z
