"""The clubhead/grip model interface (ONNX Runtime). No weights are released yet, so `ClubTracker()` raises
ModelNotReleased unless SWINGTRACK_MODEL points at an ONNX file of your own.

Model contract (what a released model will follow; see docs/model-contract.md):
    input   float32 [1, 3, H, W] RGB in 0..1, a square crop around the golfer (manifest `input.size`)
    output  float32 [1, K, H/stride, W/stride] heatmaps, one per point in manifest `outputs.heatmaps`
            (clubhead, grip), sigmoid scores

The decoding below (peak with sub-pixel refinement, crop -> frame coordinates, score -> state) is pure NumPy and
tested, so a model can drop in without touching the track format.
"""

from __future__ import annotations

import numpy as np

from .models import DEFAULT_MODEL, ensure_model, model_entry, sha256_file
from .track import empty_frame, new_track

OBSERVED_MIN = 0.5  # peak score at or above this: observed
INFERRED_MIN = 0.2  # between this and OBSERVED_MIN: inferred (weak evidence); below: unavailable


def heatmap_peak(hm):
    """(x, y, score) of the strongest peak in one heatmap, with a parabolic sub-pixel offset on each axis."""
    hm = np.asarray(hm, float)
    iy, ix = np.unravel_index(int(np.argmax(hm)), hm.shape)
    score = float(hm[iy, ix])

    def refine(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    dx = refine(hm[iy, ix - 1], hm[iy, ix], hm[iy, ix + 1]) if 0 < ix < hm.shape[1] - 1 else 0.0
    dy = refine(hm[iy - 1, ix], hm[iy, ix], hm[iy + 1, ix]) if 0 < iy < hm.shape[0] - 1 else 0.0
    return ix + dx, iy + dy, score


def spread_px(hm, x, y, stride, frac=0.5):
    """1-sigma ellipse ({rx, ry, angle_deg}) in frame pixels from the heatmap mass above frac x peak."""
    hm = np.asarray(hm, float)
    peak = hm.max()
    if peak <= 0:
        return None
    ys, xs = np.nonzero(hm >= frac * peak)
    w = hm[ys, xs]
    cov = np.cov(np.stack([xs, ys]), aweights=w) if len(w) > 2 else np.eye(2) * 0.25
    vals, vecs = np.linalg.eigh(np.atleast_2d(cov) + np.eye(2) * 0.25)
    angle = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    return {"rx": float(np.sqrt(vals[1]) * stride), "ry": float(np.sqrt(vals[0]) * stride), "angle_deg": angle}


def state_for(score):
    if score >= OBSERVED_MIN:
        return "observed"
    if score >= INFERRED_MIN:
        return "inferred"
    return "unavailable"


def decode_frame(t, heatmaps, names, crop, stride):
    """One track.v1 frame from a model's heatmaps for frame t. crop = (x0, y0, scale) maps crop px -> frame px."""
    x0, y0, scale = crop
    f = empty_frame(t)
    for hm, name in zip(heatmaps, names):
        if name not in ("clubhead", "grip"):
            continue
        x, y, score = heatmap_peak(hm)
        st = state_for(score)
        if st == "unavailable":
            f[name] = {"state": st, "x": None, "y": None, "score": round(score, 3), "uncertainty": None}
            continue
        fx, fy = x0 + (x + 0.5) * stride / scale, y0 + (y + 0.5) * stride / scale
        unc = spread_px(hm, x, y, stride / scale)
        f[name] = {"state": st, "x": round(fx, 2), "y": round(fy, 2), "score": round(score, 3), "uncertainty": unc}
    if f["clubhead"]["x"] is not None and f["grip"]["x"] is not None:
        dx, dy = f["clubhead"]["x"] - f["grip"]["x"], f["clubhead"]["y"] - f["grip"]["y"]
        worst = "inferred" if "inferred" in (f["clubhead"]["state"], f["grip"]["state"]) else "observed"
        f["shaft"] = {"state": worst, "angle_deg": round(float(np.degrees(np.arctan2(-dy, dx))), 2),
                      "length_px": round(float(np.hypot(dx, dy)), 2),
                      "score": min(f["clubhead"]["score"], f["grip"]["score"]), "uncertainty_deg": None}  # fmt: skip
    return f


class ClubTracker:
    """Per-frame clubhead and grip from a released ONNX model (none yet)."""

    def __init__(self, model_path=None, name=DEFAULT_MODEL, providers=None, session_factory=None):
        self.entry = model_entry(name)
        self.model_path = str(model_path or ensure_model(name))
        self.session = (session_factory or _ort_session)(self.model_path, providers)
        self.names = list(self.entry["outputs"]["heatmaps"])
        self.stride = int(self.entry["outputs"]["stride"])

    def track_crops(self, crops, crop_boxes, video):
        """crops: iterable of float32 [3, H, W] RGB 0..1 arrays; crop_boxes: (x0, y0, scale) per crop."""
        inp = self.session.get_inputs()[0].name
        frames = []
        for t, (img, box) in enumerate(zip(crops, crop_boxes)):
            hms = np.asarray(self.session.run(None, {inp: np.asarray(img, np.float32)[None]})[0])[0]
            frames.append(decode_frame(t, hms, self.names, box, self.stride))
        # the hash of the file actually used (an override may differ from the manifest's pinned file)
        model = {"name": self.entry["name"], "version": self.entry["version"], "sha256": sha256_file(self.model_path)}
        return new_track(video, model=model, frames=frames)


def _ort_session(path, providers=None):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError('the clubhead model needs ONNX Runtime: pip install "swingtrack[onnx]"') from exc
    return ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])


def track_video(path, model_path=None):
    """Clubhead track for a video. Not available until a model is released: raises ModelNotReleased."""
    ClubTracker(model_path=model_path)  # raises ModelNotReleased while the manifest has no released weights
    raise NotImplementedError("video decoding and golfer cropping arrive with the first released model")
