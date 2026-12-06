"""The clubhead/grip model (ONNX Runtime): hands-centred crops in, top-K peaks per keypoint out.

Model contract `rgbm-crop.v1` (docs/model-contract.md; pinned per model file in the bundled manifest):

    input  'crop'        float32 [N, 5, 512, 512]: R, G, B (0..255) and two motion channels (0..255):
                         |grey(t) - grey(t-1)| and |grey(t+1) - grey(t)|, all warped into a square crop of side
                         2 x CROP_HALF torso lengths centred on the smoothed pose hands (`crop_frame`)
    output 'heatmap'     float32 [N, 2, 112, 112] logits (clubhead, grip), stride 4 at the network's 448 input
           'offset'      float32 [N, 4, 112, 112] sub-cell offsets (x, y per keypoint)
           'visibility'  float32 [N, 2] logits
    The graph normalises the input and resizes 512 -> 448 itself.

Decoding (`decode`, pure NumPy): sigmoid, 5 x 5 max-pool peak suppression, the top-K peaks per keypoint, offsets, then
crop -> frame pixels. OpenCV (`pip install "swingtrack[onnx]"`) reads the video and warps the crops.
"""

from __future__ import annotations

import warnings

import numpy as np

from .models import DEFAULT_MODEL, ensure_model, model_entry, sha256_file

CROP = 512  # crop side in pixels (model input)
CROP_HALF = 3.4  # torso lengths from the hands to each crop edge
NET_INPUT = 448  # the network's own input size (the graph resizes to it)
STRIDE = 4  # heatmap stride at NET_INPUT
TOPK = 3  # peaks kept per keypoint and frame
KEYPOINTS = ("clubhead", "grip")
BATCH = 16


def medfilt5(x):
    """Median filter of width 5 with zero padding at both ends (same as scipy.signal.medfilt(x, 5))."""
    x = np.asarray(x, float)
    xp = np.pad(x, 2)
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, 5), axis=-1)


def smooth_hands(hands):
    """Gaps interpolated, then a width-5 median filter per axis."""
    h = np.asarray(hands, float).copy()
    T = len(h)
    idx = np.arange(T)
    for d in range(2):
        good = ~np.isnan(h[:, d])
        if good.sum() < 2:
            continue
        h[:, d] = np.interp(idx, idx[good], h[good, d])
        if T >= 5:
            h[:, d] = medfilt5(h[:, d])
    return h


def hands_track(lm, size):
    """(T, 2) pixel hands point the crops follow: mean of the wrists and index fingers (15, 16, 19, 20), smoothed."""
    W, H = size
    P = np.asarray(lm, float)[:, :, :2] * [W, H]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return smooth_hands(np.nanmean(P[:, [15, 16, 19, 20]], axis=1))


def crop_frame(prev, cur, nxt, centre, T0, half=CROP_HALF, size=CROP):
    """One model input (5, size, size) float32 and its box (x0, y0, scale): crop px = (frame px - (x0, y0)) * scale.
    prev / nxt may be None (no neighbour: zero motion). Frames are BGR uint8 (OpenCV)."""
    import cv2

    hb = half * T0
    x0, y0 = centre[0] - hb, centre[1] - hb
    s = size / (2 * hb)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)

    def warp(img):
        return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    rgb = warp(cur)
    gc = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    m1 = cv2.absdiff(gc, cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)) if prev is not None else np.zeros_like(gc)
    m2 = cv2.absdiff(cv2.cvtColor(nxt, cv2.COLOR_BGR2GRAY), gc) if nxt is not None else np.zeros_like(gc)
    x = np.empty((5, size, size), np.float32)
    x[0], x[1], x[2] = rgb[..., 2], rgb[..., 1], rgb[..., 0]  # BGR -> RGB
    x[3], x[4] = warp(m1), warp(m2)
    return x, (x0, y0, s)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float32)))


def _maxpool5(p):
    """5 x 5 max-pool, stride 1, padding 2 (padding never wins), over the last two axes."""
    pp = np.pad(p, [(0, 0)] * (p.ndim - 2) + [(2, 2), (2, 2)], constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(pp, (5, 5), axis=(-2, -1))
    return win.max(axis=(-2, -1))


def decode(heatmap, offset, topk=TOPK, stride=STRIDE, scale=CROP / NET_INPUT):
    """heatmap (N, K, h, w) logits, offset (N, 2K, h, w) -> peaks in crop pixels (N, K, topk, 2) and scores
    (N, K, topk): sigmoid, keep local maxima of a 5 x 5 window, the topk highest, plus their sub-cell offsets."""
    N, K, h, w = heatmap.shape
    prob = _sigmoid(heatmap)
    peaks = prob * (prob == _maxpool5(prob))
    flat = peaks.reshape(N, K, h * w)
    idx = np.argsort(-flat, axis=-1, kind="stable")[..., :topk]
    sc = np.take_along_axis(flat, idx, -1)
    ys = (idx // w).astype(np.float32)
    xs = (idx % w).astype(np.float32)
    o = np.asarray(offset, np.float32).reshape(N, K, 2, h * w)
    ox = np.take_along_axis(o[:, :, 0], idx, -1)
    oy = np.take_along_axis(o[:, :, 1], idx, -1)
    pts = np.stack([(xs + 0.5 + ox) * stride, (ys + 0.5 + oy) * stride], -1) * scale
    return pts, sc


class ClubModel:
    """The clubhead/grip ONNX model. model_path: an .onnx file (default: SWINGTRACK_MODEL, else the verified download
    in the cache; nothing is downloaded here)."""

    def __init__(self, model_path=None, name=DEFAULT_MODEL, providers=None, session_factory=None):
        self.entry = model_entry(name)
        self.model_path = str(model_path or ensure_model(name, download=False))
        self.sha256 = sha256_file(self.model_path)
        self.session = (session_factory or _ort_session)(self.model_path, providers)
        self.input_name = self.session.get_inputs()[0].name

    def info(self):
        return {"name": self.entry["name"], "version": self.entry["version"], "sha256": self.sha256}

    def run(self, crops):
        """crops (N, 5, 512, 512) float32 -> (heatmap, offset, visibility logits)."""
        hm, off, vis = self.session.run(None, {self.input_name: np.ascontiguousarray(crops, np.float32)})[:3]
        return np.asarray(hm), np.asarray(off), np.asarray(vis)

    def candidates(self, frames, hands, T0, batch=BATCH):
        """Top-K candidates for consecutive BGR frames (an iterable; frame i's motion uses frames i-1 and i+1 of the
        same iterable, zero at both ends). hands (N, 2) crop centres. Returns cand (N, 2, K, 2) frame px,
        cs (N, 2, K), vis (N, 2)."""
        N = len(hands)
        cand = np.full((N, 2, TOPK, 2), np.nan)
        cs = np.full((N, 2, TOPK), np.nan)
        vis = np.full((N, 2), np.nan)
        buf, boxes, idx = [], [], []

        def flush():
            if not buf:
                return
            hm, off, vl = self.run(np.stack(buf))
            pts, sc = decode(hm, off)
            box = np.array(boxes)
            src = pts / box[:, 2][:, None, None, None] + box[:, None, None, :2]
            cand[idx] = src
            cs[idx] = sc
            vis[idx] = _sigmoid(vl)
            buf.clear()
            boxes.clear()
            idx.clear()

        prev = cur = None
        it = iter(frames)
        i = -1
        for nxt in _chain(it, N):
            if cur is not None and i < N and not np.isnan(hands[i, 0]):
                x, box = crop_frame(prev, cur, nxt, hands[i], T0)
                buf.append(x)
                boxes.append(box)
                idx.append(i)
                if len(buf) >= batch:
                    flush()
            prev, cur, i = cur, nxt, i + 1
        flush()
        return cand, cs, vis


def _chain(it, n):
    """Yield the first n frames of `it`, then one None (so the last frame is processed with no next frame)."""
    k = 0
    for f in it:
        if k >= n:
            break
        yield f
        k += 1
    yield None


def _ort_session(path, providers=None):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError('the clubhead model needs ONNX Runtime: pip install "swingtrack[onnx]"') from exc
    return ort.InferenceSession(path, providers=providers or ["CPUExecutionProvider"])
