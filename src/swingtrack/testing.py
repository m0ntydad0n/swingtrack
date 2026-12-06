"""Deterministic synthetic inputs for tests and smoke checks (formula-made, no footage, no random generator)."""

from __future__ import annotations

import numpy as np


def synthetic_crops(n=2, size=512):
    """(n, 5, size, size) float32 model inputs in 0..255: smooth colour patterns, a bright bar and a dark disc, and two
    motion channels with a moving blob. The same numbers on every platform and NumPy version."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    out = np.zeros((n, 5, size, size), np.float32)
    for k in range(n):
        for c in range(3):
            out[k, c] = 127.5 + 100.0 * np.sin(0.011 * (c + 1) * xx + 0.017 * (k + 1) * yy + c)
        bar = (np.abs((xx - 256) * 0.6 + (yy - 256) * 0.8 - 40.0 * k) < 6) & (np.hypot(xx - 256, yy - 256) < 180)
        out[k, :3][:, bar] = 230.0
        disc = np.hypot(xx - (300 + 30 * k), yy - (140 + 20 * k)) < 14
        out[k, :3][:, disc] = 25.0
        for m in range(2):
            out[k, 3 + m] = 90.0 * np.exp(
                -((xx - 300 - 30 * k - 6 * m) ** 2 + (yy - 140 - 20 * k) ** 2) / (2 * 15.0**2)
            )
    return np.round(out)


def synthetic_swing(fps=120.0, width=360, height=640):
    """A made-up pose track (posetrack arrays) and P1-P10 for a short synthetic clip: wrists rise to the top and come
    back down; frames = 1.8 s at `fps`. Returns (pose dict, events list)."""
    k = fps / 120.0
    ev = [int(round(e * k)) for e in (40, 70, 85, 110, 122, 127, 130, 136, 146, 175)]
    T = int(round(216 * k))
    t = np.arange(T)
    u = np.interp(t, ev, np.arange(10.0))
    hx = np.interp(u, [0, 3, 6, 9], [0.52, 0.43, 0.545, 0.64]) * width
    hy = np.interp(u, [0, 3, 6, 9], [0.57, 0.40, 0.58, 0.41]) * height
    lm = np.zeros((T, 33, 4))
    lm[..., 3] = 0.9
    sx, sy, py = hx - 12, np.full(T, 0.31 * height), np.full(T, 0.40 * height)
    pts = {0: (sx, sy - 36), 11: (sx - 9, sy), 12: (sx + 9, sy), 23: (sx - 8, py), 24: (sx + 8, py),
           13: ((sx + hx) / 2 + 3, (sy + hy) / 2), 15: (hx - 3, hy), 16: (hx + 3, hy), 19: (hx - 3, hy + 4),
           20: (hx + 3, hy + 4)}  # fmt: skip
    for j, (x, y) in pts.items():
        lm[:, j, 0] = x / width
        lm[:, j, 1] = y / height
    return {"lm": lm, "club": np.full((T, 5), np.nan), "size": np.array([width, height]), "fps": float(fps)}, ev
