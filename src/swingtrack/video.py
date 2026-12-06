"""Video reading (OpenCV): container facts and frames."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ImportError('reading video needs OpenCV: pip install "swingtrack[onnx]"') from exc
    return cv2


@dataclass
class VideoInfo:
    name: str
    stored_fps: float
    frames: int
    width: int
    height: int


def probe(path) -> VideoInfo:
    """Container fps, frame count (the container's estimate) and size."""
    cv2 = _cv2()
    if not os.path.isfile(str(path)):
        raise FileNotFoundError(f"no such video: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return VideoInfo(os.path.basename(str(path)), round(fps, 3) if fps > 0 else 30.0, n, w, h)


def iter_frames(path, step=1, start=0, stop=None):
    """Yield (index, BGR frame) for every `step`-th decoded frame with start <= index < stop."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    i = 0
    try:
        while stop is None or i < stop:
            ok, f = cap.read()
            if not ok:
                break
            if i >= start and (i - start) % step == 0:
                yield i, f
            i += 1
    finally:
        cap.release()
