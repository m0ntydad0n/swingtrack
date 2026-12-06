"""swingtrack: per-frame golf clubhead, grip, hands and shaft tracking with states and uncertainty (track.v1).

Skeleton release: the track format, the schemas, the model download/cache/SHA-256 machinery and the ONNX inference
interface are here; the model weights are not released yet, so tracking a video raises ModelNotReleased.
"""

__version__ = "0.0.1"

from .gate import apply_reach_gate, hands_midpoint, reach_gate  # noqa: E402
from .inference import ClubTracker, decode_frame, heatmap_peak, track_video  # noqa: E402
from .models import ModelNotReleased, download_model, ensure_model, load_manifest, model_path, model_status  # noqa: E402
from .track import POINTS, STATES, TRACK_SCHEMA, check_track, new_track  # noqa: E402

__all__ = [
    "__version__",
    "POINTS",
    "STATES",
    "TRACK_SCHEMA",
    "ClubTracker",
    "ModelNotReleased",
    "apply_reach_gate",
    "check_track",
    "decode_frame",
    "download_model",
    "ensure_model",
    "hands_midpoint",
    "heatmap_peak",
    "load_manifest",
    "model_path",
    "model_status",
    "new_track",
    "reach_gate",
    "track_video",
]
