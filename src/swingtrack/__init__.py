"""swingtrack: per-frame golf clubhead, grip, hands and shaft tracking with states and uncertainty (track.v1).

    import swingtrack
    doc = swingtrack.track_video("swing.mp4")                        # needs swingtrack[onnx,pose] + the model
    doc = swingtrack.track_video("swing.mp4", pose="swing.pose.json")  # your own pose track, no MediaPipe
    doc["frames"][212]["clubhead"]                                     # {state, x, y, score, uncertainty}

The clubhead/grip model is a GitHub Release asset: `swingtrack model download` fetches it once (pinned SHA-256);
everything else runs offline. See docs/MODEL_CARD.md for what it was trained on and how well it does.
"""

__version__ = "0.2.0"

from .gate import apply_reach_gate, gate, gate_for_tracking, hands_midpoint, reach_gate  # noqa: E402
from .inference import ClubModel, decode  # noqa: E402
from .models import (  # noqa: E402
    ModelNotAvailable,
    ModelNotReleased,
    download_model,
    ensure_model,
    load_manifest,
    model_path,
    model_status,
)
from .pipeline import track_video  # noqa: E402
from .track import POINTS, STATES, TRACK_SCHEMA, check_track, new_track  # noqa: E402
from .tracker import track_candidates, viterbi  # noqa: E402

__all__ = [
    "__version__",
    "POINTS",
    "STATES",
    "TRACK_SCHEMA",
    "ClubModel",
    "ModelNotAvailable",
    "ModelNotReleased",
    "apply_reach_gate",
    "check_track",
    "decode",
    "download_model",
    "ensure_model",
    "gate",
    "gate_for_tracking",
    "hands_midpoint",
    "load_manifest",
    "model_path",
    "model_status",
    "new_track",
    "reach_gate",
    "track_candidates",
    "track_video",
    "viterbi",
]
