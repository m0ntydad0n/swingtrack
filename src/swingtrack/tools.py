"""Tools for the HTTP server and the MCP server. Nothing is written to disk; nothing uses the network."""

from __future__ import annotations

from .localapi import Service, Tool

INSTRUCTIONS = (
    "swingtrack tracks the golf clubhead, grip, hands and shaft per frame in a down-the-line swing video, with a "
    "state (observed / inferred / end_on / occluded / unavailable) and an uncertainty for each; only 'observed' is a "
    "measurement. Check setup first (doctor): track_video needs the model downloaded once by the user "
    "(`swingtrack model download`) and either MediaPipe (swingtrack[pose]) or a pose track (pose_path). Results "
    "were checked on one golfer's range and indoor-simulator swings filmed down the line; treat anything else as "
    "unverified (see the model card)."
)


def t_doctor(args):
    from .doctor import run

    return run()


def t_model_status(args):
    from .models import DEFAULT_MODEL, model_status

    return model_status(args.get("name") or DEFAULT_MODEL)


def t_validate(args):
    from .schemas import validate
    from .track import summary

    validate(args["track"], "track.v1")
    return {"ok": True, "states": summary(args["track"])}


def t_schema(args):
    from .schemas import load_schema

    return load_schema(args["name"])


def t_track_video(args):
    from .pipeline import track_video

    return track_video(args["path"], pose=args.get("pose_path"), events=args.get("events_path"),
                       capture_fps=args.get("capture_fps"))  # fmt: skip


TOOLS = [
    Tool("doctor", "Check setup", "Readiness: Python, NumPy, model, ONNX Runtime, OpenCV, swingevents, pose.",
         {"type": "object", "properties": {}}, t_doctor),
    Tool("model_status", "Model status", "Whether the clubhead model is downloaded or overridden. No network.",
         {"type": "object", "properties": {"name": {"type": "string"}}}, t_model_status),
    Tool("validate_track", "Validate a track", "Check a swingtrack/track.v1 document; returns state counts per point.",
         {"type": "object", "properties": {"track": {"type": "object"}}, "required": ["track"]}, t_validate),
    Tool("get_schema", "Get a JSON schema", "A bundled JSON schema: track.v1, manifest.v1, doctor.v1, error.v1.",
         {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, t_schema),
    Tool("track_video", "Track the clubhead in a video",
         "Per-frame clubhead/grip/hands/shaft (track.v1) for a video on this computer. Optional pose_path "
         "(posetrack.v1 JSON or .npz), events_path (swingevents events.v1 JSON), capture_fps. Needs the model.",
         {"type": "object", "properties": {"path": {"type": "string"}, "pose_path": {"type": "string"},
                                           "events_path": {"type": "string"}, "capture_fps": {"type": "number"}},
          "required": ["path"]}, t_track_video),
]  # fmt: skip


def service():
    from . import __version__
    from .errors import classify, error_doc
    from .schemas import load_schema

    return Service("swingtrack", __version__, INSTRUCTIONS, TOOLS, classify, error_doc, load_schema)
