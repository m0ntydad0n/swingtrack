"""Tools for the HTTP server and the MCP server. Nothing is written to disk."""

from __future__ import annotations

from .localapi import Service, Tool

INSTRUCTIONS = (
    "swingtrack will track the golf clubhead, grip, hands and shaft per frame in a down-the-line swing video, with "
    "a state (observed / inferred / end_on / occluded / unavailable) and an uncertainty for each. No model weights "
    "are released yet: track_video answers 'model not yet released'. Today you can check setup (doctor), read the "
    "model status (model_status), get the track.v1 schema and validate track documents."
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
    from .inference import track_video

    return track_video(args["path"])


TOOLS = [
    Tool("doctor", "Check setup", "Readiness checks: Python, NumPy, manifest, schemas, model status, ONNX Runtime.",
         {"type": "object", "properties": {}}, t_doctor),
    Tool("model_status", "Model status", "Whether the clubhead model is released, cached or overridden. No network.",
         {"type": "object", "properties": {"name": {"type": "string"}}}, t_model_status),
    Tool("validate_track", "Validate a track", "Check a swingtrack/track.v1 document; returns state counts per point.",
         {"type": "object", "properties": {"track": {"type": "object"}}, "required": ["track"]}, t_validate),
    Tool("get_schema", "Get a JSON schema", "A bundled JSON schema: track.v1, manifest.v1, doctor.v1, error.v1.",
         {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, t_schema),
    Tool("track_video", "Track the clubhead in a video",
         "Per-frame clubhead/grip/hands/shaft for a video on this computer. Not available until a model is released.",
         {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}, t_track_video),
]  # fmt: skip


def service():
    from . import __version__
    from .errors import classify, error_doc
    from .schemas import load_schema

    return Service("swingtrack", __version__, INSTRUCTIONS, TOOLS, classify, error_doc, load_schema)
