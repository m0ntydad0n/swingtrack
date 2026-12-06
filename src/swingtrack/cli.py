"""Command line interface: swingtrack track | pose | model | validate | schema | guide | doctor | serve | mcp.

Exit codes: 0 ok, 1 error, 2 invalid input, 4 setup not ready (model not downloaded, missing extra), 5 network
(model download only; see errors.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .errors import classify, error_doc


def _err(msg):
    print(msg, file=sys.stderr)


def _print_json(doc):
    print(json.dumps(doc, indent=2, ensure_ascii=False), flush=True)


def _progress(t, n):
    print(f"  pose: frame {t}/{n}", file=sys.stderr, flush=True)


def cmd_track(args):
    from .pipeline import track_video
    from .track import summary

    doc = track_video(args.video, pose=args.pose, events=args.events, model_path=args.model,
                      capture_fps=args.capture_fps, progress=None if args.json else _progress)  # fmt: skip
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    counts = summary(doc)
    if args.json:
        _print_json({"ok": True, "out": args.out, "frames": len(doc["frames"]), "swings": len(doc["swings"]),
                     "capture_fps": doc["video"]["capture_fps"], "states": counts})  # fmt: skip
    else:
        ch = counts["clubhead"]
        print(
            f"wrote {args.out}: {len(doc['frames'])} frames, {len(doc['swings'])} swing(s), capture "
            f"{doc['video']['capture_fps']} fps; clubhead " + ", ".join(f"{k} {v}" for k, v in ch.items() if v)
        )
    return 0


def cmd_pose(args):
    from .pose import pose_to_doc, track_pose

    tr = track_pose(args.video, progress=None if args.json else _progress)
    doc = pose_to_doc(tr, name=os.path.basename(args.video))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    if args.json:
        _print_json({"ok": True, "out": args.out, "frames": doc["frames"], "schema": doc["schema"]})
    else:
        print(f"wrote {args.out}: {doc['frames']} frames (schema {doc['schema']})")
    return 0


def cmd_model(args):
    from .models import download_model, model_path, model_status, sha256_file
    from .pose import POSE_ENV, POSE_MODEL_SHA256, download_pose_model, pose_model_path, pose_model_status

    if args.action == "path":
        print(model_path(args.name))
        return 0
    if args.action == "download":
        p = model_path(args.name)
        s = model_status(args.name)
        if os.environ.get("SWINGTRACK_MODEL"):
            print(f"SWINGTRACK_MODEL is set; using {p} (nothing downloaded)")
        elif p.is_file() and not args.force and sha256_file(p) == s["sha256"]:
            print(f"model already present: {p}")
        else:
            print(f"downloaded -> {download_model(args.name, dest=p)}")
        if not args.skip_pose:
            q = pose_model_path()
            if os.environ.get(POSE_ENV):
                print(f"{POSE_ENV} is set; using {q} (nothing downloaded)")
            elif q.is_file() and not args.force and sha256_file(q) == POSE_MODEL_SHA256:
                print(f"pose model already present: {q}")
            else:
                print(f"downloaded -> {download_pose_model(q)}")
        return 0
    s = model_status(args.name)
    s["pose_model"] = pose_model_status()
    if args.json:
        _print_json(s)
    else:
        print(f"{s['name']} {s['version']}: " + ("released" if s["released"] else "not yet released"))
        print(f"  path: {s['path']} ({'cached' if s['cached'] else 'not downloaded: run `swingtrack model download`'})")
        pm = s["pose_model"]
        print(f"  pose model: {pm['path']} ({'cached' if pm['cached'] else 'not downloaded'})")
    return 0


def cmd_validate(args):
    from .schemas import validate
    from .track import summary

    with open(args.track, encoding="utf-8") as f:
        doc = json.load(f)
    validate(doc, "track.v1")
    counts = summary(doc)
    if args.json:
        _print_json({"ok": True, "states": counts})
    else:
        print(f"OK: {args.track} is a valid swingtrack/track.v1 document ({len(doc['frames'])} frames)")
        for p, c in counts.items():
            print(f"  {p:<9} " + ", ".join(f"{k} {v}" for k, v in c.items() if v))
    return 0


def cmd_schema(args):
    from .schemas import NAMES, load_schema

    if not args.name:
        print("\n".join(NAMES))
        return 0
    _print_json(load_schema(args.name))
    return 0


def agent_guide_text():
    from importlib import resources

    node = resources.files("swingtrack").joinpath("data/agent-guide.md")
    if node.is_file():
        return node.read_text(encoding="utf-8")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "agent-guide.md")
    with open(src, encoding="utf-8") as f:
        return f.read()


def cmd_guide(args):
    print(agent_guide_text(), end="")
    return 0


def cmd_doctor(args):
    from . import doctor

    doc = doctor.run()
    _print_json(doc) if args.json else print(doctor.format_text(doc))
    return doc["exit_code"]


def cmd_serve(args):
    from .localapi import serve_http
    from .tools import service

    return serve_http(service(), port=args.port, host=args.host)


def cmd_mcp(args):
    from .localapi import serve_mcp
    from .tools import service

    return serve_mcp(service())


def build_parser():
    from .models import DEFAULT_MODEL

    ap = argparse.ArgumentParser(
        prog="swingtrack",
        description="Per-frame golf clubhead, grip, hands and shaft tracking with states and uncertainty "
        "(track.v1) for down-the-line swing video.",
        epilog="AI agent? Read `swingtrack guide`, then run `swingtrack doctor`.",
    )
    ap.add_argument("--version", action="version", version=f"swingtrack {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("track", help="track the club through a video -> track.v1 JSON")
    t.add_argument("video")
    t.add_argument("--out", required=True, help="output track.v1 JSON")
    t.add_argument("--pose", help="pose track (posetrack.v1 JSON or .npz); default: run MediaPipe (swingtrack[pose])")
    t.add_argument("--events", help="P1-P10 (swingevents events.v1 JSON); default: swingevents' rule detector")
    t.add_argument(
        "--capture-fps", type=float, help="real capture rate (120 slow motion, 30 real time); default: inferred"
    )
    t.add_argument("--model", help="ONNX model file (default: SWINGTRACK_MODEL, else the downloaded model)")
    t.add_argument("--json", action="store_true", help="a JSON summary on stdout; errors as error.v1 JSON")
    t.set_defaults(func=cmd_track)

    p = sub.add_parser("pose", help="pose track for a video -> posetrack.v1 JSON (needs swingtrack[pose])")
    p.add_argument("video")
    p.add_argument("--out", required=True, help="output posetrack.v1 JSON")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_pose)

    m = sub.add_parser("model", help="model status, cache path or the one-time download (the only network use)")
    m.add_argument("action", nargs="?", choices=["info", "path", "download"], default="info")
    m.add_argument("--name", default=DEFAULT_MODEL, help=f"model name in the manifest (default {DEFAULT_MODEL})")
    m.add_argument("--force", action="store_true", help="download again even if present")
    m.add_argument("--skip-pose", action="store_true", help="download only the clubhead model, not the pose model")
    m.add_argument("--json", action="store_true")
    m.set_defaults(func=cmd_model)

    v = sub.add_parser("validate", help="check a track.v1 JSON document")
    v.add_argument("track")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_validate)

    s = sub.add_parser("schema", help="list the bundled JSON schemas or print one")
    s.add_argument("name", nargs="?", help="track.v1, manifest.v1, doctor.v1 or error.v1")
    s.set_defaults(func=cmd_schema)

    gd = sub.add_parser("guide", help="print the guide for AI agents")
    gd.set_defaults(func=cmd_guide)

    dc = sub.add_parser("doctor", help="check this machine (exit 0 ready, 4 not ready); no network")
    dc.add_argument("--json", action="store_true")
    dc.set_defaults(func=cmd_doctor)

    sv = sub.add_parser("serve", help="local JSON HTTP API on 127.0.0.1")
    sv.add_argument("--port", type=int, default=8767, help="port (default 8767; 0 = any free port)")
    sv.add_argument("--host", default="127.0.0.1", help="loopback address to bind (127.0.0.1 or ::1)")
    sv.set_defaults(func=cmd_serve)

    mc = sub.add_parser("mcp", help="MCP server on stdio for AI agents")
    mc.set_defaults(func=cmd_mcp)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("SWINGTRACK_DEBUG"):
            raise
        err = classify(exc)
        if getattr(args, "json", False):
            _print_json(error_doc(err))
        _err(f"error: {err.message}")
        if err.hint:
            _err(f"hint: {err.hint}")
        return err.code


if __name__ == "__main__":
    sys.exit(main())
