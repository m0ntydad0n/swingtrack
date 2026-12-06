# swingtrack: guide for AI agents

swingtrack tracks the golf clubhead, grip, hands and shaft frame by frame in a down-the-line swing video and writes a
`swingtrack/track.v1` JSON document. Every point has a state; only `observed` points are measurements.

## 1. Check the setup

```sh
swingtrack doctor --json
```

Exit 0 means installed. Read `can_track_video` (everything needed for `swingtrack track VIDEO`) and `can_track` (enough
when the user has a pose track). Each check has a one-line `fix`. Typical fixes:

- `model` warn "not downloaded yet": ask the user, then run `swingtrack model download` once. It is the only command
  that uses the network (about 89 MB for the clubhead model plus 30 MB for MediaPipe's pose model); every later run
  is offline.
- `runtime` warn: `pip install "swingtrack[onnx]"`. `pose` warn: `pip install "swingtrack[pose]"`, or use `--pose`.
- `swingevents` warn: install swingevents (README), or pass `--events`.

## 2. Ask at most three things

1. Where is the video, and is it filmed down the line (camera behind the golfer, looking at the target)? Face-on
   video is not supported.
2. Was it slow motion (120 or 240 fps) or real time (30 or 60 fps)? Pass it as `--capture-fps`; below 60 fps the
   clubhead from P5 to P9 is never reported.
3. Do they already have a pose track (posetrack.v1 JSON or a swingpositions `.npz`) or events (swingevents
   events.v1)? Pass them with `--pose` / `--events` to skip those steps.

## 3. Run it

```sh
swingtrack track swing.mp4 --out swing.track.json --json
swingtrack track swing.mp4 --pose swing.pose.json --capture-fps 120 --out swing.track.json --json
swingtrack pose swing.mp4 --out swing.pose.json --json
swingtrack validate swing.track.json --json
```

`swingtrack track ... --json` prints `{ok, out, frames, swings, capture_fps, states}` where `states` counts each state
per point. On failure every command with `--json` prints `{schema: "swingtrack/error.v1", ok: false, error: {kind,
message, hint, exit_code}}`.

## 4. Explain the result

- Report the share of frames in the swing window with an `observed` clubhead, and say where the gaps are (for example
  "no dot from the top to impact: it was filmed at 30 fps").
- Only `observed` points are measurements. `inferred`, `end_on` and `occluded` points are estimates with an
  `uncertainty` region; draw them as regions, never use them for speeds, angles or plane lines.
- `unavailable` with `reason`: `outside_window` (before the setup or after the finish), `gate_rejected` (the model fired
  somewhere a club in these hands cannot be), `capture_policy` (below 60 fps, P5-P9), `gap` (too long to fill).
- Verified footage is one golfer's outdoor range and indoor simulator swings. On a golf course, other golfers,
  face-on or left-handed swings say the results are unverified. Indoors, at impact the dot can sit on the ball.
- Say that the accuracy numbers come from blind judging by an AI agent, not an independent human rater.

## Reading a track.v1 document

Per frame: `clubhead`, `grip`, `hands` (each `{state, x, y, score, uncertainty, reason?}`) and `shaft`
(`{state, angle_deg, length_px, score, uncertainty_deg}`). `swings` lists each tracked swing with its `frame_range`,
the P1-P10 frames used (`events`), `torso_px` and the gate summary. `model` has the model's name, version and
SHA-256. Coordinates are full-frame pixels, y down.

## Troubleshooting

| symptom | exit / kind | fix |
|---|---|---|
| `model not found ... run swingtrack model download` | 4 `model_not_available` | Ask the user, then `swingtrack model download`. |
| `pose model not found` | 4 `model_not_available` | `swingtrack model download`, or pass `--pose`. |
| `... needs ONNX Runtime` / `needs MediaPipe` | 4 `missing_extra` | `pip install "swingtrack[onnx]"` / `"swingtrack[pose]"`. |
| `No module named 'swingevents'` | 4 `missing_dependency` | Install swingevents, or pass `--events`. |
| `SWINGTRACK_MODEL points to a missing file` | 4 `model_missing` | Fix or unset SWINGTRACK_MODEL. |
| `model checksum mismatch` | 5 `checksum` | `swingtrack model download --force`. |
| no swing found (`swings` is empty, every frame `outside_window`) | 0 | Check the view and that the clip holds a full swing; pass `--events`. |
| `does not match track.v1` | 2 `invalid_input` | See `swingtrack schema track.v1`. |

Other commands: `swingtrack model --json` (status, no network), `swingtrack schema track.v1`,
`swingtrack serve --port 8767` (local HTTP API), `swingtrack mcp` (MCP server), `swingtrack guide`.
