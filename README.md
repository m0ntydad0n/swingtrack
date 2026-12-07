# swingtrack

swingtrack follows the golf club through a down-the-line swing video, frame by frame: where the clubhead is, where
the grip and hands are, and which way the shaft points. Every point comes with a state that says how it knows (seen,
filled in, shaft pointing at the camera, hidden behind the body, or no answer) and an uncertainty region, so the tools
that use it can tell a measurement from a guess.

It runs offline on a CPU: a small ONNX model (downloaded once, checked against a pinned SHA-256) finds clubhead and
grip candidates in a crop around the hands, generic gates drop candidates a club held in those hands cannot be at, and
a temporal tracker picks one per frame and fills short gaps. The model card ([docs/MODEL_CARD.md](docs/MODEL_CARD.md))
says what it was trained on, what footage it was checked on and how well it did.

## Install

Not on PyPI yet. swingtrack uses [swingevents](https://github.com/m0ntydad0n/swingevents) for the swing positions
(P1-P10), so install both from GitHub:

```sh
pip install "git+https://github.com/m0ntydad0n/swingevents" "swingtrack[onnx,pose] @ git+https://github.com/m0ntydad0n/swingtrack"
swingtrack model download     # once: the clubhead model (~89 MB) and MediaPipe's pose model; the only network use
swingtrack doctor
```

Python 3.10 or newer. The extras: `onnx` (ONNX Runtime and OpenCV: running the model on a video) and `pose`
(MediaPipe: making the pose track yourself). No PyTorch. Without `pose` you can bring your own pose track
(`--pose`).

## Track a video

```sh
swingtrack track swing.mp4 --out swing.track.json
```

That runs MediaPipe Pose on the video, finds the swing and its P1-P10 positions with swingevents' rule detector,
then tracks the club from 0.6 s before address (P1) to 1.2 s after the finish (P10). Frames outside that window are
`unavailable` with the reason `outside_window`.

Already have a pose track or the events? Skip those steps:

```sh
swingtrack pose swing.mp4 --out swing.pose.json                      # the pose track on its own (posetrack.v1)
swingtrack track swing.mp4 --pose swing.pose.json --out swing.track.json
swingtrack track swing.mp4 --pose swing.pose.json --events swing.events.json --capture-fps 120 --out swing.track.json
```

`--pose` takes swingevents' `posetrack.v1` JSON or a swingpositions `.npz` track; `--events` takes a swingevents
`events.v1` document. Tell it the real capture rate (`--capture-fps 120` for slow motion, 30 for real time) when you
know it; otherwise swingevents infers it.

## The track format

One JSON document per video (schema `swingtrack/track.v1`, [schemas/track.v1.schema.json](schemas/track.v1.schema.json)).
Each frame has four entries:

```json
{"t": 212,
 "clubhead": {"state": "observed", "x": 611.4, "y": 1030.2, "score": 0.93,
              "uncertainty": {"rx": 9.6, "ry": 9.6, "angle_deg": 0.0}},
 "grip":     {"state": "observed", "x": 560.0, "y": 905.5, "score": 0.88, "uncertainty": {"rx": 9.6, "ry": 9.6, "angle_deg": 0.0}},
 "hands":    {"state": "observed", "x": 552.1, "y": 899.0, "score": 0.97, "uncertainty": null},
 "shaft":    {"state": "observed", "angle_deg": -67.6, "length_px": 134.88, "score": 0.93, "uncertainty_deg": 4.07}}
```

| state | meaning | position |
|---|---|---|
| `observed` | the model saw it in this frame; the only state that is a measurement | always |
| `inferred` | filled in from the frames around it (or, below 60 fps, a blurred head the model half-sees: reason `blur`) | always |
| `end_on` | the shaft points at the camera (P2, P6, P8), so the head hides behind the hands | when it can be filled |
| `occluded` | hidden behind the body | when it can be filled |
| `unavailable` | no position; `reason` says why: `outside_window`, `gate_rejected`, `capture_policy`, `gap` | never |

Coordinates are pixels in the full frame (x right, y down). `uncertainty` is a circle: a fixed small radius for
observed points, a radius that grows with the gap for filled ones. The document also lists each tracked swing
(`swings`: frame range, the P1-P10 frames used, the torso length in pixels, the gate summary) and the model's name,
version and SHA-256. `swingtrack validate swing.track.json` checks a file and counts the states.

Use `observed` points for measurements and draw everything else as a region. Below 60 fps the clubhead from P5 to
P9 is never reported (`capture_policy`): the downswing is only a few frames long there and the head moves about two
torso lengths per frame.

## How well it works

Measured through `swingtrack.track_video()` (CPU ONNX Runtime, generic gates, temporal tracker) for `clubhead-dtl` 0.2.0 vs 0.1.0. Full protocol, dataset licences and phase breakdowns are in the [model card](docs/MODEL_CARD.md).

| benchmark (full video, package path) | 0.1.0 | 0.2.0 |
|---|---|---|
| unseen golfer (16 DTL swings, 87 visible + 11 occluded manual frames) — visible recall | 37.9% (33/87) | **44.8% (39/87)** |
| unseen golfer — precision @ 25 px / @ 40 px | 72.7% / 84.9% | **79.5% / 92.3%** |
| unseen golfer — p90 error / occluded rejection | 277.2 px / 81.8% | **33.4 px / 100.0%** |
| held-out owner swings (29 swings, 5,708 frames) — overall coverage | 53.2% | **63.8%** |
| held-out owner swings — indoor 120 fps / outdoor 120 fps / indoor 30 fps | 51.9% / 67.1% / 75.0% | **62.8% / 76.3% / 75.0%** |
| held-out owner blind visual check (30 shuffled observed tiles each, AI judge) | 100.0% (30/30) | **96.7% (29/30, 0 off-golfer)** |

Coverage is the share of swing-window frames with an `observed` clubhead dot; frames where the head is hidden or not placed count against it. Most frames without a dot are in the downswing and through impact.

Verified footage: outdoor driving range and indoor golf simulator, filmed down the line with a phone, across the owner's held-out sessions and a second unseen right-handed golfer (16 outdoor DTL swings). Not verified: golf courses, face-on video, left-handed golfers, juniors. Known weak spots: P6 end-on/blur frames have the lowest coverage; indoors a dot can occasionally land on the ball at impact or mid-shaft on 30 fps clips; at P2, P6 and P8 the shaft points at the camera.

## Command line

| command | what it does |
|---|---|
| `swingtrack track VIDEO --out T.json [--pose P] [--events E] [--capture-fps N] [--model M.onnx] [--json]` | track the club |
| `swingtrack pose VIDEO --out P.json [--json]` | the pose track alone (needs `swingtrack[pose]`) |
| `swingtrack model [info\|path\|download] [--name N] [--force] [--skip-pose] [--json]` | model status, cache path, one-time download |
| `swingtrack validate T.json [--json]` | check a track.v1 document |
| `swingtrack schema [NAME]` | the bundled JSON schemas |
| `swingtrack doctor [--json]` | is this machine ready to track (no network) |
| `swingtrack serve [--port 8767]` | local JSON API on 127.0.0.1 |
| `swingtrack mcp` | MCP server on stdio |
| `swingtrack guide` | the guide for AI agents |

Exit codes: 0 ok, 1 unexpected error, 2 bad input, 4 setup not ready (model not downloaded, missing extra),
5 download failed. `swingtrack model download` is the only command that uses the network; set `SWINGTRACK_MODEL`
(or `SWINGTRACK_POSE_MODEL`) to use your own copy of a model file, `SWINGTRACK_CACHE` to move the cache.

## Use it with your AI agent

Point the agent at [docs/agent-guide.md](docs/agent-guide.md) (also printed by `swingtrack guide`). A prompt that
works:

> Install swingtrack (README), run `swingtrack doctor --json`, then track my swing video with `swingtrack track`.
> Tell me what share of frames have an observed clubhead and where the gaps are, and only use observed points for
> anything you measure.

## Python

```python
import swingtrack

doc = swingtrack.track_video("swing.mp4", pose="swing.pose.json")
head = [(f["t"], f["clubhead"]["x"], f["clubhead"]["y"]) for f in doc["frames"] if f["clubhead"]["state"] == "observed"]
```

The pieces are importable on their own: `swingtrack.ClubModel` (the ONNX model and its decoding),
`swingtrack.gate` (the gates), `swingtrack.track_candidates` (gates + tracker + states from your own candidates).
The model contract is in [docs/model-contract.md](docs/model-contract.md).

## Licence

Code: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Model weights: Apache-2.0; they were trained in part on
four CC BY 4.0 datasets from Roboflow Universe, credited in [NOTICE](NOTICE) and the model card.
