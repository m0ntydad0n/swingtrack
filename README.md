# swingtrack

swingtrack will follow the golf club through a swing video, frame by frame: where the clubhead is, where the grip
and hands are, and which way the shaft points. Every point comes with a state that says how it knows (seen,
filled in, shaft pointing at the camera, hidden, or not available) and an uncertainty ellipse, so the tools that
use it can tell a measurement from a guess.

**This is a skeleton release. The model weights are not published yet**, so `swingtrack track` stops with
"model not yet released". What is here and works today:

- the output format, `swingtrack/track.v1`, with its JSON schema and a validator;
- the model plumbing: a manifest of released weights, a one-time download from GitHub Releases checked against a
  pinned SHA-256, a cache, and a `SWINGTRACK_MODEL` override for your own ONNX file;
- the ONNX Runtime interface and the heatmap decoding (peak, sub-pixel offset, uncertainty, state), tested with a
  stand-in model;
- a hand-reach gate for clubhead candidates;
- the CLI, a local JSON API, an MCP server, and a guide for AI agents.

When a model is released it will ship with a model card: what it was trained on (by source and licence), what
footage it was checked on, its limits and its benchmark numbers with the protocol used.

## Install

Not on PyPI yet. Install it from GitHub:

```sh
pip install "git+https://github.com/m0ntydad0n/swingtrack"
swingtrack doctor
```

Python 3.10 or newer; it needs only NumPy. The model will need ONNX Runtime (`pip install "swingtrack[onnx]"`),
not PyTorch.

## The track format

One JSON document per video. Each frame has four entries:

```json
{"t": 212,
 "clubhead": {"state": "observed", "x": 611.4, "y": 1030.2, "score": 0.93,
              "uncertainty": {"rx": 6.1, "ry": 3.8, "angle_deg": 12.0}},
 "grip":     {"state": "observed", "x": 560.0, "y": 905.5, "score": 0.88, "uncertainty": {"rx": 4.0, "ry": 3.1, "angle_deg": 0.0}},
 "hands":    {"state": "unavailable", "x": null, "y": null, "score": null, "uncertainty": null},
 "shaft":    {"state": "observed", "angle_deg": -67.6, "length_px": 134.88, "score": 0.88, "uncertainty_deg": null}}
```

| state | meaning | position |
|---|---|---|
| `observed` | seen in this frame | always |
| `inferred` | filled in from the frames around it | always |
| `end_on` | the shaft points at the camera, so the head is behind the hands | when it can be inferred |
| `occluded` | hidden by the body or something else | never |
| `unavailable` | out of frame, or no answer | never |

Coordinates are pixels in the full frame (x right, y down). The schema is in
[schemas/track.v1.schema.json](schemas/track.v1.schema.json); `swingtrack validate track.json` checks a file and
counts the states.

## Command line

| command | what it does |
|---|---|
| `swingtrack track VIDEO --out track.json [--model M.onnx] [--json]` | track the club (exits 4: model not yet released) |
| `swingtrack model [info\|path\|download] [--name N] [--force] [--json]` | model status, cache path, one-time download |
| `swingtrack validate TRACK.json [--json]` | check a track.v1 document |
| `swingtrack schema [NAME]` | the bundled JSON schemas |
| `swingtrack doctor [--json]` | is this machine ready (the model check warns until a release) |
| `swingtrack serve [--port 8767]` | local JSON API on 127.0.0.1 |
| `swingtrack mcp` | MCP server on stdio |
| `swingtrack guide` | the guide for AI agents |

Exit codes: 0 ok, 1 unexpected error, 2 bad input, 4 setup not ready (including "model not yet released"),
5 download failed.

## Python

```python
import swingtrack

swingtrack.model_status()  # {'released': False, 'message': 'model not yet released; ...', ...}
doc = swingtrack.new_track({"name": "x.mp4", "stored_fps": 30.0, "frames": 120, "width": 1080, "height": 1920})
```

The model contract (input crop, heatmap outputs, how they become track.v1 frames) is in
[docs/model-contract.md](docs/model-contract.md).

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Released weights will carry their own licence and model
card.
