# Changelog

Versions follow [semantic versioning](https://semver.org); the JSON schemas carry their own version in their names.

## 0.1.0 (unreleased)

The clubhead model and the full tracking path.

- Model `clubhead-dtl` 0.1.0 (GitHub Release `model-v0.1.0`, pinned by URL, size and SHA-256 in the bundled
  manifest; contract `rgbm-crop.v1`): ResNet-34 + FPN keypoint heads for the clubhead and the grip. Model card:
  docs/MODEL_CARD.md. `swingtrack model download` fetches it (and MediaPipe's pose model) once; nothing else uses the
  network and tracking never downloads by itself.
- `swingtrack track VIDEO`: pose (MediaPipe, extra `pose`, or `--pose`), P1-P10 (swingevents' rule detector, or
  `--events`), hands-centred crops through ONNX Runtime, generic gates, Viterbi dots and per-frame states with
  uncertainty regions, written as track.v1. `swingtrack pose VIDEO` writes the pose track alone (posetrack.v1).
- Gates (`swingtrack.gate`): reach in units of the swing's own club length, frame edge, lead-forearm angle, a new
  direction rule (P3-P6 the head is above the hands, only when the pose agrees with the events), address spot,
  static scene sites, body. No template fitted to anyone's swings.
- Capture policy: below 60 fps the clubhead from P5 to P9 is `unavailable` (reason `capture_policy`).
- track.v1 additions (all optional, older documents stay valid): a per-point `reason`, `occluded` points may carry the
  filled position, top-level `swings` and `events_source`. doctor.v1 adds `can_track` and `can_track_video`.
- Exit 4 kinds: `model_not_available` (download needed) and `missing_dependency` replace `not_implemented`.

## 0.0.1

Skeleton: track.v1 format and schema, model manifest and download machinery, ONNX interface, reach gate, CLI, local
HTTP API, MCP server. No weights.
