# Changelog

Versions follow [semantic versioning](https://semver.org); the JSON schemas carry their own version in their names.

## 0.2.0 (2026-12-07)

Stronger, commercially clean clubhead model (`clubhead-dtl` 0.2.0) with unseen-golfer verification.

- Model `clubhead-dtl` 0.2.0 (GitHub Release `model-v0.2.0`, drop-in `rgbm-crop.v1` contract, exact same
  88,674,384-byte ResNet-34 + FPN architecture): pretrained on nine CC BY 4.0 Roboflow Universe datasets (24,047
  training samples; zero CC BY-NC data), then fine-tuned on the owner's consented swings (including manual gold labels,
  synthetic 30 fps blur copies, and empty-background negatives) with calibrated clubhead heatmap logit bias (`-ln 1.5`)
  for `swingtrack`'s 0.40 score floor.
- Held-out full-video gains through `swingtrack.track_video()` vs 0.1.0:
  - Unseen golfer (16 full DTL swings, 87 visible + 11 occluded manual rows): visible recall 44.8% vs 37.9%, precision
    at 25 px 79.5% vs 72.7%, precision at 40 px 92.3% vs 84.9%, p90 error 33.4 px vs 277.2 px (8.3x lower), occluded
    rejection 100.0% (0/11 FP) vs 81.8% (2/11 FP).
  - Held-out owner sessions (29 swings, 5,708 swing-window frames): overall coverage 63.8% vs 53.2% (+10.7 pts;
    indoor 120 fps 62.8% vs 51.9%, outdoor 120 fps 76.3% vs 67.1%, indoor 30 fps 75.0% vs 75.0%) with 96.7% (29/30,
    0 off-golfer dots) blind visual precision.
- Updated `NOTICE` and `docs/MODEL_CARD.md` with full CC BY 4.0 attributions for all nine public datasets.
- Widened `swingevents` dependency pin to `>=0.1,<1.0` so `swingtrack` installs cleanly against `swingevents` 0.2.0.

## 0.1.0 (2026-12-06)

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
