# Model contract

What a released swingtrack model looks like, so training code, export and inference agree. The bundled manifest
(`swingtrack/data/models.json`, schema `swingtrack/manifest.v1`) describes each model; today it holds one
placeholder entry with `released: false`.

## Files and release

- Format: ONNX, run with ONNX Runtime on the CPU by default (CoreML / CUDA providers optional). No PyTorch at run
  time.
- Where: a GitHub Release asset of this repository. The manifest entry gets `url`, `sha256` (of the file),
  `size_bytes`, `license`, `model_card` and `released: true` in the same release that publishes the file.
- Download: once, by `swingtrack model download` or on first use, into the cache (`SWINGTRACK_CACHE`, else
  `~/.cache/swingtrack`), written to a temporary file and moved into place only when the SHA-256 matches. A cached
  file is re-hashed before use. `SWINGTRACK_MODEL=/path/model.onnx` uses a file as-is.
- Model card (docs/ in the release): training data by source with licence and attribution (CC BY sources also in
  NOTICE), intended use, footage verified and not verified, limits (down the line, right-handed), and benchmark
  numbers with their protocol. Weights trained on non-commercial data ship separately, if at all.

## Input and output

From the manifest entry `clubhead-dtl` (placeholder values, fixed at release):

- Input: float32 `[1, 3, 384, 384]`, RGB, values 0..1, a square crop around the golfer (from the pose box,
  generous above the head). The crop box is recorded per frame as `(x0, y0, scale)` so outputs map back to the
  full frame: `frame_px = (x0, y0) + crop_px / scale`.
- Output: float32 `[1, K, 96, 96]` heatmaps (stride 4), one per name in `outputs.heatmaps` (`clubhead`, `grip`),
  sigmoid scores.

## Decoding (swingtrack.inference)

- Peak: the arg-max of each heatmap with a parabolic sub-pixel offset on each axis (`heatmap_peak`).
- State: score >= 0.5 observed, >= 0.2 inferred, below that unavailable (`state_for`). A tracker that bridges
  frames over time, detects end-on shafts or occlusion sets those states itself.
- Uncertainty: a 1-sigma ellipse in frame pixels from the heatmap mass above half the peak (`spread_px`).
- Shaft: from grip to clubhead when both have a position; its state is the weaker of the two.
- Hands: from the pose model (wrist midpoint), not the club model.

## Hand-reach gate (swingtrack.gate)

Before temporal tracking, candidates a club held in these hands cannot reach are dropped: a candidate at distance
d from the wrist midpoint passes when `lo x L <= d <= hi x L`, with L the swing's projected hands-to-clubhead
length. The bounds are arguments with no defaults: choose them on judged frames from the footage the model is
meant for and record that in the model card.
