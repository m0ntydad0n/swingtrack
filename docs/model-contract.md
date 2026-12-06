# Model contract

What the released clubhead model looks like, so training code, export and inference agree. The bundled manifest
(`swingtrack/data/models.json`, schema `swingtrack/manifest.v1`) pins each model file's URL, size and SHA-256 next to
this contract; the ONNX file carries no metadata of its own, so swingtrack looks the contract up by the file's hash
(`swingtrack.models.contract_for`).

## Files and release

- Format: ONNX (opset 17), run with ONNX Runtime on the CPU. No PyTorch at run time.
- Where: a GitHub Release asset of this repository (tag `model-vX.Y.Z`). `swingtrack model download` fetches it once
  into the cache (`SWINGTRACK_CACHE`, else `~/.cache/swingtrack`) through a temporary file that is moved into place
  only when the size and SHA-256 match; a cached file is re-hashed before use. `SWINGTRACK_MODEL=/path/model.onnx`
  uses a file as-is. Tracking never downloads anything.
- Model card: [MODEL_CARD.md](MODEL_CARD.md).

## Input: `rgbm-crop.v1`

`crop`: float32 `[N, 5, 512, 512]`, values 0..255.

- Channels 0-2: R, G, B of the frame, warped (OpenCV `warpAffine`, `INTER_AREA`, zero border) into a square of side
  2 x 3.4 torso lengths centred on the hands.
- Channels 3-4: `|grey(t) - grey(t-1)|` and `|grey(t+1) - grey(t)|` warped the same way (zero when there is no
  neighbouring frame in the tracked window).
- Hands = the mean of the pose wrists and index fingers (MediaPipe landmarks 15, 16, 19, 20), gaps interpolated, then
  a width-5 median filter per axis. Torso length = the median shoulder-centre to hip-centre distance over the first 20
  frames of the window that have a pose.
- `(x0, y0, scale)` maps crop pixels back to the frame: `frame_px = crop_px / scale + (x0, y0)`.

The graph normalises the channels itself (RGB / 255 with the ImageNet mean and standard deviation; motion
`clamp(m / 40, 0, 3) - 0.5`) and resizes 512 -> 448 with fixed antialiased-bilinear weights.

## Outputs

- `heatmap`: float32 `[N, 2, 112, 112]` logits for `clubhead` and `grip` (stride 4 at 448).
- `offset`: float32 `[N, 4, 112, 112]` sub-cell offsets (x, y per keypoint).
- `visibility`: float32 `[N, 2]` logits.

## Decoding (`swingtrack.inference.decode`)

Sigmoid; keep cells equal to the maximum of their 5 x 5 neighbourhood; the 3 highest per keypoint; position
`((col + 0.5 + dx) x 4, (row + 0.5 + dy) x 4) x 512 / 448` crop pixels; score = the sigmoid peak; visibility =
sigmoid of the visibility logit.

## From candidates to a track (`swingtrack.tracker`)

1. Gates (`swingtrack.gate`): reach from the wrists in units of the swing's own measured club length, frame edge,
   lead-forearm angle (P1-P7), direction (P3-P6: the head is above the hands, only when the pose agrees with the
   events), the address spot (P2-P6), static scene sites, and the body (P2-P9). Every threshold is a documented
   constant in the module.
2. Viterbi over the surviving peaks with score >= 0.4 (and visibility >= 0.5 for a dot), separately for clubhead and
   grip.
3. Solver (`swingtrack.solver`): states, gap fills by linear angle interpolation between observations (no swing
   template), fill limits (400 ms at >= 60 fps, 70 ms below), end-on windows of +-25 ms at P2/P6/P8, the body test,
   and the capture policy (below 60 fps: clubhead P5-P9 unavailable). Dots come from the Viterbi; states and regions
   from the solver.
4. `swingtrack.pipeline` maps the states onto track.v1 (see the README).
