# Model card: clubhead-dtl 0.2.0 (clubhead and grip keypoints)

| | |
|---|---|
| name / version | `clubhead-dtl` 0.2.0 |
| file | `swingtrack-clubhead-dtl-v0.2.0.onnx`, 88,674,384 bytes |
| SHA-256 | `2391a22d2343f4de8a6424a8c25cd7f231e212b9c16a4afa62970417076d6fde` |
| download | GitHub Release `model-v0.2.0` of this repository, via `swingtrack model download` (pinned in `src/swingtrack/data/models.json`) |
| licence | Apache-2.0; trained in part on CC BY 4.0 datasets (attribution below and in NOTICE) |
| used by | `swingtrack track` and `swingtrack.ClubModel` |

## What it does

For one video frame it looks at a square crop around the golfer's hands and scores every location for two points:
the clubhead and the grip. swingtrack takes the three strongest peaks per point, drops the ones a club held in those
hands cannot be at (generic gates, `swingtrack.gate`), picks one per frame with a temporal tracker and gives every
frame a state (observed, inferred, end_on, occluded, unavailable) and an uncertainty region. Only `observed` points
are measurements.

- Input (`rgbm-crop.v1`, docs/model-contract.md): float32 `[N, 5, 512, 512]`: the RGB crop (side 6.8 torso lengths,
  centred on the pose hands) and two frame-difference channels (previous and next frame), 0..255. The graph
  normalises and resizes to 448 itself.
- Outputs: `heatmap` `[N, 2, 112, 112]` logits, `offset` `[N, 4, 112, 112]` sub-cell offsets, `visibility` `[N, 2]`
  logits.
- Network: torchvision's ResNet-34 (BSD-3-Clause code) initialised from torchvision's ImageNet-1k weights, with a
  5-channel first convolution (the two motion channels start from the mean of the RGB filters), a 4-level feature
  pyramid decoder to stride 4 (128 channels), and heatmap, offset and visibility heads. 21,712,072 parameters.
  Clubhead heatmap logit bias (`hm.bias[0]`) is calibrated by `-ln(1.5)` (`-0.4055`) at export so `swingtrack`'s fixed
  `MIN_SCORE = 0.40` corresponds to raw clubhead probability `0.50`, suppressing marginal off-golfer/false-positive
  detections with zero extra ONNX ops. No code or weights under the AGPL.

## Training data

1. **Nine public datasets, all CC BY 4.0** (Roboflow Universe), used in Stage 1 external pretraining (24,047 training
   samples after holding out by source video and deduplicating near-duplicates by perceptual hash) and mixed into
   every Stage 2 fine-tuning batch (25%). Images were un-stretched to their source aspect and cropped around the hands
   the same way as the owner's footage.
   - "golf-club-tracking" dataset by Roboflow Universe workspace "club-head-tracking",
     https://universe.roboflow.com/club-head-tracking/golf-club-tracking (version 2, 11,479 images), licensed CC BY 4.0
   - "Golf Club Keypoints" dataset by Roboflow Universe workspace "annotateathon",
     https://universe.roboflow.com/annotateathon/golf-club-keypoints (version 8, 1,412 images), licensed CC BY 4.0
   - "golf_club_pose" dataset by Roboflow Universe workspace "golfswing-e1qwd",
     https://universe.roboflow.com/golfswing-e1qwd/golf_club_pose (version 4, 639 images), licensed CC BY 4.0
   - "golf-club-tracker" dataset by Roboflow Universe workspace "college-5sw1n",
     https://universe.roboflow.com/college-5sw1n/golf-club-tracker-o5wny (version 2, 588 images), licensed CC BY 4.0
   - "Golf Club BBOX" dataset by Roboflow Universe workspace "golf-ltkyy",
     https://universe.roboflow.com/golf-ltkyy/golf-club-bbox (version 1, 8,607 images, DTL-tagged subset), licensed CC BY 4.0
   - "Golf Swing" dataset by Roboflow Universe workspace "golf-swing-vnwlh",
     https://universe.roboflow.com/golf-swing-vnwlh/golf-swing-msiuj (version 8, 6,077 images), licensed CC BY 4.0
   - "golf-club-head" dataset by Roboflow Universe workspace "main-85btt",
     https://universe.roboflow.com/main-85btt/golf-club-head-lfqq2 (version 2, 9,165 images, DTL view-filtered), licensed CC BY 4.0
   - "Golf Club Head Segmentation" dataset by Roboflow Universe workspace "matthew-goodmanson",
     https://universe.roboflow.com/matthew-goodmanson/golf-club-head-segmentation (version 3, 1,006 images, DTL view-filtered), licensed CC BY 4.0
   - "clubhead-detection-v1" dataset by Roboflow Universe workspace "datagolf-jj1si",
     https://universe.roboflow.com/datagolf-jj1si/clubhead-detection-v1-lt0yw (version 4, 637 images, DTL view-filtered), licensed CC BY 4.0
2. **One adult right-handed golfer who consented** to this use (the model's owner): 92 training sources from his own
   down-the-line swings filmed with a phone at outdoor driving ranges and an indoor golf simulator (120 fps slow motion,
   30 fps real time, synthetic 30 fps blur copies, 113 manually verified gold frames, and explicit empty-background
   negatives; 7,471 local training samples in Stage 2). All 29 held-out evaluation swings (two full sessions: outdoor
   range and indoor simulator) and all 16 unseen-golfer evaluation swings were strictly excluded from training and
   checkpoint selection. Footage and labels are not distributed; only the weights are.
- **Not used:** footage of the unseen evaluation golfer, GolfDB, ClubheadDB, or any other CC BY-NC / non-commercial
  dataset, AGPL detectors.

## Evaluation

All video numbers below were measured through the unmodified package path: `swingtrack.track_video()` on the real
video files (OpenCV decode, swingtrack's crops, ONNX Runtime CPU, its gates and temporal tracker) with pose tracks and
P1-P10 events held identical between `0.1.0` and `0.2.0`.

### 1. Locked unseen golfer (16 full DTL videos, manual ground truth)

Sixteen outdoor down-the-line swings from a second consenting right-handed golfer never seen during training or
checkpoint selection, with 87 visible and 11 occluded manually labelled clubhead frames across P1-P10.

| metric (full video, `observed` frames) | 0.1.0 | 0.2.0 |
|---|---|---|
| visible recall (`observed` on visible frames) | 37.9% (33/87) | **44.8% (39/87)** |
| median error (observed) | 15.6 px | 16.0 px |
| p90 error (observed) | 277.2 px | **33.4 px** |
| precision within 25 px | 72.7% | **79.5%** |
| precision within 40 px | 84.9% | **92.3%** |
| end-to-end PCK@25 px (of all 87 visible) | 27.6% | **35.6%** |
| occluded rejection (11 occluded frames) | 81.8% (2 FP) | **100.0% (0 FP)** |

### 2. Held-out owner sessions (Dev29: 29 full swings, 5,708 swing-window frames)

Two full sessions strictly held out from training (`outdoor_120fps`: 2 swings / 389 frames; `indoor_120fps`: 26 swings /
5,255 frames; `indoor_30fps`: 1 swing / 64 frames).

| stratum | frames | 0.1.0 coverage | 0.2.0 coverage | delta |
|---|---|---|---|---|
| all 29 swings | 5,708 | 53.2% (3,035) | **63.8% (3,643)** | **+10.7 pts** |
| indoor 120 fps (26 swings) | 5,255 | 51.9% (2,726) | **62.8% (3,298)** | **+10.9 pts** |
| outdoor 120 fps (2 swings) | 389 | 67.1% (261) | **76.3% (297)** | **+9.3 pts** |
| indoor 30 fps (1 swing) | 64 | 75.0% (48) | **75.0% (48)** | 0.0 pts |

**Blinded visual precision on Dev29:** 60 shuffled observed tiles (30 sampled from `0.2.0`, 30 from `0.1.0` across
phases and footage types) were graded blind by an AI agent (not an independent human rater) before unblinding:

| model | sampled observed tiles | correct | wrong (shaft/ball/hands) | off-golfer (wall/floor/screen) | precision |
|---|---|---|---|---|---|
| `0.1.0` | 30 | 30 | 0 | 0 | 100.0% |
| `0.2.0` | 30 | 29 | 1 (mid-shaft, P1 30 fps) | **0** | **96.7%** |

### 3. Single-crop diagnostics (PyTorch Epoch 9, pre-calibration)

Measured on 512x512 hands-centred crops before tracker gating:

| crop benchmark | 0.1.0 | 0.2.0 (Epoch 9) |
|---|---|---|
| unseen golfer (87 visible) — PCK@10 px / median / p90 | 66.7% / 5.68 px / — | **94.3% / 3.44 px / 6.98 px** |
| Dev29 (749 pos, 45 empty-bg neg) — det PCK@10 px / empty-bg rejection | 51.0% / 2.2% | **60.8% / 100.0%** |
| synthetic 30 fps blur (423 pos) — PCK@10 px / median | 60.3% / — | **78.5% / 2.97 px** |

## Footage verified and not verified

- Verified: phone video filmed down the line at an outdoor driving range and an indoor golf simulator (120 fps slow
  motion and 30 fps), across the owner's held-out sessions and a second unseen right-handed golfer (16 outdoor DTL
  swings).
- Not verified: golf courses, other camera angles, face-on video, left-handed golfers, juniors. Treat results there as
  unchecked.

## Known limits

- **P6 end-on/fast downswing** has the lowest full-video coverage (3/29 Dev29 swings observed at P6); at P2, P6 and P8
  the shaft points at the camera and those frames are typically marked `end_on` with a filled position and uncertainty
  region rather than `observed`.
- **30 fps downswing:** below 60 fps the clubhead from P5 to P9 is not reported (`unavailable`, reason
  `capture_policy`); on 30 fps indoor clips a dot can occasionally sit on the shaft rather than the head.
- **Indoors at impact:** the dot can occasionally sit on the ball near P7.
- **Still trained on one primary golfer plus public single-frame datasets:** unseen-golfer tracking improved sharply in
  0.2.0 (p90 error 277 px -> 33 px, 0/11 occluded FP), but multi-golfer video diversity remains limited.

## Intended use

- For: drawing the clubhead and grip on a swing video for a person to look at; shaft angles and clubhead positions
  from `observed` frames; research on club tracking.
- Not for: face-on or left-handed swings (not trained), measuring club speed or path from `inferred` frames, coaching
  or medical claims without a person checking the frames, judging a golfer.

## Speed

Identical architecture and runtime to `0.1.0` (88.7 MB ONNX, 21.7M parameters). On an Apple M3 Ultra CPU under load,
about 65 ms per frame with ONNX Runtime default threads; a slow-motion swing window of ~400 frames takes ~30 to 50 s
including decode and crops. Gates and tracker take ~0.03 s per swing.

## Integrity

- The exported `swingtrack-clubhead-dtl-v0.2.0.onnx` matches PyTorch (CPU, float32) on `swingtrack.testing.synthetic_crops()`
  within `7.6e-6` on heatmap logits, `1.2e-6` on offsets, `3.6e-6` on visibility logits, `3.7e-7` on scores, and
  `0.0 px` on decoded peaks; on random `[8, 5, 512, 512]` 0..255 crops within `9.1e-6` on heatmap logits and
  `1.5e-5 px` on decoded peaks.
- `tests/test_model.py` checks the released ONNX file against `tests/data/model_reference.json` on
  `synthetic_crops()`, and `.github/workflows/release.yml` re-runs both `tests/test_model.py` and
  `tests/test_fixture.py` (failing on any skip) against the uploaded GitHub Release asset before attaching its
  `.sha256` and this model card.
