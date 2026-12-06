# Model card: clubhead-dtl 0.1.0 (clubhead and grip keypoints)

| | |
|---|---|
| name / version | `clubhead-dtl` 0.1.0 |
| file | `swingtrack-clubhead-dtl-v0.1.0.onnx`, 88,674,384 bytes |
| SHA-256 | `a23790b63125380cb8f3cc0f5522f1508d046ef614d11eee1d30df8b24cd1ca1` |
| download | GitHub Release `model-v0.1.0` of this repository, via `swingtrack model download` (pinned in `src/swingtrack/data/models.json`) |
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
  pyramid decoder to stride 4 (128 channels), and heatmap, offset and visibility heads. 21,712,072 parameters. No
  code or weights under the AGPL.

## Training data

1. **Four public datasets, CC BY 4.0** (Roboflow Universe), used to pretrain on clubhead and grip/hand points and
   then mixed into every fine-tuning batch (25%). Images were un-stretched to their source aspect and cropped around
   the hands the same way as the owner's footage; 11,132 training samples after holding out by source video.
   - "golf-club-tracking" dataset by Roboflow Universe workspace "club-head-tracking",
     https://universe.roboflow.com/club-head-tracking/golf-club-tracking (version 2, 11,479 images), licensed CC BY 4.0
   - "Golf Club Keypoints" dataset by Roboflow Universe workspace "annotateathon",
     https://universe.roboflow.com/annotateathon/golf-club-keypoints (version 8, 1,412 images), licensed CC BY 4.0
   - "golf_club_pose" dataset by Roboflow Universe workspace "golfswing-e1qwd",
     https://universe.roboflow.com/golfswing-e1qwd/golf_club_pose (version 4, 639 images), licensed CC BY 4.0
   - "golf-club-tracker" dataset by Roboflow Universe workspace "college-5sw1n",
     https://universe.roboflow.com/college-5sw1n/golf-club-tracker-o5wny (version 2, 588 images), licensed CC BY 4.0
2. **One adult right-handed golfer who consented** to this use (the model's owner): 108 of his own swing clips filmed
   with a phone, almost all down the line (4 face-on), at outdoor driving ranges (mats) and an indoor golf simulator,
   120 fps slow motion and 30 fps real time, plus 56 synthetic 30 fps copies of 120 fps clips; 27,427 training
   samples. Labels: automatic tracker labels at half weight, not used
   for the clubhead before address or from impact to P9 where they were unreliable (29,549), labels checked by an AI model's visual review (466) and by the golfer (19),
   address labels from models that had not seen the clip (3,747), indoor labels kept only where two models agreed
   (1,796), and the synthetic 30 fps copies (8,296). Every clip was checked per person and clips of anyone
   else were excluded, as were the swings used for the footage evaluation below.
   The footage and labels are not distributed; only the weights are.
- Not used: footage of any other golfer, GolfDB or other non-commercial data, AGPL detectors.

## Evaluation

**Judge: an AI agent (Claude Opus) looking at blind, shuffled image tiles, not an independent human rater.** A tile
shows the frame around a point with a ring; the verdict is correct (on the head or its blur streak), wrong, off the
golfer, head hidden, or unsure. Points within 0.02 torso lengths (frames) or 4 web pixels (footage) of a point judged
in an earlier round reuse that verdict; every other point was judged new. Unless a row says otherwise, everything
below was run through the package path: `swingtrack.track_video()` on the video file (OpenCV decode, swingtrack's
crops, ONNX Runtime on the CPU, its gates and tracker), with the training pose track and P1-P10 passed in so the event
detector is not part of the measurement.

**Held-out frames (weights trained without these swings: the same recipe with these source videos removed).**
blind2: 93 frames from 17 range swings (120 fps and six real 30 fps clips), sampled across six phases. blind3: 42
frames from 7 synthetic 30 fps copies of 120 fps swings (worst-case 1/30 s blur).

| set | correct (coverage) | wrong | unsure | precision (excl. unsure) |
|---|---|---|---|---|
| blind2, range, 93 frames | 72 (77%) | 2 | 1 | 97% |
| blind3, synthetic 30 fps, 42 frames | 22 (52%) | 0 | 1 | 100% |
| both | 94 | 2 | 2 | 98% |

| phase (blind2) | frames | correct |
|---|---|---|
| address (before P1) | 17 | 17 |
| takeaway P1-P3 | 17 | 16 |
| top P3-P5 | 17 | 13 |
| downswing P5-P7 | 12 | 6 (1 wrong) |
| release P7-P9 | 13 | 5 (1 wrong, 1 unsure) |
| finish after P9 | 17 | 15 |

For comparison, the training code with the same weights on the whole clips scored 74/93 (no wrong dot) and 22/42 (2
wrong). The package tracks a window from 0.6 s before P1 to 1.2 s after P10 and measures the torso length there, which
changes the crops slightly; that moved two downswing frames from correct or no dot to a wrong dot and removed two
wrong blind3 dots. Removing the training code's swing template changed nothing on these frames.

**Footage swings, held out by swing (no clip of these swings was trained on; other swings from the same sessions
were).** The frames a swing viewer shows: P1-P10, four downswing frames, one frame 0.3 s before P1 and two after P10
(17 per swing). Off the golfer = a dot on the background, the simulator screen or the floor away from the club; wrong
= on the golfer, the shaft or the ball.

| footage | swings | frames | weights | dots | correct | wrong | off the golfer | unsure | precision (excl. unsure) |
|---|---|---|---|---|---|---|---|---|---|
| indoor simulator | 49 | 833 | released (0.1.0) | 473 | 450 | 10 | 1 | 12 | 98% |
| indoor simulator | 49 | 833 | fold-A check | 477 | 442 | 9 | 3 | 23 | 97% |
| outdoor range | 9 | 153 | released (0.1.0) | 79 | 76 | 1 | 0 | 2 | 99% |
| outdoor range | 9 | 153 | fold-A check | 83 | 79 | 1 | 1 | 2 | 98% |

The fold-A rows use the same weights as the held-out frames above, run from the video files. The released-weight rows
run swingtrack's gates and tracker on the released model's candidates for these swings; on 24 other swings the full
video path gave exactly the same dots. Most wrong indoor dots sit on the ball at impact (P7).


## Footage verified and not verified

- Verified (the sets above): phone video filmed down the line at an outdoor driving range and at an indoor golf
  simulator, one adult right-handed golfer, 120 fps slow motion and 30 fps.
- Not verified: golf courses (a few course swings were looked at, too few and too mixed to report), other golfers,
  other cameras and angles, face-on video, left-handed golfers, juniors. Treat results there as unchecked.

## Known limits

- **Indoors at impact the dot can land on the ball** (most wrong indoor dots are at P7).
- **End-on shaft:** at P2, P6 and P8 the shaft points at the camera; those frames are `end_on` with a filled
  position and a region, not a measurement.
- **30 fps downswing:** below 60 fps the clubhead from P5 to P9 is not reported (`unavailable`, reason
  `capture_policy`): it moves about two torso lengths per frame there and nothing can be placed reliably.
- **Release P7-P9 has the lowest coverage** (about a third of frames have a dot): the head is blurred and often
  passes behind the body.
- The gates reject correct heads now and then (in one example clip, a driver head at the top and late in the
  downswing); those frames are `unavailable` with the reason `gate_rejected` rather than a wrong dot.
- The direction rule assumes the P1-P10 frames are right; it switches itself off when the pose disagrees with them.
- One golfer, one phone: expect lower coverage and more misses on other golfers, clubs, cameras and venues.

## Intended use

- For: drawing the clubhead and grip on a swing video for a person to look at; shaft angles and clubhead positions
  from `observed` frames; research on club tracking.
- Not for: face-on or left-handed swings (not trained), measuring club speed or path from `inferred` frames, coaching
  or medical claims without a person checking the frames, judging a golfer.

## Speed

On one Apple M3 Ultra desktop CPU that was busy with other jobs (load about 20): about 65 ms per frame for the network
with ONNX Runtime's default threads, 110 ms with 4 threads, 420 ms on one thread. The gates and tracker take about
0.03 s per swing. A slow-motion swing window of about 400 frames takes 30 to 50 s from the video file including
decoding and crops; MediaPipe pose adds about 10 to 20 s for the example clips. No GPU and no phone timings.

## Integrity

- The ONNX export matches the training framework (PyTorch, CPU, float32) within 1e-5 on the heatmap and visibility
  logits and 2e-6 on the offsets, on random inputs and on real crops; the decoded peaks agree within 1e-4 pixels.
  swingtrack's crops are byte-identical to the training crops.
- From video, swingtrack's candidates match the training-side candidates within 2e-4 pixels on 24 owner swings
  (range and indoor, 120 and 30 fps), and its tracker reproduces the training-side tracker exactly (every state,
  point and radius on 74,085 frames of 254 swings) once the training side's swing template is removed and the new
  direction rule is off. `tests/test_fixture.py` repeats that check on synthetic data; `tests/test_model.py` checks
  the released file against the training-side outputs on synthetic crops.
- The training side used a direction test against a swing template measured on the owner's swings. swingtrack ships
  no template and drops that test; its only direction test is the generic rule above. On the judged frames that
  costs nothing (identical blind2/blind3 scores; footage precision equal or higher). Across all of the owner's swings
  it keeps about 3.5% more dots; of a blind sample of 82 of those extra dots, 70 were correct, 3 wrong, 3 off the
  golfer and 6 unsure.
