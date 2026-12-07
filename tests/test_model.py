"""The released clubhead model, through ONNX Runtime. Skipped unless SWINGTRACK_MODEL points at the file (the release
workflow runs these with the downloaded asset and fails on any skip).

    SWINGTRACK_MODEL=/path/swingtrack-clubhead-dtl-v0.2.0.onnx pytest tests/test_model.py
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

MODEL = os.environ.get("SWINGTRACK_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set SWINGTRACK_MODEL to the released .onnx to run the model tests")
REF = json.loads((Path(__file__).resolve().parent / "data" / "model_reference.json").read_text())


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("onnxruntime")
    from swingtrack.inference import ClubModel

    return ClubModel(MODEL)


def test_file_is_the_released_model(model):
    from swingtrack.models import contract_for, model_entry

    e = model_entry()
    assert model.sha256 == e["sha256"] == REF["sha256"]
    assert os.path.getsize(MODEL) == e["size_bytes"]
    assert contract_for(model.sha256)["input"]["kind"] == "rgbm-crop.v1"


def test_onnx_contract(model):
    ins = model.session.get_inputs()
    outs = model.session.get_outputs()
    assert [i.name for i in ins] == ["crop"] and list(ins[0].shape[1:]) == [5, 512, 512]
    assert [o.name for o in outs] == ["heatmap", "offset", "visibility"]
    assert list(outs[0].shape[1:]) == [2, 112, 112] and list(outs[1].shape[1:]) == [4, 112, 112]


def test_matches_the_training_side_model_on_synthetic_crops(model):
    from swingtrack.inference import decode
    from swingtrack.testing import synthetic_crops

    hm, off, vis = model.run(synthetic_crops())
    pts, sc = decode(hm, off)
    np.testing.assert_allclose(pts, np.array(REF["peaks_px"]), atol=0.05)
    np.testing.assert_allclose(sc, np.array(REF["scores"]), atol=1e-4)
    np.testing.assert_allclose(vis, np.array(REF["visibility_logits"]), atol=1e-3)
    np.testing.assert_allclose(hm.max(axis=(2, 3)), np.array(REF["heatmap_logit_max"]), atol=1e-3)


def test_track_video_end_to_end_is_deterministic(model, tmp_path):
    cv2 = pytest.importorskip("cv2")
    from swingtrack.pipeline import track_video
    from swingtrack.schemas import validate
    from swingtrack.testing import synthetic_swing

    pose, ev = synthetic_swing(fps=30.0, width=320, height=480)
    n = len(pose["lm"])
    path = tmp_path / "synthetic.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 480))
    for i in range(n):
        im = np.full((480, 320, 3), 110, np.uint8)
        cv2.line(im, (160, 200), (160 + int(80 * np.cos(i / 9)), 200 + int(80 * np.sin(i / 9))), (240, 240, 240), 3)
        w.write(im)
    w.release()
    a = track_video(path, pose=pose, events=ev, capture_fps=30, model=model)
    b = track_video(path, pose=pose, events=ev, capture_fps=30, model=model)
    validate(a, "track.v1")
    assert a["frames"] == b["frames"] and a["model"]["sha256"] == model.sha256
