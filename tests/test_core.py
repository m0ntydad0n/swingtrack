"""swingtrack without the model: track.v1 format, manifest and download machinery, decoding, gates, pose documents,
the video pipeline with a stand-in model, CLI, guide, HTTP and MCP servers. No network."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from swingtrack import __version__, models
from swingtrack.cli import build_parser, main
from swingtrack.gate import BELOW_MARGIN, apply_reach_gate, events_plausible, gate, hands_midpoint, reach_gate
from swingtrack.inference import decode, medfilt5, smooth_hands
from swingtrack.pose import load_pose, pose_from_doc, pose_to_doc
from swingtrack.schemas import NAMES, load_schema, validate
from swingtrack.testing import synthetic_swing
from swingtrack.track import new_track, summary

REPO = Path(os.environ.get("SWINGTRACK_TEST_REPO") or Path(__file__).resolve().parents[1])


@pytest.fixture()
def no_model(monkeypatch, tmp_path):
    monkeypatch.delenv("SWINGTRACK_MODEL", raising=False)
    monkeypatch.delenv("SWINGTRACK_POSE_MODEL", raising=False)
    monkeypatch.setenv("SWINGTRACK_CACHE", str(tmp_path / "cache"))


def video(n=4):
    return {"name": "x.mp4", "stored_fps": 30.0, "frames": n, "width": 1080, "height": 1920}


def test_schemas_are_valid_and_the_manifest_pins_a_release():
    import jsonschema

    for n in NAMES:
        jsonschema.Draft202012Validator.check_schema(load_schema(n))
    m = models.load_manifest()
    validate(m, "manifest.v1")
    e = models.model_entry()
    assert e["released"] is True and e["version"] == "0.1.0"
    assert e["url"] == f"https://github.com/m0ntydad0n/swingtrack/releases/download/model-v0.1.0/{e['file']}"
    assert re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["size_bytes"] > 10_000_000
    assert e["input"]["kind"] == "rgbm-crop.v1" and e["outputs"]["keypoints"] == ["clubhead", "grip"]
    assert models.contract_for(e["sha256"]) is e or models.contract_for(e["sha256"])["name"] == e["name"]
    assert models.contract_for("0" * 64) is None


def test_track_states_are_enforced():
    doc = new_track(video())
    validate(doc, "track.v1")
    assert summary(doc)["clubhead"]["unavailable"] == 4
    doc["frames"][1]["clubhead"] = {"state": "observed", "x": None, "y": None, "score": 0.9, "uncertainty": None}
    with pytest.raises(ValueError, match="clubhead"):
        validate(doc, "track.v1")
    doc["frames"][1]["clubhead"] = {"state": "unavailable", "x": 3.0, "y": 4.0}
    with pytest.raises(ValueError):
        validate(doc, "track.v1")
    doc["frames"][1]["clubhead"] = {"state": "occluded", "x": 3.0, "y": 4.0, "reason": None}
    with pytest.raises(ValueError):
        validate(doc, "track.v1")  # reason must be one of the listed values
    doc["frames"][1]["clubhead"] = {"state": "occluded", "x": 3.0, "y": 4.0,
                                    "uncertainty": {"rx": 9.0, "ry": 9.0, "angle_deg": 0.0}}  # fmt: skip
    validate(doc, "track.v1")
    doc["frames"][1]["clubhead"] = {"state": "unavailable", "x": None, "y": None, "reason": "gate_rejected"}
    validate(doc, "track.v1")
    doc["frames"][2]["t"] = 1
    with pytest.raises(ValueError, match="increasing t"):
        validate(doc, "track.v1")


def test_model_needs_a_download_and_never_fetches_by_itself(no_model, capsys):
    s = models.model_status()
    assert s["released"] and not s["cached"] and "swingtrack model download" in s["message"]
    with pytest.raises(models.ModelNotAvailable, match="swingtrack model download"):
        models.ensure_model()
    from swingtrack.errors import classify

    err = classify(models.ModelNotAvailable("model not found at x; run `swingtrack model download`"))
    assert err.code == 4 and err.kind == "model_not_available"


def _manifest_for(payload):
    m = json.loads(json.dumps(models.load_manifest()))
    m["models"][0].update(url="https://github.com/example/swingtrack/releases/download/v1/m.onnx",
                          sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))  # fmt: skip
    return m


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_checks_size_and_sha256(no_model, tmp_path):
    payload = b"fake onnx bytes"
    m = _manifest_for(payload)
    validate(m, "manifest.v1")
    p = models.download_model(manifest=m, opener=lambda url: _Resp(payload), quiet=True)
    assert p.read_bytes() == payload and p.parent == tmp_path / "cache"
    assert models.ensure_model(manifest=m) == p
    with pytest.raises(OSError, match="checksum mismatch"):
        models.download_model(manifest=_manifest_for(b"other bytes"), dest=tmp_path / "x.onnx",
                              opener=lambda url: _Resp(payload), quiet=True)  # fmt: skip
    m2 = _manifest_for(payload)
    m2["models"][0]["size_bytes"] = 3
    with pytest.raises(OSError, match="bytes"):
        models.download_model(manifest=m2, dest=tmp_path / "y.onnx", opener=lambda url: _Resp(payload), quiet=True)
    assert not (tmp_path / "x.onnx").exists() and not list(tmp_path.glob("*.part"))


def test_model_override_env(monkeypatch, tmp_path):
    f = tmp_path / "mine.onnx"
    monkeypatch.setenv("SWINGTRACK_MODEL", str(f))
    with pytest.raises(FileNotFoundError, match="SWINGTRACK_MODEL"):
        models.ensure_model()
    f.write_bytes(b"x")
    assert models.ensure_model() == f and models.model_status()["override"] == str(f)


def test_decode_finds_peaks_with_offsets():
    hm = np.full((1, 2, 112, 112), -9.0, np.float32)
    off = np.zeros((1, 4, 112, 112), np.float32)
    hm[0, 0, 10, 20], hm[0, 0, 50, 60], hm[0, 0, 51, 60] = 3.0, 1.0, 0.5  # (51, 60) is suppressed by (50, 60)
    off[0, 0, 10, 20], off[0, 1, 10, 20] = 0.25, -0.25
    hm[0, 1, 80, 30] = 2.0
    pts, sc = decode(hm, off)
    assert pts.shape == (1, 2, 3, 2) and sc.shape == (1, 2, 3)
    s = 512 / 448
    assert pts[0, 0, 0] == pytest.approx([(20 + 0.5 + 0.25) * 4 * s, (10 + 0.5 - 0.25) * 4 * s], abs=1e-4)
    assert pts[0, 0, 1] == pytest.approx([(60.5) * 4 * s, (50.5) * 4 * s], abs=1e-4)
    assert sc[0, 0, 0] == pytest.approx(1 / (1 + np.exp(-3.0)), abs=1e-6) and sc[0, 0, 2] < 1e-3
    assert pts[0, 1, 0] == pytest.approx([30.5 * 4 * s, 80.5 * 4 * s], abs=1e-4)


def test_hand_smoothing_matches_scipy_medfilt():
    from scipy.signal import medfilt

    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    np.testing.assert_allclose(medfilt5(x), medfilt(x, 5))
    h = rng.normal(size=(30, 2))
    h[[0, 7, 8, 29]] = np.nan
    out = smooth_hands(h)
    assert np.isfinite(out).all()


def _swing_candidates(pose, ev, ghost_at=None, ghost_dy=0.0):
    """Clubhead candidates on a plausible path for the synthetic swing (+ an optional ghost below the hands)."""
    lm, (W, H) = pose["lm"], pose["size"]
    T = len(lm)
    wm = hands_midpoint(lm, (W, H))
    T0 = float(
        np.median(np.hypot(*(((lm[:, 11, :2] + lm[:, 12, :2]) / 2 - (lm[:, 23, :2] + lm[:, 24, :2]) / 2) * [W, H]).T))
    )
    u = np.interp(np.arange(T), ev, np.arange(10.0))
    th = np.radians(np.interp(u, [0, 1, 3, 5, 6, 7, 9], [-70, 10, 160, 200, 290, 370, 470]))
    head = wm + 1.9 * T0 * np.stack([np.cos(th), -np.sin(th)], 1)
    cand = np.full((T, 3, 2), np.nan)
    cs = np.full((T, 3), np.nan)
    cand[:, 0], cs[:, 0] = head, 0.9
    if ghost_at is not None:
        cand[ghost_at, 1] = wm[ghost_at] + [0.5 * T0, ghost_dy * T0]
        cs[ghost_at, 1] = 0.95
    return cand, cs, T0


def test_direction_rule_rejects_a_head_below_the_hands_before_p6():
    pose, ev = synthetic_swing()
    size = tuple(pose["size"])
    wm = hands_midpoint(pose["lm"], size)
    p6 = ev[5]
    cand, cs, T0 = _swing_candidates(pose, ev, ghost_at=p6, ghost_dy=BELOW_MARGIN + 0.4)
    assert events_plausible(wm, ev, 120.0, T0) is True
    g, reason, info = gate(cand, cs, None, pose["lm"], size, ev, 120.0, T0)
    assert reason[p6, 1] == "direction" and np.isnan(g[p6, 1])
    g2, reason2, _ = gate(cand, cs, None, pose["lm"], size, ev, 120.0, T0, direction=False)
    assert reason2[p6, 1] != "direction"
    # mistimed events (hands never rise): the rule stays off and removes nothing
    bad_ev = [
        ev[0],
        ev[0] + 2,
        ev[0] + 4,
        ev[0] + 6,
        ev[0] + 7,
        ev[0] + 8,
        ev[0] + 9,
        ev[0] + 10,
        ev[0] + 11,
        ev[0] + 12,
    ]
    assert events_plausible(wm, bad_ev, 120.0, T0) is False


def test_reach_gate():
    lm = np.full((2, 33, 4), 0.5)
    lm[:, 15, :2], lm[:, 16, :2] = (0.4, 0.5), (0.6, 0.5)
    hands = hands_midpoint(lm, (100, 100))
    np.testing.assert_allclose(hands, [[50, 50], [50, 50]])
    cand = np.array([[[50, 52], [50, 90], [50, 200]], [[np.nan, np.nan], [90, 50], [50, 50]]], float)
    ok = reach_gate(cand, hands, 40.0, 0.25, 1.8)
    assert ok.tolist() == [[False, True, False], [False, True, False]]
    scores, _ = apply_reach_gate(cand, np.ones((2, 3)), hands, 40.0, 0.25, 1.8)
    assert np.isnan(scores[0, 0]) and scores[0, 1] == 1.0
    with pytest.raises(ValueError):
        reach_gate(cand, hands, 40.0, 2.0, 1.0)


def test_pose_documents_round_trip(tmp_path):
    pose, _ = synthetic_swing(fps=30.0)
    pose["lm"][3] = np.nan
    pose["motion"] = np.arange(len(pose["lm"]), dtype=float)
    doc = pose_to_doc(pose, name="s.mp4")
    assert doc["schema"] == "swingevents/posetrack.v1" and doc["lm"][3][0] == [None] * 4
    back = pose_from_doc(json.loads(json.dumps(doc)))
    np.testing.assert_allclose(back["lm"], pose["lm"], equal_nan=True)
    p = tmp_path / "pose.json"
    p.write_text(json.dumps(doc))
    assert load_pose(p)["lm"].shape == pose["lm"].shape
    np.savez(tmp_path / "pose.npz", lm=pose["lm"], size=pose["size"], fps=30.0)
    assert load_pose(tmp_path / "pose.npz")["club"].shape == (len(pose["lm"]), 5)
    with pytest.raises(ValueError):
        pose_from_doc({"schema": "other"})


class StubModel:
    """Stands in for ClubModel: candidates on the synthetic club path, no ONNX Runtime."""

    def __init__(self, pose, ev):
        self.pose, self.ev = pose, ev

    def info(self):
        return {"name": "stub", "version": "0", "sha256": "0" * 64}

    def candidates(self, frames, hands, T0):
        frames = list(frames)
        n = len(hands)
        assert len(frames) == n
        full_c, full_s, _ = _swing_candidates(self.pose, self.ev)
        a = self.a
        cand = np.full((n, 2, 3, 2), np.nan)
        cs = np.full((n, 2, 3), np.nan)
        cand[:, 0] = full_c[a : a + n]
        cs[:, 0] = full_s[a : a + n]
        cand[:, 1, 0] = hands
        cs[:, 1, 0] = 0.8
        return cand, cs, np.full((n, 2), 0.9)


def _write_video(path, n, size, fps):
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        im = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.circle(im, (40 + i % 200, 300), 8, (255, 255, 255), -1)
        w.write(im)
    w.release()


def test_video_pipeline_with_a_stand_in_model(tmp_path):
    from swingtrack.pipeline import track_video, trim_window

    pose, ev = synthetic_swing()
    n = len(pose["lm"])
    vid = tmp_path / "synthetic.avi"
    _write_video(vid, n, tuple(int(v) for v in pose["size"]), 30)
    stub = StubModel(pose, ev)
    stub.a, b = trim_window(ev[0], ev[9], 120.0, n)
    doc = track_video(vid, pose=pose, events=ev, capture_fps=120, model=stub)
    validate(doc, "track.v1")
    assert doc["video"]["capture_fps"] == 120 and doc["events_source"] == "given" and len(doc["swings"]) == 1
    sw = doc["swings"][0]
    assert sw["frame_range"] == [stub.a, b - 1] and sw["events"]["P7"] == ev[6]
    c = summary(doc)["clubhead"]
    assert c["observed"] > 50
    outside = [f for f in doc["frames"] if not stub.a <= f["t"] < b]
    assert all(f["clubhead"]["state"] == "unavailable" and f["clubhead"]["reason"] == "outside_window" for f in outside)
    obs = [f for f in doc["frames"] if f["clubhead"]["state"] == "observed"]
    assert all(f["clubhead"]["uncertainty"]["rx"] > 0 and f["shaft"]["state"] == "observed" for f in obs)
    # below 60 fps the clubhead from P5 to P9 is never reported
    pose30, ev30 = synthetic_swing(fps=30.0)
    stub30 = StubModel(pose30, ev30)
    stub30.a, _ = trim_window(ev30[0], ev30[9], 30.0, len(pose30["lm"]))
    vid30 = tmp_path / "s30.avi"
    _write_video(vid30, len(pose30["lm"]), tuple(int(v) for v in pose30["size"]), 30)
    d30 = track_video(vid30, pose=pose30, events=ev30, capture_fps=30, model=stub30)
    validate(d30, "track.v1")
    mid = [d30["frames"][t]["clubhead"] for t in range(ev30[4], ev30[8] + 1)]
    assert all(m["state"] == "unavailable" and m["reason"] == "capture_policy" for m in mid)


def test_cli_validate_schema_model_doctor(tmp_path, capsys, no_model):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(new_track(video())))
    assert main(["validate", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["states"]["grip"]["unavailable"] == 4
    assert main(["schema"]) == 0 and capsys.readouterr().out.split() == list(NAMES)
    assert main(["model", "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["released"] is True and st["cached"] is False and st["pose_model"]["cached"] is False
    assert main(["model", "path"]) == 0 and capsys.readouterr().out.strip().endswith(".onnx")
    code = main(["doctor", "--json"])
    doc = json.loads(capsys.readouterr().out)
    validate(doc, "doctor.v1")
    assert code == 0 and doc["can_track"] is False
    assert next(c for c in doc["checks"] if c["id"] == "model")["status"] == "warn"


def test_track_without_the_model_is_a_setup_error(tmp_path, capsys, no_model):
    pytest.importorskip("onnxruntime")
    code = main(["track", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "t.json"), "--json"])
    err = json.loads(capsys.readouterr().out)
    validate(err, "error.v1")
    assert code == 4 and err["error"]["kind"] == "model_not_available"


def test_guide(capsys):
    assert main(["guide"]) == 0
    text = capsys.readouterr().out
    assert text == (REPO / "docs" / "agent-guide.md").read_text(encoding="utf-8")
    subs = next(a for a in build_parser()._actions if a.dest == "cmd").choices
    spans = re.findall(r"`(swingtrack [^`]+)`", text)
    spans += [ln.strip() for b in re.findall(r"```sh\n(.*?)```", text, re.S) for ln in b.splitlines()]
    n = 0
    for span in spans:
        m = re.match(r"swingtrack ([a-z-]+)(.*)", span)
        if m:
            cmd, rest = m.groups()
            assert cmd in subs, cmd
            opts = {o for a in subs[cmd]._actions for o in a.option_strings}
            assert all(f in opts for f in re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", rest)), span
            n += 1
    assert n >= 6


def test_no_skeleton_wording_left():
    for p in ["README.md", "llms.txt", "docs/agent-guide.md", "docs/model-contract.md"]:
        text = (REPO / p).read_text(encoding="utf-8").lower()
        assert "skeleton" not in text and "not yet released" not in text, p


def test_http_and_mcp(no_model):
    from swingtrack.localapi import make_http_server
    from swingtrack.tools import service

    srv = make_http_server(service(), port=0, quiet=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/health") as r:
            assert json.loads(r.read()) == {"ok": True, "name": "swingtrack", "version": __version__}
        req = urllib.request.Request(base + "/v1/tools/model_status", data=b"{}")
        with urllib.request.urlopen(req) as r:
            assert json.loads(r.read())["result"]["released"] is True
        req = urllib.request.Request(base + "/v1/tools/track_video", data=b'{"path": "x.mp4"}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        body = json.loads(e.value.read())
        assert e.value.code == 503 and body["error"]["kind"] in ("model_not_available", "missing_extra")
    finally:
        srv.shutdown()
        srv.server_close()
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "model_status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "track_video",
                                                                         "arguments": {"path": "x.mp4"}}}]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    proc = subprocess.run([sys.executable, "-m", "swingtrack", "mcp"], input="\n".join(map(json.dumps, msgs)) + "\n",
                          capture_output=True, text=True, timeout=60, env=env)  # fmt: skip
    out = [json.loads(line) for line in proc.stdout.splitlines()]
    assert out[0]["result"]["protocolVersion"] == "2024-11-05"
    assert out[1]["result"]["structuredContent"]["released"] is True
    assert out[2]["result"]["isError"] and "swingtrack" in out[2]["result"]["content"][0]["text"]
