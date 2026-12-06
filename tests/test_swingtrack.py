"""swingtrack skeleton: track.v1 format, manifest and model machinery, decoding, reach gate, CLI, servers."""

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
from swingtrack.gate import apply_reach_gate, hands_midpoint, reach_gate
from swingtrack.inference import ClubTracker, decode_frame, heatmap_peak
from swingtrack.schemas import NAMES, load_schema, validate
from swingtrack.track import new_track, summary

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def no_model(monkeypatch, tmp_path):
    monkeypatch.delenv("SWINGTRACK_MODEL", raising=False)
    monkeypatch.setenv("SWINGTRACK_CACHE", str(tmp_path / "cache"))


def video(n=4):
    return {"name": "x.mp4", "stored_fps": 30.0, "frames": n, "width": 1080, "height": 1920}


def test_schemas_are_valid_and_the_manifest_matches():
    import jsonschema

    for n in NAMES:
        jsonschema.Draft202012Validator.check_schema(load_schema(n))
    validate(models.load_manifest(), "manifest.v1")


def test_empty_track_validates_and_states_are_enforced():
    doc = new_track(video())
    validate(doc, "track.v1")
    assert summary(doc)["clubhead"]["unavailable"] == 4
    doc["frames"][1]["clubhead"] = {"state": "observed", "x": None, "y": None, "score": 0.9, "uncertainty": None}
    with pytest.raises(ValueError, match="clubhead"):
        validate(doc, "track.v1")
    doc["frames"][1]["clubhead"] = {"state": "occluded", "x": 3.0, "y": 4.0}
    with pytest.raises(ValueError):
        validate(doc, "track.v1")
    doc["frames"][1]["clubhead"] = {"state": "end_on", "x": None, "y": None}
    validate(doc, "track.v1")
    doc["frames"][2]["t"] = 1
    with pytest.raises(ValueError, match="increasing t"):
        validate(doc, "track.v1")


def test_model_not_released_everywhere(no_model, capsys):
    s = models.model_status()
    assert s["released"] is False and "not yet released" in s["message"]
    with pytest.raises(models.ModelNotReleased, match="model not yet released"):
        models.ensure_model()
    with pytest.raises(models.ModelNotReleased):
        models.download_model()
    with pytest.raises(models.ModelNotReleased):
        ClubTracker()
    assert main(["track", "swing.mp4", "--out", "t.json", "--json"]) == 4
    err = json.loads(capsys.readouterr().out)
    validate(err, "error.v1")
    assert err["error"]["kind"] == "model_not_released" and "model not yet released" in err["error"]["message"]
    assert main(["model", "download"]) == 4
    assert "model not yet released" in capsys.readouterr().err


def _released_manifest(payload):
    m = models.load_manifest()
    e = m["models"][0]
    e.update(released=True, url="https://github.com/example/swingtrack/releases/download/v1/m.onnx",
             sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))  # fmt: skip
    return m


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_checks_the_pinned_sha256(no_model, tmp_path):
    payload = b"fake onnx bytes"
    m = _released_manifest(payload)
    validate(m, "manifest.v1")
    p = models.download_model(manifest=m, opener=lambda url: _Resp(payload), quiet=True)
    assert p.read_bytes() == payload and p.parent == tmp_path / "cache"
    assert models.ensure_model(manifest=m, download=False) == p
    bad = _released_manifest(b"other bytes")
    with pytest.raises(OSError, match="checksum mismatch"):
        models.download_model(manifest=bad, dest=tmp_path / "x.onnx", opener=lambda url: _Resp(payload), quiet=True)
    assert not (tmp_path / "x.onnx").exists() and not list(tmp_path.glob("*.part"))


def test_model_override_env(monkeypatch, tmp_path):
    f = tmp_path / "mine.onnx"
    monkeypatch.setenv("SWINGTRACK_MODEL", str(f))
    with pytest.raises(FileNotFoundError, match="SWINGTRACK_MODEL"):
        models.ensure_model()
    f.write_bytes(b"x")
    assert models.ensure_model() == f and models.model_status()["override"] == str(f)


def test_heatmap_decoding_and_states():
    hm = np.zeros((32, 32))
    hm[10, 20], hm[10, 21], hm[10, 19] = 0.9, 0.6, 0.3
    hm[9, 20] = hm[11, 20] = 0.4
    x, y, s = heatmap_peak(hm)
    assert 20 < x < 20.5 and abs(y - 10) < 1e-9 and s == 0.9
    weak = np.zeros((32, 32))
    weak[5, 5] = 0.1
    f = decode_frame(7, [hm, weak], ["clubhead", "grip"], crop=(100.0, 200.0, 0.5), stride=4)
    assert f["t"] == 7 and f["clubhead"]["state"] == "observed"
    assert f["clubhead"]["x"] == pytest.approx(100 + (x + 0.5) * 8, abs=0.01)
    assert f["grip"]["state"] == "unavailable" and f["grip"]["x"] is None and f["shaft"]["state"] == "unavailable"
    doc = new_track(video(8))
    doc["frames"][7] = f
    validate(doc, "track.v1")


class FakeSession:
    class _In:
        name = "image"

    def get_inputs(self):
        return [self._In()]

    def run(self, _o, feeds):
        x = feeds["image"]
        assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
        hm = np.zeros((1, 2, 16, 16), np.float32)
        hm[0, 0, 4, 12] = 0.95  # clubhead
        hm[0, 1, 8, 8] = 0.7  # grip
        return [hm]


def test_tracker_interface_with_a_stand_in_session(monkeypatch, tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"x")
    monkeypatch.setenv("SWINGTRACK_MODEL", str(f))
    tr = ClubTracker(session_factory=lambda p, prov: FakeSession())
    crops = [np.zeros((3, 64, 64), np.float32)] * 3
    doc = tr.track_crops(crops, [(0.0, 0.0, 1.0)] * 3, video(3))
    validate(doc, "track.v1")
    fr = doc["frames"][0]
    assert fr["clubhead"]["state"] == "observed" and fr["grip"]["state"] == "observed"
    assert fr["shaft"]["state"] == "observed" and fr["shaft"]["angle_deg"] == pytest.approx(45.0, abs=0.01)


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


def test_cli_validate_schema_model_doctor(tmp_path, capsys, no_model):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(new_track(video())))
    assert main(["validate", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["states"]["grip"]["unavailable"] == 4
    assert main(["schema"]) == 0 and capsys.readouterr().out.split() == list(NAMES)
    assert main(["model", "--json"]) == 0 and json.loads(capsys.readouterr().out)["released"] is False
    assert main(["model", "path"]) == 0 and capsys.readouterr().out.strip().endswith(".onnx")
    code = main(["doctor", "--json"])
    doc = json.loads(capsys.readouterr().out)
    validate(doc, "doctor.v1")
    assert code == 0 and next(c for c in doc["checks"] if c["id"] == "model")["status"] == "warn"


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
    assert n >= 5


def test_http_and_mcp(no_model):
    from swingtrack.localapi import make_http_server
    from swingtrack.tools import service

    srv = make_http_server(service(), port=0, quiet=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/health") as r:
            assert json.loads(r.read()) == {"ok": True, "name": "swingtrack", "version": __version__}
        req = urllib.request.Request(base + "/v1/tools/track_video", data=b'{"path": "x.mp4"}')
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        body = json.loads(e.value.read())
        assert e.value.code == 503 and body["error"]["kind"] == "model_not_released"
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
    assert out[1]["result"]["structuredContent"]["released"] is False
    assert out[2]["result"]["isError"] and "model not yet released" in out[2]["result"]["content"][0]["text"]
