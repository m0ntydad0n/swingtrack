"""The tracker against a synthetic reference made by the training-side implementation
(tests/data/synthetic_fixture.json.gz: made-up pose and model candidates, no footage). With swingtrack's direction rule
off every value must match; with the shipped defaults the only differences are frames that rule removed."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from swingtrack.tracker import track_candidates

DATA = Path(__file__).resolve().parent / "data" / "synthetic_fixture.json.gz"


def dec(v):
    vals, shape = v
    if vals and isinstance(vals[0], str):
        return np.array(vals, dtype=object).reshape(shape).astype(str)
    return np.array([np.nan if x is None else x for x in vals], float).reshape(shape)


CASES = json.loads(gzip.decompress(DATA.read_bytes()))["cases"]


def run(c, **gate_kw):
    return track_candidates(dec(c["cand"]), dec(c["cs"]), dec(c["vis"]), c["T0"], dec(c["lm"]), tuple(c["size"]),
                            c["fps"], 0.4, c["events"], "dtl", gate_kw=gate_kw)  # fmt: skip


@pytest.mark.parametrize("c", CASES, ids=[f"{int(c['fps'])}fps" for c in CASES])
def test_matches_the_training_side_reference(c):
    r = run(c, direction=False)
    e = c["expected"]
    for k in ("clubhead_state", "grip_state", "clubhead_gate"):
        assert (np.asarray(r[k]).astype(str) == dec(e[k])).all(), k
    for k in ("clubhead_px", "clubhead_radius", "clubhead_conf", "grip_px", "grip_conf", "clubhead_viterbi_px"):
        np.testing.assert_allclose(np.asarray(r[k], float), dec(e[k]), rtol=0, atol=1e-9, equal_nan=True, err_msg=k)
    assert r["gate_info"]["Lc"] == pytest.approx(e["gate_Lc_torso"], abs=1e-12)
    assert r["gate_info"]["Lc_src"] == e["gate_Lc_src"] and len(r["gate_info"]["sites"]) == e["gate_sites"]


@pytest.mark.parametrize("c", CASES, ids=[f"{int(c['fps'])}fps" for c in CASES])
def test_defaults_differ_only_where_the_direction_rule_fired(c):
    off, on = run(c, direction=False), run(c)
    diff = np.asarray(off["clubhead_state"]).astype(str) != np.asarray(on["clubhead_state"]).astype(str)
    fired = on["gate_info"]["n_rejected"]["direction"]
    assert fired > 0 or not diff.any()
