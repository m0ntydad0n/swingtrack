"""From per-frame model candidates to a clubhead and grip track: gate, Viterbi dots, solver states (pure NumPy).

    out = track_candidates(cand, cs, vis, T0, lm, size, fps, events=events)

cand (T, 2, K, 2) pixel candidates for (clubhead, grip) x top-K peaks, cs (T, 2, K) peak scores, vis (T, 2)
visibility probabilities, lm (T, 33, >=2) normalised pose, events = the ten P1..P10 frames (indices into these T
frames). Returns per frame: clubhead_px, clubhead_state (observed | observed_blur | inferred | end_on | occluded |
unavailable | untracked), clubhead_radius (px), clubhead_conf, grip_px, grip_conf, grip_state, plus the gate summary.
"""

from __future__ import annotations

import warnings

import numpy as np

from .gate import gate_for_tracking
from .solver import merge_viterbi_dots, solve

MIN_SCORE = 0.4  # a model peak at or above this score (and visibility >= 0.5) is a dot


def viterbi(cands, scores, T0, fps, miss_cost=4.0):
    """cands (T, K, 2) px (NaN allowed), scores (T, K). First-order Viterbi: cost = -log(score) +
    0.5 * (step / (sigma * T0))^2 with sigma = 0.9 torso per 1/120 s, scaled by 120 / fps. A 'missing' state (index
    K) costs miss_cost. Returns the chosen index per frame (K = none)."""
    T, K, _ = cands.shape
    sig = 0.9 * (120.0 / fps) * T0
    INF = 1e9
    unary = np.where(np.isnan(scores) | np.isnan(cands[..., 0]), INF, -np.log(np.clip(scores, 1e-4, 1)))
    unary = np.concatenate([unary, np.full((T, 1), miss_cost)], 1)
    D = np.full((T, K + 1), INF)
    B = np.zeros((T, K + 1), int)
    D[0] = unary[0]
    for t in range(1, T):
        for j in range(K + 1):
            best, arg = INF, K
            for i in range(K + 1):
                if D[t - 1, i] >= INF:
                    continue
                if i < K and j < K:
                    d = np.hypot(*(cands[t, j] - cands[t - 1, i]))
                    tc = 0.5 * (d / sig) ** 2
                else:
                    tc = 0.0
                c = D[t - 1, i] + tc
                if c < best:
                    best, arg = c, i
            D[t, j] = best + unary[t, j]
            B[t, j] = arg
    path = np.zeros(T, int)
    path[-1] = int(np.argmin(D[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    return path


def track_candidates(cand, cs, vis, T0, lm, size, fps=120.0, min_score=MIN_SCORE, events=None, view="dtl", gate=True,
                     low_fps_policy=True, gate_kw=None, **solver_kw):  # fmt: skip
    """Gate + Viterbi + solver from the model's top-K candidates. With events=None only the plain Viterbi runs (no
    gate, no states). Clubhead candidates the gate rejects are removed before the Viterbi and the solver, so the next
    peak can win; frames whose confident peak was rejected with nothing else left become 'untracked'."""
    T = len(cand)
    out = {"T0": T0}
    cs = np.array(cs, float)
    size = tuple(int(v) for v in size)
    if gate and events is not None:
        g, untracked, top_reason, ginfo = gate_for_tracking(cand[:, 0], cs[:, 0], vis[:, 0], lm, size, events, fps, T0,
                                                            min_score, **(gate_kw or {}))  # fmt: skip
        cs[:, 0] = g
        out["clubhead_gate"] = top_reason
        out["gate_info"] = ginfo
        out["untracked"] = untracked
    else:
        untracked = np.zeros(T, bool)
    for k, name in enumerate(("clubhead", "grip")):
        sc = np.where(cs[:, k] >= min_score, cs[:, k], np.nan)
        path = viterbi(cand[:, k], sc, T0, fps)
        p = np.full((T, 2), np.nan)
        c = np.zeros(T)
        for t in range(T):
            if path[t] < cand.shape[2]:
                p[t] = cand[t, k, path[t]]
                c[t] = cs[t, k, path[t]]
        out[name + "_px"] = p
        out[name + "_conf"] = c
        out[name + "_vis"] = vis[:, k]
    if events is not None:
        C = cand[:, 0]
        S = cs[:, 0]
        g = out["grip_px"].copy()
        P = lm[:, :, :2].astype(float) * list(size)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # frames without a pose
            pg = np.nanmean(P[:, [15, 16, 19, 20]], axis=1)
        g[np.isnan(g[:, 0])] = pg[np.isnan(g[:, 0])]
        r = solve(C, S, g, lm, size, events, fps, view, T0, min_score, None, n_model=cand.shape[2],
                  low_fps_policy=low_fps_policy, **solver_kw)  # fmt: skip
        # dots from the Viterbi tracker, states / regions from the solver
        vok = np.isfinite(out["clubhead_px"][:, 0]) & (out["clubhead_vis"] >= 0.5)
        r = merge_viterbi_dots(
            r, out["clubhead_px"], vok, T0, events, fps, low_fps_policy, vit_conf=out["clubhead_conf"]
        )
        st = np.array(r["state"], dtype=object)
        head = np.array(r["clubhead"], float)
        rad = np.array(r["radius"], float)
        ut = untracked & (st != "observed") & (st != "unavailable")
        st[ut] = "untracked"
        head[ut] = np.nan
        rad[ut] = np.nan
        out["clubhead_viterbi_px"] = out["clubhead_px"]
        out["clubhead_px"] = head
        out["clubhead_state"] = st.astype(str)
        out["clubhead_radius"] = rad
        out["clubhead_conf"] = r["score"]
        out["grip_state"] = np.where(out["grip_conf"] >= min_score, "observed", "inferred")
    return out
