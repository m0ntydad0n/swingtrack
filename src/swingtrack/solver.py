"""Clubhead states, gap fills and uncertainty radii from the gated candidates (pure NumPy).

Input per frame: top-K clubhead candidates (model heatmap peaks) with scores, the grip track, pose landmarks, the
P1-P10 frames, the capture frame rate and the view. A Viterbi over the candidates (+ a 'none' state) with physical
hard gates:

* attachment: a candidate within Lmax (97th percentile of confident grip->head lengths, x 1.08) of the grip
* free space: between P2 and P9 a candidate inside the torso quad or the head disc is rejected
* arm coupling: psi = theta - phi(lead forearm) changes smoothly (pairwise cost (dpsi / sigma)^2)

States per frame (internal names; `swingtrack.pipeline` maps them onto track.v1):

    observed       a candidate was chosen with score >= min_score                         radius R_OBS torso
    observed_blur  capture rate below BLUR_FPS only: no confident pick, but the best gated peak scores >= blur_score
                   between P1 and P10 (a blurred head the model half-sees); radius R_BLUR torso, never a measurement
    end_on         down the line, within +-END_ON_MS of P2/P6/P8: the shaft points at the camera
    occluded       a filled point inside the body (torso quad / head disc)
    inferred       any other filled point
    unavailable    no point: the gap is too long to fill (fill_limits), or the capture policy (below 60 fps the
                   clubhead from P5 to P9 is not reported: the downswing is ~7 frames and the head moves ~2 torso
                   lengths per frame)

Fills interpolate the shaft angle linearly in time between the neighbouring observations (no swing template is
bundled). Filled points carry an uncertainty radius that grows with the time to the nearest observation and the arc
swept since then (`fill_radius`, parameters in RADIUS_PARAMS). Downstream metrics should use observed frames only.

The functions are ported from the training project's solver; `template` arguments accept an optional per-view
(u, theta, L) template of your own, but swingtrack ships none and passes None.
"""

from __future__ import annotations

import numpy as np

STATES = ("observed", "observed_blur", "inferred", "end_on", "occluded", "unavailable")

LOW_FPS = 60.0  # below this: capture policy (no clubhead P5-P9) + short fills only
BLUR_FPS = 60.0  # observed_blur tagging only below this rate
END_ON_MS = 25.0  # +- window around P2/P6/P8 in ms (120 fps -> 3 frames, 60 -> 1, 30 -> 0)
R_OBS = 0.06  # torso lengths: radius of an observed point
R_BLUR = 0.15  # torso lengths: radius of an observed_blur point (and of a solver-only point)
R_MAX = 1.5  # torso lengths: cap for filled points
# fill_radius(gap_ms, arc, fast) = (R0 + R_MS * gap_ms + R_ARC * arc) * (FAST if P5 <= t <= P9 else 1) * T0, capped at
# R_MAX: calibrated so ~80% of fill errors fall inside on judged down-the-line range swings (one golfer).
RADIUS_PARAMS = dict(R0=0.13799999999999998, R_MS=0.001725, R_ARC=2.9899999999999998, FAST=6.0)


def fill_limits(fps):
    """(max interior span ms, max one-sided extrapolation ms). Below LOW_FPS a fill may bridge at most one missing
    frame between two observations at 30 fps; above it, at most 0.4 s."""
    if fps < LOW_FPS:
        return 70.0, 35.0
    return 400.0, 200.0


def end_on_halfwidth(fps):
    return int(np.floor(END_ON_MS / 1000.0 * fps + 1e-9))


def fill_radius(gap_ms, arc, params=None, fast=False):
    p = params or RADIUS_PARAMS
    m = np.where(np.asarray(fast, bool), p.get("FAST", 1.0), 1.0)
    return np.minimum(
        R_MAX, (p["R0"] + p["R_MS"] * np.asarray(gap_ms, float) + p["R_ARC"] * np.asarray(arc, float)) * m
    )


def _theta(p, g):
    d = p - g
    return np.degrees(np.arctan2(-d[..., 1], d[..., 0])), np.hypot(d[..., 0], d[..., 1])


def torso_T0(lm, size):
    """Address torso length in pixels: median shoulder-centre to hip-centre distance over the first 20 posed frames."""
    W, H = size
    P = lm[:, :, :2].astype(float) * [W, H]
    sh = (P[:, 11] + P[:, 12]) / 2
    hp = (P[:, 23] + P[:, 24]) / 2
    t = np.hypot(*(sh - hp).T)
    t = t[~np.isnan(t)]
    return float(np.median(t[:20]))


def event_u(T, ev):
    """u(t): 0 at P1 ... 9 at P10, linear between events, extrapolated by the neighbouring segment's rate."""
    ev = np.asarray(ev, float)
    t = np.arange(T, dtype=float)
    u = np.interp(t, ev, np.arange(10.0))
    r0 = 1.0 / max(1.0, ev[1] - ev[0])
    r1 = 1.0 / max(1.0, ev[9] - ev[8])
    u[t < ev[0]] = (t[t < ev[0]] - ev[0]) * r0
    u[t > ev[9]] = 9 + (t[t > ev[9]] - ev[9]) * r1
    return u


def _poly_sdist(q, x, y):
    """Signed distance of (x, y) to polygon q (N, 2): positive inside."""
    n = len(q)
    inside = False
    dmin = np.inf
    for i in range(n):
        (x1, y1), (x2, y2) = q[i], q[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xc = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xc:
                inside = not inside
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        s = 0.0 if L2 == 0 else min(1.0, max(0.0, ((x - x1) * dx + (y - y1) * dy) / L2))
        dmin = min(dmin, np.hypot(x - (x1 + s * dx), y - (y1 + s * dy)))
    return dmin if inside else -dmin


def body_test(lm, size, T0):
    """f(t, x, y) -> True if (x, y) is inside the torso quad (dilated 0.05 T0) or the head disc."""
    W, H = size
    P = lm[:, :, :2].astype(float) * [W, H]

    def inside(t, x, y):
        q = P[t, [11, 12, 24, 23]]
        if np.isnan(q).any():
            return False
        if _poly_sdist(q, float(x), float(y)) > -0.05 * T0:
            return True
        n = P[t, 0]
        return (not np.isnan(n[0])) and np.hypot(x - n[0], y - n[1]) < 0.3 * T0

    return inside


def pick(cands, scores, grip, lm, size, events, fps, T0, template=None):
    """Viterbi re-pick with hard gates. Returns (path (T,) index into K or K = none, gated scores (T, K), Lmax)."""
    T, K, _ = cands.shape
    W, H = size
    P = lm[:, :, :2].astype(float) * [W, H]
    fa = P[:, 15] - P[:, 13]
    phi = np.degrees(np.arctan2(-fa[:, 1], fa[:, 0]))
    ev = [int(e) for e in events]
    inside = body_test(lm, size, T0)
    th, L = _theta(cands, grip[:, None, :])
    sc = np.where(np.isnan(scores) | np.isnan(th), np.nan, scores)
    conf = sc >= 0.5
    Lmax = np.nanpercentile(L[conf], 97) * 1.08 if np.any(conf) else 3.0 * T0
    k = fps / 120.0
    INF = 1e9
    U = np.full((T, K + 1), INF)
    gated = np.full((T, K), np.nan)
    for t in range(T):
        mid = ev[1] <= t <= ev[8]
        for j in range(K):
            if np.isnan(sc[t, j]) or L[t, j] > Lmax or L[t, j] < 0.08 * T0:
                continue
            if mid and inside(t, *cands[t, j]):
                continue
            U[t, j] = -np.log(np.clip(sc[t, j], 1e-3, 1))
            gated[t, j] = sc[t, j]
        U[t, K] = 2.5
    dirn = np.zeros(T)
    u_all = event_u(T, ev)
    if template is not None:
        u_t, th_t, _ = template
        thT_all = np.interp(u_all, u_t, th_t)
        dT = np.r_[0, np.diff(thT_all)]
        dirn = np.where(np.abs(dT) > 2.0 / k, np.sign(dT), 0.0)
    sig_psi = 22.0 / k
    sig_xy = 0.9 * T0 / k
    top_lo, top_hi = ev[3] - int(0.05 * fps), ev[3] + int(0.05 * fps)
    D = np.full((T, K + 1), INF)
    B = np.zeros((T, K + 1), int)
    D[0] = U[0]
    for t in range(1, T):
        d_phi = phi[t] - phi[t - 1] if not (np.isnan(phi[t]) or np.isnan(phi[t - 1])) else 0.0
        d_phi = (d_phi + 180) % 360 - 180
        direction = dirn[t] if (ev[0] < t <= ev[8] and not (top_lo <= t <= top_hi)) else 0.0
        for j in range(K + 1):
            if U[t, j] >= INF:
                continue
            best, arg = INF, K
            for i in range(K + 1):
                if D[t - 1, i] >= INF:
                    continue
                c = D[t - 1, i]
                if i < K and j < K:
                    dth = ((th[t, j] - th[t - 1, i]) + 180) % 360 - 180
                    dpsi = dth - d_phi
                    dxy = np.hypot(*(cands[t, j] - cands[t - 1, i]))
                    c += 0.5 * (dpsi / sig_psi) ** 2 + 0.5 * (dxy / sig_xy) ** 2
                    if direction != 0 and dth * direction < -10:
                        c += 8.0
                if c < best:
                    best, arg = c, i
            D[t, j] = best + U[t, j]
            B[t, j] = arg
    path = np.zeros(T, int)
    path[-1] = int(np.argmin(D[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    return path, gated, Lmax


def fill(head, obs, grip, events, fps, T0, template=None, limits=None, frames=None):
    """Fill every non-observed frame from the neighbouring observations. head (T, 2) px (only obs rows used), obs (T,)
    bool. Returns dict(point (T, 2) px (NaN = no fill allowed), gap_ms (T,) time to the nearest observation used,
    span_ms (T,) interior gap length (one-sided: = gap_ms), arc (T,) torso lengths swept from the nearest observation,
    allowed (T,) bool)."""
    T = len(head)
    ev = [int(e) for e in events]
    thh, Lh = _theta(head, grip)
    u = event_u(T, ev)
    if template is not None:
        u_t, th_t, L_t = template
        thT = np.interp(u, u_t, th_t)
        LT = np.interp(u, u_t, L_t) * T0
    else:
        thT = LT = None
    max_span, max_side = limits or fill_limits(fps)
    ms = 1000.0 / fps
    oi = np.nonzero(obs & ~np.isnan(thh))[0]
    fill_th = np.full(T, np.nan)
    fill_L = np.full(T, np.nan)
    gap_ms = np.full(T, np.nan)
    span_ms = np.full(T, np.nan)
    arc = np.full(T, np.nan)
    allowed = np.zeros(T, bool)
    for t in range(T) if frames is None else frames:
        if obs[t] or len(oi) == 0:
            continue
        a = oi[oi < t]
        b = oi[oi > t]
        a = a[-1] if len(a) else None
        b = b[0] if len(b) else None
        if a is not None and b is not None:
            ta = thh[a]
            tb = ta + (((thh[b] - ta) + 180) % 360 - 180)
            if thT is not None and abs(thT[b] - thT[a]) > 5:
                f = (thT[t] - thT[a]) / (thT[b] - thT[a])
                f = f if -0.2 <= f <= 1.2 else (t - a) / (b - a)
            else:
                f = (t - a) / (b - a)
            fill_th[t] = ta + f * (tb - ta)
            fill_L[t] = Lh[a] + (t - a) / (b - a) * (Lh[b] - Lh[a])
            e = a if (t - a) <= (b - t) else b
            gap_ms[t] = abs(t - e) * ms
            span_ms[t] = (b - a) * ms
            allowed[t] = span_ms[t] <= max_span + 1e-6
        else:
            e = a if a is not None else b
            fill_th[t] = thh[e] + ((thT[t] - thT[e]) if thT is not None else 0.0)
            fill_L[t] = LT[t] if LT is not None else Lh[e]
            gap_ms[t] = abs(t - e) * ms
            span_ms[t] = gap_ms[t]
            allowed[t] = gap_ms[t] <= max_side + 1e-6
        Lref = (LT[t] if LT is not None else fill_L[t]) / T0
        if thT is not None:
            arc[t] = abs(np.radians(thT[t] - thT[e])) * Lref
        else:
            arc[t] = abs(np.radians(fill_th[t] - thh[e])) * Lref
    pt = grip + fill_L[:, None] * np.stack([np.cos(np.radians(fill_th)), -np.sin(np.radians(fill_th))], 1)
    pt[~allowed] = np.nan
    return dict(point=pt, gap_ms=gap_ms, span_ms=span_ms, arc=arc, allowed=allowed)


def in_end_on(t, events, fps, view):
    if view != "dtl":
        return False
    hw = end_on_halfwidth(fps)
    return any(abs(t - int(events[p])) <= hw for p in (1, 5, 7))


def solve(cands, scores, grip, lm, size, events, fps, view="dtl", T0=None, min_score=0.4, template=None,
          blur_score=0.3, low_fps_policy=True, radius_cal=None, limits=None, n_model=None):  # fmt: skip
    """cands (T, K, 2) px, scores (T, K) (NaN = no candidate); the first n_model columns are the model's own peaks
    (default: all). Returns dict(clubhead (T, 2), state (T,) str, radius (T,) px (NaN for 'unavailable'), score (T,),
    theta (T,) deg, gap_ms, arc, Lmax)."""
    T, K, _ = cands.shape
    T0 = T0 or torso_T0(lm, size)
    ev = [int(e) for e in events]
    inside = body_test(lm, size, T0)
    path, gated, Lmax = pick(cands, scores, grip, lm, size, ev, fps, T0, template)
    head = np.full((T, 2), np.nan)
    score = np.zeros(T)
    obs = np.zeros(T, bool)
    for t in range(T):
        j = path[t]
        if j < K:
            head[t] = cands[t, j]
            score[t] = gated[t, j]
            obs[t] = gated[t, j] >= min_score
    head[~obs] = np.nan
    F = fill(head, obs, grip, ev, fps, T0, template, limits)
    fast = (np.arange(T) >= ev[4]) & (np.arange(T) <= ev[8])
    rad_f = fill_radius(np.nan_to_num(F["gap_ms"]), np.nan_to_num(F["arc"]), radius_cal, fast) * T0
    state = np.array(["observed"] * T, dtype=object)
    radius = np.full(T, R_OBS * T0)
    for t in range(T):
        if obs[t]:
            continue
        gm = gated[t, : (n_model or K)]
        moving = ev[0] < t < ev[9]  # a static head (address / held finish) is never 'blurred'
        if fps < BLUR_FPS and blur_score is not None and moving and np.any(gm >= blur_score):
            j = int(np.argmax(np.where(np.isnan(gm), -1, gm)))
            head[t] = cands[t, j]
            score[t] = gated[t, j]
            state[t] = "observed_blur"
            radius[t] = R_BLUR * T0
            continue
        eo = in_end_on(t, ev, fps, view)
        if not F["allowed"][t]:
            head[t] = np.nan
            radius[t] = np.nan
            state[t] = "end_on" if eo else "unavailable"
            continue
        head[t] = F["point"][t]
        radius[t] = rad_f[t]
        if eo:
            state[t] = "end_on"
        elif not np.isnan(head[t, 0]) and inside(t, *head[t]):
            state[t] = "occluded"
        else:
            state[t] = "inferred"
    if low_fps_policy:
        state, head, radius = apply_capture_policy(state, head, radius, ev, fps)
    th_out, _ = _theta(head, grip)
    return dict(clubhead=head, state=state.astype(str), radius=radius, score=score, theta=th_out, Lmax=Lmax,
                gap_ms=F["gap_ms"], arc=F["arc"])  # fmt: skip


def merge_viterbi_dots(res, vit_px, vit_ok, T0, events, fps, low_fps_policy=True, vit_conf=None):
    """Dots from the plain Viterbi tracker, states and regions from the solver (the solver's own re-pick never raised
    precision on judged frames). vit_ok (T,) bool = the Viterbi has a dot (score >= min_score and visibility >= 0.5).
    Frames the solver called observed but the Viterbi did not keep the solver point as 'inferred' (radius R_BLUR)."""
    st = np.array(res["state"], dtype=object)
    head = np.array(res["clubhead"], float)
    rad = np.array(res["radius"], float)
    score = np.array(res["score"], float)
    solver_only = (st == "observed") & ~vit_ok
    st[solver_only] = "inferred"
    rad[solver_only] = R_BLUR * T0
    st[vit_ok] = "observed"
    head[vit_ok] = vit_px[vit_ok]
    rad[vit_ok] = R_OBS * T0
    if vit_conf is not None:
        score[vit_ok] = np.asarray(vit_conf, float)[vit_ok]
    if low_fps_policy:
        st, head, rad = apply_capture_policy(st, head, rad, events, fps)
    return dict(res, clubhead=head, state=st.astype(str), radius=rad, score=score)


def apply_capture_policy(state, head, radius, events, fps):
    """Below LOW_FPS the clubhead from P5 to P9 (inclusive) is not reported: state 'unavailable', no point."""
    state = np.array(state, dtype=object)
    head = np.array(head, float)
    radius = np.array(radius, float)
    if fps < LOW_FPS:
        lo, hi = int(events[4]), int(events[8])
        sl = slice(max(0, lo), max(0, hi + 1))
        state[sl] = "unavailable"
        head[sl] = np.nan
        radius[sl] = np.nan
    return state, head, radius
