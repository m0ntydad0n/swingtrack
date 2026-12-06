"""Gates for clubhead candidates: reject peaks a club held in these hands cannot be at (pure NumPy).

They run on the model's top-K candidates BEFORE the temporal tracker, so a rejected peak lets the tracker take the
next peak (or no dot at all). Every rule is generic: it uses this swing's own pose (MediaPipe wrists, elbow, torso),
its own P1-P10 frames and its own measured club length, never a template fitted to someone's swings. Per frame t and
candidate p (pixels, full frame):

1. edge        not within EDGE torso lengths of the frame border (a head leaving the frame is not observed).
2. reach       d = |p - wrist_mid(t)| within [lo, hi] x Lc. wrist_mid = midpoint of the pose wrists (landmarks 15
               and 16). Lc = this swing's projected hands-to-clubhead length (`club_length`: median over confident
               address candidates, else the 75th percentile over the swing, else L_PRIOR torso lengths). Bands: address
               (t <= P1) ADDR_BAND (or ADDR_BAND_LOOSE when Lc did not come from address), finish (u >= U_FINISH)
               FINISH_BAND, otherwise [LO, K_HI].
3. angle       P1..P7: within ANGLE_MAX degrees of the lead forearm direction (ANGLE_MAX_SCENE when the scene has
               static sites): the club moves with the lead arm.
4. direction   P3..P6 (u in BELOW_U): the clubhead is above the hands (P2 and P6 are where the shaft passes
               parallel to the ground, so between them the head is higher than the hands); a candidate more than
               BELOW_MARGIN torso lengths below the wrists is rejected. It only runs when the pose agrees with the
               events (`events_plausible`: the hands at least PLAUSIBLE_TOP above their address height at P4 and at
               most PLAUSIBLE_P6 above it at P6), because with mistimed events the rule would remove real heads.
5. address spot  P2..P6: not within ADDR_SPOT_R torso of the head's address position (the ball or tee).
6. static      the club moves with the hands: a site (radius SITE_R torso) occupied by a candidate in >= SITE_FRAC of
               the frames P2..P9, before and after the top, while the wrists travel, is a scene object (a simulator
               screen target, a bag, an alignment stick); every candidate on it is rejected in every frame. A swing
               with any static site (a simulator screen in view) shows no dots after P10.
7. body        P2..P9: a candidate inside the torso quad (dilated) or the head disc is rejected.

Rejected candidates get score NaN; the reason is returned for reporting. The thresholds were set on blind-judged
frames of one golfer's down-the-line range and indoor-simulator swings so that no judged-correct point was removed;
they are documented defaults, not fitted to a person's swing.

`reach_gate` / `apply_reach_gate` are the plain reach test with explicit bounds, for your own candidates.
"""

from __future__ import annotations

import warnings

import numpy as np

from .solver import body_test, event_u

LO = 0.25  # x Lc: closer than this the 'head' is on the hands or forearms
K_HI = 1.8  # x Lc: farther than this the point cannot be on a club held by these hands
ADDR_BAND = (0.78, 1.2)  # t <= P1 when Lc was measured at address
ADDR_BAND_LOOSE = (0.6, 1.4)  # t <= P1 when Lc came from the swing or the prior
FINISH_BAND = (0.25, 1.1)  # u >= U_FINISH
U_FINISH = 8.75  # event time u: P1 = 0 ... P10 = 9; the finish window starts 3/4 of the way from P9 to P10
ANGLE_MAX = 130.0  # deg, P1..P7: wrist_mid->head vs the lead forearm
ANGLE_MAX_SCENE = 110.0  # deg, when the scene has static sites
EDGE = 0.10  # torso lengths from the frame border
SITE_R = 0.10  # torso lengths: radius of a static site
SITE_FRAC = 0.25  # fraction of the moving frames (P2..P9) a site must be occupied
SITE_MIN_SCORE = 0.3
ADDR_SPOT_R = 0.3  # torso lengths: P2..P6 a 'head' back on its address spot is the ball or tee
POST_SITE_FRAC = 0.5  # after P10: a site occupied in >= half of the post-P10 frames (post_site_rule, off by default)
HOLD_R = 0.3  # torso lengths: a post-P10 site where the gated head was at P10 is a held finish
L_PRIOR = 1.95  # torso lengths: projected hands->clubhead length when nothing can be measured
L_PRIOR_BAND = (1.5, 2.35)  # Lc estimates are clipped to this band (torso lengths)
BELOW_U = (2.0, 5.0)  # direction rule window in event time u (P3 = 2 ... P6 = 5)
BELOW_MARGIN = 0.5  # torso lengths below the wrist midpoint
PLAUSIBLE_TOP = 1.0  # torso lengths: hands above their address height at P4 for the events to be trusted
PLAUSIBLE_P6 = 1.0  # torso lengths: hands at most this far above their address height at P6

REASONS = ("edge", "reach_far", "reach_near", "angle", "direction", "address_spot", "static", "post_scene", "body")


def hands_midpoint(lm, size):
    """(T, 2) pixel midpoint of the two wrists (MediaPipe landmarks 15 and 16) from (T, 33, >=2) normalised lm."""
    P = np.asarray(lm, float)[:, :, :2] * np.asarray(size, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames without a pose: NaN, no warning
        return np.nanmean(P[:, [15, 16]], axis=1)


wrist_mid = hands_midpoint


def lead_elbow(lm, size):
    P = np.asarray(lm)[:, :, :2].astype(float) * np.asarray(size, float)
    return P[:, 13]


def forearm_angle(pts, wm, elbow):
    """Unsigned angle (deg) between the lead forearm (elbow->wrist_mid) and wrist_mid->pts. pts (T, 2)."""
    a = wm - elbow
    b = pts - wm
    na = np.hypot(a[:, 0], a[:, 1])
    nb = np.hypot(b[:, 0], b[:, 1])
    c = (a * b).sum(1) / np.maximum(na * nb, 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def static_sites(cand, cs, wm, events, T0, r=SITE_R, frac=SITE_FRAC, min_score=SITE_MIN_SCORE):
    """Scene objects the model keeps firing on. cand (T, K, 2), cs (T, K). Returns (S, 2) site centres (px)."""
    T = len(cand)
    ev = [int(e) for e in events]
    lo, top, hi = max(0, ev[1]), ev[3], min(T - 1, ev[8])
    M = np.arange(lo, hi + 1)
    if len(M) < 8:
        return np.zeros((0, 2))
    # the wrists must travel in the window, else nothing tells a static object from a static head
    w = wm[M]
    w = w[np.isfinite(w[:, 0])]
    if len(w) < 4 or np.hypot(*(w.max(0) - w.min(0))) < 0.5 * T0:
        return np.zeros((0, 2))
    ok = np.isfinite(cs[M]) & (cs[M] >= min_score) & np.isfinite(cand[M][..., 0])
    pts, tt = cand[M][ok], np.broadcast_to(M[:, None], ok.shape)[ok]
    if len(pts) == 0:
        return np.zeros((0, 2))
    rr = r * T0
    D = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1]) <= rr
    cnt, pre, post = np.zeros(len(pts)), np.zeros(len(pts)), np.zeros(len(pts))
    for i in range(len(pts)):
        fr = np.unique(tt[D[i]])
        cnt[i] = len(fr)
        pre[i] = (fr < top).sum()
        post[i] = (fr > top).sum()
    need = frac * len(M)
    cand_i = np.nonzero((cnt >= need) & (pre >= 3) & (post >= 3))[0]
    sites = []
    for i in cand_i[np.argsort(-cnt[cand_i])]:
        if all(np.hypot(*(pts[i] - s)) > rr for s in sites):
            sites.append(pts[D[i]].mean(0))
    return np.array(sites).reshape(-1, 2)


def post_sites(cand, cs, events, T0, fps, r=SITE_R, frac=POST_SITE_FRAC, min_score=SITE_MIN_SCORE):
    """Static sites after P10 (no wrist-travel condition: the golfer may stand still). (S, 2) px."""
    T = len(cand)
    p10 = int(events[9])
    M = np.arange(p10 + 1, T)
    if len(M) < max(4, int(0.2 * fps)):
        return np.zeros((0, 2))
    ok = np.isfinite(cs[M]) & (cs[M] >= min_score) & np.isfinite(cand[M][..., 0])
    pts, tt = cand[M][ok], np.broadcast_to(M[:, None], ok.shape)[ok]
    if len(pts) == 0:
        return np.zeros((0, 2))
    rr = r * T0
    D = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1]) <= rr
    cnt = np.array([len(np.unique(tt[D[i]])) for i in range(len(pts))])
    sites = []
    for i in np.argsort(-cnt):
        if cnt[i] < frac * len(M):
            break
        if all(np.hypot(*(pts[i] - s_)) > rr for s_ in sites):
            sites.append(pts[D[i]].mean(0))
    return np.array(sites).reshape(-1, 2)


def near_sites(pts, sites, T0, r=SITE_R):
    pts = np.asarray(pts, float)
    if len(sites) == 0:
        return np.zeros(pts.shape[:-1], bool)
    d = np.hypot(pts[..., None, 0] - sites[:, 0], pts[..., None, 1] - sites[:, 1])
    return np.nan_to_num(d, nan=np.inf).min(-1) <= r * T0


def _u(T, events):
    return event_u(T, [int(e) for e in events])


def club_length(cand, cs, vis, wm, events, fps, T0, sites, prior=L_PRIOR, min_score=0.5):
    """Projected hands->clubhead length (px) and its source ('address' | 'swing_p75' | 'prior'), from each frame's
    best candidate off the static sites."""
    T = len(cand)
    ev = [int(e) for e in events]
    best = np.nanargmax(np.where(np.isfinite(cs), cs, -1), axis=1)
    p = cand[np.arange(T), best]
    s = cs[np.arange(T), best]
    v = np.ones(T) if vis is None else np.asarray(vis, float)
    d = np.hypot(*(p - wm).T) / T0
    good = (np.isfinite(d) & (s >= min_score) & (v >= 0.5) & ~near_sites(p, sites, T0)
            & (d >= L_PRIOR_BAND[0] * 0.8) & (d <= L_PRIOR_BAND[1] * 1.1))  # fmt: skip
    t = np.arange(T)
    addr = good & (t >= ev[0] - int(0.4 * fps)) & (t <= ev[0])
    if addr.sum() >= max(3, int(0.05 * fps)):
        return float(np.clip(np.median(d[addr]), *L_PRIOR_BAND)) * T0, "address"
    swing = good & (t >= ev[0]) & (t <= ev[9])
    if swing.sum() >= max(5, int(0.1 * fps)):
        return float(np.clip(np.percentile(d[swing], 75), *L_PRIOR_BAND)) * T0, "swing_p75"
    return prior * T0, "prior"


def events_plausible(wm, events, fps, T0, top=PLAUSIBLE_TOP, p6=PLAUSIBLE_P6):
    """True when the pose agrees with the P-events: the hands rise at least `top` torso lengths above their address
    height by P4 and are back below `p6` at P6. None when the hands are not seen at address, P4 or P6."""
    ev = [int(e) for e in events]
    T = len(wm)
    if not (0 <= ev[3] < T and 0 <= ev[5] < T):
        return None
    a0 = max(0, ev[0] - int(0.4 * fps))
    ya = wm[a0 : min(T, ev[0] + 1), 1]
    ya = ya[np.isfinite(ya)]
    if len(ya) == 0 or not (np.isfinite(wm[ev[3], 1]) and np.isfinite(wm[ev[5], 1])):
        return None
    base = float(np.median(ya))
    up4 = -(wm[ev[3], 1] - base) / T0
    up6 = -(wm[ev[5], 1] - base) / T0
    return bool(up4 >= top and up6 <= p6)


def analyse(cand, cs, vis, lm, size, events, fps, T0):
    """Everything the gate needs for one swing (cand / cs = clubhead (T, K, 2) / (T, K))."""
    wm = wrist_mid(lm, size)
    sites = static_sites(cand, cs, wm, events, T0)
    Lc, src = club_length(cand, cs, vis, wm, events, fps, T0, sites)
    return dict(wm=wm, elbow=lead_elbow(lm, size), sites=sites, post_sites=post_sites(cand, cs, events, T0, fps),
                Lc=Lc / T0, Lc_px=Lc, Lc_src=src, T0=T0, fps=fps,
                events_plausible=events_plausible(wm, events, fps, T0))  # fmt: skip


def reach_bands(T, events, Lc_src, lo=LO, k_hi=K_HI, phase_bands=True):
    """Per-frame (lo, hi) multipliers of Lc."""
    ev = [int(e) for e in events]
    t = np.arange(T)
    LOa = np.full(T, lo)
    HIa = np.full(T, k_hi)
    if phase_bands:
        ab = ADDR_BAND if Lc_src == "address" else ADDR_BAND_LOOSE
        a = t <= ev[0]
        LOa[a], HIa[a] = ab
        f = _u(T, ev) >= U_FINISH
        LOa[f], HIa[f] = FINISH_BAND
    return LOa, HIa


def gate(cand, cs, vis, lm, size, events, fps, T0, **kw):
    """Returns (gated scores (T, K) with NaN for rejected candidates, reason (T, K) str array, info dict).
    reason: '' kept | one of REASONS | 'none' (no candidate)."""
    cand = np.asarray(cand, float)
    cs = np.asarray(cs, float)
    info = analyse(cand, cs, vis, lm, size, events, fps, T0)
    return apply_gate(cand, cs, lm, size, events, T0, info, **kw)


def apply_gate(cand, cs, lm, size, events, T0, info, lo=LO, k_hi=K_HI, body=True, static=True, reach=True,
               phase_bands=True, angle=True, angle_max=ANGLE_MAX, direction=True, edge=True, post_scene=True,
               post_site_rule=False):  # fmt: skip
    """gate() with a precomputed analyse() (lets callers test arbitrary points against one swing's gate)."""
    cand = np.asarray(cand, float)
    cs = np.asarray(cs, float)
    T, K = cs.shape
    wm = info["wm"]
    Lc = info["Lc_px"]
    ev = [int(e) for e in events]
    reason = np.full((T, K), "", dtype=object)
    reason[~np.isfinite(cs) | ~np.isfinite(cand[..., 0])] = "none"
    d = np.hypot(cand[..., 0] - wm[:, None, 0], cand[..., 1] - wm[:, None, 1])
    nowrist = ~np.isfinite(wm[:, 0])
    if edge:
        W, H = size
        e = np.minimum(np.minimum(cand[..., 0], cand[..., 1]), np.minimum(W - 1 - cand[..., 0], H - 1 - cand[..., 1]))
        reason[(reason == "") & np.isfinite(e) & (e < EDGE * T0)] = "edge"
    if reach:
        LOa, HIa = reach_bands(T, ev, info["Lc_src"], lo, k_hi, phase_bands)
        far = np.isfinite(d) & (d > HIa[:, None] * Lc)
        near = np.isfinite(d) & (d < LOa[:, None] * Lc)
        reason[(reason == "") & far] = "reach_far"
        reason[(reason == "") & near] = "reach_near"
    if angle:
        el = info["elbow"]
        if len(info["sites"]):
            angle_max = min(angle_max, ANGLE_MAX_SCENE)
        for j in range(K):
            ang = forearm_angle(cand[:, j], wm, el)
            tt = np.arange(T)
            bad = np.isfinite(ang) & (ang > angle_max) & (tt >= ev[0]) & (tt <= ev[6])
            reason[(reason[:, j] == "") & bad, j] = "angle"
    if direction and info.get("events_plausible"):
        u = _u(T, ev)
        win = (u >= BELOW_U[0]) & (u <= BELOW_U[1])
        with np.errstate(invalid="ignore"):
            below = -(cand[..., 1] - wm[:, None, 1]) < -BELOW_MARGIN * T0
        reason[(reason == "") & win[:, None] & np.isfinite(cand[..., 1]) & below] = "direction"
    if static:
        # address spot = median of the gated, confident address candidates; P2..P6 nothing may sit there (ball/tee)
        a0 = max(0, ev[0] - int(0.4 * info.get("fps", 120.0)))
        A = np.array([cand[t, j] for t in range(a0, min(T, ev[0] + 1)) for j in range(K)
                      if reason[t, j] == "" and np.isfinite(cs[t, j]) and cs[t, j] >= 0.5]).reshape(-1, 2)  # fmt: skip
        if len(A) >= 3:
            spot = np.median(A, 0)
            info["address_spot"] = spot
            dd = np.hypot(cand[..., 0] - spot[0], cand[..., 1] - spot[1])
            tt = np.arange(T)[:, None]
            reason[(reason == "") & (dd < ADDR_SPOT_R * T0) & (tt >= ev[1]) & (tt <= ev[5])] = "address_spot"
    if static and len(info["sites"]):
        st = near_sites(cand, info["sites"], T0)
        reason[(reason == "") & st] = "static"
    if static and len(info["sites"]) and post_scene:
        # a swing with static scene objects (a simulator screen) shows no dots after P10
        reason[(reason == "") & (np.arange(T)[:, None] > int(ev[9]))] = "post_scene"
    ps = info.get("post_sites", np.zeros((0, 2)))
    if static and post_site_rule and len(ps):
        # off by default: on the range it removed held finishes
        p10 = int(ev[9])
        w0 = max(0, p10 - max(1, int(0.1 * info.get("fps", 120.0))))
        anchors = np.array(
            [
                cand[t, j]
                for t in range(w0, min(T, p10 + 1))
                for j in range(K)
                if reason[t, j] == "" and np.isfinite(cs[t, j]) and cs[t, j] >= 0.4
            ]
        ).reshape(-1, 2)
        keep = np.array([len(anchors) > 0 and np.min(np.hypot(*(anchors - s_).T)) <= HOLD_R * T0 for s_ in ps])
        bad_sites = ps[~keep]
        if len(bad_sites):
            st = near_sites(cand, bad_sites, T0) & (np.arange(T)[:, None] > p10)
            reason[(reason == "") & st] = "static"
    if body:
        inside = body_test(lm, size, T0)
        for t in range(max(0, ev[1]), min(T, ev[8] + 1)):
            for j in range(K):
                if reason[t, j] == "" and inside(t, *cand[t, j]):
                    reason[t, j] = "body"
    out = np.where(reason == "", cs, np.nan)
    out[nowrist[:, None] & np.isfinite(cs)] = cs[nowrist[:, None] & np.isfinite(cs)]  # no pose: the gate can't judge
    reason[nowrist[:, None] & (reason != "none")] = ""
    info["n_rejected"] = {r: int((reason == r).sum()) for r in REASONS}
    return out, reason, info


def gate_for_tracking(cand, cs, vis, lm, size, events, fps, T0, min_score=0.4, **kw):
    """Gate the clubhead candidates before the tracker. Returns (gated cs (T, K), untracked (T,) bool, top_reason
    (T,) str, info). untracked = the model had a confident visible peak (it would have drawn a dot) but every
    candidate in that frame failed the gate."""
    cs = np.asarray(cs, float)
    g, reason, info = gate(cand, cs, vis, lm, size, events, fps, T0, **kw)
    T = len(cs)
    best = np.nanargmax(np.where(np.isfinite(cs), cs, -1), axis=1)
    top_reason = reason[np.arange(T), best].astype(str)
    raw_conf = np.nanmax(np.where(np.isfinite(cs), cs, -1), axis=1) >= min_score
    if vis is not None:
        raw_conf &= np.asarray(vis, float) >= 0.5
    kept_conf = np.nanmax(np.where(np.isfinite(g), g, -1), axis=1) >= min_score
    untracked = raw_conf & ~kept_conf
    return g, untracked, top_reason, info


def summary(info, untracked=None):
    """JSON-ready per-swing gate summary."""
    out = {"club_length_torso": round(float(info["Lc"]), 3), "club_length_source": str(info["Lc_src"]),
           "static_sites": int(len(info["sites"])), "events_plausible": info.get("events_plausible"),
           "rejected": {k: int(v) for k, v in info.get("n_rejected", {}).items()}}  # fmt: skip
    if untracked is not None:
        out["untracked_frames"] = int(np.sum(untracked))
    return out


def reach_gate(candidates, hands, club_length, lo, hi):
    """Boolean mask (T, K): which candidates pass a plain reach test lo x L <= d <= hi x L.

    candidates: (T, K, 2) pixel positions (NaN = no candidate); hands: (T, 2); club_length: scalar or (T,) pixels;
    lo, hi: fractions of club_length. Frames without hands or a club length reject everything.
    """
    if not (0 <= lo < hi):
        raise ValueError("reach bounds need 0 <= lo < hi")
    c = np.asarray(candidates, float)
    h = np.asarray(hands, float)[:, None, :]
    L = np.broadcast_to(np.asarray(club_length, float), (c.shape[0],))[:, None]
    d = np.hypot(*(c - h).transpose(2, 0, 1))
    with np.errstate(invalid="ignore"):
        ok = (d >= lo * L) & (d <= hi * L)
    return ok & np.isfinite(d) & np.isfinite(L)


def apply_reach_gate(candidates, scores, hands, club_length, lo, hi):
    """Scores with rejected candidates set to NaN, and the mask; the tracker then takes the next-best peak."""
    ok = reach_gate(candidates, hands, club_length, lo, hi)
    out = np.asarray(scores, float).copy()
    out[~ok] = np.nan
    return out, ok
