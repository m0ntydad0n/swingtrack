"""Hand-reach gate: reject clubhead candidates that a club held in these hands cannot reach.

A clubhead is always one club length from the hands. Seen from one camera the projected length shrinks (the shaft
can point at the camera) but never grows, and the head is never right on the hands. So a candidate at distance d
from the hands' midpoint is kept only when

    lo x L <= d <= hi x L

where L is the club's projected hands-to-clubhead length for this swing (for example the median over confident
address frames). Pure NumPy. The bounds are arguments with no defaults on purpose: they depend on the model, the
footage and how L is measured, so pick them on your own judged frames and record where they came from.
"""

from __future__ import annotations

import numpy as np


def hands_midpoint(lm, size):
    """(T, 2) pixel midpoint of the two wrists (MediaPipe landmarks 15 and 16) from (T, 33, >=2) normalised lm."""
    P = np.asarray(lm, float)[:, :, :2] * np.asarray(size, float)
    return np.nanmean(P[:, [15, 16]], axis=1)


def reach_gate(candidates, hands, club_length, lo, hi):
    """Boolean mask (T, K): which candidates pass the reach test.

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
