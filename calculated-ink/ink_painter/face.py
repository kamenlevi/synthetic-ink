"""Find the written face of the sheet, column by column."""
import cv2
import numpy as np

from .core import F4, blur

FACE = 9.8             # the layer to which the face is brought while painting


def halfway_face(V, thr=78., mid=9.5, reach=5, drop=6.):
    """Half way between the sheet's own peak and the dip beside it, or NaN.

    It also works in crowded rolls, where the gap to the next sheet never falls
    under one fixed grey."""
    G = np.stack([blur(v, 2.) for v in V])
    L = len(V)
    w = np.exp(-.5 * (np.arange(-2, 3) / .5) ** 2).astype(F4)
    w /= w.sum()
    P = np.concatenate([G[1:2], G[0:1], G, G[-1:], G[-2:-1]])
    S = sum(w[k] * P[k:k + L] for k in range(5))
    z = np.arange(L)[:, None, None]
    edge = np.full((1,) + S.shape[1:], -1e9, F4)
    is_peak = (S >= np.concatenate([edge, S[:-1]])) & (S > np.concatenate([S[1:], edge])) & (S > thr - 12)
    d = np.where(is_peak, np.abs(z - (mid - 1.5)).astype(F4) - .02 * (S - thr), 1e9)
    p = d.argmin(0)
    ok = d.min(0) < reach + 1
    peak = np.take_along_axis(S, p[None], 0)[0]
    outside = z >= p[None]                     # the first dip outside the peak
    lowest = np.minimum.accumulate(np.where(outside, S, 1e9), 0)
    rise = outside & (S > lowest + 3.)
    r = np.where(rise.any(0), rise.argmax(0), L)
    dip = np.where(outside & (z <= r[None]), S, 1e9).min(0)
    ok &= peak - dip >= drop
    h = (peak + dip) / 2
    under = (z > p[None]) & (S < h[None])
    c = np.where(under.any(0), under.argmax(0), L)
    ok &= c < L
    c = np.clip(c, 1, L - 1)
    a = np.take_along_axis(S, (c - 1)[None], 0)[0]
    b = np.take_along_axis(S, c[None], 0)[0]
    f = c - 1 + (a - h) / np.maximum(a - b, 1e-3)
    return np.where(ok & (V.min(0) > 0), f, np.nan).astype(F4)


def _smooth(f, ok, s):
    def g(a):
        return cv2.GaussianBlur(a.astype(F4), (0, 0), s)
    return g(np.where(ok, f, 0)) / (g(ok) + 1e-3)


def spread_face(f, ok, s):
    """A face known in parts -> everywhere, smooth."""
    o = ok.astype(F4)
    a = blur(np.where(ok, f, 0), s) / (blur(o, s) + 1e-4)
    w = np.clip(blur(o, s) * 4, 0, 1)
    return (w * a + (1 - w) * float(f[ok].mean())).astype(F4)


def whole_face(V):
    """-> a smooth face for every column, and where it was really found."""
    f = halfway_face(V)
    k = np.isfinite(f)
    m = _smooth(np.where(k, f, 0), k, 5.)
    k &= (np.abs(np.where(k, f, 0) - m) < 2.5) & (np.abs(m - 8) <= 4)
    k &= V.min(0) > 0
    if k.mean() < .3:
        raise ValueError("no written face found: are these 17 layers with the sheet in the middle and the written side towards high layers?")
    s = _smooth(np.where(k, f, 0), k, 5.)
    return spread_face(s, (V.min(0) > 0) & (s > 1), 9.), k
