"""Find the written face of the sheet, column by column.

Both functions take a stack [layers, y, x] and return the layer (a float) at
which the sheet ends on its written side. NaN = no face found there.
"""
import numpy as np
from scipy import ndimage as ndi


def threshold_face(V, thr=78., mid=7.5, reach=5, side=1):
    """The end of the matter over one fixed grey, nearest to layer `mid`.

    Good where the gap to the next sheet is open. This is the face used in the
    teaching tests."""
    S = ndi.gaussian_filter(V.astype(np.float32), (.5, .6, .6))
    L = len(V)
    if side < 0:
        S = S[::-1]
        mid = L - 1 - mid
    matter = S > thr
    z = np.arange(L)[:, None, None]
    dist = np.where(matter, np.abs(z - mid), 1e9)
    start = dist.argmin(0)
    ok = dist.min(0) <= reach
    end = np.where(~matter & (z >= start[None]), z, L).min(0)
    ok &= end < L
    d = np.clip(end, 1, L - 1)
    a = np.take_along_axis(S, (d - 1)[None], 0)[0]
    b = np.take_along_axis(S, d[None], 0)[0]
    f = np.where(ok, d - 1 + (a - thr) / np.maximum(a - b, 1e-3), np.nan)
    return f if side > 0 else L - 1 - f


def halfway_face(V, thr=78., mid=7.5, reach=5, side=1, drop=6.):
    """Half way between the sheet's own peak and the dip beside it.

    Use it in crowded rolls: where the next sheet touches, the gap never falls
    under one fixed grey and `threshold_face` would stop at the neighbour."""
    S = ndi.gaussian_filter(V.astype(np.float32), (.5, 2., 2.))
    L = len(V)
    if side < 0:
        S = S[::-1]
        mid = L - 1 - mid
    z = np.arange(L)[:, None, None]
    edge = np.full((1,) + S.shape[1:], -1e9, np.float32)
    below = np.concatenate([edge, S[:-1]])
    above = np.concatenate([S[1:], edge])
    is_peak = (S >= below) & (S > above) & (S > thr - 12)
    d = np.where(is_peak, np.abs(z - (mid - 1.5)) - .02 * (S - thr), 1e9)
    p = d.argmin(0)
    ok = d.min(0) < reach + 1
    peak = np.take_along_axis(S, p[None], 0)[0]
    # the first dip outside the peak: stop where the grey rises again by 3
    outside = z >= p[None]
    lowest = np.minimum.accumulate(np.where(outside, S, 1e9), 0)
    rise = outside & (S > lowest + 3.)
    r = np.where(rise.any(0), rise.argmax(0), L)
    dip = np.where(outside & (z <= r[None]), S, 1e9).min(0)
    ok &= (peak - dip >= drop)
    h = (peak + dip) / 2
    under = (z > p[None]) & (S < h[None])
    c = np.where(under.any(0), under.argmax(0), L)
    ok &= c < L
    c = np.clip(c, 1, L - 1)
    a = np.take_along_axis(S, (c - 1)[None], 0)[0]
    b = np.take_along_axis(S, c[None], 0)[0]
    f = c - 1 + (a - h) / np.maximum(a - b, 1e-3)
    f = np.where(ok & (V.min(0) > 0), f, np.nan)
    return f if side > 0 else L - 1 - f


def grey_threshold(V):
    """Half way between the air and papyrus peaks of the grey histogram, less 3.5."""
    h = np.bincount(V[V > 0].ravel(), minlength=256).astype(float)
    h = ndi.gaussian_filter1d(h, 3)
    h[:3] = h[253:] = 0
    peaks = [i for i in range(3, 253) if h[i] >= h[i-1] and h[i] > h[i+1] and h[i] > .1 * h.max()]
    if len(peaks) < 2:
        return None
    top = max(peaks, key=lambda i: h[i])
    other = max((i for i in peaks if abs(i - top) >= 25), key=lambda i: h[i], default=None)
    return None if other is None else (top + other) / 2 - 3.5
