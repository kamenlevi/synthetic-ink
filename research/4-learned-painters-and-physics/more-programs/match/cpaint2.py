"""lab match cpaint2.py, version 2: the spot's own pattern, sharpened. change = wf(sd) * SUM_X SUM_k g_X[l] h_X[|k|] X[l+k] + wb(sd) * d[l].
X = F1 (x - G1), F2 (G1 - G2), M (G2 - G4) of the host itself; k = -3..3 layers. wf = detail's edge curve, measured on clear letters (full from 9 px inside, a third at the edge, 0 from 4 px outside). wb = DVA4's edge curve. Nothing comes from another spot. Empty px stay empty."""
import numpy as np, cv2
from cpaint import G, weight
WF = ((-9, -6, -5, 0, 2, 4), (1, .6, .4, .33, .15, 0)); wf = lambda sd: np.interp(sd, *WF).astype(np.float32)
def detail(x, D):
    """x (H,W,17) float32 -> sharpened own pattern, before the edge curve"""
    g1, g2, g4 = G(x, 1.), G(x, 2.), G(x, 4.); ok = x > 0; g, h = np.asarray(D['g'], np.float32), np.asarray(D['h'], np.float32); o = np.zeros_like(x)
    for b, X in enumerate((x - g1, g1 - g2, g2 - g4)):
        X = X * ok; Y = X.copy()
        for k in (1, 2, 3): Y[..., k:] += h[b, k - 1] * X[..., :-k]; Y[..., :-k] += h[b, k - 1] * X[..., k:]
        o += Y * g[b]
    return o * ok
def change(x, sd, D, a=1., c=1.):
    return a * wf(sd)[..., None] * detail(x, D) + c * weight(sd)[..., None] * np.asarray(D['d'], np.float32) * (x > 0)
def paint(B, sd, D, a=1., c=1.):
    x = np.moveaxis(np.asarray(B), 0, -1).astype(np.float32); y = np.clip(np.rint(x + change(x, sd, D, a, c)), 0, 255); y[(x > 0) & (y < 1)] = 1; return np.moveaxis(y, -1, 0).astype(np.uint8)
