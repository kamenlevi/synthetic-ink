"""Painter v2 candidate, second version of the dials: few and robust (dials.py 237c4d83's first fit didn't settle). Same calls as dials.py, so fit_dials.py's list and the critic can read it. Array maths only.
V['G']['painter scroll']: c, a = depth shift in layers (mean, spread) | h = share of the WIDE EDGE | L, Ls = its reach in px (mean, spread) | V['S']['scroll']: t, ts = strength (mean, spread), never below V['floor'] | V['on'] = dials in use
WIDE EDGE: E -> (1 - h) E + h * (E's mean layer profile inside the outline) * g, g = 1 inside, falling in a straight line to 0 at L px outside; nothing outside the painted halo mask."""
import cv2, numpy as np; from dials import mv, crop; DIALS = ('depth', 'edge', 'strength')
def draw(V, grp, sc, cls, r, wide=1.):
    """all random numbers are drawn in the same order whatever dials are on"""
    g, s, z = V['G'][grp], V['S'][sc], r.standard_normal(3); u = r.random(); on = V['on']
    return dict(k=int(np.floor(g['c'] + wide * g['a'] * z[0] + u)) if 'depth' in on else 0, h=g['h'] if 'edge' in on else 0., L=float(np.clip(g['L'] + wide * g['Ls'] * z[1], 4, 26)), t=float(max(s['t'] + wide * s['ts'] * z[2], V['floor'])) if 'strength' in on else None)
def ink(D, M, K, B, iqr, w, d):
    E = np.zeros(B.shape, np.float32); E[:, M] = D; E = mv(E, d['k'])
    if d['h']: sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); E = (1 - d['h']) * E + d['h'] * E[:, K].mean(1)[:, None, None] * np.clip(1 - sd / d['L'], 0, 1)
    if d['t'] is not None: E = E * np.clip(d['t'] / max(float((w @ E[:, K].mean(1)) / iqr), 1e-2), 0, 12)
    return E[:, M]
