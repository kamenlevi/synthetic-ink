"""Painter v3, spreads between letters: one random number per letter makes the ink OUTSIDE the outline (the halo, inside M) weaker or stronger. Factor = gamma, mean 1, spread s; it grows in over the first 2 px so that no step is drawn at the outline. Inside K nothing changes. s = 0: painter v2."""
import cv2, numpy as np; NAME, ORDER, TARGET, OFF, TRUTH = 'spread', 30, ['spread: halo 2-8 px'], dict(s=0.), dict(s=1.); GRID = (0., .5, 1., 1.5, 2.)
def apply(E, K, M, B, st, w, p, r, x):
    u = r.standard_normal(64); s = p['s']                      # the same numbers are drawn whatever s is
    if s <= 0: return E
    g = float(np.random.default_rng(int(abs(u[0]) * 1e9)).gamma(1 / s ** 2, s ** 2)); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); return E * (1 + (g - 1) * np.clip(sd / 2, 0, 1)).astype(np.float32)
def fit(c):
    """s at which the halo's spread beyond bare papyrus, pooled over the scrolls, equals real's"""
    v = lambda S: float(np.mean([q[1] ** 2 for q in c.excess(S, 'halo 2-8 px').values()])); t = v(c.real); y = np.maximum.accumulate([v(c.base)] + [v(c.run(dict(s=q))) for q in GRID[1:]]); c.say('halo spread^2, real', round(t, 4), 'on the grid', np.round(y, 4).tolist()); return dict(s=float(np.interp(t, y + 1e-9 * np.arange(len(y)), GRID)))
