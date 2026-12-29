"""Painter v3, strength between letters. Painter v2's spread (half the mean) was a rule, never fitted. One factor a letter on the whole ink, gamma, mean 1, spread s (one number for both scrolls: 0814's ink is too weak to measure alone). fit(): s such that the spread of 'strength' beyond bare papyrus equals real ink's."""
import numpy as np; NAME, ORDER, STRENGTH, TARGET, OFF, TRUTH = 'strength', 1, True, ['spread: strength'], dict(s=0.), dict(s=.9)
def apply(E, K, M, B, st, w, p, r, x): return E * np.float32(r.gamma(1 / p['s'] ** 2, p['s'] ** 2)) if p['s'] > 1e-3 else E
def fit(c):
    """excess variance, painted minus real, summed over the scrolls by their letters; every s uses the same random streams; straight line between grid points"""
    n = {s: sum(x['sc'] == s for x in c.J) for s in {x['sc'] for x in c.J}}; v = lambda S: sum(n[s] * a[1] ** 2 for s, a in c.excess(S, 'strength').items()) / sum(n.values()); t = v(c.real); g = (0., .4, .8, 1.2, 1.6); y = np.maximum.accumulate([v(c.base)] + [v(c.run(dict(s=q))) for q in g[1:]]); return dict(s=float(np.interp(t, y, g)))
