"""Example of a fix, for the kit's own test: strong and weak stretches along the stroke. Not a candidate."""
import cv2, numpy as np; NAME, ORDER, TARGET, OFF, TRUTH = 'demo', 5, ['mean: patches'], dict(p=0.), dict(p=.6)
def apply(E, K, M, B, st, w, p, r, x): z = cv2.GaussianBlur(r.standard_normal(K.shape).astype(np.float32), (0, 0), 6.); z = (z - z[K].mean()) / z[K].std(); return E * np.clip(1 + p['p'] * z, 0, 4)
def fit(c):
    t = np.mean([v[0] for v in c.excess(c.real, 'patches').values()]); g = (0., .3, .6, .9); y = [np.mean([v[0] for v in c.excess(c.run(dict(p=q)), 'patches').values()]) for q in g]; o = np.argsort(y); return dict(p=float(np.interp(t, np.array(y)[o], np.array(g)[o])))
