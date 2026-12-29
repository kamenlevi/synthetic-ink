"""Must-fail example for kit3_null.py: white noise as strong as the ink. Never a candidate."""
import os, numpy as np; NAME, ORDER, TARGET, OFF, TRUTH = 'noise', 6, ['mean: patches'], dict(a=0.), dict(a=1.)
def apply(E, K, M, B, st, w, p, r, x): g = np.random.default_rng([int(os.environ.get('V3_NOISE', 0)), x['id']]); return E * (1 + p['a'] * g.standard_normal(E.shape).astype(np.float32))
def fit(c): return dict(a=1.)
