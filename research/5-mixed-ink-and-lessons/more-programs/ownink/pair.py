"""pair.py A B: mean difference of two arms on the same judge's crops, 95 % by drawing crops again"""
import sys, numpy as np
for q in sys.argv[1:]:
    a, b = (np.load(f'LABS/ownink/out/lin_{k}_a.npy') for k in q.split(',')); d = (a - b)[np.isfinite(a - b)]; r = np.random.default_rng(1); m = [d[r.integers(0, len(d), len(d))].mean() for _ in range(2000)]; print(q, f'{d.mean():+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]')
