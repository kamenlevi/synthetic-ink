"""table.py: the few-strokes table on judge 2 (910 crops, 35 windows, 0139): N real strokes in place less 38, draws and windows drawn again; own strength (lin2) and one strength for all (lin2f)"""
import numpy as np, os, own as O
W = np.load(f'{O.H}/out/judge2_windows.npy'); u = np.unique(W); at = {k: np.flatnonzero(W == k) for k in u}
for pre in ('lin2', 'lin2f'):
    G = {n: np.array([np.load(f'{O.H}/out/{pre}_place_x_{n}_{s}_a.npy') for s in range(1, 9)]) for n in (38, 76, 150, 600)}; r = np.random.default_rng(1)
    for n in (38, 76, 150, 600):
        X = G[n] - (G[38] if n > 38 else .5); m = [np.nanmean(X[r.integers(0, 8, 8)][:, np.concatenate([at[k] for k in r.choice(u, len(u))])]) for _ in range(4000)]; print(pre, n, f'read {np.nanmean(G[n]):.4f};', 'less 38' if n > 38 else 'less .50', f'{np.nanmean(X):+.4f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}] by draw', np.nanmean(X, 1).round(3).tolist(), flush=True)
