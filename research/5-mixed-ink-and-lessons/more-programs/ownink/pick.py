"""pick.py (lab ownink): where in the scan every window of y139a and y139b lies (middle, height range, voxels), how much clear ink and bare papyrus it has -> WIN139.npz. Coordinates and labels only."""
import json, os, sys, numpy as np; os.environ.setdefault('OMP_NUM_THREADS', '1')
GEO = 'LABS/TUNERS/data/geom'; A = 'DISK/Prizes/atra9'; L = 'DISK/Prizes/OURREADER_W/labels'; mesh = {}; R = []; miss = set()
g = np.arange(16, 1024, 32); yy, xx = (a.ravel() for a in np.meshgrid(g, g, indexing='ij'))
def at(n, y, x):
    s = n['seg']
    if s not in mesh:
        f = f'{GEO}/PHerc0139_{s}.npz'
        if not os.path.exists(f): mesh[s] = None
        else: z = np.load(f); mesh[s] = z['X'].astype('f4'), [int(v) for v in z['canvas']]
    if mesh[s] is None: miss.add(s); return None
    X, c = mesh[s]; i = np.clip(((n['y0'] + y) * X.shape[0] / c[0]).astype(int), 0, X.shape[0] - 1); j = np.clip(((n['x0'] + x) * X.shape[1] / c[1]).astype(int), 0, X.shape[1] - 1); q = X[i, j]; return np.where((q > 0).all(-1)[:, None], q, np.nan)
for p in ('y139a', 'y139b'):
    N = json.load(open(f'{A}/{p}/names.json')); B = np.load(f'{L}/{p}_b.npy', mmap_mode='r'); z = np.load(f'{L}/{p}_p.npz'); m = np.bincount(z['mark_window'], minlength=len(N))
    for i, n in enumerate(N):
        b = np.asarray(B[i]); q = at(n, yy, xx); c = [np.nan] * 5 if q is None or np.isnan(q).all() else [*np.nanmean(q, 0), np.nanmin(q[:, -1]), np.nanmax(q[:, -1])]
        R.append((p == 'y139b', i, m[i], (b == 1).sum(), (b == 0).sum(), (b == 255).sum(), *c))
R = np.array(R, float); np.savez('WIN139.npz', R=R); print(R.shape, 'no mesh for', miss); print('spans of the three coordinates', np.nanmin(R[:, 6:9], 0).round(), np.nanmax(R[:, 6:9], 0).round()); print(R[:3].round())
