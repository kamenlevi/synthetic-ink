"""scanplace.py: true places in the scan. For every window of a pack (names.json) the points of its papyrus in the scan's voxels, from the public meshes (TUNERS's geom files, coordinates only) -> matrix 'these two windows show papyrus nearer than NEAR voxels' (the same sheet rendered twice, or a neighbour that touches). lab realp4 22 Dec 14:56:48: several pieces of 0500P2 are the same sheet.
"""
import sys, json, os, numpy as np; from scipy.spatial import cKDTree
GEO = 'LABS/TUNERS/data/geom'; D, SAMPLE, OUT = sys.argv[1:4]; N = json.load(open(f'{D}/names.json')); B = np.load(f'{D}/b0.npy', mmap_mode='r'); mesh = {}; P = []
def at(n, y, x):
    if n['seg'] not in mesh: z = np.load(f'{GEO}/{SAMPLE}_{n["seg"]}.npz'); mesh[n['seg']] = z['X'].astype('f4'), [int(v) for v in z['canvas']]
    X, c = mesh[n['seg']]; fy, fx = (n['y0'] + y) * X.shape[0] / c[0], (n['x0'] + x) * X.shape[1] / c[1]; i, j = np.clip(fy.astype(int), 0, X.shape[0] - 2), np.clip(fx.astype(int), 0, X.shape[1] - 2); u, v = np.clip(fy - i, 0, 1)[:, None], np.clip(fx - j, 0, 1)[:, None]; q = [X[i, j], X[i + 1, j], X[i, j + 1], X[i + 1, j + 1]]; ok = np.all([(a > 0).all(-1) for a in q], 0); return np.where(ok[:, None], (1 - u) * (1 - v) * q[0] + u * (1 - v) * q[1] + (1 - u) * v * q[2] + u * v * q[3], np.nan)
g = np.arange(8, 1024, 12); yy, xx = (a.ravel() for a in np.meshgrid(g, g, indexing='ij'))
if __name__ == '__main__':
    miss = 0
    for i, n in enumerate(N): on = np.array(B[i])[yy, xx] != 255; q = at(n, yy[on], xx[on]); miss += np.isnan(q[:, 0]).sum(); P.append(q[~np.isnan(q[:, 0])])
    T = [cKDTree(p) if len(p) else None for p in P]; box = [(p.min(0), p.max(0)) if len(p) else None for p in P]; n = len(N); d = np.full((n, n), 999., np.float32); step = [np.median(T[i].query(P[i], 2)[0][:, 1]) for i in range(n) if len(P[i]) > 2]
    for i in range(n):
        for j in range(i + 1, n):
            if not len(P[i]) or not len(P[j]) or (box[i][0] > box[j][1] + 140).any() or (box[j][0] > box[i][1] + 140).any(): continue
            d[i, j] = d[j, i] = T[i].query(P[j], distance_upper_bound=140)[0].min()
    np.fill_diagonal(d, 0); d[~np.isfinite(d)] = 999; s = np.array([q['seg'] for q in N]); o = s[:, None] != s; np.savez(OUT, d=d, names=[q['name'] for q in N]); print(SAMPLE, n, 'windows; points off the mesh', miss, '; 12 px are', round(float(np.median(step)), 1), 'voxels; pairs of windows on DIFFERENT pieces nearer than 5, 15, 30, 60 voxels:', [int((d[o] < k).sum() // 2) for k in (5, 15, 30, 60)]); print('pieces that share papyrus (< 15):', sorted({tuple(sorted((s[i], s[j]))) for i, j in zip(*np.where((d < 15) & o))})[:40])
    for f in sys.argv[4:]:
        Z = np.load(f); w = Z['windows'].astype(str); ix = {q['name']: i for i, q in enumerate(N)}; L, C = Z['laid'], Z['crop']; r = []; tree = {}
        for i, k, dw, y, x, pw, py, px, sy, sx, h, e in L:
            a, b = ix[w[dw]], ix[w[C[i][0]]]
            if d[a, b] >= 135: r.append(999.); continue
            gy, gx = (v.ravel() for v in np.meshgrid(np.arange(0, h, 8), np.arange(0, e, 8), indexing='ij')); p, q = at(N[a], sy + gy, sx + gx), at(N[b], C[i][1] + y + gy, C[i][2] + x + gx); p, q = p[~np.isnan(p[:, 0])], q[~np.isnan(q[:, 0])]; r.append(float(cKDTree(p).query(q)[0].min()) if len(p) and len(q) else 999.)
        r = np.array(r); print(f.split('/')[-2], 'letters', len(r), '; nearest to their own papyrus, voxels', r.min().round(1), '; nearer than 15, 60, 130:', [int((r < k).sum()) for k in (15, 60, 130)], 'crops nearer than 130', sorted({int(L[i][0]) for i in np.flatnonzero(r < 130)})[:40])
