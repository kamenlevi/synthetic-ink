"""t_samemark.py PACKDIR SAMPLE [LETTERS.npz]: how many marks of a pack are different ink IN THE SCAN? Two marks on different pieces are one if more than a fifth of the smaller lies within 10 voxels of the other (two renderings of one sheet); same piece: within 6"""
import sys; A = sys.argv; PACK, SAMPLE = A[1], A[2]; F_ = A[3:]; sys.argv = ['x', PACK, SAMPLE, '-']; sys.path.insert(0, 'LABS/moveteach/code'); import scanplace as P, numpy as np; from scipy.spatial import cKDTree
m = np.load(f'{PACK}/m0.npz'); M = []
for c in range(3):
    for j, w in enumerate(m[f'w0_{c}']): q = m[f'q0_{c}'][m[f'e0_{c}'][j]:m[f'e0_{c}'][j + 1]].astype(np.int64); y, x = np.divmod(q, 1024); k = (y % 4 == 0) & (x % 4 == 0); k = k if k.sum() > 5 else np.ones(len(q), bool); p = P.at(P.N[w], y[k].astype(float), x[k].astype(float)); M.append((P.N[w]['seg'], len(q), p[~np.isnan(p[:, 0])], c))
g = list(range(len(M))); T = [cKDTree(a[2]) for a in M]; B = [(a[2].min(0), a[2].max(0)) for a in M]; px = np.array([a[1] for a in M]); pair = []
def root(i):
    while g[i] != i: i = g[i]
    return i
for i in range(len(M)):
    for k in range(i):
        if (B[i][0] > B[k][1] + 12).any() or (B[k][0] > B[i][1] + 12).any(): continue
        a, b = (i, k) if len(M[i][2]) <= len(M[k][2]) else (k, i); r = 6 if M[i][0] == M[k][0] else 10
        f = np.mean(T[b].query(M[a][2], distance_upper_bound=r)[0] < r)
        if f > .2: g[root(i)] = root(k); pair.append(f)
R = np.array([root(i) for i in range(len(M))]); u, n = np.unique(R, return_counts=True); print(SAMPLE, len(M), 'marks in the pack,', len(u), 'DIFFERENT in the scan; sizes of groups', np.bincount(n).tolist(), '; pairs', len(pair), 'middle overlap', round(float(np.median(pair)), 2) if pair else '', f'; ink px {px.sum():,}, of the largest of each group {sum(px[R == v].max() for v in u):,}'); np.save(f'LABS/moveteach/out/SAMEMARK_{PACK.rstrip("/").split("/")[-1]}.npy', R)
for f in F_:
    Z = np.load(f); k = Z['laid'][:, 1]; h, c = np.unique(R[k], return_counts=True); print(f.split('/')[-2], len(k), 'letters,', len(set(k.tolist())), 'marks of the pack =', len(h), 'different in the scan, worth', round(float(c.sum() ** 2 / (c.astype(float) ** 2).sum())), 'most used', c.max())
