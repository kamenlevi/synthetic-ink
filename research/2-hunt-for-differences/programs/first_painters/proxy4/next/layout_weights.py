""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); pack, split, root = sys.argv[1:4]
for c, real in (('0B', .386), ('1B', .446)):
    D = A.Data(pack, int(c[0])); K = M.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); lab = np.asarray(K.lab); a = (lab == 1).reshape(len(lab), -1).sum(1); cl = K.I[:, 0]; first = np.unique(K.I[:, 2], return_index=True)[1]; print(f'{c}: ink px of a painted piece, percentiles 10/50/90/max {np.percentile(a[first], [10, 50, 90, 100]).astype(int).tolist()}; real ink-holding crops: ink share {real}')
    for p in (0, .5, 1, 1.5, 2, 3):
        r = np.random.default_rng(1); o, used = [], []
        for _ in range(3000):
            k = int(np.searchsorted(px.CMIX, r.random(), 'right')); ix = np.flatnonzero(cl == k); w = a[ix].astype(float) ** p; i = int(r.choice(ix, p=w / w.sum())); q = np.flatnonzero(lab[i] == 1); z = int(q[r.integers(len(q))]); y, x = (int(np.clip(v - 64 + r.integers(-16, 17), 0, 32)) for v in divmod(z, 160)); o.append((lab[i][y:y + 128, x:x + 128] == 1).mean()); used.append(int(K.I[i, 2]))
        n = np.bincount(np.unique(used, return_inverse=True)[1]) / len(used); print(f'   p = {p}: ink share {np.mean(o):.3f}; pieces that really count (1 / sum of squares): {1 / (n ** 2).sum():.0f}', flush=True)
