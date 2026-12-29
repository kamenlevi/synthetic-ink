"""lab fine rise139.py: 0139, does the brightening rise from the outline inwards WITHIN the same patches, against near and against far bare spots, one place left out at a time? layers 4-7, grey"""
import sys; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; F = 'LABS/fine'; M = dict(np.load(f'{F}/big/FM_clearS.npz')); I = np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139'); A = np.load(f'{F}/big/F_clearS.npy', mmap_mode='r'); mg = np.zeros((128, 128), bool); mg[8:-8, 8:-8] = True; E = [-99, -30, -18, -9, -4, 0]; o = np.full((len(I), 5, 4), np.nan)
for n, i in enumerate(I):
    x = np.array(A[i, :, 4:8]).astype(np.float32).mean(1); d = M['sd'][i]
    for b in range(5):
        k = (d > E[b]) & (d <= E[b + 1]) & mg
        if k.sum() >= 60: o[n, b] = x[:, k].mean(1)
pl = M['place'][I]; t = lambda q: f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'; D = dict(near=o[:, :, 0] - o[:, :, 1], far=o[:, :, 0] - o[:, :, 2:].mean(-1), placebo=o[:, :, 1] - o[:, :, 2:].mean(-1))
for nm, d in D.items():
    k = np.isfinite(d).all(1); B = R.Boot(pl[k]); print(nm, int(k.sum()), 'patches with all bins | px inside 30+, 18-30, 9-18, 4-9, 0-4:', ' | '.join(t(B(d[k, b])) for b in range(5))); v = d[:, 1] - d[:, 4]; k = np.isfinite(v); print('   18-30 minus 0-4, same patches', t(R.Boot(pl[k])(v[k])), '| one place left out:', *(round(f(v[k & (pl != p)].mean() for p in set(pl)), 2) for f in (min, max)))
