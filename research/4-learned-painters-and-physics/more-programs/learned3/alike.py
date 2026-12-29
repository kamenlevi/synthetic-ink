"""lab learned3 alike.py: why do version 8's changes on DIFFERENT bare spots look alike? Splits the correlation of two painted changes into its causes, on 40 real bare spots a side (lab fine's near bare spots, different places) with their letters' outlines. k 910300.
whole = all px of the middle 48 x 48, layer means removed (ink.py's failed test) | shape = the same, but the change replaced by the edge curve alone | shared = only px 3 px or more inside BOTH strokes, one mean a layer removed there | profile = shared px, layer means kept"""
import sys; sys.path.insert(0, 'LABS/learned3/code'); import ink as N, numpy as np
F = 'LABS/fine/big'; c = (slice(8, 13), slice(40, 88), slice(40, 88))
def cor(a, b, layer=True):
    if layer: a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))
for s in 'AB':
    M = np.load(f'{F}/FM_clear{s}.npz'); A = np.load(f'{F}/F_clear{s}.npy', mmap_mode='r'); g = np.random.default_rng([910300, ord(s)]); pl = M['place'].astype(str); u = g.permutation(np.unique(pl))[:40]; J = [int(g.choice(np.flatnonzero(pl == p))) for p in u]; D, S = [], []
    for j in J: B = np.array(A[j, 1]); K = M['sd'][j] <= 0; D.append((N.paint(K, B, 1000 + j, s).astype(np.float32) - B)[c]); S.append(N.I.signed(K)[c[1:]])
    R = {k: [] for k in ('whole', 'shape', 'shared', 'profile')}; W = [np.repeat(np.interp(q, N.XS, N.YS)[None], 5, 0) for q in S]
    for a in range(40):
        for b in range(a):
            R['whole'].append(cor(D[a].reshape(5, -1), D[b].reshape(5, -1))); R['shape'].append(cor(W[a].reshape(5, -1), W[b].reshape(5, -1))); m = (S[a] <= -3) & (S[b] <= -3)
            if m.sum() >= 300: x, y = D[a][:, m], D[b][:, m]; R['shared'].append(cor(x, y)); R['profile'].append(cor(x, y, False))
    for k, v in R.items(): v = np.array(v); print(f'side {s} {k:8s} pairs {len(v):4d} | median {np.median(v):+.3f} | 97.5 % {np.quantile(v, .975):+.3f} | largest {v.max():+.3f} | share at .5 or more {(v >= .5).mean():.3f}')
