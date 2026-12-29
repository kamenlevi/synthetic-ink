""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, bright_proof as B, near3d as Z
pack, pairs, near, op, np_, or_, nr, out = sys.argv[1:9]; n = len(np.load(near)['set'])
if np_ == 'NONE':
    F, Q = B.feats(pack, near); pl, g = np.unique(Q['comp'], return_inverse=True); w = 1 / np.sqrt(np.bincount(g)[g]); r = np.random.default_rng(94).multinomial(len(pl), np.full(len(pl), 1 / len(pl)), 4000); f = lambda v: (lambda b: f'{(w * v).sum() / w.sum():+.3f} [{b[0]:+.3f}, {b[1]:+.3f}]')(np.percentile([(w * m[g] * v).sum() / (w * m[g]).sum() for m in r], [2.5, 97.5])); print(f'letter patch - near patch, {n} letters: b {f(F[:, 0])}, brighter in {np.mean(F[:, 0] > 0):.0%}; c {f(F[:, 1])}'); sys.exit()
def scores(d, m):
    s, c = np.zeros(m), np.zeros(m); M = Z.merged(near, *((op, np_) if d == 'P' else (or_, nr)))['ink']; W = np.load(near); st = W['set'].tolist(); R = Z.P3.READS
    for cell, q in M.items():
        i = np.array([k for k in range(m) if cell in R[st[k]]])
        for z in q.values(): assert len(i) == z['X'].shape[1] and (W['comp'][i] == z['comp']).all(); s[i] += z['X'][Z.ink] - z['X'][Z.fill]; c[i] += 1
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)
B.scores = scores; B.main(pack, near, None, 'P', 'R', out)
