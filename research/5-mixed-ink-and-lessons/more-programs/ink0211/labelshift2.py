"""labelshift2.py: from out/LABELSHIFT.npz: where does the best place lie when windows / segments are redrawn? Letters minus the bare-spot mean at the same move. Report-only"""
import numpy as np; z = np.load('LABS/ink0211/out/LABELSHIFT.npz'); A, B, u, ub, G = z['ink'], z['bare'], z['win'].astype(str), z['win_bare'].astype(str), z['grid']; g = np.random.default_rng(4); sg = np.array(['_'.join(w.split('_')[:3]) for w in u])
for nm, L in (('5-7', slice(5, 8)), ('8-12', slice(8, 13)), ('4-12', slice(4, 13))):
    X = A[..., L].mean(-1)
    for un, k in (('windows', u), ('segments', sg)):
        U = np.unique(k); ix = [np.flatnonzero(k == q) for q in U]; P = []
        for _ in range(3000): m = np.nanmean(X[np.concatenate([ix[q] for q in g.integers(0, len(U), len(U))])], 0); P.append(np.unravel_index(np.argmax(m), m.shape))
        P = G[np.array(P)]; print(f'layers {nm:5s} {un:8s} best move, middle 95 %: up {np.percentile(P[:, 0], [2.5, 50, 97.5])}, left {np.percentile(P[:, 1], [2.5, 50, 97.5])} | up > 0 in {(P[:, 0] > 0).mean():.0%}, left > 0 in {(P[:, 1] > 0).mean():.0%}, edge of the grid {((np.abs(P) == 16).any(1)).mean():.0%}')
    d = lambda a, b: X[:, list(G).index(a), list(G).index(b)]; U = np.unique(u); v = {q: [np.nanmean((d(*q) - d(0, 0))[u == w]) for w in U] for q in ((8, 0), (0, 8), (8, 8), (12, 0))}; print('   gain over as it lies, window means, +- s.e.:', {q: f'{np.nanmean(e):+.3f} +- {np.nanstd(e) / len(U) ** .5:.3f}' for q, e in v.items()})
