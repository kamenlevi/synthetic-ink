"""Paired read of the placement CONTROL only (real map vs the same map displaced 24 px). Real ink only: synthetic values are not touched.
win rate = P(real beats its own displaced twin); joint = no-intercept logistic on the paired difference, LOO overlap group within cgen fold."""
import json, numpy as np
J = json.load(open('data/place/v06_round5_all.json')); FJ = json.load(open('data/cgen4/pack_v1/FOLDS.json')); G = {s: g for g, ss in FJ['groups'].items() for s in ss}; FD = FJ['fold_of_segment']; F = ('contrast', 'spill', 'iou', 'edge', 'pxauc')
def wr(x): return float((x > 0).mean() + .5 * (x == 0).mean())
for st in ('faint', 'mid', 'strong'):
    seen = {}
    for r in J['rows']:
        if r['st'] == st and r['moved'] is not None: seen.setdefault(r['src'], r)          # one control pair per COMPONENT (repeats share the real map)
    R = list(seen.values()); D = np.array([r['real'] for r in R], float) - np.array([r['moved'] for r in R], float); g = np.array([G[r['seg']] for r in R]); f = np.array([FD[r['seg']] for r in R]); sc = np.full(len(D), np.nan)
    for q in sorted(set(g)):
        te = g == q; tr = (f == f[te][0]) & ~te; s = D[tr].std(0) + 1e-6; Z = D[tr] / s; w = np.zeros(5)
        for _ in range(40): p = 1 / (1 + np.exp(-Z @ w)); w -= np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.eye(5), Z.T @ (p - 1) + w)
        sc[te] = D[te] / s @ w
    us = sorted(set(g)); rr = np.random.default_rng(7); ix = [np.nonzero(g == u)[0] for u in us]; B = [np.concatenate([ix[i] for i in rr.integers(len(us), size=len(us))]) for _ in range(1000)]; c = lambda x: f"{wr(x):.3f} [{np.percentile([wr(x[b]) for b in B], 2.5):.2f},{np.percentile([wr(x[b]) for b in B], 97.5):.2f}]"
    print(st, 'components', len(R), 'groups', len(us), '| paired joint', c(sc), '|', ' '.join(f'{n} {c(D[:, j] if n != "spill" else -D[:, j])}' for j, n in enumerate(F)))
