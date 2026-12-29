"""Power of nd_noise's WORSE test, by planted defects of known size on spent v2 views (block vs the SAME block with the defect, so paired as in a real reading; 300 or 1000 draws). A detection needs the point to leave the bar AND P(worse) >= .95, as in the rule.
"""
import sys, json, numpy as np; H = 'LABS/diverse_v3/v3b'; sys.path.insert(0, H); import nd_noise as N; VA = N.VA; s = sys.argv[1]; h = dict(A='P4B', B='P4A')[s]; B = json.load(open(VA.BANDS))
AV = json.load(open(f'{H}/../../diverse/out/VIEWS_{s}2off.json'))['views']; D = [v for v in AV if v['arm'] == 'D']; U = [v for v in AV if v['arm'] == 'U']; k = np.array([v['k'] for v in D]); assert (np.array([v['k'] for v in U]) == k).all(); NB = 400
def boots(x, pl, seed):
    u, g = np.unique(pl, return_inverse=True); ix = [np.flatnonzero(g == i) for i in range(len(u))]; r = np.random.default_rng(seed); return [np.concatenate([ix[j] for j in r.integers(0, len(u), len(u))]) for _ in range(NB)]
for n, blocks in ((300, [(a, a + 300) for a in (0, 300, 600)]), (500, [(0, 500), (500, 1000)])):
    for name, plants in (('K box w (px)', (1., .9, .85, .8)), ('grey at s+1 in CORE', (1., .95, .9, .85)), ('depth o=+0', (1., 1.1, 1.2, 1.3, 1.5)), ('EDGE 8..11', (1., 1.1, 1.2, 1.3, 1.5)), ('dCV MIDDLE s+2', (1., 1.2, 1.5, 2.))):
        kind, pex = N.VR[name]; b = B['rows'][h][name]; zw = kind == 'noisy' and b['hi'] == 0
        if kind == 'noisy' and not zw: continue
        res = {p: [] for p in plants}
        for i in blocks:
            for j in blocks:
                if i == j: continue
                qi, qj = (np.flatnonzero((k >= a) & (k < z)) for a, z in (i, j)); f = lambda L, q: (np.array([pex(L[t]) for t in q], float), np.array([L[t]['place'] for t in q])); (x, px), (y, py), (uy, _) = f(D, qi), f(D, qj), f(U, qj); (ux, _) = f(U, qi)
                bi, bj = boots(x, px, 1), boots(y, py, 2); sx = np.array([VA.gstat(kind, x[q], None) for q in bi]); m = np.nanmedian(y)
                for p in plants:
                    z = m + (y - m) * p; pt = VA.gstat(kind, z, None); sz = np.array([VA.gstat(kind, z[q], None) for q in bj])
                    if zw: out = pt > 1.05 * VA.gstat(kind, uy, None); w = (sz > sx).mean()
                    else: out = not b['lo'] <= pt <= b['hi']; w = (abs(sz - b['v']) > abs(sx - b['v'])).mean()
                    res[p].append((out, out and w >= .95))
        print(f"{s} {n} draws {name:22s} " + ' | '.join(f"x{p:g}: filed {np.mean([a for a, _ in r]):.2f}, noise-aware {np.mean([c for _, c in r]):.2f}" for p, r in res.items()), flush=True)
