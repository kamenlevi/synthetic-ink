"""Coverage check of the small-sample rule (the judge (57) section 3). Made-up worlds with NO true gap between two arms; counted: how often a one-sided bound at 97.5 / 98.75 / 99.2 % lies on the wrong side of 0 (both sides counted, halved). Opens no run and nothing of V2.
LAYOUTS  A: every cell scores its own letters (837 letters, 176 places, as option A); V2: every cell scores all 586 letters on 106 places (published counts; letters dealt to places at random, uneven).
NOISE as fitted to A's blind check: letter by run .0815, place by run .0235, arm-by-place effect .052, whole-run shift G = .055 and .033. SEEDS own: a fresh shift for every cell and seed; shared: one shift per arm and seed for all four cells, sized so that the mean of the cells is equally noisy; half: half of the variance each.
METHODS  plain: places and seeds redrawn together (as in A's read) | POOLED: place part (bootstrap over places, seeds kept) + var of the k pooled seed values / k, t with Satterthwaite's df | CELLS: the same, the seed part summed over the four cells' own variances (more df).
"""
import sys, numpy as np; from scipy import stats; from multiprocessing import Pool; MIX = np.array([.45, .35, .20]); LV = np.array([.975, .9875, .992]); NB = 400; LAY = dict(A=((377, 293, 167), 176), V2=((307, 232, 47), 106))
def world(a):
    lay, seeds, G, k, i = a; r = np.random.default_rng([570, list(LAY).index(lay), ('own', 'half', 'shared').index(seeds), int(1000 * G), k, i]); cnt, M = LAY[lay]; p = r.lognormal(0, .8, M); b = np.repeat([0, 1, 2], cnt); g = r.choice(M, len(b), p=p / p.sum()); u, g = np.unique(g, return_inverse=True); m = len(u); cell = r.permutation(m) % 4; d = np.zeros((4, k, 3, m)); N = np.zeros((3, m)); np.add.at(N, (b, g), 1); sh = dict(own=0., half=.5, shared=1.)[seeds]
    for s in (1, -1):
        fx = r.normal(0, .052, m); z = r.normal(0, G * np.sqrt(sh) / 2, k)
        for c in range(4):
            for j in range(k):
                v = r.normal(0, G * np.sqrt(1 - sh)) + z[j] + (fx + r.normal(0, .0235, m))[g] + r.normal(0, .0815, len(b)); np.add.at(d[c, j], (b, g), s * v)
    w = MIX[:, None] / N.sum(1, keepdims=True); y = np.array([[(w * d[c, j] * ((cell == c) if lay == 'A' else .25)).sum() for j in range(k)] for c in range(4)]); e = (d * (np.stack([cell == c for c in range(4)])[:, None, None] if lay == 'A' else .25)).sum(0); v = y.sum(0).mean(); W = np.stack([np.bincount(r.integers(0, m, m), minlength=m) for _ in range(NB)]).astype(float); q = r.multinomial(k, np.full(k, 1 / k), NB) / k; den = W @ N.T; num = np.einsum('bm,jcm->bjc', W, e); f = lambda Q: (MIX * np.einsum('bj,bjc->bc', Q, num) / den).sum(1)
    z = f(q); vp = np.nanvar(f(np.full((NB, k), 1 / k))); lo, hi = np.nanpercentile(z, 100 * (1 - LV)), np.nanpercentile(z, 100 * LV); out = [lo > 0, hi < 0]; vt = []
    for vs, dfs in ((y.sum(0).var(ddof=1) / k, k - 1), ((y.var(1, ddof=1) / k).sum(), None)):
        if dfs is None: x = y.var(1, ddof=1) / k; dfs = x.sum() ** 2 / (x ** 2 / (k - 1)).sum()
        t = vp + vs; df = t ** 2 / (vp ** 2 / (m - 1) + vs ** 2 / dfs); h = stats.t.ppf(LV, df) * np.sqrt(t); out += [v - h > 0, v + h < 0]; vt.append(h[2])
    return np.array(out, float), vt
if __name__ == '__main__':
    n, pr = int(sys.argv[1]), int(sys.argv[2]); print(f'{n} worlds a row (each counted on both sides). Error in % at nominal 2.5 / 1.25 / 0.8. "half-width" = mean distance from value to bound at 99.2 %, in points.'); ok = {'POOLED': True, 'CELLS': True, 'CELLS, own seeds only': True}; bad = []
    with Pool(pr) as P:
        for lay in LAY:
            for G in (.055, .033):
                for seeds in ('own', 'half', 'shared'):
                    for k in (3, 5, 10):
                        o = P.map(world, [(lay, seeds, G, k, i) for i in range(n)], chunksize=20); E = np.mean([x[0] for x in o], 0); h = np.mean([x[1] for x in o], 0); nom = 1 - LV; se = np.sqrt(nom * (1 - nom) / (2 * n)); T = []
                        for i, name in enumerate(('plain', 'POOLED', 'CELLS')):
                            e = (E[2 * i] + E[2 * i + 1]) / 2; good = (e <= nom + 2 * se).all(); T.append(f"{name} {' / '.join(f'{100 * x:.1f}' for x in e)}{'' if name == 'plain' else ' ok' if good else ' TOO MANY'}")
                            if name != 'plain' and not good: ok[name] = False
                            if name == 'CELLS' and seeds == 'own' and not good: ok['CELLS, own seeds only'] = False
                            if name == 'plain' and k == 3: bad.append((e > nom + 2 * se).all())
                        print(f'{lay:2s} G {G} seeds {seeds:6s} k {k:2d}: ' + ' | '.join(T) + f' | half-width POOLED {100 * h[0]:.1f}, CELLS {100 * h[1]:.1f}', flush=True)
    print('RULE HOLDS IN EVERY ROW:', ok, '| known-bad plain bootstrap above nominal at 3 seeds in', f'{sum(bad)} of {len(bad)} rows')
