"""Coverage check of the small-sample rule (the judge (57) section 3). Made-up worlds with NO true gap between two arms; counted: how often a one-sided bound at 97.5 / 98.75 / 99.2 % lies on the wrong side of 0 (both sides counted, halved). Opens no run and nothing of V2.
LAYOUTS  A: every cell scores its own letters (837 letters, 176 places, as option A); V2: every cell scores all 586 letters on 106 places (published counts; letters dealt to places at random, uneven).
NOISE as fitted to A's blind check: letter by run .0815, place by run .0235, arm-by-place effect .052, whole-run shift G = .055 and .033. SEEDS own: a fresh shift for every cell and seed; shared: one shift per arm and seed for all four cells, sized so that the mean of the cells is equally noisy; half: half of the variance each.
METHODS  plain: as in A's read | SATT: the rule of a_smallsample.py (f71f29c5), which FAILED coverage.py's check (its df are too high whenever the seeds' variance comes out small by luck) | ADD: place part and seed part each get their OWN t quantile and are added in squares, so luck in one can't loosen the other; places count as their effective number 1 / sum(w^2), w = a place's share of the score | ADDC: the same, seed part from each cell's own seeds (df up to 4 (k - 1)); allowed only where no two cells share a seed.
"""
import sys, numpy as np; from scipy import stats; from multiprocessing import Pool; MIX = np.array([.45, .35, .20]); LV = np.array([.975, .9875, .992]); NB = 400; LAY = dict(A=((377, 293, 167), 176), V2=((307, 232, 47), 106))
def world(a):
    lay, seeds, G, k, i = a; r = np.random.default_rng([571, list(LAY).index(lay), ('own', 'half', 'shared').index(seeds), int(1000 * G), k, i]); cnt, M = LAY[lay]; p = r.lognormal(0, .8, M); b = np.repeat([0, 1, 2], cnt); g = r.choice(M, len(b), p=p / p.sum()); u, g = np.unique(g, return_inverse=True); m = len(u); cell = r.permutation(m) % 4; d = np.zeros((4, k, 3, m)); N = np.zeros((3, m)); np.add.at(N, (b, g), 1); sh = dict(own=0., half=.5, shared=1.)[seeds]
    for s in (1, -1):
        fx = r.normal(0, .052, m); z = r.normal(0, G * np.sqrt(sh) / 2, k)
        for c in range(4):
            for j in range(k):
                v = r.normal(0, G * np.sqrt(1 - sh)) + z[j] + (fx + r.normal(0, .0235, m))[g] + r.normal(0, .0815, len(b)); np.add.at(d[c, j], (b, g), s * v)
    w = MIX[:, None] / N.sum(1, keepdims=True); y = np.array([[(w * d[c, j] * ((cell == c) if lay == 'A' else .25)).sum() for j in range(k)] for c in range(4)]); e = (d * (np.stack([cell == c for c in range(4)])[:, None, None] if lay == 'A' else .25)).sum(0); v = y.sum(0).mean(); W = np.stack([np.bincount(r.integers(0, m, m), minlength=m) for _ in range(NB)]).astype(float); q = r.multinomial(k, np.full(k, 1 / k), NB) / k; den = W @ N.T; num = np.einsum('bm,jcm->bjc', W, e); f = lambda Q: (MIX * np.einsum('bj,bjc->bc', Q, num) / den).sum(1)
    z = f(q); vp = np.nanvar(f(np.full((NB, k), 1 / k))); lo, hi = np.nanpercentile(z, 100 * (1 - LV)), np.nanpercentile(z, 100 * LV); out = [lo > 0, hi < 0]; vt = []
    e2 = (w / 1.)[:, :] * N; pm = e2.sum(0); me = 1 / (pm ** 2).sum(); vpp = vp * me / (me - 1); tp = stats.t.ppf(LV, me - 1); s1 = y.sum(0).var(ddof=1) / k; x = y.var(1, ddof=1) / k; s2 = x.sum(); dc = s2 ** 2 / (x ** 2 / (k - 1)).sum()
    tt = vp + s1; df = tt ** 2 / (vp ** 2 / (m - 1) + s1 ** 2 / (k - 1)); H = (stats.t.ppf(LV, df) * np.sqrt(tt), np.sqrt(tp ** 2 * vpp + stats.t.ppf(LV, k - 1) ** 2 * s1), np.sqrt(tp ** 2 * vpp + stats.t.ppf(LV, dc) ** 2 * s2))
    for h in H: out += [v - h > 0, v + h < 0]; vt.append(h[2])
    return np.array(out, float), vt
if __name__ == '__main__':
    n, pr = int(sys.argv[1]), int(sys.argv[2]); print(f'{n} worlds a row (each counted on both sides). Error in % at nominal 2.5 / 1.25 / 0.8. "half-width" = mean distance from value to bound at 99.2 %, in points.'); ok = {'SATT': True, 'ADD': True, 'ADDC (own rows)': True}; bad = []
    with Pool(pr) as P:
        for lay in LAY:
            for G in (.055, .033):
                for seeds in ('own', 'half', 'shared'):
                    for k in (3, 5, 10):
                        o = P.map(world, [(lay, seeds, G, k, i) for i in range(n)], chunksize=20); E = np.mean([x[0] for x in o], 0); h = np.mean([x[1] for x in o], 0); nom = 1 - LV; se = np.sqrt(nom * (1 - nom) / (2 * n)); T = []
                        for i, name in enumerate(('plain', 'SATT', 'ADD', 'ADDC')):
                            e = (E[2 * i] + E[2 * i + 1]) / 2; good = (e <= nom + 2 * se).all(); T.append(f"{name} {' / '.join(f'{100 * x:.1f}' for x in e)}{'' if name == 'plain' else ' ok' if good else ' TOO MANY'}")
                            if name in ok and not good: ok[name] = False
                            if name == 'ADDC' and seeds == 'own' and not good: ok['ADDC (own rows)'] = False
                            if name == 'plain' and k == 3: bad.append((e > nom + 2 * se).all())
                        print(f'{lay:2s} G {G} seeds {seeds:6s} k {k:2d}: ' + ' | '.join(T) + f' | half-width SATT {100 * h[0]:.1f}, ADD {100 * h[1]:.1f}, ADDC {100 * h[2]:.1f}', flush=True)
    print('RULE HOLDS IN EVERY ROW:', ok, '| known-bad plain bootstrap above nominal at 3 seeds in', f'{sum(bad)} of {len(bad)} rows')
