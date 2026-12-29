""""""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import px
import numpy as np
D = px.Data(); T = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); G = sorted(px.GROUPS); N = np.zeros((len(G), 3)); NS, GMIN, M, Z = 3, .05, 40000, 1.645; rng = np.random.default_rng(8)
for n in D.names:
    if T[n]:
        for t in T[n]['tmed']: N[G.index(px.GROUP[D.seg[n]]), int(t >= px.CUTS[0]) + int(t >= px.CUTS[1])] += 1
print('unit AUC: spread between letters .20; between groups and between seeds as listed; null truly at chance; REAL at 1x has 60 % of its gain at 4x; noise correlation 1x-4x .5\nP(a and b) / P(a, b and c) by the REAL arm\'s true gain over chance')
GA = (.05, .075, .10, .125, .15, .20, .25, .30)
for b in range(3):
    n = N[:, b]; n = n[n > 0]; w = np.sqrt(n); print(f'{px.BINS[b]}: {int(n.sum())} letters in {len(n)} groups, effective groups {w.sum() ** 2 / (w ** 2).sum():.1f}')
    for nm, sg, ss in (('small', .04, .01), ('middle', .07, .02), ('large', .10, .03)):
        se = np.sqrt((w ** 2 * (sg ** 2 + .2 ** 2 / n)).sum() / w.sum() ** 2 + ss ** 2 / NS); o = []
        for g in GA:
            e = rng.standard_normal((4, M)) * se; r4 = g + e[0]; r1 = .6 * g + .5 * e[0] + np.sqrt(.75) * e[1]; a = r4 - Z * se > GMIN; bb = e[2] + Z * se < r4 / 3; c = r4 - r1 - Z * se > 0; o.append(f'{g:.3f}: {(a & bb).mean():.2f} / {(a & bb & c).mean():.2f}')
        print(f'  {nm} spread (groups {sg}, seeds {ss}; se {se:.3f}):', '  '.join(o))
print('readers B and C: P(b) when null training leaves a share k of the reader\'s gain over chance (middle spread, mid bin)')
w = np.sqrt(N[:, 1][N[:, 1] > 0]); n = w ** 2; se = np.sqrt((w ** 2 * (.07 ** 2 + .2 ** 2 / n)).sum() / w.sum() ** 2 + .02 ** 2 / NS)
for g in (.20, .30, .40): e = rng.standard_normal((2, M)) * se; print(f'  REAL gain {g:.2f}:', '  '.join(f'k {k:.2f}: {(k * g + e[0] + Z * se < (g + e[1]) / 3).mean():.2f}' for k in (0, .1, .2, .3, .4, .6, .9)))
