"""lab inkphys loop5/diag/chance.py: chance figures for the two filings. Real letters only (real-against-real repeats of the rehearsals mock1 = CNN, mock5 = features). No stand-in's score is used for a figure.
false alarm of 'a harmless stand-in reads NOT REACHED': cells drawn from the null (centre .50, error bar of a cell) against the real-against-real interval re-centred on .50."""
import sys, glob, json; import numpy as np; H = 'LABS/inkphys'; sys.path.insert(0, H + '/loop5'); import read as R; from read import *; from math import erf, sqrt
Q = lambda z: .5 * (1 - erf(z / sqrt(2))); r = np.random.default_rng(1); S = {'cnn': [], 'gbm': []}; bias = {}; fa = {}
for fam, rd, tf, n in (('cnn', f'{H}/loop/mock1', ('near', 'RRX'), 3), ('gbm', f'{H}/loop5/mock5', ('near',), 5)):
    if fam not in sys.argv[1:]: continue
    for h in ('P4A', 'P4B'):
        T = [f'{rd}/TASKS_{h}_{v}.json' for v in tf]; J = [json.load(open(f)) for f in T]; P = {}; pl = lambda f, i: np.load(f)['place'][i]
        for v in tf:
            for f in glob.glob(f'{rd}/P_{fam}_{h}_{v}_*.npz'): z = np.load(f); P |= {k: z[k] for k in z.files if k.startswith('RR|')}
        for fr in ('crop', 'window'):
            L = [(np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))], P[t['id']], np.r_[pl(t['A'], t['ia']), pl(t['B'], t['ib'])], np.full(len(t['ia']) + len(t['ib']), -1)) for j in J for t in j['tasks'] if t['id'].startswith(f'RR|{fr}|') and fam in t['fam']]; B = Boot(sorted({x for l in L for x in l[2]})); c = Cell(L, B); q = rr(L, B); S[fam] += (c.each - c.auc).tolist(); bias[fam, h, fr] = c.auc
            u = [Cell([L[i] for i in r.choice(len(L), n, replace=False)], B).se for _ in range(20)]; se = float(np.mean(u)); hi = min(q['hi'] - q['mean'], 2.73 * se); fa[fam, h, fr] = Q(hi / se); print(fam, h, fr, len(L), f'repeats, mean {c.auc:.4f}; error bar of a {n}-repeat cell {se:.4f}; NOT REACHED from +{hi:.3f}; chance for a harmless cell {100 * fa[fam, h, fr]:.2f} %')
print('any of 8 cells, at most (sum):', f'{100 * sum(fa.values()):.1f} %')
for fam in S:
    if not S[fam]: continue
    s = float(np.sqrt(np.sum(np.square(S[fam])) / (len(S[fam]) - 4))); m = float(np.mean([v for k, v in bias.items() if k[0] == fam])); print(f'{fam}: one repeat scatters by {s:.4f}, mean of the 4 cells {m:.4f}')
    for n in (12, 24):
        e = s / n ** .5
        for c in (.5, .494, .4896, .489, .46): f = Q((c - .47) / e) + Q((.53 - c) / e); g = Q((c - .485) / e); g2 = Q((.515 - c) / e); print(f'  {n} repeats, true centre {c:.4f}: control fails {100 * f:.2f} % per cell, {100 * (1 - (1 - f) ** 4):.2f} % in any of 4 | guard blocks REACHED {100 * g:.1f} % per cell, {100 * (1 - (1 - g) ** 4):.1f} % any of 4 | blocks NOT REACHED {100 * g2:.2f} % per cell')
