"""known.py: job 1. Which measures of 0211's INK (ink less bare ring, less twins) do 38 or 56 strokes fix? Public rolls from lab inklook's rows, 0211 ONLY from its printed table (D_0211b.txt).
A measure is KNOWN if its 95 % error at 56 strokes is smaller than the spread between rolls (sd over the open rolls, their own error taken off). Errors also when the 56 come from few windows (0211's come from 2 places): whole windows drawn, 6 at a time."""
import re, numpy as np
I = 'LABS/inklook/out/'; NAMES = ('grey 0..+2', 'grey +3..+5', 'swing 2-8 -1..+2', 'swing 8-32 -1..+2', 'likeness +1..+4', 'fibre order -1..+2')
def row(f):
    """the printed table -> {measure: (mean over its layers, error a layer)}"""
    T = open(I + f).read().split('\n'); v = {}
    for i, l in enumerate(T):
        m = re.match(r'\s+(grey|swing 2-8|swing 8-32|likeness|fibre order)\s+([+-].*)', l)
        if m: v[m[1]] = np.array([float(x) for x in m[2].split()]), np.array([float(x) for x in T[i + 1].split()[1:]])
    L = dict(zip(NAMES, (('grey', 5, 8), ('grey', 8, 11), ('swing 2-8', 4, 8), ('swing 8-32', 4, 8), ('likeness', 6, 10), ('fibre order', 4, 8)))); return {n: (v[k][0][a:b].mean(), v[k][1][a:b].mean()) for n, (k, a, b) in L.items()}
open_ = {r: row(f'D_{r}.txt') for r in ('0139', '0841', '0009B', 'P4')}; me = row('D_0211b.txt'); print('ink less bare, less twins; layers counted from the own sheet. Errors 95 %, a layer at a time (neighbouring layers go together, so averaging gains little)')
for n in NAMES:
    x = np.array([open_[r][n][0] for r in open_]); e = np.array([open_[r][n][1] for r in open_]) / 1.96; sd = np.sqrt(max(x.var(ddof=1) - (e ** 2).mean(), 0)); m, h = me[n]; far = (m - x.mean()) / np.sqrt(sd ** 2 + (h / 1.96) ** 2 + 1e-9)
    print(f'{n:20s} 0211 {m:+.3f} +- {h:.3f} | ' + ' '.join(f'{r} {open_[r][n][0]:+.3f}+-{open_[r][n][1]:.3f}' for r in open_) + f' | spread between rolls {sd:.3f} | {"KNOWN" if h < sd else "not known"}; needs {int(np.ceil(56 * (h / max(sd, 1e-3)) ** 2)) if sd > .001 else "more than can be said"} strokes; 0211 lies {far:+.1f} sd from the rolls')
