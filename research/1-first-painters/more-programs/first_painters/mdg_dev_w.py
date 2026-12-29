"""As mdg_dev.py, but UNIT-weighted: gain = pooled change over units, SE = cluster-robust over segments (ratio estimator, G/(G-1)). Scaled to 11 segments of DEV-like size by sqrt(G/11)."""
import json, collections, numpy as np
from scipy.stats import t as T
J = json.load(open('LABS/READERWORK/ds/P1_RESULT.json')); U = {c: v for c, v in J['raw']['real']['units'].items() if len(v) == 111}; b = [(u['win'], u['uid']) for u in U['C1']]
for st in ('all', 'faint', 'mid', 'strong'):
    ix = [i for i, u in enumerate(U['C1']) if st == 'all' or st == ('faint' if u['tmed'] < 208 else 'mid' if u['tmed'] < 226 else 'strong')]; sg = np.array([U['C1'][i]['seg'] for i in ix]); gs = sorted(set(sg)); G = len(gs); se = {}
    for c in U:
        if c == 'C1': continue
        M = {(u['win'], u['uid']): u for u in U[c]}; d = np.array([(M[b[i]]['r'] >= .7) * 1. - (U['C1'][i]['r'] >= .7) for i in ix]); m = d.mean(); e = np.array([(d[sg == g] - m).sum() for g in gs]); se[c] = float(np.sqrt(G / (G - 1) * (e ** 2).sum()) / len(d))
    s, h = np.median(list(se.values())), max(se.values()); f = lambda x, g: 100 * (T.ppf(.95, g - 1) + T.ppf(.80, g - 1)) * x
    print(f"{st:6s} n {len(ix)} segs {G} units/seg {sorted(collections.Counter(sg).values())} | cluster SE median {100*s:.1f} max {100*h:.1f} pp | MDG DEV {f(s,G):.0f}-{f(h,G):.0f} pp | 11 segs {f(s*np.sqrt(G/11),11):.0f}-{f(h*np.sqrt(G/11),11):.0f} pp")
