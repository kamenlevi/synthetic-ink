"""Minimum detectable gain (MDG) for a PAIRED change in LEG70 (unit read = r >= .7 at 5 % FPR), from already-unsealed DEV reads only (READERWORK8 ds/P1_RESULT.json raw real units; argus3 baseline
C1 against the SAME weights read under other geometries). f-d4x LIST_e8d and every reserve are NOT touched. Segment = unit of inference.
Per condition: d_g = segment LEG70(condition) - LEG70(C1). SD over segments -> one-sided 5 % test, 80 % power: MDG = (t_.95 + t_.80) SD / sqrt(G). Same weights on both sides, so a
re-trained reader will very likely vary MORE: these are optimistic (lower) bounds."""
import json, sys, numpy as np
from scipy.stats import t as T
J = json.load(open('LABS/READERWORK/ds/P1_RESULT.json')); U = J['raw']['real']['units']; print('unit record', U['C1'][0]); cuts = J['RES']['cuts']
R = {c: v for c, v in U.items() if len(v) == 111}; print({c: len(v) for c, v in U.items()})
def get(u, *ks):
    for k in ks:
        if k in u: return u[k]
    raise KeyError(ks)
if isinstance(U['C1'][0], dict):
    k = lambda u: (get(u, 'win', 'w'), get(u, 'uid', 'k', 'id')); seg = lambda u: get(u, 'seg') if 'seg' in u else get(u, 'win', 'w').split('_')[2]
    B = {k(u): u for u in U['C1']}; out = {}
    for st in ('all', 'faint', 'mid', 'strong'):
        S = lambda u: st == 'all' or st == ('faint' if get(u, 'tmed', 'tm') < cuts[0] else 'mid' if get(u, 'tmed', 'tm') < 226 else 'strong'); ks = [q for q in B if S(B[q])]; gs = sorted({seg(B[q]) for q in ks}); sds = {}
        for c in R:
            if c == 'C1': continue
            M = {k(u): u for u in R[c]}; d = [np.mean([(M[q]['r'] >= .7) * 1. - (B[q]['r'] >= .7) for q in ks if seg(B[q]) == g and q in M]) for g in gs]; sds[c] = (float(np.std(d, ddof=1)), float(np.mean(d)))
        sd = float(np.median([v[0] for v in sds.values()])); hi = max(v[0] for v in sds.values()); f = lambda s, G: (T.ppf(.95, G - 1) + T.ppf(.80, G - 1)) * s / np.sqrt(G)
        out[st] = dict(units=len(ks), segments=len(gs), LEG70_base=float(np.mean([B[q]['r'] >= .7 for q in ks])), sd_median=sd, sd_max=hi, MDG_DEV=[f(sd, len(gs)), f(hi, len(gs))], MDG_11=[f(sd, 11), f(hi, 11)], one_unit_pp=100 / len(ks), sds=sds)
        o = out[st]; print(f"{st:6s} units {o['units']:3d} segs {o['segments']} base LEG70 {o['LEG70_base']:.3f} one unit = {o['one_unit_pp']:.1f} pp | seg SD median {sd:.3f} max {hi:.3f} | MDG DEV {100*o['MDG_DEV'][0]:.0f}-{100*o['MDG_DEV'][1]:.0f} pp | at 11 independent segments {100*o['MDG_11'][0]:.0f}-{100*o['MDG_11'][1]:.0f} pp")
    json.dump(out, open('data/place/../MDG_DEV_1215.json', 'w'), indent=1)
