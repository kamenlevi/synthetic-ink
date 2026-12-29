"""the painter lab mix_an2.py (report-only): (i) calibrated upper limit on the blank share: largest pi for which a sample in which each UNIT is blank with prob pi
(its crops replaced by their own b-matched blanks) and every other unit scores above all blanks (worst case) still gives a lower-tail min-ratio T = min_t
F_x(t) / F_blank(t), F_blank >= .2, as small as observed with prob >= .05; (ii) ink vs twin; (iii) zero-distance twins and their untouched sources."""
import sys, io, contextlib, json, numpy as np
sys.argv = ['mix_an.py', 'LABS/first_painters/data/obs_dev/mix_dev3.rows.json']
src = open('LABS/first_painters/code/mix_an.py').read(); pre = src[:src.index('# ---------------- 1. pi_blank')]
Z = json.load(open('LABS/first_painters/data/obs_dev/mix_twin0_dev3.rows.json'))['rows']
pre = pre.replace("R = D['rows'];", "R = D['rows'] + Z;"); exec(pre)
rg = np.random.default_rng(7)
def Tst(x, y): o = np.percentile(y, np.arange(20, 81, 2)); return min((np.mean(x <= t) / np.mean(y <= t)) for t in o)
for st in ('faint', 'mid'):
    bl = BL[st]; y = np.array([r['s'] for r in bl]); by = {}
    for r in bl: by.setdefault((r['unit'], r['ci']), []).append(r['s'])
    L = K('real', st, True); us = sorted({r['unit'] for r in L}); uc = {u: [by[(r['unit'], r['ci'])] for r in L if r['unit'] == u] for u in us}; T0 = Tst(np.array([r['s'] for r in L]), y); res = {}
    for pi in np.arange(.05, 1.001, .05):
        t = []
        for _ in range(600): t.append(Tst(np.concatenate([[v[rg.integers(len(v))] for v in uc[u]] if b else [1e9] * len(uc[u]) for u, b in zip(us, rg.random(len(us)) < pi)]), y))
        res[round(float(pi), 2)] = (np.mean(np.array(t) <= T0), np.median(t))
    ul = max([p for p, v in res.items() if v[0] >= .05], default=0); print(f'{st}: real T {T0:.2f}; 95 % upper limit on blank-like unit share {ul:.2f}; median T at pi .25 {res[.25][1]:.2f}, at pi 1 {res[1.0][1]:.2f}')
for st in M.BINS:
    bl = BL[st]; a = {k: auc(K(k, st), bl) for k in ('ink', 'twin', 'twin0', 'twinsrc')}; tu = {r['unit'] for r in K('twin', st)}; a['ink'] = auc([r for r in K('ink', st) if r['unit'] in tu], bl); print(st, {k: (len(K(k, st)), round(float(v[0]), 3), ci(v[1])) for k, v in a.items()})
    for p, q in (('ink', 'twin'), ('twin', 'twinsrc'), ('twin0', 'twinsrc')): print(f'   {p} - {q}: {a[p][0] - a[q][0]:+.3f} {ci(a[p][1] - a[q][1])}')
