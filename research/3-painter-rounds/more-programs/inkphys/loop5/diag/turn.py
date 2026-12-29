"""lab inkphys loop5/diag/turn.py: which of the 110 features change when a real letter is turned by 90 or by 180 degrees? Even places, no classifier, no score. feats() as in feat.py, unbalanced masks."""
import sys, os; sys.path.insert(0, 'LABS/inkphys/loop5'); import feat as FE; from common import *; D1, D2 = FE.D1, FE.D2; one = np.ones((96, 96), bool); ZW = FE.winframe()
def row(X, K, b, o, zw):
    K = D1.own_comp(K); zo = D2.zc_crop(X, K, b, o, one); r = []
    for z in (zo, zw):
        f = D2.feats(X, K, b, o, one, z, zo)
        if f is None: return None
        r.append({k: v for k, v in f.items() if k not in D2.DESCRIPTIVE_ONLY} | FE.outline(K))
    return r
for h in ('P4A', 'P4B'):
    D = dict(np.load(f'{HERE}/crops/REAL_{h}_LOOP.npz')); ix = np.random.default_rng(4).choice(len(D['X']), 150, replace=False); R = {0: [], 1: [], 2: []}
    for i in ix:
        q = {t: row(*(np.ascontiguousarray(np.rot90(D[k][i], t, (-2, -1))) for k in ('X', 'K', 'bare', 'other')), ZW[str(D['win'][i])]) for t in (0, 1, 2)}
        if all(q.values()): [R[t].append(q[t]) for t in q]
    nm = list(R[0][0][0]); F = {t: np.array([[[f[k] for k in nm] for f in r] for r in R[t]]) for t in R}; sd = np.nanstd(F[0], 0) + 1e-9
    for t, w in ((1, 90), (2, 180)):
        d = (F[t] - F[0]) / sd; mv = np.nanmean(np.abs(d), 0); sh = np.nanmean(d, 0)
        for j, fr in enumerate(('crop', 'window')): o = np.argsort(-mv[j]); print(h, fr, f'turned {w}: {len(R[0])} letters, features that move by more than .02 sd on average: {(mv[j] > .02).sum()} of {len(nm)}; largest (mean size of the move; mean shift, in sd):', ', '.join(f'{nm[k]} {mv[j][k]:.2f} ({sh[j][k]:+.2f})' for k in o[:5]))
