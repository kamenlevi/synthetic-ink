"""(197) FE3's level: on seed 511's training draws (300 pairs = 600 views, the gate's streams rng([seed, 8686, k, 0])), train3arms15's FE3 mode at F_FE3 = 1, no neighbours (they paint outside K, so the
K-only profile is unchanged): the E4-aligned profile depth() (gate_febasics ebeee951's, basics 9ab417d2 re-typed: log mean over K of rendered - bare at s4 + o), its view-mean sum over o = -1..+2,
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms15 as Q; Q.F_FE3 = 1.0
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
OFFS = np.arange(-3, 9); ERODE, MINPX = 4, 20
def lm(X, z, R): return float(np.log(max(np.asarray(X[z], np.float64)[R].mean(), 1e-6)))
def depth(X, Ref, K, r):
    out = np.full(len(OFFS), np.nan)
    for j, o in enumerate(OFFS):
        z = r + o
        if 0 <= z < X.shape[0]: out[j] = lm(X, z, K) - lm(Ref, z, K)
    return out
def core(K): K = np.asarray(K, bool); return cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] > ERODE
def dose(X, Ref, C, r): zs = [z for z in (r + 1, r + 2) if 0 <= z < X.shape[0]]; return float(np.mean([lm(X, z, C) - lm(Ref, z, C) for z in zs])) if zs and C.sum() >= MINPX else np.nan
Q.CTX_Q = Q.CTX_T; Q.MODE = 'FE3'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
DP, DS, AR, NS = [], [], [], 0
for e in Q.LOG:
    B = np.asarray(e['B'], np.float64)
    for K, u, s_ in ((e['Ka'], e['ua'], e['s']), (e['Kb'], e['ub'], e['sb'])):
        AR.append(float(np.asarray(K).sum()))
        if s_ < 0: NS += 1; continue
        Rf = np.asarray(u, np.float64); DP.append(depth(Rf, B, np.asarray(K, bool), int(s_))); DS.append(dose(Rf, B, core(K), int(s_)))
dp = np.nanmean(np.array(DP), 0); I = list(OFFS); sm = float(sum(dp[I.index(o)] for o in (-1, 0, 1, 2)))
O = dict(profile=dp.tolist(), sum_m1_p2=sm, f=.256 / sm, f_2dp=round(.256 / sm, 2), dose_F1=float(np.nanmean(DS)), views=len(DP), not_painted=NS, area=float(np.mean(AR)), code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__)))
print('profile o=-3..+8 at F 1:', ' '.join(f'{v:+.4f}' for v in dp)); [print(f'{k_}: {v}') for k_, v in O.items() if k_ != 'profile']; json.dump(O, open(a.out, 'w'), indent=1)
