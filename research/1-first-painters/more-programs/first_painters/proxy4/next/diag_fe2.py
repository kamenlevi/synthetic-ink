"""DIAGNOSTIC for FE2's size and level (seed 511 training draws, never the gate's seed 512; report-only): (1) the K area (ink.lab == 1) and strength k = MX's letter strength / KREF_H of
(a) every faint-bin store item, (b) 600 unconditioned faint draws (ink.use, CM_FE2), (c) 600 unconditioned all-bin draws (px.CMIX), (d) the letters FE2's pair draw ACCEPTS (300 pairs = 600 letters);
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q; Q.F_FE2 = 1.0      # (192) 1: f is measured at F 1
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('diagnostics on seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); area = lambda i: int((np.asarray(ink.lab[i]) == 1).sum())
def kof(i, e): m = un(ink.M, i); return float(np.asarray(e, np.float64).reshape(px.NL, -1).sum(0).mean()) / Q.KREF_H if m.any() else np.nan
st = lambda v: f'mean {np.nanmean(v):.3f} median {np.nanmedian(v):.3f} n {len(v)}'
O = {}; fa = [area(int(i)) for i in ink.by[0]]; O['store_faint_area'] = st(fa)
for nm, cm in (('draw_faint', Q.CM_FE2), ('draw_all', px.CMIX)):
    r = np.random.default_rng([s, 4242, len(nm)]); A_, K_ = [], []
    for _ in range(600): i, e, _, _ = ink.use(r, False, cm); A_.append(area(i)); K_.append(kof(i, e))
    O[nm + '_area'], O[nm + '_k'] = st(A_), st(K_)
Q.CTX_Q = Q.CTX_T; Q.MODE = 'FE2'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
AA = [float(e['Ka'].sum()) for e in Q.LOG]; AB = [float(e['Kb'].sum()) for e in Q.LOG]; O['accepted_area_a'], O['accepted_area_b'] = st(AA), st(AB)
KA = []
for e in Q.LOG:
    m = e['ma']; KA.append(float(np.asarray(e['Ea'], np.float64)[:, m].sum(0).mean()))
H = []
for e in Q.LOG:
    for K in (e['Ka'], e['Kb']): oth = ((e['box'] > 0) & (e['box'] != 255)) & ~cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); H.append(bool((Q.canvas(K) & oth).any()))
def lm(X, z, R): return float(np.log(max(np.asarray(X[z], np.float64)[R].mean(), 1e-6)))      # basics.py 9ab417d2's lm / dose / CORE (din > 4), re-typed
def dose(X, Ref, C, r): zs = [z for z in (r + 1, r + 2) if 0 <= z < X.shape[0]]; return float(np.mean([lm(X, z, C) - lm(Ref, z, C) for z in zs])) if zs and C.sum() >= 20 else np.nan
DS = []
for e in Q.LOG:
    for K, u, s_ in ((e['Ka'], e['ua'], e['s']), (e['Kb'], e['ub'], e['sb'])):
        if s_ < 0: continue
        din = cv2.distanceTransform(np.pad(np.asarray(K, bool), 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; DS.append(dose(np.asarray(u, np.float64), np.asarray(e['B'], np.float64), din > 4, int(s_)))
O['dose_F1'] = st(DS); O['f'] = .110 / float(np.nanmean(DS)); O['f_2dp'] = round(O['f'], 2)
O['ctx_q'] = float(np.mean(H)); O['ctx_q_se'] = float(np.sqrt(O['ctx_q'] * (1 - O['ctx_q']) / len(H))); O['area_all_views'] = st(AA + AB); O['code'] = Q.A.md5f(Q.__file__)
for k_, v in O.items(): print(f'{k_}: {v}', flush=True)
json.dump(O, open(a.out, 'w'), indent=1)
