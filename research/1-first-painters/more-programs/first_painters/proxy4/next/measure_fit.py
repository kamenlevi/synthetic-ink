"""(192) 2 step 2: P(fit | partner area quintile) for FE2's partner placement, on seed 511's TRAINING draws (300 pairs), at the step-1 code: every faint partner that reaches placement is logged
(its K area, whether it was placed). Quintile edges = the faint store's K areas (all bin-0 items) at 20 / 40 / 60 / 80 %. Prints the edges, P per quintile and 1 / P; the painter lab pins them in train3arms12.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
ar = np.array([int((np.asarray(ink.lab[int(i)]) == 1).sum()) for i in ink.by[0]]); E = [float(np.quantile(ar, q)) for q in (.2, .4, .6, .8)]
Q.F_FE2, Q.CTX_Q, Q.FIT, Q.MODE, Q.LOG = 1.0, Q.CTX_T, [], 'FE2', None; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
A_ = np.array([x for x, _ in Q.FIT]); O_ = np.array([o for _, o in Q.FIT]); qi = np.searchsorted(E, A_, 'right'); P = [float(O_[qi == q].mean()) if (qi == q).any() else float('nan') for q in range(5)]; N = [int((qi == q).sum()) for q in range(5)]
print('quintile edges (faint store K area):', [round(e, 1) for e in E]); print('partners logged per quintile:', N); print('P(fit | quintile):', [round(x, 4) for x in P]); print('1 / P:', [round(1 / x, 4) for x in P])
json.dump(dict(edges=E, n=N, p=P, code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
