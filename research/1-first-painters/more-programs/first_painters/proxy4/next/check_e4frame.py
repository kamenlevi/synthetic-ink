"""the checker's FE3 build check (a), 23:49: on seed 511's training draws (300 pairs = 600 views, rng([seed, 8686, k, 0])), round(E4) with the ring on the training pool's label 0 (train3arms15's s4_of)
against round(E4) with the ring on the pack's label map == 0 (cg5.Pack(pack, 0, 'train').lab, lab depth's frame); same volume, K and tile. Prints the agreement share (>= .95 keeps the pool's label).
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms15 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split)); P = cg5.Pack(a.pack, 0, 'train'); NI = {nm: k for k, nm in enumerate(P.names)}
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
R = []; F0 = Q.s4_of
def s4w(sw, w, ty, tx, i, key):
    out = F0(sw, w, ty, tx, i, key); j, dy, dx = (int(q) for q in key); V = sw.v[w]; L = np.asarray(P.lab[NI[sw.w[w]]]); L.shape == V.shape[1:] or sys.exit(f'pack label shape {L.shape} vs volume {V.shape}'); ok = L == 0
    for (sp, _), Kt in zip(out, (np.asarray(sw.ink_.lab[i]) == 1, Q._mv(np.asarray(sw.ink_.lab[j]) == 1, dy, dx, False))):
        pp, k = Q.pk_of(Kt, ty, tx); e = Q.e4(V, ok, pp, k) if pp is not None else None; R.append((sp, int(np.rint(e)) if e is not None else -1))
    return out
Q.s4_of = s4w; Q.CTX_Q = Q.CTX_T; Q.F_FE3 = Q.F_FE3 or 1.0; Q.MODE = 'FE3'; Q.LOG = None; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
A_ = np.array(R); ag = float((A_[:, 0] == A_[:, 1]).mean()); d = A_[:, 0] - A_[:, 1]
O = dict(views=len(R), agree=ag, within1=float((np.abs(d) <= 1).mean()), mean_diff=float(d.mean()), pool_unpainted=int((A_[:, 0] < 0).sum()), pack_unpainted=int((A_[:, 1] < 0).sum()), code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__)))
[print(f'{k_}: {v}') for k_, v in O.items()]; json.dump(O, open(a.out, 'w'), indent=1)
