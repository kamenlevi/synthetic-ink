""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, learn3d as L, decoy as D; T3, A = L.T3, L.A; from types import SimpleNamespace as NS
cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); pack, split, root = sys.argv[1:4]; sp = json.load(open(split)); a = NS(pack=pack, split=split, ink=root, dry=True); c, s = '1A', 121; w = T3.world(a, px, a2, c, s, sp, True); sd = T3.M.ts(c, s); mk = lambda: L.pool0('S', a2, px, *w[:3], c, s, *w[3:]); ink = w[4]
p0 = L.swapped(mk(), ink, px, sd); B0 = [p0.at(k) for k in range(6)]; p1 = D.decoyed(mk(), ink, px, sd, None); B1 = [p1.at(k) for k in range(6)]; assert all((x == y).all() for q, z in zip(B0, B1) for x, y in zip(q, z)); print('size 0: 6 batches byte for byte as today')
for sdv in (.05, .1, .2):
    C = np.linalg.cholesky(sdv ** 2 * (.7 * np.ones((px.NL,) * 2) + .3 * np.eye(px.NL))); log = []; f0 = D.decoys
    def spy(r, ch, t, reg, sp_): o = f0(r, ch, t, reg, sp_); log.append((t, o, reg, sp_)); return o
    D.decoys = spy; p2 = D.decoyed(mk(), ink, px, sd, C); B2 = [p2.at(k) for k in range(12)]; D.decoys = f0; assert all((x[1] == y[1]).all() for x, y in zip(B0, B2)); pa, ba, dp, db, cl = [], [], [], [], []
    for t, o, reg, sc in log:
        Ka, Kb = reg[0][0] & ~reg[1][1], reg[1][0] & ~reg[0][1]; out = ~(reg[0][1] | reg[1][1] | reg[0][0] | reg[1][0]); assert all((x[:, out] == y[:, out]).all() for x, y in zip(t, o)); m = lambda x, k: x[:, k].astype(float).mean() / sc
        pa += [m(o[0], Ka) - m(o[1], Ka), m(o[1], Kb) - m(o[0], Kb)]; ba += [m(t[0], Ka) - m(t[1], Ka), m(t[1], Kb) - m(t[0], Kb)]; dp += [m(o[0], Ka) - m(t[0], Ka), m(o[1], Kb) - m(t[1], Kb)]; db += [m(o[1], Ka) - m(t[1], Ka), m(o[0], Kb) - m(t[0], Kb)]; e = lambda x, k: np.isin(x[:, k], (0, 255)).mean(); cl.append((e(o[0], Ka) - e(t[0], Ka) + e(o[1], Kb) - e(t[1], Kb), e(o[1], Ka) - e(t[1], Ka) + e(o[0], Kb) - e(t[0], Kb)))
    print(f'made-up sd {sdv}: labels equal, nothing changed outside the halos; {len(log)} pairs; decoy sd on painted / bare regions {np.std(dp):.3f} / {np.std(db):.3f}; painted minus bare twin brighter in {np.mean(np.array(ba) > 0):.0%} today, {np.mean(np.array(pa) > 0):.0%} with decoys (paint mean {np.mean(ba):+.3f}); newly clipped px painted {np.mean([q[0] for q in cl]) / 2:.3%}, bare {np.mean([q[1] for q in cl]) / 2:.3%}')
print('ALL OK')
