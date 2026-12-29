"""
 
 (X2) XH: slots 0..11 byte-identical to RH; slots 12..15 are FE2 swap views (not RH's blanks; the FE2 paint: |X - B| > 0 inside the swap's label); batches 0..19.
 (X3) RQ: blank slots 8..15 byte-identical to MB; every real-ink crop from quarter(src) (1 600 draws); |quarter| windows / segments and real-ink letters per class printed.
 (X4) XQ: slots 0..11 byte-identical to RQ; slots 12..15 FE2 swap views, as (X2).
 (X5) FE2 unchanged: train3arms14's FE2 swap pool (MODE FE2) byte-identical to train3arms12 8ad0b2f6's on 20 pairs; arm X too.
"""
import sys, json, argparse, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms14 as Q, train3arms13 as Q3, train3arms12 as Q2
Q3.A.md5f(Q3.__file__) == 'f7ac8345b61f46443f4960888ac7ea2a' or sys.exit('not train3arms13 f7ac8345'); Q2.A.md5f(Q2.__file__) == '8ad0b2f66cb35df23414d65e950b3c7f' or sys.exit('not train3arms12 8ad0b2f6')
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'out')]; a = p.parse_args(); s = int(a.seed)
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); ts = Q.M.ts(a.cell, s)
eq = lambda A_, B_, qs: all(np.array_equal(A_[0][q], B_[0][q]) and np.array_equal(A_[1][q], B_[1][q]) for q in qs)
mb = Q.T3.pool('RP', a2, px, D, TU, W, a.cell, s, src, None); rh = Q.pool('RH', a2, px, D, TU, W, a.cell, s, src, ink); rh3 = Q3.pool('RH', a2, px, D, TU, W, a.cell, s, src, None)
x1 = all(eq(rh.at(k), rh3.at(k), range(16)) for k in range(20)); print(f'(X1) RH (train3arms14) byte-identical to train3arms13 RH, all 16 slots, batches 0..19: {x1}', flush=True)
def mixcheck(tag, base, arm):
    x = Q.pool(arm, a2, px, D, TU, W, a.cell, s, src, ink); ok, sw, nd = True, 0, 0
    for k in range(20):
        B_, X_ = base.at(k), x.at(k); ok &= eq(B_, X_, range(12))
        for q in range(12, 16): sw += int(not np.array_equal(B_[0][q], X_[0][q])); nd += int((X_[1][q] == 1).sum() > 0)
    r = ok and sw == 80; print(f'({tag}) {arm}: slots 0..11 byte-identical to its base: {ok}; slots 12..15 replaced {sw} / 80; of them with ink label {nd} / 80: {r}', flush=True); return r
x2 = mixcheck('X2', rh, 'XH')
rq = Q.pool('RQ', a2, px, D, TU, W, a.cell, s, src, ink); qt = set(Q.quarter(src)); x3a = all(eq(mb.at(k), rq.at(k), range(8, 16)) for k in range(20)); WR = []
for k in range(200):
    for j in range(8): WR.append(rq.one(np.random.default_rng([ts, 8484, k, j]))[3][0])
x3 = x3a and all(w in qt for w in WR); seg = lambda L: sorted({D.seg[n] for n in L}); cnt = lambda P, keep: [sum(1 for q in L if mb.w[q[0]] in keep) for L in P.ink]
print(f'(X3) RQ: blanks byte-identical to MB {x3a}; real-ink crops from quarter(src) {sum(w in qt for w in WR)} / {len(WR)}: {x3}; quarter {len(qt)} windows on {len(seg(qt))} segments; real-ink letters per class (faint, mid, strong): quarter {cnt(rq, qt)}, all {cnt(mb, set(src))}', flush=True)
x4 = mixcheck('X4', rq, 'XQ')
def sw(QQ, md): QQ.MODE, QQ.LOG = md, None; return [QQ.swapped(QQ.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, ts).duo(np.random.default_rng([ts, 8686, k, 0]))[:4] for k in range(20)]
x5 = all(all(all(np.array_equal(u_, v_) for u_, v_ in zip(u, v)) for u, v in zip(sw(Q, md), sw(Q2, md))) for md in ('FE2', 'X')); print(f'(X5) FE2 and X swap pools byte-identical to train3arms12 on 20 pairs: {x5}', flush=True)
ok = x1 and x2 and x3 and x4 and x5; print('ALL MIX-HALF / DS-QUARTER CHECKS PASS' if ok else 'CHECK MISS', flush=True)
json.dump(dict(x1=bool(x1), x2=bool(x2), x3=bool(x3), x4=bool(x4), x5=bool(x5), quarter=sorted(qt), code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
