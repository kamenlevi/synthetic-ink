"""
 (R1) the 8 blank crops of every batch (slots 8..15, crops and labels) are BYTE-IDENTICAL to MB's, batches 0..19;
 (R2) every RH real-ink crop comes from a window in half(src) (1 600 draws: batches 0..199 x 8 slots, the pool's own streams); MB's share from those windows printed beside;
 (R3) train3arms13 is train3arms11 plus RH: arm X's swap pool byte-identical on 20 pairs; printed: |src|, |half|, their segments (places), and the real-ink letters per strength class in each.
"""
import sys, json, argparse, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms13 as Q, train3arms11 as Q1
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'out')]; a = p.parse_args(); s = int(a.seed)
Q1.A.md5f(Q1.__file__) == 'd4d7d2b9e2077f847cca05e7dde03d25' or sys.exit('not train3arms11 d4d7d2b9')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); ts = Q.M.ts(a.cell, s); hf = Q.half(src)
mb = Q.T3.pool('RP', a2, px, D, TU, W, a.cell, s, src, None); rh = Q.pool('RH', a2, px, D, TU, W, a.cell, s, src, None)
r1 = True
for k in range(20):
    (XM, YM), (XR, YR) = mb.at(k), rh.at(k); r1 &= all(np.array_equal(XM[q], XR[q]) and np.array_equal(YM[q], YR[q]) for q in range(8, 16))
print(f'(R1) blank slots 8..15 byte-identical to MB at batches 0..19: {r1}', flush=True)
hs = set(hf); WR, WM = [], []
for k in range(200):
    for j in range(8):
        WR.append(rh.one(np.random.default_rng([ts, 8484, k, j]))[3][0]); WM.append(mb.one(np.random.default_rng([ts, 8484, k, j]))[3][0])
r2 = all(w in hs for w in WR); print(f'(R2) RH real-ink crops from half(src): {sum(w in hs for w in WR)} / {len(WR)}: {r2}; MB beside: {sum(w in hs for w in WM)} / {len(WM)} from those windows; RH distinct windows {len(set(WR))}, MB {len(set(WM))}', flush=True)
Q.MODE = Q1.MODE = 'X'; Q.LOG = Q1.LOG = None
U = [Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, ts).duo(np.random.default_rng([ts, 8686, k, 0]))[:4] for k in range(20)]
U1 = [Q1.swapped(Q1.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, ts).duo(np.random.default_rng([ts, 8686, k, 0]))[:4] for k in range(20)]
r3 = all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(U, U1)); print(f'(R3) arm X unchanged vs train3arms11 on 20 pairs: {r3}', flush=True)
seg = lambda L: sorted({D.seg[n] for n in L}); ixs = {n: i for i, n in enumerate(mb.w)}
cnt = lambda P, keep: [sum(1 for q in L if mb.w[q[0]] in keep) for L in P.ink]
print(f'  src {len(src)} windows on {len(seg(src))} segments; half {len(hf)} windows on {len(seg(hf))} segments; real-ink letters per class (faint, mid, strong): all {cnt(mb, set(src))}, half {cnt(rh, hs)}', flush=True)
print('ALL RH CHECKS PASS' if r1 and r2 and r3 else 'RH CHECK MISS', flush=True)
json.dump(dict(r1=bool(r1), r2=bool(r2), r3=bool(r3), src=list(src), half=hf, code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
