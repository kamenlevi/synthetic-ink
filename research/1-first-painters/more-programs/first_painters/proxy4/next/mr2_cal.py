"""
WHAT: gains G_FINE[o], G_MIDDLE[o] (o = the profile's offsets) such that, on MR2's own training draws (train3arms5 mode M2, MX's letters, seed 511, N pairs, cell 0B, every view with
  its own training k = MX strength / KREF_2), the LETTER-AVERAGED band log ratio per layer (gate_mr2's measure: .5 log mean(band(rendered)^2) / mean(band(host)^2) over the eroded core,
  place-weighted as gate_mr2's pm) equals the target T (T_W, or T_W' for the meter's cross-fit) within .002 per band-layer, and within gate (c)'s tolerance (10 % of |T|, or .01) after
  rounding to 4 places. KREF_2 (brightness) is refitted alongside, by gate_mr2's own bisection rule (mean rise / profile over layers with profile >= .02 = 1), each round.
HOW: one shared function, mr2paint.delta (the file lab bench imports). Layers are independent (all operators are 2-D per layer), so each Newton round perturbs every layer at once:
  3 renders per round ((a_F, a_M), (+.02, 0), (0, +.02)), a 2 x 2 solve per layer from the finite differences, up to 8 rounds. Start: (152)'s gains for T_W, 1 for T_W'.
  Draws: gate_mr2's draw(); hosts = the rendered views (>= 150 asserted), skipped layers counted per (150).
"""
import sys, os, json, argparse, hashlib, numpy as np, cv2; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import train3arms5 as Q, train3arms2 as Q2, mr2paint as P2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; p.add_argument('--prime', action='store_true'); a = p.parse_args()
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); os.path.exists(a.out) and sys.exit('REFUSED: the gains file exists (never refitted)')
RWF, TWF, GNF = 'LABS/mr/out/RW.npz', 'LABS/mr/out/TW.npz', 'LABS/mr/out/MR2_GAINS.npz'
(md5f(RWF), md5f(TWF), md5f(GNF)) == ('ad299587fc9505a282c3ba544493933d', '9b0f1737e4702d0da2dc2fd76629258a', 'd85bb03fa7e48819c53e09933babc9c6') or sys.exit('REFUSED: R_W / T_W / (152) gains not at their pinned md5s')
rw, tw, gn = np.load(RWF, allow_pickle=False), np.load(TWF, allow_pickle=False), np.load(GNF, allow_pickle=False)
if a.prime: OFFS = [int(x) for x in rw['offsp']]; PROF = np.asarray(rw['rwp'], np.float64); TGT = np.asarray(tw['twp'], np.float64); A0 = np.zeros((2, len(OFFS)))
else: OFFS = [int(x) for x in rw['offs']]; PROF = np.asarray(rw['rw'], np.float64); TGT = np.asarray(tw['tw'], np.float64); A0 = np.stack([np.asarray(gn['G_FINE']), np.asarray(gn['G_MIDDLE'])]) - 1
[int(x) for x in (tw['offsp'] if a.prime else tw['offs'])] == OFFS or sys.exit('REFUSED: T and the profile have other offsets'); L_ = len(OFFS); DEC = [d for d in range(L_) if PROF[d] >= .02]
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split)); s, n = int(a.seed), int(a.n)
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
Q.KREF_2 = 21.76462847309013      # only so that draw() can render; every measurement below re-renders from MX's own changes (Ea0 / Eb0) with the fitted KREF_2
Q.MODE = 'M2'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for i in range(n): pl.duo(np.random.default_rng([seed, 8686, i, 0]))
core4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); V = []
for e in Q.LOG:
    for E0, m, o, sv in ((e['Ea0'], e['ma'], e['mb'], e['s']), (e['Eb0'], e['mb'], e['ma'], e['sb'])):
        lab = e['K'] if m is e['ma'] else m; core = cv2.erode((lab & m & ~o).astype(np.uint8), core4).astype(bool)
        if core.sum() < 40 or sv < 0: continue
        V.append((comp[e['w']], np.asarray(e['B'], np.float64), m, sv, float(np.asarray(E0, np.float64)[:, m].sum(0).mean()), core))
len(V) >= 150 or sys.exit(f'REFUSED: only {len(V)} hosts (>= 150 needed)')
pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})]))
band = lambda x, b_: (x - cv2.GaussianBlur(x, (0, 0), 1.2)) if b_ == 0 else (cv2.GaussianBlur(x, (0, 0), 1.2) - cv2.GaussianBlur(x, (0, 0), 3.31))
HB = [[[None if not 0 <= sv + OFFS[0] + d <= 16 else float((band(B[sv + OFFS[0] + d], b_)[core] ** 2).mean()) for d in range(L_)] for b_ in (0, 1)] for (pl_, B, m, sv, es, core) in V]
def measure(A, kref):
    """-> rise per layer (place mean), band log ratios (2, L) (place mean), with gains 1 + A and KREF kref"""
    R, LB = {}, {}
    for (pl_, B, m, sv, es, core), hb in zip(V, HB):
        Dl, _ = P2.delta(B, m, sv, es / kref, PROF, OFFS[0], 1 + A[0], 1 + A[1]); x1 = np.clip(np.rint(B + Dl), 0, 255)
        for d in range(L_):
            z = sv + OFFS[0] + d
            if not 0 <= z <= 16: continue
            R.setdefault(d, []).append((pl_, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
            for b_ in (0, 1): LB.setdefault((b_, d), []).append((pl_, .5 * float(np.log((band(x1[z], b_)[core] ** 2).mean() / max(hb[b_][d], 1e-12)))))
    return np.array([pm(R[d]) for d in range(L_)]), np.array([[pm(LB[(b_, d)]) for d in range(L_)] for b_ in (0, 1)])
def fitk(A, kref):
    f = lambda kr: float((measure(A, kr)[0][DEC] / PROF[DEC]).mean()); lo, hi = np.log(kref / 2), np.log(kref * 2); f(np.exp(lo)) > 1 > f(np.exp(hi)) or sys.exit('REFUSED: KREF_2 not bracketed')
    for _ in range(40):
        md = (lo + hi) / 2; fm = f(np.exp(md))
        if abs(fm - 1) < .0005: break
        lo, hi = (md, hi) if fm > 1 else (lo, md)
    return float(np.exp(md))
ok = lambda l, T: abs(l - T) <= (.1 * abs(T) if abs(T) >= .1 else .01); A, kref, h = A0.copy(), Q.KREF_2, .02
for rd in range(8):
    kref = fitk(A, kref); r0, l0 = measure(A, kref); _, lf = measure(A + [[h], [0]], kref); _, lm = measure(A + [[0], [h]], kref); err = l0 - TGT
    print(f'round {rd}: KREF_2 {kref:.4f}; max |l - T| {np.abs(err).max():.4f}; FINE {np.round(l0[0], 4).tolist()}; MIDDLE {np.round(l0[1], 4).tolist()}', flush=True)
    if np.abs(err).max() < .002: break
    for d in range(L_):
        J = np.array([[lf[0, d] - l0[0, d], lm[0, d] - l0[0, d]], [lf[1, d] - l0[1, d], lm[1, d] - l0[1, d]]]) / h; A[:, d] -= np.linalg.solve(J, err[:, d])
G = np.round(1 + A, 4); kref = fitk(G - 1, kref); rf, lfin = measure(G - 1, kref); bok = [[ok(lfin[b_, d], TGT[b_, d]) for d in range(L_)] for b_ in (0, 1)]; rok = [ok(rf[d], PROF[d]) for d in range(L_)]
print(f'PINNED (4 places): G_FINE {G[0].tolist()}\n  G_MIDDLE {G[1].tolist()}\n  KREF_2 {kref:.6f}; band log ratios FINE {np.round(lfin[0], 4).tolist()} MIDDLE {np.round(lfin[1], 4).tolist()} against T {np.round(TGT, 4).tolist()}; '
      f'within tolerance: FINE {sum(bok[0])}/{L_}, MIDDLE {sum(bok[1])}/{L_}; brightness rise within tolerance {sum(rok)}/{L_}; hosts {len(V)} on {len({v[0] for v in V})} places')
all(bok[0]) and all(bok[1]) or sys.exit('NOT PINNED: a band-layer is outside tolerance at the rounded gains')
meta = dict(code=md5f(os.path.abspath(__file__)), mr2paint=md5f(P2.__file__), train3arms5=md5f(Q.__file__), filed='153 e70f338b', rw='ad299587', tw='9b0f1737', start='152 d85bb03f' if not a.prime else 'ones', prime=a.prime, cell=a.cell, seed=s, n=n, hosts=len(V), places=len({v[0] for v in V}), kref2=kref, dose='linear 1 + k (G - 1)')
np.savez(a.out + '.tmp.npz', offs=np.array(OFFS), G_FINE=G[0], G_MIDDLE=G[1], prof=PROF, target=TGT, measured=lfin, rise=rf, KREF_2=kref, meta=json.dumps(meta)); os.replace(a.out + '.tmp.npz', a.out); print('SAVED', a.out, md5f(a.out))
