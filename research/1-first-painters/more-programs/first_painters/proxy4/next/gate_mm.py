"""GATES FOR ARM MM, MM-BETA FORM (DRAFT; the test rulesb54420b section 2, (145) 57974add): rendered pairs of train3arms3.py on its own training hosts, the pool's own draws (rng [seed, 8686, k, 0]), as gate_arms2.py draws them. Printed before any training.
--fit ((145)): KREF and BETA, reader-free, on this sample, jointly in 4 rounds: KREF scaled so that gate 1's mean over the 4 layers of rise / R_Z is 1 (gate 1's own weighting: places, letter cores); BETA by bisection on [0, 2] so that gate 2's pooled h ratio equals 1.079; each candidate rendered by train3arms3.mm itself on MX's logged draws (the exact MM-beta change). Both are then written into train3arms3.py and pinned.
KREF: with MODE MX, the mean over letters of the letter-mean summed change of MX's paint inside its mask (view a's e at ma, view b's E at mb). Written into train3arms3.py before filing; here --kref measures it.
Per letter view (a: letter i at ma; b: the moved partner at mb), core = (letter label & its mask & not the other mask) eroded 4 px (TRATIO's core), at least 40 px; s = round(mean height over the mask), as MM uses.
GATE 1 RISE (decides): per layer d = 1..4, the rendered rise (x' - x) / x at s+d in the core, mean over places of the place means; within 10 % of real faint ink's R_Z[d].
GATE 2 h RATIO (decides): TRATIO's operator h = x - G1.2 x per layer (sigma 1.2 px); l = 1/2 log mean(h(x')^2) - 1/2 log mean(h(x)^2) over the core at s+1..s+4; ratio = exp(mean over places); |log ratio - log 1.079| <= .1 log 1.079 (TR2 (i)'s 1.079 [1.018, 1.134]).
GATE 3 OUTSIDE (decides): every rendered px outside the two masks equals the host, byte for byte, in every pair.
GATE 4 MX UNCHANGED (decides): with MODE X, train3arms3 renders exactly what train3arms2 65507e89 renders, on the same draws.
PRINTED BESIDE: mean k and its spread, share of core px clipped at 255, letters with s + d past layer 16, places and letters counted.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms3 as Q, train3arms2 as Q2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; p.add_argument('--fit', action='store_true'); p.add_argument('--kref-value', type=float); p.add_argument('--beta-value', type=float); a = p.parse_args(); s, n = int(a.seed), int(a.n)
Q2.A.md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' or sys.exit('not train3arms2 65507e89'); cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})])); REAL_RZ, REAL_H = np.array(Q.R_Z), 1.079; FIT_SEED = 511; DRY = a.kref_value is not None
(s == FIT_SEED) == a.fit or DRY or sys.exit(f'REFUSED: --fit runs on seed {FIT_SEED} only, and the deciding gates on another seed'); IDS = dict(cell=a.cell, seed=s, n=n, manifest=Q.A.md5f(f'{a.pack}/MANIFEST_V5.json'), split=Q.A.md5f(a.split), ink=Q.A.md5f(f'{a.ink}/MANIFEST_V5.json') if os.path.exists(f'{a.ink}/MANIFEST_V5.json') else a.ink); core4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
def draw(mod, mode):
    mod.MODE = mode; mod.LOG = []; pl = mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); V = []
    for k in range(n): V.append(pl.duo(np.random.default_rng([seed, 8686, k, 0]))[:2])
    return list(mod.LOG), V
LX, VX = draw(Q, 'X'); sums = [float(np.asarray(E, float)[:, m].sum(0).mean()) for e in LX for E, m in ((e['Ea'], e['ma']), (e['Eb'], e['mb'])) if m.any()]; kref = float(np.mean(sums)); print(f'{n} pairs; MX letter-mean summed change: mean {kref:.4f} (KREF), median {np.median(sums):.4f}, {len(sums)} letter views', flush=True)
def views(L, rend):
    """-> (place, B, rendered, core, s) per letter view; rend(e, which) gives the rendered stack"""
    out = []
    for e in L:
        B = np.asarray(e['B'], np.float64)
        for wh, m, o in (('a', e['ma'], e['mb']), ('b', e['mb'], e['ma'])):
            lab = e['K'] if wh == 'a' else m; core = cv2.erode((lab & m & ~o).astype(np.uint8), core4).astype(bool)
            if core.sum() < 40 or not m.any(): continue
            out.append((comp[e['w']], B, rend(e, wh), core, int(np.rint(Q.height(e['B'])[m].mean()))))
    return out
def hstat(V):
    H_, R_, past = [], {}, 0
    for pl, B, x1, core, sv in V:
        zz = [sv + d for d in (1, 2, 3, 4)]
        if max(zz) > 16 or min(zz) < 0: past += 1; continue
        for d, z in enumerate(zz): R_.setdefault(d, []).append((pl, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
        hb = np.stack([B[z] - cv2.GaussianBlur(B[z].astype(np.float32), (0, 0), 1.2) for z in zz]); hx = np.stack([x1[z] - cv2.GaussianBlur(x1[z].astype(np.float32), (0, 0), 1.2) for z in zz]); H_.append((pl, .5 * np.log((hx[:, core] ** 2).mean() / max((hb[:, core] ** 2).mean(), 1e-12))))
    return H_, R_, past
if a.fit:
    Q.KREF = kref; rend = lambda e, wh: np.clip(np.rint(np.asarray(e['B'], np.float64) + Q.mm(e['B'], e['Ea'] if wh == 'a' else e['Eb'], e['ma'] if wh == 'a' else e['mb'])), 0, 255)
    def ratio(b): Q.BETA = b; return float(np.exp(pm(hstat(views(LX, rend))[0])))
    def fitb():
        lo, hi = 0., 2.; rl, rh = ratio(lo), ratio(hi); (rl - REAL_H) * (rh - REAL_H) < 0 or sys.exit(f'1.079 is not between {rl:.4f} and {rh:.4f}')
        for _ in range(30):
            mid = (lo + hi) / 2; rm = ratio(mid)
            if (rm - REAL_H) * (rl - REAL_H) > 0: lo, rl = mid, rm
            else: hi = mid
        return (lo + hi) / 2
    beta = fitb()
    for rd in range(4):
        Q.BETA = beta; _, R_, _ = hstat(views(LX, rend)); rr = np.array([pm(R_[d]) for d in range(4)]) / REAL_RZ; Q.KREF = kref = kref * float(rr.mean()); beta = fitb(); print(f'round {rd}: rise / R_Z before {np.round(rr, 4).tolist()} -> KREF {kref:.4f}, BETA {beta:.4f}', flush=True)
    Q.BETA = beta; _, R_, _ = hstat(views(LX, rend)); ra = np.array([pm(R_[d]) for d in range(4)]) / REAL_RZ; print('rise / R_Z after:', np.round(ra, 4).tolist()); abs(ra.mean() - 1) < .002 or sys.exit(f'the fit did not converge: mean rise / R_Z {ra.mean():.4f}'); rb = ratio(beta); print(f'FIT: KREF {kref!r}, BETA {beta!r} (h ratio {rb:.5f}), on {n} pairs, cell {a.cell}, seed {s}'); json.dump(dict(kref=kref, beta=beta, h_ratio=rb, **IDS, code=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1); sys.exit(0)
if Q.KREF is None or Q.BETA is None:
    a.kref_value and a.beta_value is not None or sys.exit('KREF / BETA are not written into train3arms3.py'); print('DRY: KREF and BETA from the command line, MEANS NOTHING', a.kref_value, a.beta_value); Q.KREF, Q.BETA = a.kref_value, a.beta_value
L2, V2 = draw(Q2, 'X'); g4 = all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(VX, V2)); print('GATE 4 MX UNCHANGED (train3arms3 X = train3arms2 X, rendered views):', g4, flush=True)
LM, VM = draw(Q, 'MM'); g3 = True; R, Hh, K, clip, past = {}, [], [], [], 0
for e in LM:
    B = np.asarray(e['B'], np.float64); out = ~(e['ma'] | e['mb'])
    for E, m, o, sv in ((e['Ea'], e['ma'], e['mb'], e['s']), (e['Eb'], e['mb'], e['ma'], e['sb'])):
        x1 = np.clip(np.rint(B + E), 0, 255); g3 &= bool((x1[:, out] == B[:, out]).all())
        lab = e['K'] if m is e['ma'] else m; core = cv2.erode((lab & m & ~o).astype(np.uint8), core4).astype(bool)
        if core.sum() < 40 or sv < 0: continue
        pl = comp[e['w']]; zz = [sv + d for d in (1, 2, 3, 4)]
        if max(zz) > 16: past += 1; continue
        for d, z in enumerate(zz): R.setdefault(d, []).append((pl, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
        hb = np.stack([B[z] - cv2.GaussianBlur(B[z].astype(np.float32), (0, 0), 1.2) for z in zz]); hx = np.stack([x1[z] - cv2.GaussianBlur(x1[z].astype(np.float32), (0, 0), 1.2) for z in zz])
        Hh.append((pl, .5 * np.log((hx[:, core] ** 2).mean() / max((hb[:, core] ** 2).mean(), 1e-12)))); clip.append(float((x1[zz][:, core] >= 255).mean())); K.append(float(E[zz[0]][core].mean() / max(B[zz[0]][core].mean(), 1e-6) / Q.R_Z[0]))
rise = np.array([pm(R[d]) for d in range(4)]); hr = float(np.exp(pm(Hh))); g1 = bool(np.all(np.abs(rise / REAL_RZ - 1) <= .1)); g2 = abs(np.log(hr) - np.log(REAL_H)) <= .1 * np.log(REAL_H)
print(f'GATE 1 RISE per layer s+1..s+4: {np.round(rise, 4).tolist()} against real {np.round(REAL_RZ, 4).tolist()}: ratios {np.round(rise / REAL_RZ, 3).tolist()} -> {"PASS" if g1 else "FAIL"}')
print(f'GATE 2 h RATIO at s+1..s+4: {hr:.4f} against real {REAL_H}: log ratio {np.log(hr):.4f} vs {np.log(REAL_H):.4f} (within 10 %: {np.log(REAL_H) * .9:.4f} .. {np.log(REAL_H) * 1.1:.4f}) -> {"PASS" if g2 else "FAIL"}')
print('GATE 3 OUTSIDE the masks equal to the host in every pair:', g3)
print(f'BESIDE: k mean {np.mean(K):.3f}, 10-90 % {np.percentile(K, 10):.3f} .. {np.percentile(K, 90):.3f}; core px clipped at 255 {np.mean(clip):.4f}; letter views past layer 16 {past}; views used {len(Hh)} on {len({p_ for p_, _ in Hh})} places')
G = dict(RISE=g1, H_RATIO=bool(g2), OUTSIDE=bool(g3), MX_UNCHANGED=bool(g4)); print('GATES:', G, '| ALL PASS' if all(G.values()) else '| NOT ALL PASS')
json.dump(dict(**IDS, kref=Q.KREF, beta=Q.BETA, kref_measured=kref, rise=rise.tolist(), h_ratio=hr, gates=G, k_mean=float(np.mean(K)), clipped=float(np.mean(clip)), past=past, views=len(Hh), code=Q.A.md5f(os.path.abspath(__file__)), arms=Q.A.md5f(Q.__file__), dry=bool(a.kref_value)), open(a.out, 'w'), indent=1)
