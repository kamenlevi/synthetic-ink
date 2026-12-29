"""
The statistic functions (geo / lm / edge / dose / depth / bands / dcv, BINS, OFFS, SIGF, SIGM, ERODE, MINPX) are basics.py 9ab417d2's definitions, read in full and re-typed here; no LAB file is imported or run.

 (G1) cut share 0: view a's K_a fully labelled 1, view b's K_b fully labelled 1 (ea == K_a, eb == K_b);
 (G2) paint on label 0 = 0: view a's change (own + neighbour, before rounding) is 0 on eb and the rendered view equals the host there; view b's likewise on ea;
 (G3) reach <= 11: the letter's own paint lies within sd_K < 11 of its K;   (G4) no K pixel in the other letter's support ((192) 2: the no-cut minimum);
 (G5) mean K area of the painted letters inside [1 152, 1 628];   (G6) context share .44 +- .05: other ink (host real ink = window label > 0 and != 255 (a component-ID map), or a neighbour's K) inside the K canvas (bbox +- 24 px), BASICS' real definition;
 (G8) core dose (basics' statistic, view mean) inside REAL's [.063, .159] ((192) 1);
 (G7) the Mix's real-ink and blank crops byte-identical to MX's (train3arms11 X) at batches 0..9; and every other mode of train3arms12 byte-identical to train3arms11 on the same draws (X, FE: 40 pairs).
PRINTED: depth s+0..s+3 (and -3..+8) vs REAL's own - NEAR 1 and own - mean NEAR lines; core dose; EDGE bins; dCV at s+1 / s+2; the fed label contrast; context distances; the neighbour count.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q, train3arms11 as Q1
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s != 511 or sys.exit('seed 511 fitted KREF_R: check on another seed')
Q1.A.md5f(Q1.__file__) == 'd4d7d2b9e2077f847cca05e7dde03d25' or sys.exit('not train3arms11 d4d7d2b9')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
# ---- basics.py 9ab417d2's definitions, re-typed
BINS = [(-1e9, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 11)]; BN = ['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11']; OFFS = np.arange(-3, 9)
SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi); ERODE, MINPX = 4, 20
def geo(K):
    K = np.asarray(K, bool); din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return din, dout, dout.astype(np.float64) - din.astype(np.float64), din > ERODE
def lm(X, z, R): return float(np.log(max(np.asarray(X[z], np.float64)[R].mean(), 1e-6)))
def edge(X, Ref, sd, r):
    zs = [z for z in (r + 1, r + 2, r + 3) if 0 <= z < X.shape[0]]; out = np.full(len(BINS), np.nan)
    for j, (lo, hi) in enumerate(BINS):
        sel = (sd > lo) & (sd <= hi)
        if sel.sum() >= 5 and zs: out[j] = np.mean([lm(X, z, sel) - lm(Ref, z, sel) for z in zs])
    return out
def dose(X, Ref, C, r): zs = [z for z in (r + 1, r + 2) if 0 <= z < X.shape[0]]; return float(np.mean([lm(X, z, C) - lm(Ref, z, C) for z in zs])) if zs and C.sum() >= MINPX else np.nan
def depth(X, Ref, K, r):
    out = np.full(len(OFFS), np.nan)
    for j, o in enumerate(OFFS):
        z = r + o
        if 0 <= z < X.shape[0]: out[j] = lm(X, z, K) - lm(Ref, z, K)
    return out
def bands(x): x = np.asarray(x, np.float32); g1 = cv2.GaussianBlur(x, (0, 0), SIGF); g2 = cv2.GaussianBlur(x, (0, 0), SIGM); return x - g1, g1 - g2
def dcv(X, Ref, C, r):
    out = np.full((2, 2), np.nan)
    if C.sum() < MINPX: return out
    for i, z in enumerate((r + 1, r + 2)):
        if not 0 <= z < X.shape[0]: continue
        bx, br = bands(X[z]), bands(Ref[z]); dm = lm(X, z, C) - lm(Ref, z, C)
        for b in range(2): out[i, b] = .5 * np.log(max((bx[b][C].astype(np.float64) ** 2).mean(), 1e-12)) - .5 * np.log(max((br[b][C].astype(np.float64) ** 2).mean(), 1e-12)) - dm
    return out
# ---- REAL lines (RESULT_BASICS 980c6b92, TABLES.txt)
R_DEPTH_N1 = (.017, .018, .019, .049, .095, .098, .045, -.010, -.040, -.035, -.025, .002); R_DEPTH_MN = (.044, .091, .104, .067); R_DOSE = .110
R_EDGE = (.072, .070, .061, .052, .041, .032, .022, .010, -.002); R_DCV = ((-.043, -.027), (-.020, .004)); R_CON = .019
# ---- (G7) other modes and the Mix's real slots unchanged
def pool(mod, mode, log=False): mod.MODE = mode; mod.LOG = [] if log else None; return mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
same = lambda U, V: all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(U, V))
g7m = True
for md in ('X', 'FE'):
    U = [pool(Q, md).duo(np.random.default_rng([seed, 8686, k, 0]))[:4] for k in range(40)]; U1 = [pool(Q1, md).duo(np.random.default_rng([seed, 8686, k, 0]))[:4] for k in range(40)]; g7m &= same(U, U1)
real = Q.T3.pool('RP', a2, px, D, TU, W, a.cell, s, src, None); mx = Q1.X.Mix(real, pool(Q1, 'X'), seed); X12 = Q.X.Mix(Q.T3.pool('RP', a2, px, D, TU, W, a.cell, s, src, None), pool(Q, 'FE2'), seed)
syn = set(range(8 - Q.X.PAIRS, 8)) | set(range(16 - Q.X.PAIRS, 16)); g7c = True; nsl = 0
for k in range(10):
    (A_, YA), (B_, YB) = mx.at(k), X12.at(k)
    for q in range(16):
        if q in syn: continue
        g7c &= bool(np.array_equal(A_[q], B_[q]) and np.array_equal(YA[q], YB[q])); nsl += 1
print(f'(G7) other modes (X, FE) of train3arms12 byte-identical to train3arms11 on 40 pairs: {g7m}; the Mix real-ink / blank slots byte-identical to MX at batches 0..9 ({nsl} crops): {g7c}', flush=True)
# ---- FE2 views
pl = pool(Q, 'FE2', True); FED = []
for k in range(n):
    va, vb, la, lb, bare, _ = pl.duo(np.random.default_rng([seed, 8686, k, 0]))
    for v_, l_ in ((va, la), (vb, lb)):
        x = np.asarray(v_, np.float64); l1 = l_ == 1; FED.append(float(x[:, l1].mean() - x[:, l_ == 0].mean()) if l1.any() and (l_ == 0).any() else np.nan)
LG = Q.LOG; len(LG) == n or sys.exit(f'{len(LG)} logged pairs for {n} draws')
ND = []; G = dict(cut=[], lab0=[], reach=[], disjoint=[], area=[], ctx=[], ctxd=[], nb=0); ST = dict(depth=[], dose=[], edge=[], dcv=[])
for e in LG:
    B = np.asarray(e['B'], np.float64); G['disjoint'].append(not bool((e['Sa'] & e['Kb']).any() or (e['Sb'] & e['Ka']).any())); G['nb'] += len(e['NB']); ND.extend(float(d_) for _, d_ in e['NB']); NK = [k_ for k_, _ in e['NB']]
    for K, ek, eo, Do, u, s_ in ((e['Ka'], e['ea'], e['eb'], e['Ea'], e['ua'], e['s']), (e['Kb'], e['eb'], e['ea'], e['Eb'], e['ub'], e['sb'])):
        G['cut'].append(not bool(np.array_equal(ek, K))); Dt = Do + e['En']; G['lab0'].append(float(np.abs(Dt[:, eo]).sum()) + float(np.abs(np.asarray(u, np.float64)[:, eo] - B[:, eo]).sum()))
        din, dout, sd, C = geo(K); P = (np.abs(Do) > 0).any(0); G['reach'].append(float(sd[P].max()) if P.any() else np.nan); G['area'].append(float(K.sum()))
        oth = (((e['box'] > 0) & (e['box'] != 255)) & ~cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)); [oth.__ior__(k_) for k_ in NK]; cv_ = Q.canvas(K) & oth
        G['ctx'].append(bool(cv_.any())); G['ctxd'].append(float(dout[cv_].min()) if cv_.any() else np.nan)
        if s_ >= 0:
            Rf = np.asarray(u, np.float64); ST['depth'].append(depth(Rf, B, K, int(s_))); ST['dose'].append(dose(Rf, B, C, int(s_))); ST['edge'].append(edge(Rf, B, sd, int(s_))); ST['dcv'].append(dcv(Rf, B, C, int(s_)))
cut, lab0, reach, area, ctx = np.mean(G['cut']), float(np.max(G['lab0'])), float(np.nanmax(G['reach'])), float(np.mean(G['area'])), float(np.mean(G['ctx']))
OK = dict(G1=cut == 0, G2=lab0 == 0, G3=reach < 11, G4=all(G['disjoint']), G5=1152 <= area <= 1628, G6=abs(ctx - .44) <= .05, G7=g7m and g7c)
print(f'(G1) cut share {cut:.4f} (views {len(G["cut"])}): {OK["G1"]}'); print(f'(G2) paint on label 0, total |change| over all views {lab0:.3g}: {OK["G2"]}'); print(f'(G3) reach: largest sd of the own paint {reach:.3f} (< 11): {OK["G3"]}')
print(f'(G4) no K pixel in the other support in {sum(G["disjoint"])} / {len(G["disjoint"])} pairs: {OK["G4"]}'); print(f'(G5) mean K area {area:.0f} px (TR2 (i) faint 1 381 [1 152, 1 628]): {OK["G5"]}')
cd = np.array(G['ctxd']); cd = cd[~np.isnan(cd)]; print(f'(G6) context share {ctx:.3f} (target .44 +- .05; host ink or neighbour inside the K canvas): {OK["G6"]}; neighbours painted {G["nb"]}; context-hit distance median, hits <= 24 px {np.median(cd[cd <= 24]):.2f} (REAL d_K_other_ink <= 24 px: 11.66), all hits {np.median(cd):.2f}; drawn d of the painted neighbours median {np.median(ND):.2f} (CTX_D, all 198: 15.00); share <= 24 px {np.mean(np.array(G["ctxd"]) <= 24):.3f}')
dp, ds, ed, dc = (np.nanmean(np.array(ST[k_], np.float64), 0) for k_ in ('depth', 'dose', 'edge', 'dcv')); OK['G8'] = bool(.063 <= float(ds) <= .159); print(f'(G8) core dose {float(ds):+.3f} inside REAL [.063, .159]: {OK["G8"]}')
print('PRINTED (not gating), view means over', len(ST['dose']), 'views with s >= 0:')
print('  depth o=+0..+3: FE2 ' + ' '.join(f'{v:+.3f}' for v in dp[3:7]) + ' | REAL own - NEAR 1 ' + ' '.join(f'{v:+.3f}' for v in R_DEPTH_N1[3:7]) + ' | REAL own - mean NEAR ' + ' '.join(f'{v:+.3f}' for v in R_DEPTH_MN))
print('  depth o=-3..+8: FE2 ' + ' '.join(f'{v:+.3f}' for v in dp)); print(f'  core dose: FE2 {float(ds):+.3f} | REAL {R_DOSE:+.3f}')
print('  EDGE ' + ' '.join(f'{b} {v:+.3f} (R {r_:+.3f})' for b, v, r_ in zip(BN, ed, R_EDGE)))
print(f'  dCV FINE / MIDDLE r+1: {dc[0, 0]:+.3f} / {dc[0, 1]:+.3f} (REAL {R_DCV[0][0]:+.3f} / {R_DCV[0][1]:+.3f}); r+2: {dc[1, 0]:+.3f} / {dc[1, 1]:+.3f} (REAL {R_DCV[1][0]:+.3f} / {R_DCV[1][1]:+.3f}); mean {np.nanmean(dc):+.3f}')
print(f'  fed label contrast (normalised, before augmentation): FE2 {np.nanmean(FED):+.3f} | MX real-ink slots (BASICS) {R_CON:+.3f}')
print('ALL GATES PASS' if all(OK.values()) else 'GATE MISS: ' + ', '.join(k_ for k_, v in OK.items() if not v), flush=True)
json.dump(dict(ok={k_: bool(v) for k_, v in OK.items()}, cut=cut, lab0=lab0, reach=reach, area=area, ctx=ctx, nb=G['nb'], depth=dp.tolist(), dose=float(ds), edge=ed.tolist(), dcv=dc.tolist(), fed=float(np.nanmean(FED)), code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
