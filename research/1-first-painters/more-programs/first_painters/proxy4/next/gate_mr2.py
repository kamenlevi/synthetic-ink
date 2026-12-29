"""GATES FOR ARM M2 = MR2 (DRAFT, unfiled; the test rulesb36408e, the judge 11:3x): gate_mr.py ebee9045 (frozen in mr_pkg_1129) on train3arms5.py's M2 mode. Changes from gate_mr:
 - mode M2 (MR's brightness + the host's own FINE / MIDDLE bands scaled by 1 + k (G - 1), the painter lab's pinned gains data/teach/mr2/MR2_GAINS_F.npz fa5fc657 ((153) 3 / (156); REFUSED otherwise), inside m); KREF_2 in place of KREF_R (fitted the same way, on the brightness rise);
 - T_W is read from lab bench's pinned TW.npz (9b0f1737; REFUSED if missing, at another md5, or if train3arms5's T_F / T_M differ from it);
 - gate (c) adds, per band and in-volume layer, the rendered band log ratio l = log rms(band of the rendered view over the core) - log rms(band of the host over the same core),
   place-weighted, against T_W: within 10 % of T, or .01 absolute where |T| < .1 (every T_W value is under .1). Layers T_W leaves unshown (the checker 11:38: s-3..s+0 and s+5..s+8) are
   printed and decided the same way unless the judge rules otherwise; their verdicts are also printed apart.
 Everything else as gate_mr (R_W brightness per layer, OUTSIDE byte-equal, MX byte-identical to train3arms2, skips per (150), no-ring views, h ratio beside).
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms5 as Q, train3arms2 as Q2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; p.add_argument('--fit', action='store_true'); p.add_argument('--beta0', action='store_true');  p.add_argument('--kref-value', type=float); p.add_argument('--beta-value', type=float); a = p.parse_args(); a.beta0 = True      # (147): MR is purely additive, BETA_R = 0; no beta is fitted
s, n = int(a.seed), int(a.n)
Q2.A.md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' or sys.exit('not train3arms2 65507e89'); cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
RWF, RW_MD5 = 'LABS/mr/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'; os.path.exists(RWF) and Q.A.md5f(RWF) == RW_MD5 or sys.exit('REFUSED: R_W is not at its pinned md5 ad299587'); _rw = np.load(RWF, allow_pickle=False); OFFS, TGT = [int(x) for x in _rw['offs']], np.array(_rw['rw'], np.float64)
OFFS == list(range(OFFS[0], OFFS[0] + len(OFFS))) and Q.OFF_R == OFFS[0] and len(Q.P_R) == len(TGT) and np.array_equal(np.array(Q.P_R), TGT) or sys.exit('REFUSED: MR\'s P_R / OFF_R are not R_W')
TWF, TW_MD5 = 'LABS/mr/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'; os.path.exists(TWF) and Q.A.md5f(TWF) == TW_MD5 or sys.exit('REFUSED: T_W is not at its pinned md5 9b0f1737'); _tw = np.load(TWF, allow_pickle=False)
[int(x) for x in _tw['offs']] == OFFS and np.array_equal(np.array([Q.T_F, Q.T_M]), np.asarray(_tw['tw'], np.float64)) or sys.exit('REFUSED: train3arms5 T_F / T_M are not T_W'); TWV = np.asarray(_tw['tw'], np.float64); GNF, GN_MD5 = 'LABS/first_painters/data/teach/mr2/MR2_GAINS_F.npz', 'fa5fc6571c412aa0e398fbd0656200a5'; os.path.exists(GNF) and Q.A.md5f(GNF) == GN_MD5 or sys.exit('REFUSED: MR2_GAINS_F is not at its pinned md5 fa5fc657'); _gn = np.load(GNF, allow_pickle=False); [int(x) for x in _gn['offs']] == [int(x) for x in _tw['offs']] and np.array_equal(np.array(Q.G_F), np.asarray(_gn['G_FINE'], np.float64)) and np.array_equal(np.array(Q.G_M), np.asarray(_gn['G_MIDDLE'], np.float64)) or sys.exit('REFUSED: train3arms5 G_F / G_M are not the pinned gains'); SHOWN = [1, 2, 3, 4]      # the checker 11:38: T_W shown at s+1..s+4 only
okb = lambda l, T: abs(l - T) <= (.1 * abs(T) if abs(T) >= .1 else .01); band = lambda x, b_: (x - cv2.GaussianBlur(x, (0, 0), 1.2)) if b_ == 0 else (cv2.GaussianBlur(x, (0, 0), 1.2) - cv2.GaussianBlur(x, (0, 0), 3.31))
pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})])); REAL_RZ, REAL_H = TGT, 1.079; DL = range(len(TGT)); DEC = [d for d in DL if TGT[d] >= .02]; IPK = int(np.argmax(TGT)); ok1 = lambda r, w: abs(r - w) <= (.1 * w if w >= .1 else .01)      # (147) gate (c): within 10 %, or .01 absolute where the target is below .1; KREF_R is fitted on the layers with target >= .02
FIT_SEED = 511; DRY = a.kref_value is not None      # TGT: gate (c)'s target R_W (lab bench, pinned) when given; else the draft profile itself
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
            sv = e['s'] if wh == 'a' else e['sb']
            if sv < 0: continue
            out.append((comp[e['w']], B, rend(e, wh), core, sv))      # (149): MR's own surface (mr_s, as in training)
    return out
def hstat(V):
    H_, R_, past = [], {}, 0
    for pl, B, x1, core, sv in V:
        zr = [sv + o for o in OFFS]; zz = [sv + d for d in (1, 2, 3, 4)]
        for d, z in enumerate(zr):      # (150): every R_W layer inside the 17-layer volume is read; layers outside are skipped and counted
            if 0 <= z <= 16: R_.setdefault(d, []).append((pl, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
        if max(zz) > 16 or min(zz) < 0: past += 1; continue
        hb = np.stack([B[z] - cv2.GaussianBlur(B[z].astype(np.float32), (0, 0), 1.2) for z in zz]); hx = np.stack([x1[z] - cv2.GaussianBlur(x1[z].astype(np.float32), (0, 0), 1.2) for z in zz]); H_.append((pl, .5 * np.log((hx[:, core] ** 2).mean() / max((hb[:, core] ** 2).mean(), 1e-12))))
    return H_, R_, past
if a.fit:
    Q.KREF_2 = kref; rend = lambda e, wh: np.clip(np.rint(np.asarray(e['B'], np.float64) + Q.mr2(e['B'], e['Ea'] if wh == 'a' else e['Eb'], e['ma'] if wh == 'a' else e['mb'], e['s'] if wh == 'a' else e['sb'])), 0, 255)
    def ratio(b): Q.BETA_R = b; return float(np.exp(pm(hstat(views(LX, rend))[0])))
    def fitb():
        lo, hi = 0., 2.; rl, rh = ratio(lo), ratio(hi); (rl - REAL_H) * (rh - REAL_H) < 0 or sys.exit(f'1.079 is not between {rl:.4f} and {rh:.4f}')
        for _ in range(30):
            mid = (lo + hi) / 2; rm = ratio(mid)
            if (rm - REAL_H) * (rl - REAL_H) > 0: lo, rl = mid, rm
            else: hi = mid
        return (lo + hi) / 2
    beta = 0. if a.beta0 else fitb()
    def mr_(kr): Q.KREF_2 = kr; Q.BETA_R = beta; _, R_, _ = hstat(views(LX, rend)); return float((np.array([pm(R_[d]) for d in DEC]) / REAL_RZ[DEC]).mean())
    lo, hi = np.log(kref / 4), np.log(kref * 4); flo, fhi = mr_(np.exp(lo)), mr_(np.exp(hi)); flo > 1 > fhi or sys.exit(f'REFUSED: mean rise / R_W {flo:.4f} .. {fhi:.4f} does not bracket 1')
    for rd in range(40):      # bisection: grey-level rounding makes a fixed-point step overshoot (the dry oscillated); the rise falls monotonically as KREF_R grows
        md = (lo + hi) / 2; fm = mr_(np.exp(md))
        if fm > 1: lo = md
        else: hi = md
        if abs(fm - 1) < .0005: break
        if hi - lo < 1e-6: md = (lo + hi) / 2; break
    kref = float(np.exp(md)); Q.KREF_2 = kref; print(f'bisection: {rd + 1} steps, KREF_R {kref:.4f}', flush=True)      # kref: the value last evaluated (converged), not the bracket's midpoint
    Q.BETA_R = beta; _, R_, _ = hstat(views(LX, rend)); ra = np.array([pm(R_[d]) for d in DEC]) / REAL_RZ[DEC]; print('rise / R_W after (layers with R_W >= .02):', np.round(ra, 4).tolist()); abs(ra.mean() - 1) < .002 or sys.exit(f'the fit did not converge: mean rise / R_W {ra.mean():.4f}'); rb = ratio(beta); print(f'FIT: KREF {kref!r}, BETA {beta!r} (h ratio {rb:.5f}), on {n} pairs, cell {a.cell}, seed {s}'); json.dump(dict(kref=kref, beta=beta, h_ratio=rb, **IDS, code=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1); sys.exit(0)
if Q.KREF_2 is None or Q.BETA_R is None:
    a.kref_value and a.beta_value is not None or sys.exit('KREF_2 is not written into train3arms5.py'); print('DRY: KREF and BETA from the command line, MEANS NOTHING', a.kref_value, a.beta_value); Q.KREF_2, Q.BETA_R = a.kref_value, a.beta_value
L2, V2 = draw(Q2, 'X'); g4 = all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(VX, V2)); print('GATE (c) MX UNCHANGED (train3arms5 X = train3arms2 X, rendered views):', g4, flush=True)
LM, VM = draw(Q, 'M2'); g3 = True; R, Hh, K, clip, past, NV, SK, SK_view, NOS, BL, BL0 = {}, [], [], [], 0, 0, [0] * len(OFFS), [], 0, {}, {}
for e in LM:
    B = np.asarray(e['B'], np.float64); out = ~(e['ma'] | e['mb'])
    for E, m, o, sv, E0 in ((e['Ea'], e['ma'], e['mb'], e['s'], e['Ea0']), (e['Eb'], e['mb'], e['ma'], e['sb'], e['Eb0'])):
        x1 = np.clip(np.rint(B + E), 0, 255); Q.KREF_R = Q.KREF_2; xb = np.clip(np.rint(B + Q.mr(e['B'], E0, m, sv)), 0, 255) if sv >= 0 else None      # xb: MR's brightness alone (the texture-free baseline b, beside) g3 &= bool((x1[:, out] == B[:, out]).all())
        lab = e['K'] if m is e['ma'] else m; core = cv2.erode((lab & m & ~o).astype(np.uint8), core4).astype(bool)
        if core.sum() < 40: continue
        if sv < 0: NOS += 1; continue
        pl = comp[e['w']]; zz = [sv + d for d in (1, 2, 3, 4)]; zr = [sv + o for o in OFFS]; NV += 1
        for d, z in enumerate(zr):      # (150): every R_W layer inside the volume is read; skipped layers counted
            if 0 <= z <= 16:
                R.setdefault(d, []).append((pl, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
                for b_ in (0, 1):
                    bx, bb, b0 = band(x1[z].astype(np.float64), b_)[core], band(B[z], b_)[core], band(xb[z].astype(np.float64), b_)[core]
                    BL.setdefault((b_, d), []).append((pl, .5 * float(np.log((bx ** 2).mean() / max((bb ** 2).mean(), 1e-12))))); BL0.setdefault((b_, d), []).append((pl, .5 * float(np.log((b0 ** 2).mean() / max((bb ** 2).mean(), 1e-12)))))
            else: SK[d] += 1
        SK_view.append(sum(not 0 <= z <= 16 for z in zr))
        if max(zz) > 16 or min(zz) < 0 or not 0 <= zr[IPK] <= 16: past += 1; continue
        hb = np.stack([B[z] - cv2.GaussianBlur(B[z].astype(np.float32), (0, 0), 1.2) for z in zz]); hx = np.stack([x1[z] - cv2.GaussianBlur(x1[z].astype(np.float32), (0, 0), 1.2) for z in zz])
        Hh.append((pl, .5 * np.log((hx[:, core] ** 2).mean() / max((hb[:, core] ** 2).mean(), 1e-12)))); clip.append(float((x1[zz][:, core] >= 255).mean())); K.append(float(E[zr[IPK]][core].mean() / max(B[zr[IPK]][core].mean(), 1e-6) / TGT[IPK]))
rise = np.array([pm(R[d]) if d in R else np.nan for d in DL]); hr = float(np.exp(pm(Hh))); g1 = len(rise) == len(TGT) and all(ok1(r, w) for r, w in zip(rise, TGT)); g2 = abs(np.log(hr) - np.log(REAL_H)) <= .1 * np.log(REAL_H)
print(f'GATE (c) RISE per layer s{OFFS[0]:+d}..s{OFFS[-1]:+d} (R_W\'s window, the s that placed MR): {np.round(rise, 4).tolist()} against {np.round(TGT, 4).tolist()} (10 %, or .01 absolute under .1): per layer {[ok1(r, w) for r, w in zip(rise, TGT)]} -> {"PASS" if g1 else "FAIL"}')
print(f'BESIDE (not a gate under (147)): h RATIO at s+1..s+4: {hr:.4f} against real {REAL_H}: log ratio {np.log(hr):.4f} vs {np.log(REAL_H):.4f} (within 10 %: {np.log(REAL_H) * .9:.4f} .. {np.log(REAL_H) * 1.1:.4f}) -> {"PASS" if g2 else "FAIL"}')
print('GATE (c) OUTSIDE the masks equal to the host in every pair:', g3)
print(f'BESIDE: k mean {np.mean(K):.3f}, 10-90 % {np.percentile(K, 10):.3f} .. {np.percentile(K, 90):.3f}; core px clipped at 255 {np.mean(clip):.4f}; views with s+1..s+4 or the peak outside the volume (h / k / clip skipped) {past}; R_W layers skipped (outside the volume) per offset {dict(zip(OFFS, SK))} of {NV} views; views with no ring (not painted) {NOS}; whole-profile views {sum(x == 0 for x in SK_view)}, cut views {sum(x > 0 for x in SK_view)}; views used {len(Hh)} on {len({p_ for p_, _ in Hh})} places')
LB = {k_: pm(v) for k_, v in BL.items()}; LB0 = {k_: pm(v) for k_, v in BL0.items()}; BOK = {(b_, d): okb(LB[(b_, d)], TWV[b_, d]) for (b_, d) in LB}; g5 = len(BOK) == 2 * len(OFFS) and all(BOK.values())
for b_, nm in ((0, 'FINE'), (1, 'MIDDLE')): print(f'GATE (c) {nm} band log ratio per layer s{OFFS[0]:+d}..s{OFFS[-1]:+d}: {[round(LB.get((b_, d), float("nan")), 4) for d in DL]} against T_W {np.round(TWV[b_], 4).tolist()}: per layer {[BOK.get((b_, d)) for d in DL]}; on the shown layers s+1..s+4 only: {all(BOK.get((b_, OFFS.index(o_)), False) for o_ in SHOWN)}'); print(f'   BESIDE {nm} baseline b (MR brightness alone, no texture term): {[round(LB0.get((b_, d), float("nan")), 4) for d in DL]}')
G = dict(RISE=g1, BANDS=bool(g5), OUTSIDE=bool(g3), MX_UNCHANGED=bool(g4)); print('GATES:', G, '| ALL PASS' if all(G.values()) else '| NOT ALL PASS')
json.dump(dict(**IDS, t_w=dict(path=TWF, md5=TW_MD5, values=TWV.tolist()), gains=dict(path=GNF, md5=GN_MD5), bands={f'{b_}_{OFFS[d]}': [LB[(b_, d)], bool(BOK[(b_, d)]), LB0.get((b_, d))] for (b_, d) in LB}, r_w=dict(path=RWF, md5=RW_MD5, offs=OFFS, values=TGT.tolist()), kref=Q.KREF_2, beta=Q.BETA_R, kref_measured=kref, rise=rise.tolist(), h_ratio=hr, gates=G, k_mean=float(np.mean(K)), clipped=float(np.mean(clip)), no_ring_views=NOS, ring_px_min=int(min([x for e in LM for x in (e['na'], e['nb']) if x is not None] or [0])), past=past, skipped_per_offset=dict(zip([str(o) for o in OFFS], SK)), n_views=NV, whole_profile_views=sum(x == 0 for x in SK_view), views=len(Hh), code=Q.A.md5f(os.path.abspath(__file__)), arms=Q.A.md5f(Q.__file__), dry=bool(a.kref_value)), open(a.out, 'w'), indent=1)
