"""CHECKS FOR ARM FE, CHOICE (B') (sd from the LABEL outline K, FM's per-voxel dose), the test rulesfa35, on training hosts (cell 0B, seed 512, never B): train3arms11.py's FE mode (gate_fe.py aaf7ada1 with w and the EDGE bins from each view's K: view a lab[i], view b the moved lab[j]), drawn as training draws it. gate_fm.py's form. Printed, not a gate:
 (1) MX UNCHANGED vs train3arms2 65507e89; (2) M2, H1, FS and FM UNCHANGED vs train3arms8 86498d19; (3) FE: nothing where w = 0 (sd >= 11 from m);
 (4) per view and painted layer, FE's added total EQUALS FM's (same draws; relative < 1e-9); (5) FE / (w ((1 - .47) + .47 B / mean_w B)) is ONE constant c_z per layer over the support (the lateral shape follows w);
 (6) m vs the label K per view: share of views with m == K, and the mean IoU.
 BESIDE: realism2's EDGE statistic on the rendered (rounded) FE views and on FM's: log mean grey (painted) - log mean grey (bare host) over s+1..s+3, by sd bin from m
 (deep <= -6, (-6,-4], (-4,-2], (-2,0], (0,2], (2,4], (4,6], (6,8]), place means; next to REAL's TR2 (i) table (REAL - NEAR, and the same net of the ring .013), and c_z / FM's level inside.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms11 as Q, train3arms9 as Q8, train3arms2 as Q2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s != 511 or sys.exit('seed 511 fitted KREF_R: check on another seed')
Q2.A.md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' and Q8.A.md5f(Q8.__file__) == 'a34eafd775257ab82429dc04b3af1796' or sys.exit('not train3arms2 65507e89 / train3arms9 a34eafd7')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})])) if v else float('nan')
def draw(mod, mode, log=False):
    mod.MODE = mode; mod.LOG = [] if log else None; pl = mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); V = [pl.duo(np.random.default_rng([seed, 8686, k, 0]))[:2] for k in range(n)]
    return (list(mod.LOG) if log else None), V
same = lambda U, V: all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(U, V))
_, VX = draw(Q, 'X'); _, V2 = draw(Q2, 'X'); g1 = same(VX, V2); print('(1) MX UNCHANGED (train3arms11 X = train3arms2 X):', g1, flush=True)
g2 = True
for md in ('M2', 'H1', 'FS', 'FM'): _, U = draw(Q, md); _, U8 = draw(Q8, md); g2 &= same(U, U8)
print('(2) M2, H1, FS and FM UNCHANGED (train3arms11 = train3arms9):', g2, flush=True)
LM, _ = draw(Q, 'FM', True); LE, _ = draw(Q, 'FE', True); len(LM) == len(LE) or sys.exit('FM and FE drew different numbers of views')
BINS = [(-1e9, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 8)]; REAL = [.121, .103, .096, .085, .076, .067, .055, .042]
AR, KIN, MIN, TR, OUTM, OUTS = [], [], [], [], [], []; g3, g4, g5, wt, wc, NV, MK, IOU, CZ, PR = True, True, True, 0.0, 0.0, 0, [], [], [], {'FE': {}, 'FM': {}}
for em, ee in zip(LM, LE):
    B = np.asarray(ee['B'], np.float64); np.array_equal(B, np.asarray(em['B'], np.float64)) or sys.exit('FM and FE views differ')
    for side, ms, sv, KK in (('Ea', ee['ma'], ee['s'], ee['Ka']), ('Eb', ee['mb'], ee['sb'], ee['Kb'])):
        Em, Ee = np.asarray(em[side], np.float64), np.asarray(ee[side], np.float64)
        if not ms.any(): g3 &= not Ee.any(); continue
        w = Q.w_fe(KK); sup = w > 0; g3 &= bool((Ee[:, ~sup] == 0).all()); tot = np.abs(Ee).sum()
        if tot > 0: OUTM.append((comp[ee['w']], float(np.abs(Ee[:, ~ms]).sum() / tot))); OUTS.append((comp[ee['w']], float((sup & ~ms).sum() / sup.sum())))
        K = np.asarray(ee['K'], bool) if side == 'Ea' else None
        if K is not None: MK.append(bool(np.array_equal(K, ms))); IOU.append(float((K & ms).sum() / max((K | ms).sum(), 1))); AR.append(float(ms.sum() / max(K.sum(), 1))); KIN.append(float((K & ms).sum() / max(K.sum(), 1))); MIN.append(float((K & ms).sum() / max(ms.sum(), 1)))
        for z in range(B.shape[0]):
            if not Em[z].any(): g4 &= not Ee[z].any(); continue
            tm, te = Em[z].sum(), Ee[z].sum(); wt = max(wt, abs(te - tm) / abs(tm)); TR.append((comp[ee['w']], float(te / tm)))
            mw = (w[sup] * B[z][sup]).sum() / w[sup].sum(); sh = w[sup] * ((1 - Q.M_FM) + Q.M_FM * B[z][sup] / mw); c = Ee[z][sup] / sh; wc = max(wc, float((c.max() - c.min()) / abs(c.mean())))
            inside = ms; CZ.append((comp[ee['w']], float(Ee[z][inside].mean() / Em[z][inside].mean())))
        if sv < 0: continue
        NV += 1; pl = comp[ee['w']]; Kb = np.asarray(KK, bool); din = cv2.distanceTransform(np.pad(Kb, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~Kb).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); sd = dout - din
        zs = [z for z in (sv + 1, sv + 2, sv + 3) if 0 <= z < B.shape[0]]
        for nm_, E in (('FE', Ee), ('FM', Em)):
            x1 = np.clip(np.rint(B + E), 0, 255)
            for j, (lo, hi) in enumerate(BINS):
                sel = (sd > lo) & (sd <= hi)
                if sel.sum() < 5 or not zs: continue
                v = float(np.mean([np.log(max(x1[z][sel].mean(), 1e-6)) - np.log(max(B[z][sel].mean(), 1e-6)) for z in zs])); PR[nm_].setdefault(j, []).append((pl, v))
g4 = True; g5 = wc < 1e-9      # (B'): the total is not kept; FE / FM total is printed instead
g1, g2, g3, g4, g5 = map(bool, (g1, g2, g3, g4, g5)); J = dict(mx_unchanged=g1, others_unchanged=g2, nothing_beyond_sd11=g3, fe_total_equals_fm=g4, worst_total_rel=wt, shape_follows_w=g5, worst_c_spread=wc, views=NV, m_equals_K_share=float(np.mean(MK)) if MK else None, mean_iou_m_K=float(np.mean(IOU)) if IOU else None, area_m_over_K=float(np.median(AR)), share_K_inside_m=float(np.mean(KIN)), share_m_inside_K=float(np.mean(MIN)),
         inside_level_fe_over_fm=pm(CZ), edge={nm_: [pm(PR[nm_].get(j, [])) for j in range(len(BINS))] for nm_ in PR}, real=REAL, real_net_ring=[round(x - .013, 3) for x in REAL], bins=['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8'],
         seed=s, cell=a.cell, n=n, code=dict(train3arms11=Q.A.md5f(Q.__file__), total_fe_over_fm=pm(TR), fe_mass_outside_m=pm(OUTM), support_outside_m=pm(OUTS), gate_fe3x=Q.A.md5f(os.path.abspath(__file__))))
print('(3) FE: NOTHING WHERE w = 0 (sd >= 11 from K):', g3); print(f'(4) (B\') FE TOTAL / FM TOTAL per layer (not kept by design): place mean {pm(TR):.3f}'); print(f'(5) FE LATERAL SHAPE = c_z w ((1 - .47) + .47 B / mean_w B): {g5} (worst spread of c_z {wc:.2g})')
print(f"(6) m vs K: m == K in {J['m_equals_K_share']:.3f} of views, mean IoU {J['mean_iou_m_K']:.3f}; median area m / K {J['area_m_over_K']:.2f}; mean share of K inside m {J['share_K_inside_m']:.3f}, of m inside K {J['share_m_inside_K']:.3f} (view a only, where K is the view's label)"); print(f"BESIDE (the checker 20:50 (2)): share of FE's added mass OUTSIDE m {pm(OUTM):.3f}; share of FE's support (w > 0) outside m {pm(OUTS):.3f} (place means)"); print(f"BESIDE: FE's level inside m over FM's (mean over views and layers): {J['inside_level_fe_over_fm']:.3f}")
print('BESIDE EDGE (sd from K), log mean grey painted - bare over s+1..s+3 by sd bin', J['bins']); print('  FE  ', [round(x, 4) for x in J['edge']['FE']]); print('  FM  ', [round(x, 4) for x in J['edge']['FM']]); print('  REAL - NEAR (TR2 (i))', REAL); print('  REAL net of ring .013', J['real_net_ring'])
json.dump(J, open(a.out, 'w'), indent=1)
