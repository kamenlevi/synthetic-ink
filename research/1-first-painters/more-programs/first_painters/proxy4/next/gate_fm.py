"""CHECKS FOR ARM FM = FS-m (the test rulesf72c2c), on training hosts (cell 0B, seed 512, never B): train3arms8.py's FM mode, drawn as training draws it. gate_fs.py's form:
 (1) MX UNCHANGED vs train3arms2 65507e89; (2) M2, H1 and FS UNCHANGED vs train3arms7 532b5fff; (3) FM: nothing outside the masks;
 (4) per view and painted layer, FM's added total inside the mask EQUALS FS's (same draws, same order; relative difference < 1e-9), and FM / FS per voxel = (1 - .47) + .47 B / mean(B over the mask) exactly;
 BESIDE, printed, not a gate: on the eroded letter core of the rendered (rounded) volume at s+1 / s+2, brightness log rise log(mean x / mean B) and FINE texture log rise log(rms fine(x) / rms fine(B)),
 fine = v - GaussianBlur(v, sigma 1.5) per layer (the painter lab's own simple band, NOT lab gapfill's filter), and their ratio, for FS and FM.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms8 as Q, train3arms7 as Q7, train3arms2 as Q2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s != 511 or sys.exit('seed 511 fitted KREF_R: check on another seed')
Q2.A.md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' and Q7.A.md5f(Q7.__file__) == '532b5fffb1969b5448b290776d38bbfb' or sys.exit('not train3arms2 65507e89 / train3arms7 532b5fff')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
core4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})])) if v else float('nan')
def draw(mod, mode, log=False):
    mod.MODE = mode; mod.LOG = [] if log else None; pl = mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); V = [pl.duo(np.random.default_rng([seed, 8686, k, 0]))[:2] for k in range(n)]
    return (list(mod.LOG) if log else None), V
same = lambda U, V: all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(U, V))
_, VX = draw(Q, 'X'); _, V2 = draw(Q2, 'X'); g1 = same(VX, V2); print('(1) MX UNCHANGED (train3arms8 X = train3arms2 X):', g1, flush=True)
g2 = True
for md in ('M2', 'H1', 'FS'): _, U = draw(Q, md); _, U7 = draw(Q7, md); g2 &= same(U, U7)
print('(2) M2, H1 and FS UNCHANGED (train3arms8 = train3arms7):', g2, flush=True)
LS, _ = draw(Q, 'FS', True); LM, _ = draw(Q, 'FM', True); len(LS) == len(LM) or sys.exit('FS and FM drew different numbers of views')
fine = lambda v: v - cv2.GaussianBlur(v, (0, 0), 1.5); g3, g4, worst_t, worst_f, NV, BR, TX = True, True, 0.0, 0.0, 0, {}, {}
for es, em in zip(LS, LM):
    B = np.asarray(em['B'], np.float64); np.array_equal(B, np.asarray(es['B'], np.float64)) or sys.exit('FS and FM views differ'); out = ~(em['ma'] | em['mb'])
    for side, ms, sv in (('Ea', em['ma'], em['s']), ('Eb', em['mb'], em['sb'])):
        Es, Em = np.asarray(es[side], np.float64), np.asarray(em[side], np.float64); g3 &= bool((Em[:, out] == 0).all())
        for z in range(B.shape[0]):
            if not ms.any() or not Es[z][ms].any(): g4 &= bool(not Em[z].any()) if ms.any() else True; continue
            ts, tm = Es[z][ms].sum(), Em[z][ms].sum(); worst_t = max(worst_t, abs(tm - ts) / abs(ts))
            fac = (1 - Q.M_FM) + Q.M_FM * B[z][ms] / B[z][ms].mean(); worst_f = max(worst_f, float(np.abs(Em[z][ms] - Es[z][ms] * fac).max() / max(np.abs(Es[z][ms]).max(), 1e-12)))
        lab = em['K'] if side == 'Ea' else ms; o_ = em['mb'] if side == 'Ea' else em['ma']; core = cv2.erode((lab & ms & ~o_).astype(np.uint8), core4).astype(bool)
        if core.sum() < 40 or sv < 0: continue
        NV += 1; pl = comp[em['w']]
        for nm_, E in (('FS', Es), ('FM', Em)):
            x1 = np.clip(np.rint(B + E), 0, 255)
            for d in (1, 2):
                z = sv + d
                if 0 <= z < B.shape[0]:
                    br = np.log(x1[z][core].mean() / max(B[z][core].mean(), 1e-6)); tx = np.log(np.sqrt((fine(x1[z].astype(np.float32))[core] ** 2).mean()) / max(np.sqrt((fine(B[z].astype(np.float32))[core] ** 2).mean()), 1e-6))
                    BR.setdefault((nm_, d), []).append((pl, float(br))); TX.setdefault((nm_, d), []).append((pl, float(tx)))
g4 &= worst_t < 1e-9 and worst_f < 1e-9
J = dict(mx_unchanged=g1, m2_h1_fs_unchanged=g2, outside_unchanged=g3, fm_equals_fs_total_and_factor=g4, worst_total_rel=worst_t, worst_factor_rel=worst_f, views=NV, m=Q.M_FM,
         beside={f'{nm_} s+{d}': dict(bright_log_rise=pm(BR[(nm_, d)]), fine_texture_log_rise=pm(TX[(nm_, d)]), ratio=pm(TX[(nm_, d)]) / pm(BR[(nm_, d)])) for nm_ in ('FS', 'FM') for d in (1, 2) if (nm_, d) in BR},
         seed=s, cell=a.cell, n=n, code=dict(train3arms8=Q.A.md5f(Q.__file__), gate_fm=Q.A.md5f(os.path.abspath(__file__))))
print('(3) FM: OUTSIDE THE MASKS UNCHANGED:', g3); print(f'(4) FM TOTAL PER LAYER = FS TOTAL, AND FM / FS = THE DECLARED FACTOR: {g4} (worst relative {worst_t:.2g} / {worst_f:.2g}; {NV} letter views on the core)')
for k, v in J['beside'].items(): print(f"BESIDE {k}: brightness log rise {v['bright_log_rise']:+.4f}, fine texture log rise {v['fine_texture_log_rise']:+.4f}, ratio {v['ratio']:+.3f}")
json.dump(J, open(a.out, 'w'), indent=1)
