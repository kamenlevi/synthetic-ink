"""CHECKS FOR ARM FS = FLATS (the test rules), on training hosts (cell 0B, seed 512, never B): train3arms7.py's FS mode, drawn as training draws it. gate_h1.py's form:
 (1) MX UNCHANGED vs train3arms2 65507e89; (2) MR2 UNCHANGED vs train3arms5 92d23766 and H1 UNCHANGED vs train3arms6 20b2bc0d; (3) FS: nothing outside the masks; rise per FLAT layer s-3..s+8
 (FLATS puts .1867 k / .2104 k whole on s+1 / s+2 and nothing elsewhere); the host's relief sd is printed beside (FS ignores it). Prints only; nothing is fitted.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms7 as Q, train3arms6 as Q6, train3arms5 as Q5, train3arms2 as Q2, hugsub as HS
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s != 511 or sys.exit('seed 511 fitted KREF_R: check on another seed')
Q2.A.md5f(Q2.__file__) == '65507e8909091f4f5cc9c97f92e578c6' and Q5.A.md5f(Q5.__file__) == '92d237662336443fb73bc48804a31a0e' and Q6.A.md5f(Q6.__file__) == '20b2bc0da5064f43452936724876a5cc' or sys.exit('not train3arms2 65507e89 / train3arms5 92d23766')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); comp = {q['win']: q['comp'] for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; seed = Q.M.ts(a.cell, s)
core4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); pm = lambda v: float(np.mean([np.mean([x for p_, x in v if p_ == u]) for u in sorted({p_ for p_, _ in v})])) if v else float('nan')
def draw(mod, mode, log=False):
    mod.MODE = mode; mod.LOG = [] if log else None; pl = mod.swapped(mod.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed); V = [pl.duo(np.random.default_rng([seed, 8686, k, 0]))[:2] for k in range(n)]
    return (list(mod.LOG) if log else None), V
same = lambda U, V: all(all(np.array_equal(x, y) for x, y in zip(u, v)) for u, v in zip(U, V))
_, VX = draw(Q, 'X'); _, V2 = draw(Q2, 'X'); g1 = same(VX, V2); print('(1) MX UNCHANGED (train3arms6 X = train3arms2 X):', g1, flush=True)
_, VM = draw(Q, 'M2'); _, VM5 = draw(Q5, 'M2'); _, VH = draw(Q, 'H1'); _, VH6 = draw(Q6, 'H1'); g2 = same(VM, VM5) and same(VH, VH6); print('(2) MR2 UNCHANGED (train3arms7 M2 = train3arms5 M2) and H1 UNCHANGED (= train3arms6 H1):', g2, flush=True)
LH, _ = draw(Q, 'FS', True); g3 = True; OF = list(range(-3, 9)); FO = list(range(-1, 5)); RF, RH, K, SD, NV, NOS, BL = {}, {}, [], [], 0, 0, []
for e in LH:
    B = np.asarray(e['B'], np.float64); out = ~(e['ma'] | e['mb'])
    for E, m, o, sv in ((e['Ea'], e['ma'], e['mb'], e['s']), (e['Eb'], e['mb'], e['ma'], e['sb'])):
        x1 = np.clip(np.rint(B + E), 0, 255); g3 &= bool((x1[:, out] == B[:, out]).all())
        lab = e['K'] if m is e['ma'] else m; core = cv2.erode((lab & m & ~o).astype(np.uint8), core4).astype(bool)
        if core.sum() < 40: continue
        if sv < 0: NOS += 1; continue
        pl = comp[e['w']]; NV += 1; c = HS.core_of(m); c = c if c.sum() >= 10 else m; rho = HS.relief(e['B'], c); SD.append((pl, float(rho[core].std()))); BL.append((pl, float(np.abs(rho[core]).max())))
        K.append((pl, float(np.asarray(E, np.float64)[:, m].sum(0).mean())))      # not k: E here is H1's change; k is printed from the sum / .3971 / mean host level below
        for d in OF:
            z = sv + d
            if 0 <= z <= 16: RF.setdefault(d, []).append((pl, float(((x1[z] - B[z])[core]).mean() / max(B[z][core].mean(), 1e-6))))
        ys, xs = np.nonzero(core)
        for d in FO:
            z = sv + rho[ys, xs] + d; z0 = np.floor(z).astype(int); f = z - z0; ok = (z0 >= 0) & (z0 + 1 <= 16)
            if ok.sum() < 20: continue
            dx = (1 - f[ok]) * (x1 - B)[z0[ok], ys[ok], xs[ok]] + f[ok] * (x1 - B)[z0[ok] + 1, ys[ok], xs[ok]]; bb = (1 - f[ok]) * B[z0[ok], ys[ok], xs[ok]] + f[ok] * B[z0[ok] + 1, ys[ok], xs[ok]]
            RH.setdefault(d, []).append((pl, float(dx.mean() / max(bb.mean(), 1e-6))))
J = dict(mx_unchanged=g1, mr2_h1_unchanged=g2, outside_unchanged=g3, views=NV, no_surface=NOS, relief_sd_core=pm(SD), relief_absmax_core=pm(BL), rise_flat={d: pm(RF.get(d, [])) for d in OF}, rise_following={d: pm(RH.get(d, [])) for d in FO},
         seed=s, cell=a.cell, n=n, code=dict(train3arms7=Q.A.md5f(Q.__file__), hugsub=Q.A.md5f(HS.__file__), gate_fs=Q.A.md5f(os.path.abspath(__file__))))
print('(3) OUTSIDE THE MASKS UNCHANGED:', g3, f'| {NV} letter views, {NOS} without a surface'); print(f"relief over the core: sd {J['relief_sd_core']:.3f} layers, |max| {J['relief_absmax_core']:.3f} (place means)")
print('rise per FLAT layer s-3..s+8 (FLATS: .1867 k / .2104 k on s+1 / s+2, 0 elsewhere):', [round(J['rise_flat'][d], 4) for d in OF]); print('rise FOLLOWING the surface, o = -1..+4:', [round(J['rise_following'][d], 4) for d in FO], '(HUG1s puts .1867 k / .2104 k on +1 / +2; k ~ 1 for the mean letter)')
json.dump(J, open(a.out, 'w'), indent=1)
