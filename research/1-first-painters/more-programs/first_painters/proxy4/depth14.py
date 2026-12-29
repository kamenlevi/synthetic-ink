"""REPORT-ONLY depth comparison of painted 0814 ink with 0814's OWN real ink, the judge (44) §3. Decides nothing; printed before A3's first result is read.

       depth14.py calib OUT.json                           controls only: T per painter, or NOT RESOLVABLE. Opens no painted crop
       depth14.py read CALIB.json DIR_m0 DIR_m1 OUT.json    the one read. DIR_m<k> = the repaint's folder of painter k (holds A3_<cell>/)
Real ink: REF51 (3a93c780), already measured: PHerc0814, mid + strong, windows of A3's ground only (training windows of the fold the painter paints; no V2, reserve, held window, none of the 33). Per place: mean real profile minus the mean of the blank spots in the same windows; then the mean over places.
  NOTE: A3's two cells of a fold swap halves, so every training window of one cell is a test window of the other. These real profiles were measured for pooled B days ago; nothing new is read from them, and nothing here reaches training.
Painted ink: as SHAPE is read at the gate: mid + strong, randomized setting, FIRST shift per place, filed 0814 law, per place the mean of f0 x shift_k0(D) over the letter's pixels; places that also have real ink.
Cross-fitted: places are split in two halves by seed; painted places of one half are read against the real ink of the other half, both ways, and the two readings are averaged (offset, correlation, distance). Offset = shapepower.py's: + = painted deeper.
Bars: correlation CI low (2.5 %) > 0; distance (point) <= 0814's own split-half P95 (this fold's places, 1,000 splits); 95 % CI of the offset inside +-T.
Calibration, 2,000 looks per stand-in on the painter's own places: each look = a new random halving (no place twice, as in the read and in the P95) and new law shifts; truth = the place's own real ink moved by the filed 0814 law (one integer shift per place); -3 / +3 = truth, 3 layers shallower / deeper. T = smallest value on the .25 grid (<= 6) at which truth holds all three bars in >= .80 of looks and each of -3 / +3 in <= .20; none = NOT RESOLVABLE."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, json, hashlib; H = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(os.path.dirname(H)); sys.path[:0] = [H, f'{S}/code/cgen4']; import numpy as np, dial, uselaw as U; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); GD = f'{S}/data/proxy4/grounds/full255'; LF = f'{S}/data/night/LAWS_V2d.json'; assert m5(LF) == 'fe30d6a4ce5b68ffb905a63b9f6b32ef' and m5(U.__file__) == 'b359865a882a01e91fe862c9dd1bfdc5'; L = json.load(open(LF)); SC, SEED, NL, NB = 'PHerc0814', 4414, 2000, 1000
def real():
    """-> per fold: place names, (n, 17) ink profiles, windows"""
    p = f'{S}/data/cgen51/power/REF51.npz'; assert m5(p).startswith('3a93c780'); R = np.load(p); M = {w['win']: w for w in json.load(open(f'{GD}/pack/MANIFEST_V5.json'))['windows']}; SP = json.load(open(f'{GD}/SPLIT3.json')); ok = {w for c in SP['cells'].values() for w in c['train']}; S33 = set(json.load(open(f'{S}/data/proxy4/LIST_ea1.json'))['windows']); W = R['win'].astype(str); r = R['kind'] == 'real'; use = np.array([w in ok and M[w]['part'] == 'train' and M[w]['sample'] == SC for w in W]); assert not set(W[use]) & S33; o = {}
    for f in (0, 1):
        k = use & np.array([w in M and M[w]['fold'] == f for w in W]); C = np.array([M[w]['comp'] if w in M else '' for w in W]); u, D = [], []
        for c in sorted(set(C[k & r])):
            a = k & r & (C == c); b = k & ~r & (C == c) & np.isin(W, W[a])
            if b.any(): u.append(c); D.append(R['prof'][a].astype(float).mean(0) - R['prof'][b].astype(float).mean(0))
        o[f] = np.array(u), np.array(D), sorted(set(W[k]))
    return o
def halves(n, rg): q = rg.permutation(n); return q[:n // 2], q[n // 2:]
def p95(sp, D): rg = np.random.default_rng([SEED, 1]); return float(np.percentile([(lambda a, b: sp.dist(D[a].mean(0), D[b].mean(0)))(*halves(len(D), rg)) for _ in range(1000)], 95))
def look(sp, P, D, h, rg, n=NB):
    """P painted, D real, same places in the same order; h = the two halves -> corr CI low, distance, offset, CI"""
    bw = lambda x: (np.vstack([np.ones(len(x)), rg.multinomial(len(x), np.full(len(x), 1 / len(x)), n)]) / len(x)) @ x; o, c, d = [], [], []
    for a, b in (h, h[::-1]): p, q = bw(P[a]), bw(D[b]); o.append(sp.offset(p, q)); c.append(sp.cc(p, q)); d.append(float(sp.dist(p[0], q[0])))
    o, c = np.mean(o, 0), np.mean(c, 0); lo, hi = np.percentile(o[1:], [2.5, 97.5]); return float(np.percentile(c[1:], 2.5)), float(np.mean(d)), float(o[0]), float(lo), float(hi)
def calib(out):
    sp = dial.ref(); R = real(); J = dict(code=m5(os.path.abspath(__file__)), laws=m5(LF), looks=NL, painters={})
    for m in (0, 1):
        u, D, W = R[1 - m]; lim = p95(sp, D); c = L['depth'][f'{m} {SC}']; V = {}
        for j, (nm, x) in enumerate((('truth', 0), ('-3', -3), ('+3', 3))):
            rg = np.random.default_rng([SEED, 2, m, j]); v = []
            for _ in range(NL):
                P = np.array([dial.mv(z, U.shift(rg, c) + x) for z in D]); P = P + 1e-9 * rg.standard_normal(P.shape); v.append(look(sp, P, D, halves(len(D), rg), rg, 200))
            V[nm] = np.array(v)
        ok = lambda v, T: float(((v[:, 0] > 0) & (v[:, 1] <= lim) & (np.abs(v[:, 3:]).max(1) <= T)).mean()); G = np.arange(.25, 6.01, .25); T = next((float(t) for t in G if ok(V['truth'], t) >= .8 and ok(V['-3'], t) <= .2 and ok(V['+3'], t) <= .2), None); q = {k: [ok(v, t) for t in G] for k, v in V.items()}; se = lambda p: (p * (1 - p) / NL) ** .5; i = int(np.flatnonzero(G == T)[0]) if T else len(G) - 1; J['painters'][str(m)] = dict(places=len(D), P95=lim, T=T, shares={k: v for k, v in q.items()}, grid=G.tolist(), windows=len(W))
        print(f"painter {m}: {len(D)} places with real 0814 ink in fold {1 - m}, split-half P95 {lim:.3f} | at T {G[i]:.2f}: " + ', '.join(f'{k} {q[k][i]:.3f} (SE {se(q[k][i]):.3f})' for k in V) + f" | truth alone: corr {(V['truth'][:, 0] > 0).mean():.2f}, distance {(V['truth'][:, 1] <= lim).mean():.2f} -> " + (f'T {T:.2f}, RESOLVABLE' if T else 'NOT RESOLVABLE'), flush=True)
    json.dump(J, open(out, 'x'), indent=1); print('wrote', out, m5(out))
def painted(d, m):
    """per place: mean over its mid + strong 0814 crops of the first-shift delta profile"""
    import items3, a3data as A; ref = np.load(f'{S}/data/cgen51/power/REF51.npz'); r = ref['kind'] == 'real'; q = ref['prof'][r].astype(float).mean(0); ink = q - ref['prof'][~r].astype(float).mean(0); unit = lambda p: np.asarray(p) @ q / (ink @ q); f = 1 - m; P = items3.cg5.Pack(f'{GD}/pack', f, 'train'); o = {}
    for c in (f'{f}A', f'{f}B'):
        it = f'{GD}/v2rule/ITEMS3_{c}.npz'; I = np.load(it)['items']; J = json.load(open(f'{d}/A3_{c}/PAINT_A3_{c}.json')); assert J['items_md5'] == m5(it) and J['complete'] and J['model'] == m; sc = np.array([P.w[i]['sample'] for i in I[:, 3]]); u = np.zeros(len(I))
        for n, s in enumerate(('PHerc0139', SC)): j = np.flatnonzero(sc == s); u[j] = U.strat(len(j), np.random.default_rng([L['seed'], 40, m, n]))
        for a in range(0, len(I), 128):
            j = [i for i in range(a, min(a + 128, len(I))) if sc[i] == SC and I[i, 0] > 0]
            if not j: continue
            n = f'D_A3_{c}_{a:05d}.npz'; assert m5(f'{d}/A3_{c}/{n}') == J['files'][n]; z = np.load(f'{d}/A3_{c}/{n}'); D, of = z['d'], z['off']
            for i in j: K, M, _ = items3.outline(P, I[i]); p = (D[:, of[i - a]:of[i - a + 1]] / 128.)[:, K[M]].mean(1); g = P.unit[I[i, 3]]; t = np.array([unit(dial.mv(p, k)) for k in range(-9, 10)]); k0, f0, *_ = U.place(L, m, SC, t, U.first(L, m, SC, g), u[i], [L['seed'], m, i]); o.setdefault(str(g), []).append(f0 * dial.mv(p, k0))
    return {g: np.mean(v, 0) for g, v in o.items()}, {g: len(v) for g, v in o.items()}
def read(cal, d0, d1, out):
    assert not os.path.exists(out), 'REFUSED: read once'; C = json.load(open(cal)); assert C['code'] == m5(os.path.abspath(__file__)), 'REFUSED: calibrated with other code'; sp = dial.ref(); R = real(); J = dict(code=C['code'], calib=m5(cal), painters={}); r3 = lambda v: [round(float(x), 2) for x in v]
    for m, d in ((0, d0), (1, d1)):
        u, D, W = R[1 - m]; X, n = painted(d, m); k = [i for i, g in enumerate(u) if g in X]; P = np.array([X[u[i]] for i in k]); Q = D[k]; rg = np.random.default_rng([SEED, 3, m]); cl, di, of, lo, hi = look(sp, P, Q, halves(len(k), rg), rg); q = C['painters'][str(m)]; T = q['T']; ok = cl > 0 and di <= q['P95'] and T is not None and max(abs(lo), abs(hi)) <= T; v = 'NOT RESOLVABLE' if T is None else 'PASS' if ok else 'FAIL'; o39 = sp.offset(P.mean(0)[None], sp.REF[None])[0]; J['painters'][str(m)] = dict(result=v, corr_lo=cl, distance=di, P95=q['P95'], offset=[of, lo, hi], T=T, places=len(k), crops=sum(n[u[i]] for i in k), profile_painted=r3(P.mean(0)), reference_0814=r3(Q.mean(0)), reference_0139=r3(sp.REF), offset_to_0139=float(o39))
        print(f"REPORT-ONLY, painter {m} on 0814, {len(k)} places, {sum(n[u[i]] for i in k)} crops, against 0814's own real ink: {v} (information, decides nothing) | corr CI low {cl:+.2f}, distance {di:.2f} (limit {q['P95']:.2f}), offset {of:+.2f} [{lo:+.2f}, {hi:+.2f}], T {T} | offset against 0139's reference {o39:+.2f}\n   painted  {r3(P.mean(0))}\n   real 0814 {r3(Q.mean(0))}\n   real 0139 {r3(sp.REF)}")
    json.dump(J, open(out, 'x'), indent=1); print('wrote', out, m5(out))
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'windows': R = real(); json.dump({f'painter {1 - f} (fold {f})': dict(places=R[f][0].tolist(), windows=R[f][2]) for f in (0, 1)}, open(a[1], 'x'), indent=1); print({f: (len(R[f][0]), 'places', len(R[f][2]), 'windows') for f in R}, m5(a[1]))
    else: dict(calib=calib, read=read)[a[0]](*a[1:])
