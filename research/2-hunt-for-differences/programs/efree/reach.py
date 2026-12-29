"""lab bench REACH (the lead 04:0x, item 1 'the one fix'; REPORT-ONLY, no word): the void smooth-ink projection line of EDIT-FREE repaired, and how much of
the readers' gradient each edit reaches, against the real letters' own difference D on the same letters.
Letters, readers, objective, crops and gradients: exactly EDIT-FREE (ii)'s (efree.py 13cf7d7a, grad_lowmem.py 9f8f939c: the same 200 letters, read from
EF_GRAD__*'s 'sub', the chunked gradient of the density-weighted smoothed map at the outline, mode W with prep's cached statistics). Gradients recomputed
(EDIT-FREE saved only their summaries). Per letter, at the letter's site L (the NEAR site N for D0):
  PAINT   today's paint (gate4 arm S, efree.paint_of), placed as in EDIT-FREE, each depth shift of the law k, rendered (clip(rint(B + e)) - B)
  PAINTU  the same, not rendered (the checker's advice: rounding noise is in the rendered edits only)
  
          65507e89: depth clip 6, smoothing 2 px), rendered. MF v2's ink view is this same edit (rint(Ea) before the field; the field is another letter's)
  MF2DEC  MF v2's decoy of this letter, as MF puts it into the OTHER view: the rendered MS2's depth sum spread over the layers by its own mean depth
          
  SMOOTH  the repaired smooth made-up ink: the outline blurred (sigma = efree.S25), times the paint's mean depth profile clipped at 0 (the void line divided
          by a signed sum; 6 letters had it < 0), 3.3 grey levels mean in the stroke; not rendered (a probe, as before)
  D       the real letter's own difference on R (the outline + 5 px): CT - the bare ring estimate (transplant dry run's estimator, tx2.estimate; the letter's
          own ink and halo kept out of its ring)
  D0      the same estimator at the NEAR site (hidden bare papyrus: the estimator's texture error), with the gradient at N
Per edit X and gradient g (the whole crop): FIRST = <g, X> (rank units, first order); COS = <g, X> / (|g| |X|) (COS^2 = the share of the gradient's
energy along X); FOOT = the share of |g|^2 on voxels where |X| >= 10 % of its max; FINE = the share of X's own energy above 1/6.3 px^-1 (the band of
EDIT-FREE (ii)). The depth law's shifts are averaged with the law's weights. Lines: proof3d.est by place, readers as seeds (as EDIT-FREE), 95 %; printed only.
"""
import os, sys, json, time; os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, f'{os.path.dirname(HERE)}/transplant')
import efree as E, grad_lowmem as GL, tx2 as TX, numpy as np, cv2
ARMS2, ARMS2_MD5, TX_MD5 = f'{E.NX}/train3arms2.py', '65507e8909091f4f5cc9c97f92e578c6', None
EDITS, METS = ('PAINT', 'MS2', 'MF2DEC', 'SMOOTH', 'PAINTU', 'D', 'D0'), ('FIRST', 'COS', 'FOOT', 'FINE')
#
MAXD, SIG = 6., 2.; ZZ = np.arange(17.)
def height(B):
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), SIG) for x in B]); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); z = (G * (ZZ[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), SIG)
def warp(E_, h, m):
    ys, xs = np.nonzero(m)
    if not len(ys): return E_
    d = np.clip(h[ys, xs] - h[ys, xs].mean(), -MAXD, MAXD); c = E_[:, ys, xs].astype(np.float64); zs = ZZ[:, None] - d[None]; i0 = np.floor(zs).astype(int); fr = zs - i0; n = np.arange(len(ys))[None]
    g = lambda k: np.where((k >= 0) & (k < 17), c[np.clip(k, 0, 16), np.broadcast_to(n, k.shape)], 0.); O = E_.astype(np.float64).copy(); O[:, ys, xs] = g(i0) * (1 - fr) + g(i0 + 1) * fr; return O
def sp(Sm, P, rk):
    a_ = np.abs(Sm)[None] * P[:, None, None]; fl = np.floor(a_); r = (np.abs(Sm) - fl.sum(0)).astype(int); o = np.argsort(-((a_ - fl) + 1e-6 * rk), axis=0).argsort(0); return np.sign(Sm)[None] * (fl + (o < r[None]))
prof_of = lambda I, m: (lambda p: p / p.sum() if p.sum() > 0 else np.full(17, 1 / 17))(np.abs(I[:, m]).mean(1) if m.any() else np.ones(17))
# --- end of the copy
def tile(V, y, x, n=160):
    """V's (17, n, n) tile at window (y, x), edge-padded where it leaves the window"""
    H = V.shape[1]; a, b, c, d = max(0, y), min(H, y + n), max(0, x), min(H, x + n); T = np.asarray(V[:, a:b, c:d], np.float64)
    return np.pad(T, ((0, 0), (a - y, y + n - b), (c - x, x + n - d)), mode='edge')
def put(T, shape, ya, xa):
    """the 160 tile T placed with its corner at crop (ya, xa), cut to the crop"""
    o = np.zeros((T.shape[0],) + shape); sy0, sx0, sy1, sx1 = max(0, ya), max(0, xa), min(shape[0], ya + T.shape[1]), min(shape[1], xa + T.shape[2])
    if sy1 > sy0 and sx1 > sx0: o[:, sy0:sy1, sx0:sx1] = T[:, sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa]
    return o
def met(g, X):
    xx = float((X * X).sum()); gg = float((g * g).sum())
    if xx <= 0 or not np.isfinite(xx): return np.full(4, np.nan)
    f = float((g * X).sum()); ax = np.abs(X); X1 = np.stack([cv2.GaussianBlur(x.astype(np.float32), (0, 0), E.S63) for x in X]).astype(np.float64)
    return np.array([f, f / np.sqrt(gg * xx), float((g * g)[ax >= .1 * ax.max()].sum()) / gg, float(((X - X1) ** 2).sum()) / xx])
def run(a):
    E.filed(); E.pins(); E.md5f(ARMS2) == ARMS2_MD5 or E.stop('train3arms2 is not 65507e89'); px, a2, torch = E.frozen(); P = E.cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(a)
    nms, load = E.readers(px, a2, torch); rd = [f'T3__RP__1B__s{x}' for x in os.environ['EF_READERS'].split(',')]; GL.CACHE = f'{a.out}/cache'
    import items3, diag_ct as Q1; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; LW = json.load(open(f'{E.INK0A}/LAWS.json'))['depth']
    subs = [np.load(f'{a.out}/EF_GRAD__T3__RP__1B__s{s}.npz')['sub'] for s in (131, 132, 133, 134)]; all((x == subs[0]).all() for x in subs) or E.stop('readers on other letters'); sub = subs[0]; SM = int(os.environ.get('REACH_SMOKE', 0)); sub = sub[:SM] if SM else sub
    kl = {sc: np.bincount(np.array([int(np.floor(LW[f'1 {sc}']['c'] + r.uniform(-LW[f'1 {sc}']['a'], LW[f'1 {sc}']['a']) + r.random())) for r in [np.random.default_rng([8812, u]) for u in range(2000)]]) + 9, minlength=19) / 2000 for sc in ('PHerc0139', 'PHerc0814')}   #
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    for nm in [n for n in nms if n in rd]:
        f = f'{a.out}/REACH__{nm}.npz' if not SM else f'{os.environ["REACH_SMOKE_DIR"]}/SMOKE__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        m = load(nm); GL.CUR[0] = nm; Mx = np.full((len(sub), len(EDITS), 4), np.nan); info = np.zeros((len(sub), 3)); t = time.time()
        for w in sorted(set(z['w'][sub].tolist())):
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, _, _, sb = GL.wpass_cached(px, m, P, w, st, torch); okw = TX.okring(P, w)
            for i in np.flatnonzero(z['w'][sub] == w):
                q = int(sub[i]); k = K[q]; sc = str(z['scroll'][q]); r = I[int(z['item'][q])]; pL, pN = tuple(int(v) for v in z['own'][q]), tuple(int(v) for v in z['near'][q][0])
                Kt, Mt = items3.masks(P, r); int(r[3]) == w or E.stop('paint item in another window'); e = E.paint_of((q0, Mt), int(z['item'][q]), st[1], sc, Kt)
                g, Kc, (y0, x0), _ = GL.grad_at_chunked(m, V, st, S, sb, pL, k, torch); sh = Kc.shape; Bc = np.asarray(V[:, y0:y0 + sh[0], x0:x0 + sh[1]], np.float64)
                ren = lambda X: np.clip(np.rint(Bc + X), 0, 255) - Bc
                ty, tx = np.nonzero(Kt); ya, xa = pL[0] - ty.min() - y0, pL[1] - tx.min() - x0; h = height(tile(V, y0 + ya, x0 + xa)); rk = np.random.default_rng([8831, q]).random((17, 160, 160))
                pr = np.clip(e[:, Kt].mean(1), 0, None); blob = cv2.GaussianBlur(Kc.astype(np.float32), (0, 0), E.S25).astype(np.float64)
                if pr.sum() > 0: base = blob[None] * (pr / pr.sum())[:, None, None]; base *= 3.3 / base[:, Kc].mean()
                else: base = None
                acc = np.zeros((5, 4)); wsum = 0.
                for kk, wk in enumerate(kl[sc]):
                    if wk == 0: continue
                    ek = E.mv(e, kk - 9); ms = warp(ek, h, Mt); Ims = np.rint(ms); dec = sp(Ims.sum(0).astype(int), prof_of(Ims, Mt), rk)
                    row = [met(g, ren(put(ek, sh, ya, xa))), met(g, ren(put(ms, sh, ya, xa))), met(g, ren(put(dec, sh, ya, xa))), met(g, E.mv(base, kk - 9)) if base is not None else np.full(4, np.nan), met(g, put(ek, sh, ya, xa))]
                    acc += wk * np.array(row); wsum += wk
                Mx[i, :5] = acc / wsum
                c_ = int(P.comps[int(z['j'][q]), 1]); own = (np.asarray(P.lab[w]) == c_) | (np.asarray(P.hal[w]) == c_)
                yy, xx, Bl, T, nr, lo, _ = TX.estimate(V, TX.okring(P, w, own), pL, k)
                if nr >= TX.MINRING and not lo:
                    X = np.zeros((17,) + sh); X[:, yy - y0, xx - x0] = T - Bl; Mx[i, 5] = met(g, X); info[i, 0] = 1
                del g
                gN, KcN, (yn, xn), _ = GL.grad_at_chunked(m, V, st, S, sb, pN, k, torch); yy, xx, Bl, T, nr, lo, _ = TX.estimate(V, okw, pN, k)
                if nr >= TX.MINRING and not lo:
                    X = np.zeros((17,) + KcN.shape); X[:, yy - yn, xx - xn] = T - Bl; Mx[i, 6] = met(gN, X); info[i, 1] = 1
                info[i, 2] = base is not None; del gN
        np.savez(f + '.tmp.npz', sub=sub, M=Mx, info=info, meta=json.dumps(dict(reader=nm, code=E.md5f(os.path.abspath(__file__)), tx2=E.md5f(TX.__file__), efree=E.md5f(E.__file__), lowmem=E.md5f(GL.__file__), sec=time.time() - t, foot=E.YC.foot())))
        os.replace(f + '.tmp.npz', f); print(f'SAVED {nm}: {len(sub)} letters, {time.time() - t:.0f} s, peak {E.YC.foot()} (values not printed)', flush=True)
def lines(a):
    import proof3d as Q; z, K = E.load_props(a); Z = [np.load(f'{a.out}/REACH__T3__RP__1B__s{s}.npz') for s in (131, 132, 133, 134)]
    all(json.loads(str(x['meta']))['code'] == E.md5f(os.path.abspath(__file__)) for x in Z) or E.stop('saved by other code'); sub = Z[0]['sub']; pl = z['place'][sub]; P_ = sorted(set(pl)); g_ = np.searchsorted(P_, pl)
    def est(x):
        kk = np.isfinite(x).all(0); n = np.zeros((len(P_), 1)); np.add.at(n, (g_[kk], 0), 1); d = np.stack([np.bincount(g_[kk], weights=r[kk], minlength=len(P_)) / np.maximum(n[:, 0], 1) for r in x])
        return Q.est(n, {'1B': np.where(n[:, 0] > 0, d, np.nan)[:, :, None]})
    ln = lambda e, f='+.4f': f'{e[0]:{f}} [{e[0] - e[1]:{f}}, {e[0] + e[1]:{f}}]'; M = np.stack([x['M'] for x in Z])          # (4 readers, n, edits, mets)
    print(f'REACH (report-only; the lead item 1): frozen 1B RP s131-s134, mode W; EDIT-FREE (ii)\'s {len(sub)} letters, {len(P_)} places; the same chunked gradients, recomputed; place means, places resampled, readers as seeds, 95 %')
    print(f'  letters with D: {int(Z[0]["info"][:, 0].sum())}; with D0: {int(Z[0]["info"][:, 1].sum())}; with SMOOTH (paint profile > 0 somewhere): {int(Z[0]["info"][:, 2].sum())}')
    for j, mt in enumerate(METS):
        tr = (lambda x: np.abs(x)) if mt == 'COS' else (lambda x: x); print(f'  {mt + (" (|COS|)" if mt == "COS" else "")}:')
        for i, ed in enumerate(EDITS): print(f'    {ed:7s} {ln(est(tr(M[:, :, i, j])), "+.2e" if mt == "FIRST" else "+.4f")}')
    print('  paired, |COS| and FOOT, each edit minus D on the same letters:')
    for i, ed in enumerate(EDITS[:5]): print(f'    {ed:7s} - D: |COS| {ln(est(np.abs(M[:, :, i, 1]) - np.abs(M[:, :, 5, 1])))}; FOOT {ln(est(M[:, :, i, 2] - M[:, :, 5, 2]))}')
    print(f'    D - D0 : |COS| {ln(est(np.abs(M[:, :, 5, 1]) - np.abs(M[:, :, 6, 1])))}; FOOT {ln(est(M[:, :, 5, 2] - M[:, :, 6, 2]))}')
    print('  disclosed: PAINT, MS2 and MF2DEC are rendered (uint8 rounding against the crop\'s CT, about +-.5 level: it raises FINE and lowers |COS| for them only); PAINTU, SMOOTH, D and D0 are not. At L the MS host tile holds the real letter (training hosts are bare). the checker CHECKED c24641ec; PAINTU added at its advice.')
if __name__ == '__main__':
    import argparse; p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run', 'lines']); p.add_argument('out'); a = p.parse_args(); dict(run=run, lines=lines)[a.cmd](a)
