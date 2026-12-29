"""lab labelcheck (the test rules(c), the test rules 63e5c217; PF0_LABELCHECK.md): do TR2 (i)'s real faint letters sit off their labels?
Reader-free, report-only, CPU. Reuses basics.py (9ab417d2) read-only: geo(), edge(), dose(), lm(), centroid(), the letter canvas logic of basics.real(), and its synthetic draw (train3arms11 d4d7d2b9, cell 0B, seed 512, rng [ts, 8686, k, 0]).
Shift convention: surface[(dy, dx)] = mean rise over K moved by (dy, dx) (down / right for +): the argmax is where the ink sits relative to its label.
"""
import os, sys, json, time, argparse, resource
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
sys.path.insert(0, 'LABS/basics')
import basics as BS          # sets LE_DIALS, the paths, cv2 threads (4)
import numpy as np, cv2
HERE = f'{BS.LB}/labelcheck'; OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_LABELCHECK.txt'
PIN = {'basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', 'train3arms11.py': 'd4d7d2b9e2077f847cca05e7dde03d25'}
S6 = [(dy, dx) for dy in range(-6, 7) for dx in range(-6, 7)]; I00 = S6.index((0, 0)); PLANT = (2, -3); MINPX = 20; ISO = 24.
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def _mv(a, dy, dx):
    """a moved by (dy, dx), zero fill, no wrap (= train3arms11._mv's arithmetic)"""
    o = np.zeros_like(a); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
def surf(Rm, K, valid, plant=(0, 0)):
    """mean Rm over K moved by (dy, dx) + plant's move, valid px only; nan if < MINPX px. plant (py, px) moves K by (-py, -px) first, so the ink sits plant from the label"""
    K0 = _mv(K, -plant[0], -plant[1]) if plant != (0, 0) else K; out = np.full(len(S6), np.nan)
    for j, (dy, dx) in enumerate(S6):
        sel = _mv(K0, dy, dx) & valid
        if sel.sum() >= MINPX: out[j] = float(Rm[sel].mean())
    return out
def mask_other(lw, K, dil=2):
    """other labelled ink (window label ids not under K), dilated by dil px -> valid = ~that"""
    ids = np.setdiff1d(np.unique(lw[K]), [0]); oth = (lw > 0) & ~np.isin(lw, ids)
    return ~cv2.dilate(oth.astype(np.uint8), np.ones((2 * dil + 1, 2 * dil + 1), np.uint8)).astype(bool), oth
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30          # macOS: bytes
# ---------------------------------------------------------------- synthetic FE (B') views: control 2 and dry 1 (a)
def synthetic(n):
    import train3arms11 as Q
    BS.md5f(Q.__file__) == PIN['train3arms11.py'] or stop('train3arms11.py is not d4d7d2b9')
    a = argparse.Namespace(pack=f'{BS.FA}/data/cgen5/pack', split=f'{BS.FA}/data/a3speed/kit_real_v3/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main')
    cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); Sp = json.load(open(a.split)); t = time.time()
    D, TU, W, src, ink = Q.T3.world(a, px, a2, BS.CELL, BS.SEED, Sp, True); seed = Q.M.ts(BS.CELL, BS.SEED); print(f'synthetic world {time.time() - t:.0f} s; ts {seed}; peak RSS {rss():.1f} GB', flush=True)
    orig = Q.put2; CAP = []
    def put2w(s, B, i, e, ma, Eb, mb, w, ty, tx, key):
        out = orig(s, B, i, e, ma, Eb, mb, w, ty, tx, key); CAP.clear(); CAP.append(dict(s=s, B=np.array(B), i=i, w=w, ty=ty, tx=tx, key=tuple(int(q) for q in key), ua=out[0], ub=out[1])); return out
    Q.put2 = put2w; Q.MODE = 'FE'; Q.LOG = []; V = []; t = time.time()
    pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, BS.CELL, BS.SEED, src, ink), ink, px, seed)
    for k in range(n):
        pl.duo(np.random.default_rng([seed, 8686, k, 0])); c = CAP[-1]; s = c['s']; i = c['i']; j, dy, dx = c['key']; ty, tx, w = c['ty'], c['tx'], c['w']
        box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); Ka = np.asarray(s.ink_.lab[i]) == 1; Kb = Q._mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False)
        (sa_, _), (sb_, _) = Q.mr_s(s, w, ty, tx, i, c['key']); B = c['B'].astype(np.float64)
        for K, R, r in ((Ka, c['ua'], int(sa_)), (Kb, c['ub'], int(sb_))):
            if r < 0 or not K.any(): continue
            zs = [z for z in (r + 1, r + 2) if 0 <= z < 17]
            if not zs: continue
            Rm = np.mean([np.asarray(R, np.float64)[z] - B[z] for z in zs], 0); valid = ~cv2.dilate((((box > 0) & (box != 255)) & ~K).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            V.append(dict(place=str(s.w[w]), sf=surf(Rm, K, valid).tolist(), sfp=surf(Rm, K, valid, PLANT).tolist()))
        CAP.clear()
    Q.put2 = orig; print(f'FE synthetic: {n} pairs, {len(V)} views in {time.time() - t:.0f} s; peak RSS {rss():.1f} GB', flush=True); return V
# ---------------------------------------------------------------- real: TR2 (i), basics.real()'s canvases
def real(limit=None):
    import tr2 as T2, train3arms11 as Q
    E, cg5 = T2.E, T2.cg5; z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])
    P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())]); L = []; drop = {}; MRG = BS.MRG
    for w in sorted(set(z['w'][sel].tolist())):
        V = P.sv[w]; H, Wd = V.shape[1], V.shape[2]; lab = np.asarray(P.lab[w]); ok = lab == 0
        for q in np.flatnonzero(sel & (z['w'] == w)):
            if limit is not None and len(L) >= limit: break
            k = K[q]; s = float(z['surf'][q]); r = int(round(s)); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
            Kf = np.zeros((k.shape[0] + 2 * MRG, k.shape[1] + 2 * MRG), bool); Kf[MRG:MRG + k.shape[0], MRG:MRG + k.shape[1]] = k
            def box(p):
                oy, ox = p[0] - MRG, p[1] - MRG; b = (max(0, -oy), min(Kf.shape[0], H - oy), max(0, -ox), min(Kf.shape[1], Wd - ox))
                return b if b[0] <= MRG and b[1] >= MRG + k.shape[0] and b[2] <= MRG and b[3] >= MRG + k.shape[1] else None
            bo = box(own)
            if bo is None: drop['own K cut'] = drop.get('own K cut', 0) + 1; continue
            nps = [p for p in near if box(p) is not None][:2]
            if not nps: drop['no NEAR with K uncut'] = drop.get('no NEAR with K uncut', 0) + 1; continue
            bs = [bo] + [box(p) for p in nps]; cb = (max(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), min(b[3] for b in bs)); Kc = Kf[cb[0]:cb[1], cb[2]:cb[3]]
            cv = lambda p: np.asarray(V[:, p[0] - MRG + cb[0]:p[0] - MRG + cb[1], p[1] - MRG + cb[2]:p[1] - MRG + cb[3]], np.float64)
            Xo = cv(own); nc = [cv(p) for p in nps]; X1 = nc[0]; zs = [zz for zz in (r + 1, r + 2) if 0 <= zz < 17]
            oy, ox = own[0] - MRG + cb[0], own[1] - MRG + cb[2]; lw = lab[oy:oy + Kc.shape[0], ox:ox + Kc.shape[1]]; valid, _ = mask_other(lw, Kc)
            # isolation on the window (not the cropped canvas): other labelled ink within ISO px of K, edge to edge
            M2 = 32; y0, x0 = max(0, own[0] - M2), max(0, own[1] - M2); y1, x1 = min(H, own[0] + k.shape[0] + M2), min(Wd, own[1] + k.shape[1] + M2); Kw = np.zeros((y1 - y0, x1 - x0), bool); Kw[own[0] - y0:own[0] - y0 + k.shape[0], own[1] - x0:own[1] - x0 + k.shape[1]] = k
            _, othw = mask_other(lab[y0:y1, x0:x1], Kw, 0); dw = cv2.distanceTransform((~Kw).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); dmin = float(dw[othw].min()) if othw.any() else np.inf
            o = dict(place=str(z['place'][q]), w=int(w), s=s, n_near=len(nc), d_other=dmin, iso=bool(dmin > ISO), K_area=int(Kc.sum()), valid_K=float(valid[Kc].mean()))
            Rm = np.mean([Xo[zz] - X1[zz] for zz in zs], 0); o['sf'] = surf(Rm, Kc, valid).tolist(); o['sfp'] = surf(Rm, Kc, valid, PLANT).tolist()
            if len(nc) > 1:
                X2 = nc[1]; o['sf_mn'] = surf(np.mean([Xo[zz] - .5 * (X1[zz] + X2[zz]) for zz in zs], 0), Kc, valid).tolist(); o['sf_pl'] = surf(np.mean([X2[zz] - X1[zz] for zz in zs], 0), Kc, valid).tolist()
            din, dout, sd, C = BS.geo(Kc); zone = (dout <= 12) & valid; o['cen_off'] = (BS.centroid(np.where(zone, Rm, 0)) - BS.centroid(Kc)).tolist()
            # EDGE (basics.edge, own - NEAR 1, r+1..r+3, 9 sd bins) and the ring dose (8-20 px) with K moved by every shift: the table for the re-pin is read at the decided shift
            ED = []; RG = []
            for (dy, dx) in S6:
                Ks = _mv(Kc, dy, dx)
                if Ks.sum() != Kc.sum(): ED.append([np.nan] * len(BS.BINS)); RG.append(np.nan); continue
                _, do_, sd_, _ = BS.geo(Ks); ED.append(BS.edge(Xo, X1, sd_, r).tolist()); RG.append(BS.dose(Xo, X1, (do_ > 8) & (do_ <= 20), r))
            o['edge6'] = ED; o['ring6'] = RG
            # report-only: surface estimators vs real ink's own depth peak
            o['prof'] = [BS.lm(Xo, zz, Kc) - BS.lm(X1, zz, Kc) for zz in range(17)]; o['zpk'] = int(np.nanargmax(o['prof']))
            se = Q.s_ef(V, ok, own, k); o['s_mr'] = float(se[0]) if se[0] is not None else None
            cy, cx = own[0] + k.shape[0] // 2, own[1] + k.shape[1] // 2; ty, tx = int(np.clip(cy - 80, 0, H - 160)), int(np.clip(cx - 80, 0, Wd - 160)); Bt = np.asarray(V[:, ty:ty + 160, tx:tx + 160]); h = Q.height(Bt)
            Kt = np.zeros((H, Wd), bool); Kt[own[0]:own[0] + k.shape[0], own[1]:own[1] + k.shape[1]] = k; Kt = Kt[ty:ty + 160, tx:tx + 160]
            o['s_h'] = float(h[Kt].mean()) if Kt.any() else None
            L.append(o)
    return L, drop
def pins():
    for nm, f in (('basics.py', BS.__file__),): BS.md5f(f) == PIN[nm] or stop(f'{nm} changed')
    os.path.exists(CHECKED) and BS.md5f(os.path.abspath(__file__)) in open(CHECKED).read() or stop('CHECKED_EXT2_LABELCHECK.txt does not name this code')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['smoke', 'run']); p.add_argument('--n', type=int, default=300); a = p.parse_args(); me = BS.md5f(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
    if a.mode == 'smoke':          # plumbing only: 2 pairs, 3 real letters; prints keys, counts, shapes and RSS, never a statistic
        V = synthetic(2); print(f'SMOKE syn: {len(V)} views, keys {sorted(V[0])}, len sf {len(V[0]["sf"])}', flush=True)
        L, drop = real(3); print(f'SMOKE real: {len(L)} letters, keys {sorted(L[0])}; drops {drop}; edge6 {np.shape(L[0]["edge6"])}; code {me}; peak RSS {rss():.1f} GB', flush=True); sys.exit(0)
    pins(); f = f'{OUT}/LABELCHECK.json'; os.path.exists(f) and stop('LABELCHECK.json exists: one reading'); t0 = time.time(); print(f'lab labelcheck labelcheck.py {me}: FE {a.n} pairs, cell {BS.CELL} seed {BS.SEED}; TR2 (i)', flush=True)
    V = synthetic(a.n)          # synthetic FIRST (basics' import-order note: tr2 first leaves train3d.pool bound to fam3d's)
    L, drop = real(); print(f'real TR2 (i): {len(L)} letters, {len({l["place"] for l in L})} places, isolated {sum(l["iso"] for l in L)}; drops {drop}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB', flush=True)
    json.dump(dict(code=me, n=a.n, S6=S6, plant=PLANT, real=L, real_drop=drop, syn=V), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else (None if x is None else str(x))); os.replace(f + '.tmp', f)
    print(f'LABELCHECK.json {BS.md5f(f)} written; {time.time() - t0:.0f} s', flush=True)
