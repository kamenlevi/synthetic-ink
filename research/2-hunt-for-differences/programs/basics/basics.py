"""lab basics (NOTES_BASICS 18a58621): reader-free basics checklist, synthetic letters as the training code makes them vs real faint letters (TR2 (i) only). No reader, no score, no word.
SYNTHETIC: the painter lab's train3arms11.py (d4d7d2b9; modes X = MX, FS, FM, FE (B')), cell 0B, seed 512 (never 511: the fitted seed), drawn exactly as training draws (swapped(...).duo with rng [ts, 8686, k, 0], as gate_fe3x);
  put2 is wrapped (pass-through) to keep each view's host tile B, the RENDERED uint8 view (ua / ub), the masks m, the label outlines K (a: lab[i]; b: lab[j] moved, as mr_s) and the trained labels (ea -> 1 / eb -> 0 in view a; swapped in view b; 255 elsewhere).
  Paint P = rendered - B (what the net sees, after rounding and clipping). Input scaling: Mix(real RP pool, swap pool).at(k), k = 0..NB-1, exactly as training batches (augmentation included).
REAL: TR2 (i) letters (tr2.load_letters('i') 0c3bb45b, ok = RW.npz ok as GAPFILL), own site vs NEAR 1 (placebo NEAR 2 vs NEAR 1), canvases K + 24 px (covers the 8-20 px ring and sd <= 11), windows 0B TRAIN / 0A TEST (no_h1 asserted).
"""
import os, sys, json, time, argparse
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
LB = 'LABS/'; NX = 'LABS/first_painters/code/proxy4/next'; FA = 'LABS/first_painters/'
sys.path[:0] = [NX, f'{LB}/tratio2', f'{LB}/tratio']
import numpy as np, cv2
cv2.setNumThreads(4)
HERE = f'{LB}/basics'; OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_BASICS.txt'
PIN = {'train3arms11.py': 'd4d7d2b9e2077f847cca05e7dde03d25'}
ARMS = (('MX', 'X'), ('FS', 'FS'), ('FM', 'FM'), ('FE', 'FE')); CELL, SEED = '0B', 512
BINS = [(-1e9, -6), (-6, -4), (-4, -2), (-2, 0), (0, 2), (2, 4), (4, 6), (6, 8), (8, 11)]; BC = np.array([-7, -5, -3, -1, 1, 3, 5, 7, 9.5]); BN = ['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11']
OFFS = np.arange(-3, 9); SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi); ERODE, MINPX, MRG = 4, 20, 24
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5f(f): import hashlib; return hashlib.md5(open(f, 'rb').read()).hexdigest()
# ---------------------------------------------------------------- shared geometry and statistics (the SAME functions for real and synthetic)
def geo(K):
    """K (h, w) bool -> din (1-padded, as realism2.geom), dout, sd = dout - din, CORE = din > 4"""
    K = np.asarray(K, bool); din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return din, dout, dout.astype(np.float64) - din.astype(np.float64), din > ERODE
def lm(X, z, R): return float(np.log(max(np.asarray(X[z], np.float64)[R].mean(), 1e-6)))
def edge(X, Ref, sd, r):
    """log mean X - log mean Ref over layers r+1..r+3 (each layer's log, then the mean), per sd bin (nan if < 5 px or no layer)"""
    zs = [z for z in (r + 1, r + 2, r + 3) if 0 <= z < X.shape[0]]; out = np.full(len(BINS), np.nan)
    for j, (lo, hi) in enumerate(BINS):
        sel = (sd > lo) & (sd <= hi)
        if sel.sum() >= 5 and zs: out[j] = np.mean([lm(X, z, sel) - lm(Ref, z, sel) for z in zs])
    return out
def dose(X, Ref, C, r): zs = [z for z in (r + 1, r + 2) if 0 <= z < X.shape[0]]; return float(np.mean([lm(X, z, C) - lm(Ref, z, C) for z in zs])) if zs and C.sum() >= MINPX else np.nan
def depth(X, Ref, K, r):
    """log mean ratio over K per offset o = z - r, OFFS"""
    out = np.full(len(OFFS), np.nan)
    for j, o in enumerate(OFFS):
        z = r + o
        if 0 <= z < X.shape[0]: out[j] = lm(X, z, K) - lm(Ref, z, K)
    return out
def bands(x):
    x = np.asarray(x, np.float32); g1 = cv2.GaussianBlur(x, (0, 0), SIGF); g2 = cv2.GaussianBlur(x, (0, 0), SIGM); return x - g1, g1 - g2
def dcv(X, Ref, C, r):
    """(FINE, MIDDLE) dCV at r+1 and r+2 over CORE: (log rms band X - log rms band Ref) - (log mean X - log mean Ref) -> (2 layers, 2 bands)"""
    out = np.full((2, 2), np.nan)
    if C.sum() < MINPX: return out
    for i, z in enumerate((r + 1, r + 2)):
        if not 0 <= z < X.shape[0]: continue
        bx, br = bands(X[z]), bands(Ref[z]); dm = lm(X, z, C) - lm(Ref, z, C)
        for b in range(2): out[i, b] = .5 * np.log(max((bx[b][C].astype(np.float64) ** 2).mean(), 1e-12)) - .5 * np.log(max((br[b][C].astype(np.float64) ** 2).mean(), 1e-12)) - dm
    return out
def width(K):
    """stroke width: 2 x the median inside distance on the ridge (3 x 3 local maxima of din inside K)"""
    K = np.asarray(K, bool)
    if K.sum() < 5: return np.nan
    din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; rid = K & (din >= cv2.dilate(din, np.ones((3, 3), np.uint8))); return float(2 * np.median(din[rid])) if rid.any() else np.nan
def shape_stats(K):
    """area, bbox h, bbox w, components (8-conn), principal-axis angle (deg, 0..180), stroke width"""
    K = np.asarray(K, bool); ys, xs = np.nonzero(K); n = cv2.connectedComponents(K.astype(np.uint8), connectivity=8)[0] - 1
    c = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else np.eye(2); ev, evec = np.linalg.eigh(c); ang = float(np.degrees(np.arctan2(evec[1, -1], evec[0, -1])) % 180)
    return [float(K.sum()), float(np.ptp(ys) + 1), float(np.ptp(xs) + 1), float(n), ang, width(K)]
def air_side_low(X): return bool(np.asarray(X[:3], np.float64).mean() < np.asarray(X[-3:], np.float64).mean())      # the darker end of the stack is air (as train3arms height())
def centroid(Wt):
    Wt = np.clip(np.asarray(Wt, np.float64), 0, None); s = Wt.sum()
    if s <= 0: return np.array([np.nan, np.nan])
    ys, xs = np.indices(Wt.shape); return np.array([(ys * Wt).sum() / s, (xs * Wt).sum() / s])
# ---------------------------------------------------------------- synthetic: one view
def syn_view(B, R, m, K, lab, s_, box):
    """B host tile (17,160,160) uint8, R rendered uint8, m paint mask, K label outline, lab trained label of this view (1 / 0 / 255), s_ the view's rounded surface (-1 none), box = the window label under the tile"""
    Bf = np.asarray(B, np.float64); P = np.asarray(R, np.float64) - Bf; din, dout, sd, C = geo(K); Ab = np.abs(P); tot = Ab.sum()
    Sup = (Ab > 0).any(0); kA = max(K.sum(), 1); o = {}
    o['area_sup_K'] = float(Sup.sum() / kA); o['area_m_K'] = float(m.sum() / kA); o['iou_sup_K'] = float((Sup & K).sum() / max((Sup | K).sum(), 1)); o['iou_m_K'] = float((m & K).sum() / max((m | K).sum(), 1))
    o['sup_out_K'] = float((Sup & ~K).sum() / max(Sup.sum(), 1)); o['K_no_paint'] = float((K & ~Sup).sum() / kA)
    o['mass_out_K'] = float(Ab[:, ~K].sum() / tot) if tot > 0 else np.nan
    o['mass_lab1'], o['mass_lab0'], o['mass_lab255'] = ((float(Ab[:, lab == v].sum() / tot) if tot > 0 else np.nan) for v in (1, 0, 255))
    o['K_lab1'] = float(((lab == 1) & K).sum() / kA); o['lab1_painted'] = float(((lab == 1) & Sup).sum() / max((lab == 1).sum(), 1)); o['lab0_painted'] = float(((lab == 0) & Sup).sum() / max((lab == 0).sum(), 1))
    o['reach95'] = float(np.percentile(sd[Sup], 95)) if Sup.any() else np.nan; o['reach_max'] = float(sd[Sup].max()) if Sup.any() else np.nan
    o['cen_off'] = (centroid(Ab.sum(0)) - centroid(K)).tolist(); o['iou_flipLR'], o['iou_flipUD'], o['iou_T'] = (float((Sup & F).sum() / max((Sup | F).sum(), 1)) for F in (K[:, ::-1], K[::-1], K.T if K.shape[0] == K.shape[1] else K))
    o['w_K'], o['w_sup'], o['w_m'] = width(K), width(Sup), width(m)
    lowair = air_side_low(B); o['air_low'] = lowair
    if s_ >= 0:
        r = int(s_); za = np.arange(17) < r if lowair else np.arange(17) > r; o['mass_air'] = float(Ab[za].sum() / tot) if tot > 0 else np.nan
        Rf = np.asarray(R, np.float64); o['edge'] = edge(Rf, Bf, sd, r).tolist(); o['dose'] = dose(Rf, Bf, C, r); o['depth'] = depth(Rf, Bf, K, r).tolist(); o['dcv'] = dcv(Rf, Bf, C, r).tolist()
        pk = np.abs(P[:, K]).mean(1) if K.any() else np.zeros(17); o['peak_off'] = int(np.argmax(pk)) - r if pk.max() > 0 else None
        o['clip255'] = float(((np.asarray(R) == 255) & (Ab > 0)).sum() / max((Ab > 0).sum(), 1)); o['grey_core_mean'] = float(Bf[r + 1][C].mean()) if C.any() and r + 1 < 17 else np.nan
    o['mass_on_box1'] = float(Ab[:, (box == 1) & ~K].sum() / tot) if tot > 0 else np.nan; o['mass_on_box255'] = float(Ab[:, (box == 255) & ~K].sum() / tot) if tot > 0 else np.nan
    o['K_on_box1'] = float(((box == 1) & K).sum() / kA); o['K_on_box0'] = float(((box == 0) & K).sum() / kA); o['tile_box1'] = float((box == 1).mean())
    o['d_K_box1'] = float(dout[(box == 1) & ~K].min()) if ((box == 1) & ~K).any() else np.nan
    o['shape'] = shape_stats(K); return o
def synthetic(n, nb, smoke=False):
    import train3arms11 as Q
    md5f(Q.__file__) == PIN['train3arms11.py'] or stop('train3arms11.py is not d4d7d2b9')
    a = argparse.Namespace(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main')
    cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); Sp = json.load(open(a.split)); t = time.time()
    D, TU, W, src, ink = Q.T3.world(a, px, a2, CELL, SEED, Sp, True); seed = Q.M.ts(CELL, SEED); print(f'synthetic world {time.time() - t:.0f} s; ts {seed}', flush=True)
    orig = Q.put2; CAP = []
    def put2w(s, B, i, e, ma, Eb, mb, w, ty, tx, key):
        out = orig(s, B, i, e, ma, Eb, mb, w, ty, tx, key); CAP.append(dict(s=s, B=np.array(B), i=i, ma=ma, mb=mb, w=w, ty=ty, tx=tx, key=tuple(int(q) for q in key), ua=out[0], ub=out[1], log=Q.LOG[-1])); return out
    Q.put2 = put2w; RES = {}; SC = {}
    for arm, mode in ARMS:
        Q.MODE = mode; Q.LOG = []; CAP.clear(); pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, CELL, SEED, src, ink), ink, px, seed); V = []; FED = []; t = time.time()
        for k in range(n):
            va, vb, la, lb, bare, _ = pl.duo(np.random.default_rng([seed, 8686, k, 0])); c = CAP[-1]; s = c['s']; i = c['i']; j, dy, dx = c['key']; ty, tx, w = c['ty'], c['tx'], c['w']
            t_ = np.asarray(s.ink_.lab[i]); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); blank = np.where(t_ == 255, box == 0, t_ == 0) | (t_ == 1)
            Ka = t_ == 1; Kb = Q._mv(np.asarray(s.ink_.lab[j]) == 1, dy, dx, False); ea, eb = Ka & ~c['mb'], Kb & ~c['ma'] & blank
            la_t = np.full((160, 160), 255, np.uint8); la_t[ea] = 1; la_t[eb] = 0; lb_t = np.where(la_t == 255, 255, 1 - np.minimum(la_t, 1)).astype(np.uint8)
            (sa_, _), (sb_, _) = Q.mr_s(s, w, ty, tx, i, c['key']); sa_, sb_ = int(sa_), int(sb_); lg = c['log']          # the checker 21:21: every arm's surfaces from train3arms11.mr_s, unchanged; LOG's s / sb must agree where logged
            for nm_, v_ in (('s', sa_), ('sb', sb_)):
                if lg.get(nm_) is not None and int(lg[nm_]) != v_: stop(f'{arm}: mr_s {nm_} {v_} differs from LOG {lg[nm_]}')
            SC[arm] = SC.get(arm, [0, 0, 0]); SC[arm][0] += 2; SC[arm][1] += (sa_ >= 0) + (sb_ >= 0); SC[arm][2] += sum(lg.get(x) is not None for x in ('s', 'sb'))
            pa = syn_view(c['B'], c['ua'], c['ma'], Ka, la_t, sa_, box); pb = syn_view(c['B'], c['ub'], c['mb'], Kb, lb_t, sb_, box)
            pa.update(view='a', place=s.w[w], dKab=float(np.linalg.norm(centroid(Ka) - centroid(Kb))), Kb_in_ma=float((Kb & c['ma']).sum() / max(Kb.sum(), 1)), K_cut_by_mb=float((Ka & c['mb']).sum() / max(Ka.sum(), 1)), ink_K_eq=bool(np.array_equal(Ka, np.unpackbits(ink.K[i]).reshape(160, 160).astype(bool))) if hasattr(ink, 'K') else None)
            pb.update(view='b', place=s.w[w])
            for v_, l_, p_ in ((va, la, pa), (vb, lb, pb)):          # the fed crop (normalised, before augmentation): paint vs label alignment
                d_ = np.asarray(v_, np.float64) - np.asarray(bare, np.float64); Am = np.abs(d_).sum(0); l1 = l_ == 1
                p_['fed_cen_off'] = (centroid(Am) - centroid(l1)).tolist() if l1.any() else None; p_['fed_contrast'] = float(np.asarray(v_, np.float64)[:, l1].mean() - np.asarray(v_, np.float64)[:, l_ == 0].mean()) if l1.any() and (l_ == 0).any() else None
                p_['fed_bare_contrast'] = float(np.asarray(bare, np.float64)[:, l1].mean() - np.asarray(bare, np.float64)[:, l_ == 0].mean()) if l1.any() and (l_ == 0).any() else None
            V += [pa, pb]
        print(f'{arm}: {n} pairs in {time.time() - t:.0f} s; views {SC[arm][0]}, with s >= 0 {SC[arm][1]}, LOG carried s / sb on {SC[arm][2]} (all equal to mr_s)', flush=True)
        SC[arm][1] == SC[ARMS[0][0]][1] or stop(f'{arm}: {SC[arm][1]} views with s >= 0, MX had {SC[ARMS[0][0]][1]}: the arms do not share their surfaces')
        real = Q.T3.pool('RP', a2, px, D, TU, W, CELL, SEED, src, None); mix = Q.X.Mix(real, pl, seed)
        for k in range(nb):
            X, Y = mix.at(k)
            for q in range(16):
                x = np.asarray(X[q], np.float64); y = Y[q]; kind = 'syn' if q in (6, 7, 14, 15) else 'real_ink' if q < 8 else 'blank'
                FED.append(dict(kind=kind, mean=float(x.mean()), std=float(x.std()), p01=float(np.percentile(x, 1)), p99=float(np.percentile(x, 99)), finite=bool(np.isfinite(x).all()), n1=int((y == 1).sum()), n0=int((y == 0).sum()), n255=int((y == 255).sum()),
                                con=float(x[:, y == 1].mean() - x[:, y == 0].mean()) if (y == 1).any() and (y == 0).any() else None, conz=(x[:, y == 1].mean(1) - x[:, y == 0].mean(1)).tolist() if (y == 1).any() and (y == 0).any() else None))
        RES[arm] = dict(views=V, fed=FED); print(f'{arm}: {nb} batches fed', flush=True)
        if smoke: print(f'SMOKE {arm}: {len(V)} views, keys {sorted(V[0])[:8]}..., fed {len(FED)}', flush=True)
    Q.put2 = orig; return RES
# ---------------------------------------------------------------- real: TR2 (i)
def real(limit=None):
    import tr2 as T2, tratio as TR
    E, cg5 = T2.E, T2.cg5; z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])
    P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())]); L = []; drop = {}
    for w in sorted(set(z['w'][sel].tolist())):
        V = P.sv[w]; H, Wd = V.shape[1], V.shape[2]; lab = np.asarray(P.lab[w])
        for q in np.flatnonzero(sel & (z['w'] == w)):
            if limit is not None and len(L) >= limit: break
            k = K[q]; s = float(z['surf'][q]); r = int(round(s)); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
            Kf = np.zeros((k.shape[0] + 2 * MRG, k.shape[1] + 2 * MRG), bool); Kf[MRG:MRG + k.shape[0], MRG:MRG + k.shape[1]] = k
            def box(p):          # the canvas part inside the window, canvas coords; None if K itself is cut (as tratio.regions' cut)
                oy, ox = p[0] - MRG, p[1] - MRG; b = (max(0, -oy), min(Kf.shape[0], H - oy), max(0, -ox), min(Kf.shape[1], Wd - ox))
                return b if b[0] <= MRG and b[1] >= MRG + k.shape[0] and b[2] <= MRG and b[3] >= MRG + k.shape[1] else None
            bo = box(own)
            if bo is None: drop['own K cut'] = drop.get('own K cut', 0) + 1; continue
            nps = [p for p in near if box(p) is not None][:2]
            if not nps: drop['no NEAR with K uncut'] = drop.get('no NEAR with K uncut', 0) + 1; continue
            bs = [bo] + [box(p) for p in nps]; cb = (max(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), min(b[3] for b in bs)); Kc = Kf[cb[0]:cb[1], cb[2]:cb[3]]          # the common canvas: same px set at every site
            cv = lambda p: np.asarray(V[:, p[0] - MRG + cb[0]:p[0] - MRG + cb[1], p[1] - MRG + cb[2]:p[1] - MRG + cb[3]], np.float64)
            Xo = cv(own); nc = [cv(p) for p in nps]
            din, dout, sd, C = geo(Kc); o = dict(place=str(z['place'][q]), scroll=str(z['scroll'][q]), w=int(w), s=s, n_near=len(nc))
            X1 = nc[0]; o['edge'] = edge(Xo, X1, sd, r).tolist(); o['dose'] = dose(Xo, X1, C, r); o['depth'] = depth(Xo, X1, Kc, r).tolist(); o['dcv'] = dcv(Xo, X1, C, r).tolist(); o['air_low'] = air_side_low(Xo)
            ring = (dout > 8) & (dout <= 20); o['ring_dose'] = dose(Xo, X1, ring, r); o['grey_core_mean'] = float(Xo[r + 1][C].mean()) if C.any() and r + 1 < 17 else np.nan
            if len(nc) > 1: X2 = nc[1]; o['pl_edge'] = edge(X2, X1, sd, r).tolist(); o['pl_dose'] = dose(X2, X1, C, r); o['pl_depth'] = depth(X2, X1, Kc, r).tolist(); o['pl_dcv'] = dcv(X2, X1, C, r).tolist()
            Rm = np.mean([Xo[zz] - X1[zz] for zz in (r + 1, r + 2) if 0 <= zz < 17], 0); zone = dout <= 8; o['cen_off'] = (centroid(np.where(zone, Rm, 0)) - centroid(Kc)).tolist()
            o['rise_K'] = float(Rm[Kc].mean()); o['rise_shift'] = {f'{dy},{dx}': float(Rm[np.roll(np.roll(Kc, dy, 0), dx, 1)].mean()) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)}
            oy, ox = own[0] - MRG + cb[0], own[1] - MRG + cb[2]; lw = lab[oy:oy + Kc.shape[0], ox:ox + Kc.shape[1]]; oth = (lw > 0) & ~cv2.dilate(Kc.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            o['d_K_other_ink'] = float(dout[oth].min()) if oth.any() else np.nan; o['lab_on_K_ink'] = float((lw[Kc] == 1).mean()); o['shape'] = shape_stats(Kc); L.append(o)
    return L, drop
def pins():
    os.path.exists(CHECKED) and md5f(os.path.abspath(__file__)) in open(CHECKED).read() or stop('CHECKED_EXT2_BASICS.txt does not name this code')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['smoke', 'run']); p.add_argument('--n', type=int, default=300); p.add_argument('--nb', type=int, default=40); a = p.parse_args(); me = md5f(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
    if a.mode == 'smoke':          # plumbing only: 2 pairs, 1 batch, 3 real letters; prints keys and counts, never a statistic
        R = synthetic(2, 1, True); L, drop = real(3); print(f'SMOKE real: {len(L)} letters, keys {sorted(L[0])}; drops {drop}; code {me}', flush=True); sys.exit(0)
    pins(); f = f'{OUT}/BASICS.json'; os.path.exists(f) and stop('BASICS.json exists: one reading'); t0 = time.time(); print(f'lab basics basics.py {me}: n {a.n} pairs / arm, {a.nb} fed batches / arm, cell {CELL} seed {SEED}', flush=True)
    R = synthetic(a.n, a.nb)          # synthetic FIRST, as the smoke: importing tr2 / tratio first leaves train3d.pool bound to fam3d's (crash 21:51, nothing written)
    L, drop = real(); print(f'real TR2 (i): {len(L)} letters, {len({l["place"] for l in L})} places; drops {drop}; {time.time() - t0:.0f} s', flush=True); json.dump(dict(code=me, n=a.n, nb=a.nb, real=L, real_drop=drop, syn=R), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)); os.replace(f + '.tmp', f)
    print(f'BASICS.json {md5f(f)} written; {time.time() - t0:.0f} s', flush=True)
