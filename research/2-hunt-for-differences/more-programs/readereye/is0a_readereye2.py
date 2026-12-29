"""lab readereye6 IS0A copy (the judge (231)(4) ee4a0399): readereye2.py b8ea91a5 copied unchanged except the IS0A block (reader set A3 R-0A s1-s3, md5-pinned; its own window caches;
output tag IS0A / IS0AT3; its own CHECKED and PF0 files). RF arm only. Diff: logs/is0a_readereye2.diff.
lab readereye pass 2 (the judge (196)(B)): FE2's (and later FE3's) frozen paint through the same frozen real-ink readers, same TR2 (i) hosts, K-only MOVED / PLACM (A2 / A3),
everything else from readereye.py (imported unchanged, md5-pinned): versions BARE, MOVED, PLACM, FE2 [, FE3]; records SC (HUG score on K), A2 / A3 (hooks), PA (part insertion), DS (descriptors).
FE2 = the painter lab's frozen train3arms12.fe2(B, E, m, s_, K) (md5-pinned), one view: B = the host canvas (T.canvas, as FS / FM), K = the letter's outline on it, m = K, s_ = round(s),
E = S / 17 on K at every layer (so k = F_FE2 * S / KREF_H), S = a faint donor strength drawn per host (rng [1962, host index]) from the painter lab's FE2_VIEWS_512.npz call_S (training-side ink store only;
TR2 (i) windows are in no donor bank). Rendered clip(rint(B + O)) on O != 0. The host is skipped for FE2 if the support (sd_K < 11) meets the canvas edge (as A3).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import readereye as R
np, H, T, P3, E, YC, cv2, cg5, PH = R.np, R.H, R.T, R.P3, R.E, R.YC, R.cv2, R.cg5, R.PH
RE_MD5 = '96c47a3254dd1879381cb1c3586adcd1'
FZ = 'LABS/first_painters/code/frozen/proxy4/next'
VIEWS, VIEWS_MD5 = 'LABS/first_painters/data/teach/fe2/FE2_VIEWS_512.npz', '83449d63c790c151c8a17dea8ccb9708'
CHECKED2 = f'{R.HERE}/CHECKED_EXT2_IS0A.txt'; ARM = os.environ.get('RE2_ARM', 'RF'); RSET = os.environ.get('IS0A_SET', 'A3'); TAG = {'A3': 'IS0A', 'T3': 'IS0AT3'}[RSET]          # IS0A: RF arm only; A3 = A3 R-0A s1-s3 (fresh); T3 = the T3 RP readers (bridge: must reproduce out/RF bitwise)
ARM == 'RF' or (print('REFUSED / STOP: IS0A runs the RF arm only', flush=True), sys.exit(1))
A3W = 'LABS/first_painters/data/pod_out/a3-main-0a/out'          # (231)(4)(2): the A3 arm the lead named, R-0A s1-s3; weights .pt (RESULT_MAIN.json e0c03712 out_md5) and the named zips, both pinned
A3PIN = {'A3__R__0A__s1': ('bfc6e958e36c6161c4f1bf6cfb868070', '1d1a2296d9fc84e89bfdcc294b81e29c'), 'A3__R__0A__s2': ('7119fdc25e639bc9bfeaa461409a5334', '64321a1b10a1960196e8504ad3f9872d'), 'A3__R__0A__s3': ('f1edbb52ce7d2e295b25898dd99aa574', '670b2f0b9c0c764a84cd07ea788c3e24')}
A3RES, A3RES_MD5, STEM3_MD5 = f'{A3W}/RESULT_MAIN.json', 'e0c03712', '2e1ba3f290e96fd6395a744c089e223b'          # stem3.py as A3 trained it (RESULT_MAIN code) = the harness's T3.stem3
IS0A_CACHE = f'{R.HERE}/is0a_cache'
ARMS_SRC = {'FE2': (f'{FZ}/train3arms12.py', '8ad0b2f66cb35df23414d65e950b3c7f', 'fe2'), 'FE3': (f'{FZ}/train3arms15.py', 'ebc6a6be7d5ffe8c0af8f39e4d5925c3', 'fe3')}; ARMS_SRC['D1'] = ARMS_SRC['D3'] = ARMS_SRC['D5'] = ARMS_SRC['D7'] = ARMS_SRC['D9'] = ARMS_SRC['D11'] = ARMS_SRC['RF'] = ARMS_SRC['FE3']          # FE3 FINAL (the painter lab 01:36; (204)); s_ = rint(e4(V, ok, p, k)), ok = px.allow_of(t, pap) (the window's blank label, = s_ef's ok)
A12_PATH, A12_MD5, FN = ARMS_SRC[ARM]
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
_A = []
def a12():
    if not _A:
        R.md5(R.__file__) == RE_MD5 or stop('readereye.py is not the checked 96c47a32')
        (A12_MD5 and R.md5(A12_PATH) == A12_MD5) or stop(f'{os.path.basename(A12_PATH)} not pinned / not the frozen md5'); (VIEWS_MD5 and R.md5(VIEWS) == VIEWS_MD5) or stop('FE2_VIEWS not pinned')
        sys.path.insert(0, FZ); import importlib.util as IU; sp = IU.spec_from_file_location(os.path.basename(A12_PATH)[:-3], A12_PATH); mod = IU.module_from_spec(sp); sp.loader.exec_module(mod)
        zv = np.load(VIEWS); S = np.asarray(zv['call_S'], float)[np.isin(zv['call_role'], ['a', 'b'])]; S = S[np.isfinite(S) & (S > 0)];          # roles a / b (the painter lab 01:05), 600 values
        len(S) or stop('no donor strengths'); _A.extend([mod, S])
    return _A
def paint_fe2(V, p, k, s, i, ok=None):
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return None
    if ARM == 'FE3':
        e = A.e4(V, ok, tuple(p), k)
        if e is None: return None          # ring < 200 px: not painted (the painter lab), counted as skipped
        s_ = int(np.rint(e))
    else: s_ = int(round(s))
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.
    O = np.asarray(getattr(A, FN)(B, Ef, Kc, s_, Kc), np.float64); sel = np.abs(O).max(0) > 0; np.any(sel & ~sup) and stop('FE2 painted outside its support')
    ii, jj, val, *_ = P3.render(B.astype(np.float32), O.astype(np.float32), sel); return (y0 + ii, x0 + jj, val)
D1V = ['V2', 'V3', 'V4']; D1_GAIN = 1.5          # (210) D1: V2 = FE3's window at s+0..+3 of round(s) (s_ = round(s) + 1, FE3 paints s_-1..s_+2); V3 = FE3 at its E4 anchor with E x 1.5; V4 (BESIDE, not in (210)) = FE3 at its E4 anchor, normal E, painted on the PLACM-pasted host (numerator V4 - PLACM)
def paint_d1(V, p, k, s, i, ok, p2):
    """-> {V2, V3, V4: (rows, cols, uint8) | None}; same canvas, support, skip rules and S draw as paint_fe2 (FE3)"""
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc); out = dict.fromkeys(D1V)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return out
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.; e = A.e4(V, ok, tuple(p), k); s1 = None if e is None else int(np.rint(e))
    def one(Bx, E_, s_, extra=None):
        O = np.asarray(getattr(A, FN)(Bx, E_, Kc, s_, Kc), np.float64); sel = np.abs(O).max(0) > 0; np.any(sel & ~sup) and stop('FE3 painted outside its support')
        if extra is not None: sel = sel | extra
        ii, jj, val, *_ = P3.render(Bx.astype(np.float32), O.astype(np.float32), sel); return (y0 + ii, x0 + jj, val)
    out['V2'] = one(B, Ef, int(round(s)) + 1)
    if s1 is not None:
        out['V3'] = one(B, D1_GAIN * Ef, s1)
        pl = None if p2 is None else R.paste(V, p2, p, k)
        if pl is not None:
            Bp = B.copy(); yd, xd, vv = pl; Bp[:, yd - y0, xd - x0] = vv; pm = np.zeros(Kc.shape, bool); pm[yd - y0, xd - x0] = True; out['V4'] = one(Bp, Ef, s1, pm)
    return out
D3V = [f'A{j}{x}' for j in (1, 2, 3, 4) for x in ('M', 'P')]; D3_SIG = 1.5          # (211) 2b347fd0 D3: ablations of the K-only paste (M = MOVED's, P = PLACM's), each inside K (the paste is K exactly, DIL 0)
def ablate(V, pst, p, k, s, j, i):
    """the paste (yd, xd, vals (17, n)) with ablation j inside K: 1 = per-layer mean over K; 2 = per-layer Gaussian low-pass sigma 1.5 px, normalized within K (blur(v K) / blur(K));
    3 = residual about the per-layer mean phase-randomized on the K bounding box (one white-noise phase field per host, rng [2111, i], shared by all layers and by M / P; result taken on K and
    rescaled to the residual's own std over K per layer); 4 = per pixel, layers round(s)+0..+3 replaced by their mean (keeps each px's total over those layers). -> (yd, xd, uint8)"""
    yd, xd, vv = pst; v = vv.astype(np.float64); ky, kx = np.nonzero(k); y, x = yd - p[0], xd - p[1]
    if j == 1: v = np.repeat(v.mean(1, keepdims=True), v.shape[1], 1)
    elif j == 2:
        Km = k.astype(np.float64); dn = cv2.GaussianBlur(Km, (0, 0), D3_SIG, borderType=cv2.BORDER_CONSTANT)
        for zl in range(v.shape[0]):
            L_ = np.zeros(k.shape); L_[y, x] = v[zl]; v[zl] = (cv2.GaussianBlur(L_, (0, 0), D3_SIG, borderType=cv2.BORDER_CONSTANT) / dn)[y, x]
    elif j == 3:
        ph = np.angle(np.fft.fft2(np.random.default_rng([2111, int(i)]).standard_normal(k.shape)))
        for zl in range(v.shape[0]):
            mu = v[zl].mean(); r = v[zl] - mu; sd = r.std(); L_ = np.zeros(k.shape); L_[y, x] = r; F_ = np.fft.fft2(L_); q_ = np.real(np.fft.ifft2(np.abs(F_) * np.exp(1j * (np.angle(F_) + ph))))[y, x]
            q_ = q_ - q_.mean(); v[zl] = mu + (q_ * (sd / q_.std()) if q_.std() > 0 else 0)
    elif j == 4:
        r0 = int(round(s)); L = [zl for zl in range(r0, r0 + 4) if 0 <= zl < v.shape[0]]; v[L] = v[L].mean(0, keepdims=True)
    return yd, xd, np.clip(np.rint(v), 0, 255).astype(np.uint8)
def paint_d3(V, p, k, s, i, own, p2):
    mv = R.paste(V, own, p, k); pl = None if p2 is None else R.paste(V, p2, p, k); out = {}
    for j in (1, 2, 3, 4): out[f'A{j}M'] = None if mv is None else ablate(V, mv, p, k, s, j, i); out[f'A{j}P'] = None if pl is None else ablate(V, pl, p, k, s, j, i)
    return out
D5V = ['V5', 'V6', 'V5P', 'V6P']          # (214) 841d83a8: V5 = FE3 re-profiled radially to TABLE v2.1's real EDGE row; V6 = FE3 x c (per host) to V5's added total over K at rint(E4)+1..+2; V5P / V6P = the same painted on the PLACM-pasted host ((B) v3 form, beside)
T21_FE3 = np.array([.058, .047, .043, .039, .033, .028, .022, .015, .005]); T21_REAL = np.array([.059, .062, .056, .050, .041, .032, .024, .016, .007])          # RESULT_DIFFTABLE_FE3 EDGE row (TABLE v2.1), bins <=-6 .. 8..11 (basics.BINS)
T21_BC = np.array([-7, -5, -3, -1, 1, 3, 5, 7, 9.5]); T21_G = np.r_[1.0, T21_REAL[1:] / T21_FE3[1:]]          # bin centres = basics.BC; the core bin's factor is held at 1 ("core unchanged"); np.interp between centres, clamped outside (as FE's w)
def sd_of(Kc):
    """sd = dout - din from K, exactly as basics.geo / train3arms15.w_fe (din on the 1-padded mask)"""
    K_ = np.asarray(Kc, bool); din = cv2.distanceTransform(np.pad(K_, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K_).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dout.astype(np.float64) - din.astype(np.float64)
def paint_d5(V, p, k, s, i, ok, p2):
    """-> {V5, V6, V5P, V6P: (rows, cols, uint8) | None}; same canvas, support, skip rules, S draw and E4 anchor as FE3 (paint_fe2 / paint_d1)"""
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc); out = dict.fromkeys(D5V)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return out
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.; e = A.e4(V, ok, tuple(p), k)
    if e is None: return out
    s1 = int(np.rint(e)); g = np.interp(sd_of(Kc), T21_BC, T21_G); zd = [z_ for z_ in (s1 + 1, s1 + 2) if 0 <= z_ < B.shape[0]]
    def two(Bx, extra=None):
        O = np.asarray(getattr(A, FN)(Bx, Ef, Kc, s1, Kc), np.float64); O5 = O * g[None]; c = float(O5[zd][:, Kc].sum() / O[zd][:, Kc].sum()) if zd and O[zd][:, Kc].sum() > 0 else np.nan
        if not np.isfinite(c): return None, None
        res = []
        for Ox in (O5, O * c):
            sel = np.abs(Ox).max(0) > 0; np.any(sel & ~sup) and stop('D5 painted outside its support')
            if extra is not None: sel = sel | extra
            ii, jj, val, *_ = P3.render(Bx.astype(np.float32), Ox.astype(np.float32), sel); res.append((y0 + ii, x0 + jj, val))
        return res
    out['V5'], out['V6'] = two(B)
    pl = None if p2 is None else R.paste(V, p2, p, k)
    if pl is not None:
        Bp = B.copy(); yd, xd, vv = pl; Bp[:, yd - y0, xd - x0] = vv; pm = np.zeros(Kc.shape, bool); pm[yd - y0, xd - x0] = True; out['V5P'], out['V6P'] = two(Bp, pm)
    return out
D7V = ['V1', 'V7', 'V8', 'V1P', 'V7P', 'V8P']          # (216) f0654c6d (c) as amended by (217) 6fddf9c0: V1 = FE3 as is (re-scored in the pass for pairing); V7 = FE3 + real's E4 profile at -6..-2, +3..+4 on K; V8 = FE3 x c (per host) to V7's integrated dose; xP = the same on the PLACM-pasted host ((B) v3 form, beside)
MU7 = {-6: 0.021798627988934026, -5: 0.02924299683810667, -4: 0.03305281080719801, -3: 0.02754918589574398, -2: 0.025455289687339115, 3: 0.032986551252242126, 4: 0.007179468898698949}          # lab depth depth/out/TABLES.json 425137eb partA/E4 'prof' (own - NEAR 1, log mean over K, place means), offsets from rint(E4); core -1..+2 not added (FE3's own)
D7_OFF = tuple(range(-6, 5))          # the integration window -6..+4 (V7's painted extent); integrated dose = sum over these offsets of lm(X, z, K) - lm(B, z, K)
def lmK(X, z, Kc): return float(np.log(max(np.asarray(X[z], np.float64)[Kc].mean(), 1e-6)))          # basics.lm's form
def idose(Bf, O, Kc, s1):
    return float(sum(lmK(Bf + O, z, Kc) - lmK(Bf, z, Kc) for z in (s1 + o for o in D7_OFF) if 0 <= z < Bf.shape[0]))
def paint_d7(V, p, k, s, i, ok, p2):
    """-> {V1, V7, V8, V1P, V7P, V8P: (rows, cols, uint8) | None}; same canvas, support, skip rules, S draw and E4 anchor as FE3 (paint_fe2 / paint_d1 / paint_d5).
    V7's added layers z = s1 + o (o in MU7, inside 0..16): on K only, Oa[z][K] = (exp(mu_o) - 1) mean_K B[z] ((1 - M_FE2) + M_FE2 B[z][K] / mean_K B[z]) (FE3's own texture mix; its mean over K is exactly
    (exp(mu_o) - 1) mean_K B[z], so lm(B + Oa, z, K) - lm(B, z, K) = mu_o before rint). V8 = O_FE3 x c, c by bisection so that idose(V8) = idose(V7) (float, before rint), per host and per base."""
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc); out = dict.fromkeys(D7V)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return out
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.; e = A.e4(V, ok, tuple(p), k)
    if e is None: return out
    s1 = int(np.rint(e)); M = float(A.M_FE2)
    def three(Bx, extra=None):
        Bf = Bx.astype(np.float64); O = np.asarray(getattr(A, FN)(Bx, Ef, Kc, s1, Kc), np.float64); Oa = np.zeros_like(O)
        for o, mu in MU7.items():
            z = s1 + o
            if not 0 <= z < Bf.shape[0]: continue
            mk = float(Bf[z][Kc].mean()); (mk > 0) or stop('D7: K mean not positive'); Oa[z][Kc] = (np.exp(mu) - 1) * mk * ((1 - M) + M * Bf[z][Kc] / mk)
        np.any((np.abs(Oa) > 0) & (np.abs(O) > 0)) and stop('D7: added layers overlap FE3')          # disjoint by construction: O at s1-1..s1+2, Oa outside
        O7 = O + Oa; t7 = idose(Bf, O7, Kc, s1); d1 = idose(Bf, O, Kc, s1)
        if not (np.isfinite(t7) and d1 > 0): return None, None, None
        lo, hi = 1.0, 2.0
        while idose(Bf, hi * O, Kc, s1) < t7: hi *= 2; hi < 64 or stop('D7: V8 scale > 64')
        for _ in range(50):
            c = .5 * (lo + hi); lo, hi = (c, hi) if idose(Bf, c * O, Kc, s1) < t7 else (lo, c)
        res = []
        for Ox in (O, O7, .5 * (lo + hi) * O):
            sel = np.abs(Ox).max(0) > 0; np.any(sel & ~sup) and stop('D7 painted outside its support')
            if extra is not None: sel = sel | extra
            ii, jj, val, *_ = P3.render(Bx.astype(np.float32), Ox.astype(np.float32), sel); res.append((y0 + ii, x0 + jj, val))
        return res
    out['V1'], out['V7'], out['V8'] = three(B)
    pl = None if p2 is None else R.paste(V, p2, p, k)
    if pl is not None:
        Bp = B.copy(); yd, xd, vv = pl; Bp[:, yd - y0, xd - x0] = vv; pm = np.zeros(Kc.shape, bool); pm[yd - y0, xd - x0] = True; out['V1P'], out['V7P'], out['V8P'] = three(Bp, pm)
    return out
D9V = ['V1', 'V9', 'V1P', 'V9P']          # (220) 0474be09 R1 + V9: V1 = FE3 as is (re-scored for pairing); V9 = FE3's paint (same fe3 call, same E, K, amounts A_FE3 x host layer mean, texture) anchored at rint(E2_host) instead of rint(E4); V1P / V9P = the same on the PLACM-pasted host ((B) v3 form, beside), V9P anchored at E2 of the pasted tile
MINPX9 = 20          # depth.h_site's MINPX (labelcheck.MINPX): E2 needs >= 20 K px on the tile
def tile_of(V, p, k):
    """FE3's E4 tile (train3arms15.e4 / depth.h_site): 160 px centred on the outline k at window position p -> (ty, tx, Kt on the tile)"""
    H_, Wd = V.shape[1], V.shape[2]; cy, cx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; ty, tx = int(np.clip(cy - 80, 0, H_ - 160)), int(np.clip(cx - 80, 0, Wd - 160))
    Kt = np.zeros((H_, Wd), bool); Kt[p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]] = k; return ty, tx, Kt[ty:ty + 160, tx:tx + 160]
def e2_of(V, p, k, pl=None, ed=None):
    """E2 = height() (train3arms15's, = depth.h_site's) on FE3's E4 tile, mean over K (depth.h_site's E2), on the BARE host (pl = ed = None), or with the paste pl / a rendered edit ed
    (window coords (y, x, vals (17, n))) written into the tile first. None if K on the tile < MINPX9 px or not finite."""
    A = a12()[0]; ty, tx, Kt = tile_of(V, p, k); Vt = np.array(V[:, ty:ty + 160, tx:tx + 160])
    for w in (pl, ed):
        if w is None: continue
        yd, xd, vv = w; yy, xx = np.asarray(yd) - ty, np.asarray(xd) - tx; inb = (yy >= 0) & (yy < 160) & (xx >= 0) & (xx < 160); (w is ed or inb.all()) or stop('D9: paste outside the E4 tile'); Vt[:, yy[inb], xx[inb]] = np.asarray(vv)[:, inb]          # a rendered edit (beside only) is written where it falls on the tile
    if Kt.sum() < MINPX9: return None
    v = float(A.height(Vt)[Kt].mean()); return v if np.isfinite(v) else None
def paint_d9(V, p, k, s, i, ok, p2, info=None):
    """-> {V1, V9, V1P, V9P: (rows, cols, uint8) | None}; same canvas, support, skip rules, S draw, E and K as FE3 (paint_fe2); V1 at s1 = rint(E4), V9 at s9 = rint(E2_host)
    (E2_host = e2_of on the bare host, before any paint; no finite E2_host -> s9 = s1, so V9 = V1). Where s9 == s1, V9 must equal V1 bitwise (STOP otherwise). Hosts FE3 skips (E4 None) stay skipped for all four."""
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc); out = dict.fromkeys(D9V)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return out
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.; e = A.e4(V, ok, tuple(p), k)
    if e is None: return out
    s1 = int(np.rint(e)); e2 = e2_of(V, p, k); s9 = s1 if e2 is None else int(np.rint(e2))
    def one(Bx, s_, extra=None):
        O = np.asarray(getattr(A, FN)(Bx, Ef, Kc, s_, Kc), np.float64); sel = np.abs(O).max(0) > 0; np.any(sel & ~sup) and stop('D9 painted outside its support')
        if extra is not None: sel = sel | extra
        ii, jj, val, *_ = P3.render(Bx.astype(np.float32), O.astype(np.float32), sel); return (y0 + ii, x0 + jj, val)
    out['V1'] = one(B, s1); out['V9'] = one(B, s9)
    if s9 == s1 and not all(np.array_equal(a, b) for a, b in zip(out['V9'], out['V1'])): stop('D9: V9 != V1 bitwise where rint(E2_host) == rint(E4)')
    pl = None if p2 is None else R.paste(V, p2, p, k); e2p = s9p = None
    if pl is not None:
        Bp = B.copy(); yd, xd, vv = pl; Bp[:, yd - y0, xd - x0] = vv; pm = np.zeros(Kc.shape, bool); pm[yd - y0, xd - x0] = True
        e2p = e2_of(V, p, k, pl); s9p = s1 if e2p is None else int(np.rint(e2p)); out['V1P'] = one(Bp, s1, pm); out['V9P'] = one(Bp, s9p, pm)
    if info is not None: info.update(e4=float(e), e2=e2, s1=s1, s9=s9, e2p=e2p, s9p=s9p)
    return out
D11V = ['V1', 'V11', 'V11Q']          # (221) f10507b7 4.1: V1 = FE3 as is (re-scored for pairing); V11 = BARE + (MOVED_vol - PLACM_vol) on K (the K-only paste footprint, DIL 0), clip 0..255: the real letter's own voxel-wise delta ADDED to the bare host as paint is added; V11Q = the plumbing: the same delta added to the PLACM-pasted host (must be MOVED bitwise; STOP otherwise)
def paint_d11(V, p, k, s, i, ok, p2, own, info=None):
    """-> {V1, V11, V11Q: (rows, cols, uint8) | None}. Same canvas, support, skip rules, S draw, E and K as FE3 (paint_fe2); hosts FE3 skips (support meets the canvas edge, E4 None) are skipped
    for all three (identical hosts). V11 / V11Q need both K-only pastes (MOVED from own, PLACM from NEAR 2), else None. Delta dl = MOVED_vol - PLACM_vol (int, all 17 layers, K px);
    V11 = clip(BARE + dl, 0, 255) on K, nothing outside K; V11Q = clip(PLACM_vol + dl, 0, 255) == MOVED_vol bitwise (asserted). info: s1, clip counts, the letter's dose."""
    A, S = a12(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); sup = A.supp(Kc); out = dict.fromkeys(D11V)
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any(): return out
    Sv = float(np.random.default_rng([1962, int(i)]).choice(S)); Ef = np.zeros(B.shape, np.float64); Ef[:, Kc] = Sv / 17.; e = A.e4(V, ok, tuple(p), k)
    if e is None: return out
    s1 = int(np.rint(e)); O = np.asarray(getattr(A, FN)(B, Ef, Kc, s1, Kc), np.float64); sel = np.abs(O).max(0) > 0; np.any(sel & ~sup) and stop('D11 painted outside its support')
    ii, jj, val, *_ = P3.render(B.astype(np.float32), O.astype(np.float32), sel); out['V1'] = (y0 + ii, x0 + jj, val)
    mv = R.paste(V, own, p, k); pl = None if p2 is None else R.paste(V, p2, p, k)
    if info is not None: info.update(s1=s1, e4=float(e), mv=mv is not None, pl=pl is not None)
    if mv is None or pl is None: return out
    (np.array_equal(mv[0], pl[0]) and np.array_equal(mv[1], pl[1])) or stop('D11: MOVED / PLACM footprints differ')
    yd, xd = mv[0], mv[1]; dl = mv[2].astype(np.int32) - pl[2].astype(np.int32); b = np.asarray(V[:, yd, xd]).astype(np.int32); raw = b + dl
    out['V11'] = (yd, xd, np.clip(raw, 0, 255).astype(np.uint8)); rq = pl[2].astype(np.int32) + dl; out['V11Q'] = (yd, xd, np.clip(rq, 0, 255).astype(np.uint8))
    np.array_equal(out['V11Q'][2], mv[2]) or stop('D11 plumbing: PLACM + (MOVED - PLACM) != MOVED bitwise')
    if info is not None: info.update(lo=int((raw < 0).sum()), hi=int((raw > 255).sum()), qclip=int(((rq < 0) | (rq > 255)).sum()), nvox=int(raw.size), npx=int(raw.shape[1]), dose=float(dl.sum(0).mean()), lost=float(np.abs(np.clip(raw, 0, 255) - raw).sum()), absdl=float(np.abs(dl).sum()))
    return out
RFV = ['N2', 'MOVED_f', 'PLACM_f', 'OWN', 'OWNQ']          # (225) 426e3b39 + ADDENDUM_REF 0af1ca41 (lab readereye5): N2 = NEAR 2's untouched canvas scored on K AT p2 (IS placebo; scoring hook AtSite below); MOVED_f / PLACM_f = the feathered K paste (r = FR) of own / NEAR 2 at p (FP reference / placebo); OWN = the letter at its own site, untouched (readereye's native OWN, re-scored for the bridge to RE); OWNQ = the plumbing of the AtSite hook: OWN's site through the hook (must equal OWN bitwise in ref_lines)
FR, CTX_PX, CTX_IN, CTX_T, CTX_OWN, CTX_CC = 2, 20, 8, 64, 3, 60          # (225) FP feather radius r = 2 px; IS context band: other-letter outline within 20 px of K at the own site
class AtSite:
    """an 'edit' that is no edit: score the untouched window on K at another site (as readereye scores OWN at own). Only the RF hooks below understand it."""
    __slots__ = ('site',)
    def __init__(self, site): self.site = tuple(int(v) for v in site)
_O2, _O3, _OD = R.acts2, R.acts3, R.descr_at
def acts2_rf(px, m, hk, V, st, S, G, sb, at_site, k, e): return _O2(px, m, hk, V, st, S, G, sb, e.site, k, None) if isinstance(e, AtSite) else _O2(px, m, hk, V, st, S, G, sb, at_site, k, e)
def acts3_rf(m, torch, V, st, S, site_, k, s, e): return _O3(m, torch, V, st, S, e.site, k, s, None) if isinstance(e, AtSite) else _O3(m, torch, V, st, S, site_, k, s, e)
def descr_rf(V, site_, k, s, e): return _OD(V, e.site, k, s, None) if isinstance(e, AtSite) else _OD(V, site_, k, s, e)
def feather(k, r):
    """-> (w, d, o) on K padded by max(r, 1): d = signed L2 distance to K's edge (pixel centres; -distance to the nearest non-K px inside, +distance to the nearest K px outside);
    w = clip((r - d) / (2 r), 0, 1) on d <= r, 0 beyond ((225)); r = 0: w = [d < 0] = K exactly (the K-only paste, readereye.paste DIL 0); o = the frame corner's offset relative to K's corner"""
    pd = max(int(r), 1); kp = np.pad(np.asarray(k, bool), pd); dout = cv2.distanceTransform((~kp).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); din = cv2.distanceTransform(kp.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d = np.where(kp, -din, dout).astype(np.float64); w = (d < 0).astype(np.float64) if r == 0 else np.where(d <= r, np.clip((r - d) / (2. * r), 0., 1.), 0.); return w, d, -pd
def paste_f(V, src, dst, k, r=FR, wd=None):
    """feathered paste: on w > 0, rint(BARE * (1 - w) + SRC * w), all 17 layers, uint8; SRC = the window's voxels at src, BARE = at dst (window coordinates); None if any px leaves the window (as readereye.paste)"""
    Hh = V.shape[1]; w, d, o = feather(k, r); yy, xx = np.nonzero(w > 0); ys, xs = yy + src[0] + o, xx + src[1] + o; yd, xd = yy + dst[0] + o, xx + dst[1] + o
    if min(ys.min(), xs.min(), yd.min(), xd.min()) < 0 or max(ys.max(), xs.max(), yd.max(), xd.max()) >= Hh: return None
    ww = w[yy, xx]; Sv = np.asarray(V[:, ys, xs], np.float64); Bv = np.asarray(V[:, yd, xd], np.float64)
    if wd is not None: wd.update(w=ww, d=d[yy, xx])
    return yd, xd, np.rint(Bv * (1. - ww) + Sv * ww).astype(np.uint8)
def paint_rf(V, p, k, s, i, own, p2, rok):
    """-> {N2, MOVED_f, PLACM_f, OWNQ}: N2 = AtSite(p2) if NEAR 2 exists; OWNQ = AtSite(own) if rok (OWN's own condition in readereye.per_reader); MOVED_f / PLACM_f = paste_f of own / p2 at p (footprints asserted equal)"""
    out = dict(N2=None if p2 is None else AtSite(p2), OWNQ=AtSite(own) if rok else None, MOVED_f=paste_f(V, own, p, k), PLACM_f=None if p2 is None else paste_f(V, p2, p, k))
    mf, pf = out['MOVED_f'], out['PLACM_f']
    if mf is not None and pf is not None: (np.array_equal(mf[0], pf[0]) and np.array_equal(mf[1], pf[1])) or stop('RF: MOVED_f / PLACM_f footprints differ')
    return out
def per_reader2(px, torch, P, m, nm, z, K, zi, todo):
    AR = D1V if ARM == 'D1' else D3V if ARM == 'D3' else D5V if ARM == 'D5' else D7V if ARM == 'D7' else D9V if ARM == 'D9' else D11V if ARM == 'D11' else RFV if ARM == 'RF' else [ARM]; R.ARMS[:] = AR; R.VERS[:] = ['BARE'] + AR; R.IGV[:] = list(AR)          # MOVED / PLACM / BARE of the same 8 readers x 280 hosts are in RE (readereye 96c47a32); BARE is re-made here as the bridge
    cur = {}
    R.paint_fs_fm = (lambda V, p, k, s: paint_rf(V, p, k, s, cur['i'], tuple(int(v) for v in zi['own'][cur['i']]), cur['p2'], bool(zi['rok'][cur['i']]))) if ARM == 'RF' else (lambda V, p, k, s: paint_d11(V, p, k, s, cur['i'], cur['ok'], cur['p2'], tuple(int(v) for v in zi['own'][cur['i']]))) if ARM == 'D11' else (lambda V, p, k, s: paint_d9(V, p, k, s, cur['i'], cur['ok'], cur['p2'])) if ARM == 'D9' else (lambda V, p, k, s: paint_d7(V, p, k, s, cur['i'], cur['ok'], cur['p2'])) if ARM == 'D7' else (lambda V, p, k, s: paint_d5(V, p, k, s, cur['i'], cur['ok'], cur['p2'])) if ARM == 'D5' else (lambda V, p, k, s: paint_d3(V, p, k, s, cur['i'], tuple(int(v) for v in zi['own'][cur['i']]), cur['p2'])) if ARM == 'D3' else (lambda V, p, k, s: paint_d1(V, p, k, s, cur['i'], cur['ok'], cur['p2'])) if ARM == 'D1' else (lambda V, p, k, s: {ARM: paint_fe2(V, p, k, s, cur['i'], cur['ok'])})
    R.paint_fe = lambda V, p, k, s: cur.setdefault('fe', None)
    orig_near2 = R.near2
    def near2_hook(V, z_, K_, q, p1):
        cur['i'] = int(np.flatnonzero(zi['ix'] == q)[0]); w = int(z_['w'][q])
        if cur.get('w') != w: cur['w'] = w; cur['ok'] = np.asarray(px.allow_of(P.t[w], P.pap[w]), bool)
        cur['p2'] = orig_near2(V, z_, K_, q, p1); return cur['p2']
    R.near2 = near2_hook
    if ARM == 'RF': R.acts2, R.acts3, R.descr_at = acts2_rf, acts3_rf, descr_rf          # RF: N2 / OWNQ (AtSite) scored at their own site, everything else passed through unchanged
    out = R.per_reader(px, torch, P, m, nm, z, K, zi, todo, ARM not in ('D3', 'D5', 'D7', 'D9', 'D11', 'RF')); R.near2 = orig_near2; R.acts2, R.acts3, R.descr_at = _O2, _O3, _OD; return out          # D3: SCORE only ((211)), no part insertion
def run():
    me = R.md5(os.path.abspath(__file__)); os.path.exists(CHECKED2) and me in open(CHECKED2).read() or stop(f'CHECKED_EXT2_READEREYE2.txt does not name {me}'); a12()
    H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); nl = int(os.environ.get('RE_LETTERS', '280')); todo = o[:nl]
    px, torch, P, nms, load_ = setup_is0a(); PH.windows(P); H.T2.no_h1([P.names[int(z['w'][zi['ix'][i]])] for i in todo]); no_a3_train(P, [int(z['w'][zi['ix'][i]]) for i in todo])
    for nm in nms:
        f = f'{R.OUT}/{TAG}__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        t = time.time(); Rr = per_reader2(px, torch, P, load_(nm), nm, z, K, zi, todo)
        np.savez(f + '.tmp.npz', **Rr, todo=todo, vers=np.array(R.VERS), igv=np.array(R.IGV), meta=json.dumps(dict(reader=nm, arm=ARM, code=me, re=RE_MD5, a12=A12_MD5, views=VIEWS_MD5, items=R.ITEMS_MD5, sec=time.time() - t, foot=YC.foot(), dn=R.DNAMES, pn=R.PNAMES)))
        os.replace(f + '.tmp.npz', f); print(f'SAVED {nm}: {time.time() - t:.0f} s (nothing printed)', flush=True)
def check():
    """reader-free: the arm (FE2 / FE3) on the first N hosts: painted layers (rel. round(s); FE3 also prints rint(E4) - round(s)), support inside sd_K < 11, skipped hosts, mean added log level on K at s+0..s+3"""
    H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '40')); P = cg5.Pack(E.PACK, 0, 'train'); lay, lv, sk, dz = set(), [], 0, []; px_ = E.frozen()[0]; a12()
    for i in o[:n]:
        q = zi['ix'][i]; V = P.sv[int(z['w'][q])]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); w_ = int(z['w'][q]); okw = np.asarray(px_.allow_of(P.t[w_], P.pap[w_]), bool); ARM == 'FE3' and (lambda e_: dz.append(np.nan if e_ is None else float(np.rint(e_)) - round(s)))(a12()[0].e4(V, okw, p, k)); e = paint_fe2(V, p, k, s, i, okw)
        if e is None: sk += 1; continue
        (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); wy, wx, val = e; d = val.astype(float) - np.asarray(V[:, wy, wx], float); r0 = int(round(s)); lay |= {int(zl) - r0 for zl in np.nonzero(np.abs(d).max(1) > 0)[0]}
        B = np.asarray(V[:, y0:y1, x0:x1], float); A_ = np.zeros_like(B); A_[:, wy - y0, wx - x0] = d; lv.append([float(np.log((B[zl][Kc] + A_[zl][Kc]).mean() / B[zl][Kc].mean())) if 0 <= zl < 17 else np.nan for zl in range(r0, r0 + 4)])
    print(f'CHECK {ARM} on {n} hosts: painted layers {sorted(lay)}; skipped {sk}; mean added log level on K at round(s)+0..+3 {np.nanmean(lv, 0).round(3).tolist()} (arm {ARM})' + (f'; rint(E4) - round(s): median {np.nanmedian(dz):+.0f}, 10-90 % {np.nanpercentile(dz, 10):+.0f} / {np.nanpercentile(dz, 90):+.0f}, |.| >= 3 on {int((np.abs(np.array(dz)) >= 3).sum())} hosts' if dz else ''), flush=True)
def check_d1():
    """reader-free (D1): on the first N hosts: V1 rebuilt in paint_d1's path (gain 1, own base) == paint_fe2's FE3 bitwise; V2's painted layers rel. round(s); added log level on K
    (layers summed over the painted window) of V3 / V1 and of (V4 - PLACM) / V1, host means; skips per variant"""
    global ARM
    H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '40')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; a12()
    lay2, r3, r4, same, sk, tot = set(), [], [], 0, dict.fromkeys(D1V, 0), 0
    def add(V, e, k, p, base=None):
        (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); B = np.asarray(V[:, y0:y1, x0:x1], float)
        if base is not None: yd, xd, vv = base; B[:, yd - y0, xd - x0] = vv
        A_ = np.asarray(V[:, y0:y1, x0:x1], float).copy(); wy, wx, val = e; A_[:, wy - y0, wx - x0] = val; return float(np.log(A_.sum(0)[Kc].mean() / B.sum(0)[Kc].mean()))
    for i in o[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
        d = paint_d1(V, p, k, s, i, ok, p2); ARM = 'FE3'; v1 = paint_fe2(V, p, k, s, i, ok); ARM = 'D1'; tot += 1          # V1 = FE3 exactly as pass R3 painted it
        for v in D1V: sk[v] += d[v] is None
        if v1 is None or d['V3'] is None: continue
        sv = globals()['D1_GAIN']; globals()['D1_GAIN'] = 1.0; d1 = paint_d1(V, p, k, s, i, ok, p2); globals()['D1_GAIN'] = sv
        same += all(np.array_equal(a, b) for a, b in zip(d1['V3'], v1))
        wy, wx, val = d['V2']; dd = val.astype(float) - np.asarray(V[:, wy, wx], float); r0 = int(round(s)); lay2 |= {int(zl) - r0 for zl in np.nonzero(np.abs(dd).max(1) > 0)[0]}
        a1 = add(V, v1, k, p); r3.append(add(V, d['V3'], k, p) / a1)
        if d['V4'] is not None: r4.append(add(V, d['V4'], k, p, R.paste(V, p2, p, k)) / a1)
    print(f'CHECK D1 on {tot} hosts: V1 rebuilt == FE3 (paint_fe2) bitwise on {same} of {len(r3)}; V2 painted layers rel. round(s) {sorted(lay2)}; skipped {sk}; added level on K (layer sum), host median ratio V3 / V1 {np.median(r3):.2f} (10-90 % {np.percentile(r3, 10):.2f} / {np.percentile(r3, 90):.2f}); (V4 - PLACM) / V1 {np.median(r4):.2f} (10-90 % {np.percentile(r4, 10):.2f} / {np.percentile(r4, 90):.2f}, {len(r4)} hosts)', flush=True)
def check_d3():
    """reader-free (D3): on the first N hosts, per ablation and paste: host means of (layer-summed mean over K after / before), (std over K px of the layer sum, after / before),
    corr over K px of the per-layer residual after vs before (layers round(s)+0..+3), and A4's largest per-px change of the s+0..+3 total"""
    H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '40')); P = cg5.Pack(E.PACK, 0, 'train'); st = {}; a4 = 0.; nh = 0
    for i in o[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i]); p2 = R.near2(V, z, K, q, p)
        d = paint_d3(V, p, k, s, i, own, p2); base = dict(M=R.paste(V, own, p, k), P=None if p2 is None else R.paste(V, p2, p, k)); nh += 1; r0 = int(round(s)); L = [zl for zl in range(r0, r0 + 4) if 0 <= zl < 17]
        for v, e in d.items():
            b = base[v[-1]]
            if e is None or b is None: continue
            x0, x1 = b[2].astype(float), e[2].astype(float); c = np.mean([np.corrcoef(x0[zl] - x0[zl].mean(), x1[zl] - x1[zl].mean())[0, 1] if x1[zl].std() > 0 else 0. for zl in L])
            st.setdefault(v, []).append([x1.sum(0).mean() / x0.sum(0).mean(), x1.sum(0).std() / x0.sum(0).std(), c])
            if v[1] == '4': a4 = max(a4, float(np.abs(x1[L].sum(0) - x0[L].sum(0)).max()))
    print(f'CHECK D3 on {nh} hosts (mean ratio, std ratio of the layer sum over K; corr of the s+0..+3 residuals after vs before):', flush=True)
    for v in D3V: a = np.array(st.get(v, [[np.nan] * 3])); print(f'  {v}: n {len(a)}  mean x{a[:, 0].mean():.4f}  std x{a[:, 1].mean():.3f}  corr {np.nanmean(a[:, 2]):+.3f}', flush=True)
    print(f'  A4: largest per-px change of the s+0..+3 total {a4:.0f} grey levels (rint only)', flush=True)
def check_d5():
    """reader-free PF0 of (214): on the first N hosts, measured on the painted canvases with basics.py 9ab417d2's own functions in the E4 frame (r = rint(E4)): EDGE row (basics.edge, layers r+1..r+3)
    for V1 (FE3), V5, V6, V3 (FE3 x 1.5) against TABLE v2.1's real and FE3 rows; mean dose over K (layers r+1, r+2, basics.lm form) and core dose (basics.dose over CORE) per variant; |dose_K(V6) - dose_K(V5)| per host"""
    global ARM
    sys.path.insert(0, f'{R.LB}/basics'); import basics as BA; BA.md5f(BA.__file__) == '9ab417d2911c3d2cdf8f756bd6509bf3' or stop('basics.py is not 9ab417d2')
    H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '40')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; a12()
    ED, DK, DC, gap, nh = {v: [] for v in ('V1', 'V5', 'V6', 'V3')}, {v: [] for v in ('V1', 'V5', 'V6', 'V3')}, {v: [] for v in ('V1', 'V5', 'V6', 'V3')}, [], 0
    for i in o[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
        d5 = paint_d5(V, p, k, s, i, ok, p2); d1 = paint_d1(V, p, k, s, i, ok, p2); ARM = 'FE3'; v1 = paint_fe2(V, p, k, s, i, ok); ARM = 'D5'
        if d5['V5'] is None or v1 is None or d1['V3'] is None: continue
        e = a12()[0].e4(V, ok, p, k); r = int(np.rint(e)); (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); Bf = np.asarray(V[:, y0:y1, x0:x1], np.float64); din, dout, sd, C = BA.geo(Kc); nh += 1
        for v, ed in (('V1', v1), ('V5', d5['V5']), ('V6', d5['V6']), ('V3', d1['V3'])):
            X = Bf.copy(); wy, wx, val = ed; X[:, wy - y0, wx - x0] = val
            ED[v].append(BA.edge(X, Bf, sd, r)); zs = [z_ for z_ in (r + 1, r + 2) if 0 <= z_ < 17]; DK[v].append(np.mean([BA.lm(X, z_, Kc) - BA.lm(Bf, z_, Kc) for z_ in zs]) if zs else np.nan); DC[v].append(BA.dose(X, Bf, C, r))
        gap.append(abs(DK['V6'][-1] - DK['V5'][-1]))
    f = lambda a: ' '.join(f'{x:.3f}' for x in a)
    print(f'CHECK D5 ((214) PF0) on {nh} hosts, measured on the painted canvases (basics 9ab417d2, E4 frame); EDGE bins {" / ".join(BA.BN)}:', flush=True)
    print(f'  TABLE v2.1 real : {f(T21_REAL)}', flush=True); print(f'  TABLE v2.1 FE3  : {f(T21_FE3)}', flush=True)
    for v in ED: print(f'  {v} here (host mean): {f(np.nanmean(ED[v], 0))}   dose over K {np.nanmean(DK[v]):.3f}   core dose {np.nanmean(DC[v]):.3f}', flush=True)
    r5 = np.nanmean(ED['V5'], 0) / np.nanmean(ED['V1'], 0); print(f'  V5 / V1 per bin here: {f(r5)}  (target real / FE3: {f(T21_G)})', flush=True)
    print(f'  |dose over K, V6 - V5| per host: median {np.median(gap):.4f}, max {np.max(gap):.4f}', flush=True)
T21_DEPTH_FE3 = np.array([.042, .065, .076, .062])          # RESULT_DIFFTABLE_FE3: TABLE v2.1 FE3 depth rows o = -1..+2 (512); real .042 / .067 / .081 / .067
def check_d7():
    """reader-free PF0 of (216)(c) / (217), on the first N hosts, measured on the painted (rendered) canvases in the E4 frame (r = rint(E4)): (1) V1 == paint_fe2's FE3 bitwise; V7 == V1 on the core
    layers r-1..r+2 (whole canvas); (2) per-offset profile lm(X, r+o, K) - lm(B, r+o, K), o = -6..+6, host means, for V1 / V7 / V8 (and V7P - V1P on the pasted base) against real's E4 points;
    (3) integrated dose over -6..+4 per variant, |V8 - V7| per host; (4) core dose (basics.dose over CORE) for V1 / V7 / V8 / V3; (5) V1's depth rows / TABLE v2.1's FE3 rows; out-of-range layer counts"""
    global ARM
    sys.path.insert(0, f'{R.LB}/basics'); import basics as BA; BA.md5f(BA.__file__) == '9ab417d2911c3d2cdf8f756bd6509bf3' or stop('basics.py is not 9ab417d2')
    H.pins(); z, K, zi, place, half = R.load(); o_ = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '60')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; a12()
    OF = np.arange(-6, 7); VV = ('V1', 'V7', 'V8', 'V3'); PR = {v: [] for v in VV}; ID = {v: [] for v in VV}; DC = {v: [] for v in VV}; PP = []; IDP = []; gap = []; gapP = []; cs = []
    same1 = same7 = same4 = n4 = tot = nh = oor = 0; sk = dict.fromkeys(D7V, 0)
    def canv(Bf, ed, base=None):
        X = Bf.copy()
        if base is not None: yd, xd, vv = base; X[:, yd - Y0, xd - X0] = vv
        wy, wx, val = ed; X[:, wy - Y0, wx - X0] = val; return X
    for i in o_[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
        d7 = paint_d7(V, p, k, s, i, ok, p2); d1 = paint_d1(V, p, k, s, i, ok, p2); ARM = 'FE3'; v1 = paint_fe2(V, p, k, s, i, ok); ARM = 'D7'; tot += 1
        for v in D7V: sk[v] += d7[v] is None
        if d7['V1'] is None or v1 is None or d1['V3'] is None: continue
        same1 += all(np.array_equal(a, b) for a, b in zip(d7['V1'], v1))
        if d7['V1P'] is not None and d1['V4'] is not None: n4 += 1; same4 += all(np.array_equal(a, b) for a, b in zip(d7['V1P'], d1['V4']))
        e = a12()[0].e4(V, ok, p, k); r = int(np.rint(e)); (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); globals().update(Y0=y0, X0=x0); Bf = np.asarray(V[:, y0:y1, x0:x1], np.float64); din, dout, sd, C = BA.geo(Kc); nh += 1
        oor += sum(not 0 <= r + o < 17 for o in MU7)
        X = {v: canv(Bf, ed) for v, ed in (('V1', d7['V1']), ('V7', d7['V7']), ('V8', d7['V8']), ('V3', d1['V3']))}
        zc = [zz for zz in range(r - 1, r + 3) if 0 <= zz < 17]; same7 += bool(np.array_equal(X['V7'][zc], X['V1'][zc]))
        for v in VV:
            PR[v].append([lmK(X[v], r + o, Kc) - lmK(Bf, r + o, Kc) if 0 <= r + o < 17 else np.nan for o in OF]); ID[v].append(np.nansum([PR[v][-1][j] for j, o in enumerate(OF) if -6 <= o <= 4])); DC[v].append(BA.dose(X[v], Bf, C, r))
        gap.append(ID['V8'][-1] - ID['V7'][-1]); ad = lambda v: (X[v][zc][:, Kc] - Bf[zc][:, Kc]).sum(); cs.append(ad('V8') / ad('V1'))
        if d7['V7P'] is not None and d7['V1P'] is not None:
            pst = R.paste(V, p2, p, k)
            yd, xd, vv = pst; Bq = Bf.copy(); Bq[:, yd - y0, xd - x0] = vv; Xp = {v: canv(Bf, d7[v]) for v in ('V1P', 'V7P', 'V8P')}          # (each xP render covers the paste px too: sel | pm, so Bf overwritten by it is the painted pasted host)
            PP.append([lmK(Xp['V7P'], r + o, Kc) - lmK(Xp['V1P'], r + o, Kc) if 0 <= r + o < 17 else np.nan for o in OF])
            ip = {v: np.nansum([lmK(Xp[v], r + o, Kc) - lmK(Bq, r + o, Kc) for o in range(-6, 5) if 0 <= r + o < 17]) for v in Xp}; IDP.append([ip['V1P'], ip['V7P'], ip['V8P']]); gapP.append(ip['V8P'] - ip['V7P'])
    f = lambda a: ' '.join(f'{x:+.3f}' for x in a); RP = np.array([MU7.get(o, np.nan) for o in OF]); RP[[5, 6, 7, 8, 11, 12]] = [.042, .067, .081, .067, -.004, -.011]
    print(f'CHECK D7 ((216)(c) / (217) PF0) on {nh} of {tot} hosts, measured on the rendered canvases (lm over K, E4 frame r = rint(E4)); skipped {sk}; added layers outside 0..16: {oor} of {nh * len(MU7)}', flush=True)
    print(f'  V1 == paint_fe2 FE3 (pass R3) bitwise on {same1} of {nh}; V7 == V1 on layers r-1..r+2 (whole canvas) on {same7} of {nh}; V1P == D1 V4 (FE3 on the PLACM paste) bitwise on {same4} of {n4}', flush=True)
    print(f'  offsets          : ' + ' '.join(f'{o:+6d}' for o in OF), flush=True); print(f'  real (lab depth) : {f(RP)}', flush=True)
    for v in VV: print(f'  {v} here (mean)   : {f(np.nanmean(PR[v], 0))}', flush=True)
    d71 = np.nanmean(np.array(PR['V7']) - np.array(PR['V1']), 0); print(f'  V7 - V1 here     : {f(d71)}', flush=True)
    if PP: print(f'  V7P - V1P (paste): {f(np.nanmean(PP, 0))}   ({len(PP)} hosts)', flush=True)
    jj = [j for j, o in enumerate(OF) if o in MU7]; print(f'  V7 - V1 / real at the added offsets: {f(d71[jj] / RP[jj])}; plateau sum -6..-2: V7 - V1 {np.nansum(d71[:5]):.3f} vs real {RP[:5].sum():.3f}; +3..+4: {np.nansum(d71[9:11]):.3f} vs {RP[9:11].sum():.3f}', flush=True)
    for v in VV: print(f'  {v}: integrated dose -6..+4 {np.mean(ID[v]):.3f}   core dose {np.nanmean(DC[v]):.3f}', flush=True)
    print(f'  real: integrated -6..+4 {np.nansum(RP[:11]):.3f}; core dose (TABLE) .084', flush=True)
    g = np.abs(gap); print(f'  V8 - V7 integrated dose per host: mean {np.mean(gap):+.4f}, |.| median {np.median(g):.4f}, max {np.max(g):.4f}; V8 - V7 core dose {np.nanmean(DC["V8"]) - np.nanmean(DC["V7"]):+.3f} (host median {np.nanmedian(np.array(DC["V8"]) - np.array(DC["V7"])):+.3f}); V8 scale c (core add V8 / V1 over K): median {np.median(cs):.2f}, 10-90 % {np.percentile(cs, 10):.2f} / {np.percentile(cs, 90):.2f}', flush=True)
    if IDP: a = np.array(IDP); print(f'  pasted base ({len(IDP)} hosts): integrated dose vs PLACM V1P {a[:, 0].mean():.3f}, V7P {a[:, 1].mean():.3f}, V8P {a[:, 2].mean():.3f}; |V8P - V7P| median {np.median(np.abs(gapP)):.4f}, max {np.max(np.abs(gapP)):.4f}', flush=True)
    c1 = np.nanmean(PR['V1'], 0)[5:9]; print(f'  V1 depth rows -1..+2 here: {f(c1)}; / TABLE v2.1 FE3 (.042 .065 .076 .062): {" ".join(f"{x:.2f}" for x in c1 / T21_DEPTH_FE3)}; sum {c1.sum():.3f} / .245 = {c1.sum() / .245:.2f}; / real .257 = {c1.sum() / .257:.2f}', flush=True)
R1_JSON = f'{R.HERE}/logs/R1_D9.json'
def check_d9():
    """(220) R1 (reader-free audit) + PF0 of V9, on the first N (default 280 = all bench) hosts in R.order, before any D9 score exists. Per host: E4 (FE3's anchor), E2_host (bare tile, before paint),
    E3_host = TR2's surf s (as check()); d = rint(E4) - rint(E2_host); PF0: (1) V1 == paint_fe2 FE3 (R3) bitwise; V1P == D1's V4 bitwise; (2) where d == 0, V9 == V1 bitwise (also asserted inside paint_d9);
    (3) 'mass': FE3's amounts per offset, lm(X, a+o, K) - lm(B, a+o, K), o = -1..+2, at each variant's own anchor a (V1: s1, V9: s9), summed, per host |V9 - V1|; absolute added grey over the canvas V9 / V1 beside;
    (4) the |d| spread; (5) E2_host is taken on the bare tile: E2 re-measured with V1's paint written in, shift beside; also own-code E4 from the same tile == A.e4. Clipping: anchor + (-1..+2) outside 0..16.
    Writes logs/R1_D9.json (per host: i, place, e4, e2, e3, s1, s9, d, e2p, s9p) for d9_lines' split."""
    global ARM
    sys.path.insert(0, f'{R.LB}/basics'); import basics as BA; BA.md5f(BA.__file__) == '9ab417d2911c3d2cdf8f756bd6509bf3' or stop('basics.py is not 9ab417d2')
    H.pins(); z, K, zi, place, half = R.load(); o_ = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '280')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; A = a12()[0]
    rows = []; sk = dict.fromkeys(D9V, 0); same1 = same4 = n4 = same9 = n0 = nh = tot = 0; dm = []; ga = []; e2pull = []; e4own = 0; clip = {'V1': 0, 'V9': 0, 'V9P': 0}; prof = {'V1': [], 'V9': []}; OF = np.arange(-3, 5)
    for i in o_[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
        info = {}; d9 = paint_d9(V, p, k, s, i, ok, p2, info); ARM = 'FE3'; v1 = paint_fe2(V, p, k, s, i, ok); ARM = 'D9'; tot += 1
        for v in D9V: sk[v] += d9[v] is None
        e2b = e2_of(V, p, k); rows.append(dict(i=int(i), place=str(place[i]), e3=s, e2=e2b, e4=info.get('e4'), s1=info.get('s1'), s9=info.get('s9'), e2p=info.get('e2p'), s9p=info.get('s9p'), painted=d9['V1'] is not None))
        if d9['V1'] is None or v1 is None: continue
        nh += 1; s1, s9 = info['s1'], info['s9']; rows[-1]['d'] = s1 - s9
        same1 += all(np.array_equal(a, b) for a, b in zip(d9['V1'], v1))
        if s1 == s9: n0 += 1; same9 += all(np.array_equal(a, b) for a, b in zip(d9['V9'], d9['V1']))
        if d9['V1P'] is not None:
            ARM = 'D1'; d1 = paint_d1(V, p, k, s, i, ok, p2); ARM = 'D9'
            if d1['V4'] is not None: n4 += 1; same4 += all(np.array_equal(a, b) for a, b in zip(d9['V1P'], d1['V4']))
        ty, tx, Kt = tile_of(V, p, k); hb = A.height(np.asarray(V[:, ty:ty + 160, tx:tx + 160])); dd = cv2.distanceTransform((~Kt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        rg = (dd >= 11) & (dd <= 20) & ok[ty:ty + 160, tx:tx + 160]; e4o = float(hb[rg].mean()); e4own += abs(e4o - info['e4']) < 1e-9
        e2v1 = e2_of(V, p, k, ed=d9['V1']); e2pull.append(e2v1 - info['e2'] if (e2v1 is not None and info['e2'] is not None) else np.nan)
        clip['V1'] += any(not 0 <= s1 + o < 17 for o in (-1, 0, 1, 2)); clip['V9'] += any(not 0 <= s9 + o < 17 for o in (-1, 0, 1, 2))
        if info['s9p'] is not None: clip['V9P'] += any(not 0 <= info['s9p'] + o < 17 for o in (-1, 0, 1, 2))
        (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); Bf = np.asarray(V[:, y0:y1, x0:x1], np.float64)
        def cv_(ed): X = Bf.copy(); wy, wx, val = ed; X[:, wy - y0, wx - x0] = val; return X
        X1, X9 = cv_(d9['V1']), cv_(d9['V9'])
        dz = lambda X, a: sum(lmK(X, a + o, Kc) - lmK(Bf, a + o, Kc) for o in (-1, 0, 1, 2) if 0 <= a + o < 17); m1, m9 = dz(X1, s1), dz(X9, s9); dm.append((m1, m9))
        ga.append((X9 - Bf).sum() / max((X1 - Bf).sum(), 1e-9))
        for v, X in (('V1', X1), ('V9', X9)): prof[v].append([lmK(X, s9 + o, Kc) - lmK(Bf, s9 + o, Kc) if 0 <= s9 + o < 17 else np.nan for o in OF])
    json.dump(dict(code=R.md5(os.path.abspath(__file__)), n=tot, rows=rows), open(R1_JSON + '.tmp', 'w')); os.replace(R1_JSON + '.tmp', R1_JSON)
    pr = [r for r in rows if r.get('d') is not None]; d = np.array([r['d'] for r in pr]); ad = np.abs(d)
    e4 = np.array([r['e4'] for r in pr]); e2 = np.array([r['e2'] if r['e2'] is not None else np.nan for r in pr]); e3 = np.array([r['e3'] for r in pr]); s1 = np.rint(e4); s9 = np.array([r['s9'] for r in pr]); r3 = np.array([round(x) for x in e3])
    sh = lambda a: f'|.| = 0 {np.mean(a == 0):.3f} / 1 {np.mean(a == 1):.3f} / 2 {np.mean(a == 2):.3f} / >= 3 {np.mean(a >= 3):.3f}'
    dist = lambda x: f'median {np.median(x):+.0f}, 10-90 % {np.percentile(x, 10):+.0f} / {np.percentile(x, 90):+.0f}, mean {np.mean(x):+.2f}'
    nf = sum(r['e2'] is None for r in pr); P_ = lambda x: print(x, flush=True)
    P_(f'R1 / CHECK D9 ((220) 0474be09) on {nh} painted of {tot} hosts (FE3 skips {sk["V1"]}); code {R.md5(os.path.abspath(__file__))}; E2_host = height() over K on FE3\'s E4 tile, BARE (before paint)')
    P_(f'  sites with no finite E2_host (V9 = V1 there): {nf}')
    P_(f'  d = rint(E4) - rint(E2_host): {dist(d)}; {sh(ad)}')
    P_(f'  beside, E3_host = TR2 surf s: rint(E4) - round(E3): {dist(s1 - r3)}; {sh(np.abs(s1 - r3))}')
    P_(f'  beside: rint(E2_host) - round(E3): {dist(s9 - r3)}; {sh(np.abs(s9 - r3))}')
    P_(f'  levels: E4 mean {e4.mean():.2f} sd {e4.std():.2f}; E2_host mean {np.nanmean(e2):.2f} sd {np.nanstd(e2):.2f}; E3 mean {e3.mean():.2f} sd {e3.std():.2f}; corr(E4, E2) {np.corrcoef(e4, e2)[0, 1]:.2f}, corr(E2, E3) {np.corrcoef(e2, e3)[0, 1]:.2f}, corr(E4, E3) {np.corrcoef(e4, e3)[0, 1]:.2f}')
    P_(f'  PF0: V1 == paint_fe2 FE3 (R3) bitwise on {same1} of {nh}; V9 == V1 bitwise where d == 0 on {same9} of {n0}; V1P == D1 V4 bitwise on {same4} of {n4}; own-code E4 from the same tile == A.e4 on {e4own} of {nh}')
    dm_ = np.array(dm); g = np.abs(dm_[:, 1] - dm_[:, 0])
    P_(f'  PF0 amounts: FE3 lm dose -1..+2 at own anchor, V1 {dm_[:, 0].mean():.4f}, V9 {dm_[:, 1].mean():.4f}; per host |V9 - V1| median {np.median(g):.4f}, 90 % {np.percentile(g, 90):.4f}, max {g.max():.4f} (on d != 0 hosts: median {np.median(g[d != 0]) if (d != 0).any() else np.nan:.4f})')
    P_(f'  beside: absolute added grey over the canvas V9 / V1 per host: median {np.median(ga):.3f}, 10-90 % {np.percentile(ga, 10):.3f} / {np.percentile(ga, 90):.3f} (FE3 scales its add by the host layer mean at the anchor)')
    P_(f'  PF0 spread: d != 0 on {int((d != 0).sum())} of {nh} hosts; d range {int(d.min())} .. {int(d.max())}')
    ep = np.array(e2pull); P_(f'  E2 measured AFTER V1 paint minus bare E2_host: median {np.nanmedian(ep):+.3f}, 10-90 % {np.nanpercentile(ep, 10):+.3f} / {np.nanpercentile(ep, 90):+.3f} (why E2_host is taken before paint)')
    P_(f'  clipping (anchor -1..+2 outside 0..16), sites: V1 {clip["V1"]}, V9 {clip["V9"]}, V9P {clip["V9P"]}; skipped per variant {sk}')
    s9p = np.array([r['s9p'] if r.get('s9p') is not None else np.nan for r in pr]); okp = np.isfinite(s9p)
    P_(f'  V9P anchor (E2 on the PLACM-pasted tile) minus V9 anchor: {dist(s9p[okp] - s9[okp])} on {int(okp.sum())} hosts; |.| = 0 on {np.mean(s9p[okp] == s9[okp]):.3f}')
    f = lambda a: ' '.join(f'{x:+.3f}' for x in a)
    P_(f'  beside, E2 frame offsets {" ".join(f"{o:+d}" for o in OF)} (lm over K, host means): V1 {f(np.nanmean(prof["V1"], 0))}; V9 {f(np.nanmean(prof["V9"], 0))}')
PF0_D11 = f'{R.HERE}/logs/PF0_D11.json'
def check_d11():
    """(221) 4.1 PF0 of V11, reader-free, on the first N (default 280 = all bench) hosts in R.order, before any D11 score exists: (1) V1 == paint_fe2 FE3 (R3) bitwise, same skip pattern;
    (2) V11's footprint == K on the canvas; V11 - BARE == MOVED_vol - PLACM_vol voxel-wise on K except at clipped voxels (their count must equal the clip count), and zero outside K;
    (3) V11Q == MOVED bitwise (asserted in paint_d11); (4) clipping counts; (5) the letter's dose (sum over 17 layers of the mean over K of MOVED_vol - PLACM_vol, pre-clip) and its tertile edges
    on the hosts with V1 and V11. Writes logs/PF0_D11.json (code md5; per host i, place, v1, v11, dose, lo, hi, nvox) for d11_lines' tertile split."""
    global ARM
    H.pins(); z, K, zi, place, half = R.load(); o_ = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '280')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; a12()
    rows = []; sk = dict.fromkeys(D11V, 0); same1 = nh = n11 = tot = fp = addok = outz = qc = 0; lo = hi = nv = hcl = 0; lost = absd = 0.; nomv = nopl = 0
    for i in o_[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i])
        ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
        info = {}; d = paint_d11(V, p, k, s, i, ok, p2, own, info); ARM = 'FE3'; v1 = paint_fe2(V, p, k, s, i, ok); ARM = 'D11'; tot += 1
        for v in D11V: sk[v] += d[v] is None
        (d['V1'] is None) == (v1 is None) or stop('D11: V1 skip pattern differs from FE3 (paint_fe2)')
        row = dict(i=int(i), place=str(place[i]), v1=d['V1'] is not None, v11=d['V11'] is not None); rows.append(row)
        if d['V1'] is None: continue
        nh += 1; same1 += all(np.array_equal(a, b) for a, b in zip(d['V1'], v1)); nomv += not info['mv']; nopl += not info['pl']
        if d['V11'] is None: continue
        n11 += 1; row.update(dose=info['dose'], lo=info['lo'], hi=info['hi'], nvox=info['nvox']); lo += info['lo']; hi += info['hi']; nv += info['nvox']; hcl += (info['lo'] + info['hi']) > 0; lost += info['lost']; absd += info['absdl']; qc += info['qclip']
        (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); Bf = np.asarray(V[:, y0:y1, x0:x1], np.int32); wy, wx, val = d['V11']; X = Bf.copy(); X[:, wy - y0, wx - x0] = val; Ad = X - Bf
        fpm = np.zeros(Kc.shape, bool); fpm[wy - y0, wx - x0] = True; fp += np.array_equal(fpm, Kc); outz += not Ad[:, ~Kc].any()
        dl = R.paste(V, own, p, k)[2].astype(np.int32) - R.paste(V, p2, p, k)[2].astype(np.int32); Ak = Ad[:, wy - y0, wx - x0]; mis = Ak != dl
        addok += int(mis.sum()) == info['lo'] + info['hi'] and np.array_equal(Ak[~mis], dl[~mis])
    js = [r for r in rows if r['v1'] and r['v11']]; dz = np.array([r['dose'] for r in js]); ed = np.quantile(dz, [1 / 3, 2 / 3])
    json.dump(dict(code=R.md5(os.path.abspath(__file__)), n=tot, edges=ed.tolist(), rows=rows), open(PF0_D11 + '.tmp', 'w')); os.replace(PF0_D11 + '.tmp', PF0_D11); P_ = lambda x: print(x, flush=True)
    P_(f'PF0 / CHECK D11 ((221) f10507b7 4.1) on {tot} hosts; code {R.md5(os.path.abspath(__file__))}; V11 = BARE + (MOVED_vol - PLACM_vol) on K, clip 0..255')
    P_(f'  V1 == paint_fe2 FE3 (R3) bitwise on {same1} of {nh} painted (same skip pattern on all {tot}); of these, MOVED paste refused {nomv}, no PLACM (NEAR 2) {nopl}; hosts with V1 and V11: {n11}')
    P_(f'  V11 footprint == K on the canvas on {fp} of {n11}; V11 - BARE == MOVED_vol - PLACM_vol on K except exactly the clipped voxels on {addok} of {n11}; zero outside K on {outz} of {n11}')
    P_(f'  plumbing: V11Q = PLACM_vol + (MOVED_vol - PLACM_vol) == MOVED bitwise on {n11} of {n11} (asserted in paint_d11; voxels clipped in V11Q {qc})')
    P_(f'  clipping in V11 (BARE + delta outside 0..255): low {lo}, high {hi} of {nv} voxels ({(lo + hi) / max(nv, 1):.2%}); hosts with any clip {hcl} of {n11}; grey lost to clipping / sum |delta| = {lost / max(absd, 1e-9):.2%}')
    P_(f'  skipped per variant {sk}; dose (sum over 17 layers of mean over K of MOVED_vol - PLACM_vol, pre-clip) tertile edges on the {len(js)} hosts: {ed[0]:.2f} / {ed[1]:.2f} (counts {int((dz < ed[0]).sum())} / {int(((dz >= ed[0]) & (dz < ed[1])).sum())} / {int((dz >= ed[1]).sum())})')
PF0_RF = f'{R.HERE}/logs/is0a_PF0.json'
def ctx_of(z, K, q, t=None):
    """IS context covariates ((225) 2), at the letter's own site: (A, literal) the number of px of OTHER letters' outlines (K of every other TR2 (i) letter in the same window, at its own site) within CTX_PX (0 < L2 distance <= 20) of K;
    (B, proposed primary, PF0_RF: A is 0 on 225 of 264 IS hosts) the share of the scorer's RING band (CTX_IN < d <= CTX_PX, readereye RING 8-20 px) around K that the window's ink label marks as ink (t >= CTX_T = 64, px.allow_of's ink level).
    (C, (226) 4bf19d67 primary) B after excluding the letter's OWN label: the 8-connected components of (t >= 64) touching K dilated CTX_OWN = 3 px (components found on a crop CTX_CC = 60 px beyond the band, so a neighbour joined to the own label outside the band is still own);
    -> (A px, letters touching the band, B share, C share, mean label t over K at own)"""
    w = int(z['w'][q]); k = K[q]; oy, ox = (int(v) for v in z['own'][q]); M = CTX_PX; y0, x0 = oy - M, ox - M; h, wd_ = k.shape[0] + 2 * M, k.shape[1] + 2 * M
    Kf = np.zeros((h, wd_), bool); Kf[M:M + k.shape[0], M:M + k.shape[1]] = k; dist = cv2.distanceTransform((~Kf).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); band = (dist > 0) & (dist <= M); O = np.zeros((h, wd_), bool); nl = 0
    for q2 in np.flatnonzero(np.asarray(z['w']) == w):
        if q2 == q: continue
        k2 = K[q2]; a, b = int(z['own'][q2][0]) - y0, int(z['own'][q2][1]) - x0; ya, yb, xa, xb = max(a, 0), min(a + k2.shape[0], h), max(b, 0), min(b + k2.shape[1], wd_)
        if ya < yb and xa < xb: sub = k2[ya - a:yb - a, xa - b:xb - b] & band[ya:yb, xa:xb]; nl += bool(sub.any()); O[ya:yb, xa:xb] |= sub
    if t is None: return int(O.sum()), nl, None, None, None
    Hh, Wd = t.shape; G_ = CTX_CC; h2, w2 = h + 2 * G_, wd_ + 2 * G_; y2, x2 = y0 - G_, x0 - G_; T2 = np.zeros((h2, w2), np.uint8); ya, yb, xa, xb = max(y2, 0), min(y2 + h2, Hh), max(x2, 0), min(x2 + w2, Wd); T2[ya - y2:yb - y2, xa - x2:xb - x2] = t[ya:yb, xa:xb]
    ink2 = T2 >= CTX_T; nc, lab = cv2.connectedComponents(ink2.astype(np.uint8), connectivity=8); K2 = np.zeros((h2, w2), bool); K2[G_ + M:G_ + M + k.shape[0], G_ + M:G_ + M + k.shape[1]] = k
    d2 = cv2.distanceTransform((~K2).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); ownc = np.setdiff1d(np.unique(lab[ink2 & (d2 <= CTX_OWN)]), [0]); oth = ink2 & ~np.isin(lab, ownc)
    rb = (d2 > CTX_IN) & (d2 <= M); return int(O.sum()), nl, float(ink2[rb].mean()), float(oth[rb].mean()), float(T2[K2].mean())
def check_rf():
    """PF0 of RF ((225) 426e3b39 / ADDENDUM_REF 0af1ca41), reader-free, on the first N (default 280 = all bench) hosts in R.order, before any RF score exists:
    (1) feather: w == 1 wherever d <= -2 (inside K deeper than 2 px), w == 0 wherever d >= 2, 0 < w < 1 only on -2 < d < 2, footprint (w > 0) within K dilated 2 px; (2) MOVED_f == MOVED (K-only, readereye.paste) on every w == 1 px;
    (3) PLUMBING: paste_f with r = 0 == readereye.paste (MOVED from own, PLACM from NEAR 2) bitwise, same None pattern; (4) the inputs exercise the test: voxels changed by PLACM_f vs BARE, MOVED_f vs PLACM_f,
    the feathered ring (outside K), N2's canvas vs BARE's on K; (5) the IS context covariate per host (ctx_of) and its tertiles on rok & NEAR 2 hosts (preliminary; ref_lines sets the edges on its matched hosts).
    Writes logs/PF0_RF.json (code md5; per host i, place, rok, n2, mf, pf, ctx, nlet)."""
    H.pins(); z, K, zi, place, half = R.load(); o_ = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '280')); P = cg5.Pack(E.PACK, 0, 'train'); P_ = lambda x: print(x, flush=True)
    rows = []; c = dict.fromkeys(['tot', 'w1', 'w0', 'ramp', 'fpin', 'eqm', 'nmf', 'z0m', 'z0p', 'npf', 'ownz', 'ownq'], 0); npx = dict(fp=0, k=0, ramp=0, one=0); dv = dict(pb=[], mp=[], ring=[], n2=[], pbr=[])
    for i in o_[:n]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i]); rok = bool(zi['rok'][i])
        own == tuple(int(v) for v in z['own'][q]) or stop('zi own != z own'); tuple(k.shape) == tuple(int(v) for v in z['kshape'][q]) or stop('K shape'); p2 = R.near2(V, z, K, q, p); c['tot'] += 1
        d = paint_rf(V, p, k, s, i, own, p2, rok); m0, mk = paste_f(V, own, p, k, r=0), R.paste(V, own, p, k); l0 = None if p2 is None else paste_f(V, p2, p, k, r=0); lk = None if p2 is None else R.paste(V, p2, p, k)
        (m0 is None) == (mk is None) or stop('r = 0 MOVED None pattern differs'); (l0 is None) == (lk is None) or stop('r = 0 PLACM None pattern differs')
        if mk is not None: c['z0m'] += all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(m0, mk))
        if lk is not None: c['z0p'] += all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(l0, lk))
        c['ownz'] += rok; c['ownq'] += rok == (d['OWNQ'] is not None) and (d['OWNQ'] is None or d['OWNQ'].site == own); ctx, nlet, ctxb, ctxc, labk = ctx_of(z, K, q, np.asarray(P.t[w]))
        row = dict(i=int(i), place=str(place[i]), rok=rok, n2=p2 is not None, mf=d['MOVED_f'] is not None, pf=d['PLACM_f'] is not None, mk=mk is not None, lk=lk is not None, ctx=ctx, nlet=nlet, ctxb=ctxb, ctxc=ctxc, labk=labk); rows.append(row)
        wf, dd, o = feather(k, FR); c['w1'] += bool(np.all(wf[dd <= -2] == 1)); c['w0'] += bool(np.all(wf[dd >= 2] == 0)); rm = (wf > 0) & (wf < 1); c['ramp'] += bool(np.all((dd[rm] > -2) & (dd[rm] < 2)))
        Kd, od = R.dil(k, FR); c['fpin'] += bool(np.all(Kd[wf > 0])) and od == o
        if d['MOVED_f'] is not None:
            c['nmf'] += 1; yd, xd, vf = d['MOVED_f']; wd = {}; paste_f(V, own, p, k, wd=wd); one = wd['w'] == 1; npx['fp'] += len(yd); npx['k'] += int(k.sum()); npx['ramp'] += int(((wd['w'] > 0) & (wd['w'] < 1)).sum()); npx['one'] += int(one.sum())
            if mk is not None:
                mp_ = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(mk[0], mk[1]))}; jj = [mp_.get((int(a), int(b)), -1) for a, b in zip(yd[one], xd[one])]; min(jj) >= 0 or stop('a w == 1 px is not in K')
                c['eqm'] += bool(np.array_equal(vf[:, one], mk[2][:, jj]))
            bv = np.asarray(V[:, yd, xd], np.int32); outk = wd['d'] > 0; dv['ring'].append(float((vf[:, outk].astype(np.int32) != bv[:, outk]).mean()) if outk.any() else np.nan)
        if d['PLACM_f'] is not None:
            c['npf'] += 1; yd, xd, vp = d['PLACM_f']; bv = np.asarray(V[:, yd, xd], np.int32); dv['pb'].append(float((vp.astype(np.int32) != bv).mean())); dv['pbr'].append(float(np.abs(vp.astype(np.int32) - bv).mean()))
            if d['MOVED_f'] is not None: dv['mp'].append(float(np.abs(d['MOVED_f'][2].astype(np.int32) - vp.astype(np.int32)).mean()))
        if p2 is not None:
            ky, kx = np.nonzero(k); dv['n2'].append(float(np.abs(np.asarray(V[:, ky + p2[0], kx + p2[1]], np.int32) - np.asarray(V[:, ky + p[0], kx + p[1]], np.int32)).mean()))
    js = [r for r in rows if r['rok'] and r['n2']]; cx = np.array([r['ctx'] for r in js]); ed = np.quantile(cx, [1 / 3, 2 / 3]); cb = np.array([r['ctxb'] for r in js]); eb = np.quantile(cb, [1 / 3, 2 / 3]); cc = np.array([r['ctxc'] for r in js]); ec = np.quantile(cc, [1 / 3, 2 / 3]); lk = np.array([r['labk'] for r in js])
    json.dump(dict(code=R.md5(os.path.abspath(__file__)), n=c['tot'], fr=FR, ctx_px=CTX_PX, ctx_in=CTX_IN, ctx_t=CTX_T, ctx_own=CTX_OWN, ctx_cc=CTX_CC, rows=rows), open(PF0_RF + '.tmp', 'w')); os.replace(PF0_RF + '.tmp', PF0_RF)
    t = c['tot']; P_(f'PF0 / CHECK RF ((225) 426e3b39, ADDENDUM_REF 0af1ca41) on {t} hosts; code {R.md5(os.path.abspath(__file__))}; FP r = {FR} px; IS context band {CTX_PX} px')
    P_(f'  (1) feather: w == 1 wherever d <= -2 on {c["w1"]} of {t}; w == 0 wherever d >= 2 on {c["w0"]} of {t}; 0 < w < 1 only on -2 < d < 2 on {c["ramp"]} of {t}; footprint within K dilated 2 px (readereye.dil) on {c["fpin"]} of {t}')
    P_(f'      footprint px {npx["fp"]} (K px {npx["k"]}; w == 1 px {npx["one"]}; ramp px 0 < w < 1 {npx["ramp"]}) over the {c["nmf"]} hosts with MOVED_f')
    P_(f'  (2) MOVED_f == MOVED (K-only) on every w == 1 px on {c["eqm"]} of {sum(r["mf"] and r["mk"] for r in rows)} hosts with both')
    P_(f'  (3) PLUMBING r = 0: paste_f == readereye.paste bitwise (coords + uint8 values): MOVED {c["z0m"]} of {sum(r["mk"] for r in rows)}, PLACM {c["z0p"]} of {sum(r["lk"] for r in rows)} (None pattern identical on all {t}); OWNQ = AtSite(own) exactly where rok on {c["ownq"]} of {t}')
    f = lambda a: f'mean {np.nanmean(a):.3f}, min {np.nanmin(a):.3f}' if len(a) else 'none'
    P_(f'  (4) inputs exercise the test: PLACM_f vs BARE share of footprint voxels changed {f(dv["pb"])}, mean |grey| {f(dv["pbr"])} ({c["npf"]} hosts); MOVED_f vs PLACM_f mean |grey| {f(dv["mp"])} ({len(dv["mp"])} hosts);')
    P_(f'      MOVED_f vs BARE share changed in the ring outside K {f(dv["ring"])}; N2 canvas vs BARE canvas on K mean |grey| {f(dv["n2"])} ({len(dv["n2"])} hosts with NEAR 2)')
    P_(f'  hosts: rok {c["ownz"]}, NEAR 2 {sum(r["n2"] for r in rows)}, rok & NEAR 2 (IS) {len(js)}, MOVED_f & PLACM_f (FP) {sum(r["mf"] and r["pf"] for r in rows)}; MOVED (K-only) & PLACM {sum(r["mk"] and r["lk"] for r in rows)}')
    P_(f'  (5) IS context (other-letter outline px within {CTX_PX} px of K at own) on the {len(js)} IS hosts: zero on {int((cx == 0).sum())}, median {np.median(cx):.0f}, max {cx.max()}; preliminary tertile edges {ed[0]:.1f} / {ed[1]:.1f} (counts {int((cx < ed[0]).sum())} / {int(((cx >= ed[0]) & (cx < ed[1])).sum())} / {int((cx >= ed[1]).sum())}); other letters touching the band: median {np.median([r["nlet"] for r in js]):.0f}, nonzero on {sum(r["nlet"] > 0 for r in js)}')
    P_(f'      (B) label-ink share of the RING band {CTX_IN} < d <= {CTX_PX} px (t >= {CTX_T}): median {np.median(cb):.3f}, 10-90 % {np.quantile(cb, .1):.3f} / {np.quantile(cb, .9):.3f}, zero on {int((cb == 0).sum())}; preliminary tertile edges {eb[0]:.3f} / {eb[1]:.3f} (counts {int((cb < eb[0]).sum())} / {int(((cb >= eb[0]) & (cb < eb[1])).sum())} / {int((cb >= eb[1]).sum())}); Spearman with (A) {float(__import__("scipy.stats").stats.spearmanr(cx, cb)[0]):+.2f}')
    sp = lambda a, b_: float(__import__("scipy.stats").stats.spearmanr(a, b_)[0]); gc = [int((cc < ec[0]).sum()), int(((cc >= ec[0]) & (cc < ec[1])).sum()), int((cc >= ec[1]).sum())]
    P_(f'      (C) ((226) primary) B after excluding the own label (components of t >= {CTX_T} touching K dilated {CTX_OWN} px): median {np.median(cc):.3f}, 10-90 % {np.quantile(cc, .1):.3f} / {np.quantile(cc, .9):.3f}, zero on {int((cc == 0).sum())}; preliminary tertile edges {ec[0]:.3f} / {ec[1]:.3f} (counts {gc[0]} / {gc[1]} / {gc[2]}) -> (226) fallback test (3 groups >= 60, distinct edges): {"PASS, (C) used" if ec[1] > ec[0] and min(gc) >= 60 else "FAIL, (B) used"} (preliminary; ref_lines decides on its IS hosts)')
    P_(f'      beside: Spearman (C) with (B) {sp(cc, cb):+.2f}, with (A) {sp(cc, cx):+.2f}; with the own mean label inside K: (C) {sp(cc, lk):+.2f}, (B) {sp(cb, lk):+.2f}')
G_DRY = os.environ.get('G11_DRY'); G_OUT = f'{G_DRY}/g11.txt' if G_DRY else f'{R.HERE}/logs/g11.txt'; G_SEED, G_SIG, G_NB, G_BS, G_BAR = 2211, 1.2, 4000, 196, 1.25
def g_host(Ak, hp, hA):
    """per-host G stats of the added grey Ak (17, nK) on K: G1 net / |.| grey (sum over 17 layers of the mean over K); G2 the depth profile aligned on its own peak, cross-fitted (peak on one half of K,
    measured on the other, both ways, offsets -16..+16, per K px); G3 per px added grey over (peak-1..peak+1, the peak from the OTHER half), its mean / sd / p90 / p50 over K, corr with hp (BARE's FINE band) over the same layers"""
    nK = Ak.shape[1]; Z = np.arange(17); pa, pb = Ak[:, hA].sum(1), Ak[:, ~hA].sum(1); za, zb = int(np.argmax(pa)), int(np.argmax(pb)); ali = np.zeros(33)
    np.add.at(ali, Z - za + 16, pb); np.add.at(ali, Z - zb + 16, pa); ali /= nK; wn = lambda z0: slice(max(z0 - 1, 0), min(z0 + 2, 17))
    a = np.empty(nK); h = np.empty(nK); a[~hA] = Ak[wn(za)][:, ~hA].sum(0); a[hA] = Ak[wn(zb)][:, hA].sum(0); h[~hA] = hp[wn(za)][:, ~hA].sum(0); h[hA] = hp[wn(zb)][:, hA].sum(0)
    c = float(np.corrcoef(a, h)[0, 1]) if a.std() > 0 and h.std() > 0 else np.nan
    return dict(g1=float(Ak.sum(0).mean()), g1a=float(np.abs(Ak).sum(0).mean()), ali=ali, m=float(a.mean()), sd=float(a.std()), p90=float(np.percentile(a, 90)), p50=float(np.median(a)), iqr=float(np.percentile(a, 90) - np.median(a)), corr=c)
def fwhm(Pp):
    """full width at half of the value at offset 0 (index 16), linear interpolation each side; -> (width, hit the edge)"""
    hv = Pp[16] / 2; edge = False; r = l = None
    for j in range(17, 33):
        if Pp[j] < hv: r = j - 1 + (Pp[j - 1] - hv) / (Pp[j - 1] - Pp[j]); break
    if r is None: r, edge = 32., True
    for j in range(15, -1, -1):
        if Pp[j] < hv: l = j + 1 - (Pp[j + 1] - hv) / (Pp[j + 1] - Pp[j]); break
    if l is None: l, edge = 0., True
    return r - l, edge
def audit_g():
    """(221) 4.2 AUDIT G, reader-free, ONCE (refuses if logs/g11.txt exists, before the V11 reading (logs/d11_lines.txt), or if CHECKED does not name this code). real = V11 - BARE, FE3 = V1 - BARE
    on the identical hosts (both rendered), all on K (canvas). Per host: G1, G2, G3 (g_host). The split of K into halves: rng [2211, i] permutation < nK // 2, shared by real and FE3.
    Place bootstrap (4000 draws, seed 196, multinomial place weights as D1.draws); point = all weights 1. G1 = ratio of host sums; G2 peak share = P(0) / sum_o P(o) and FWHM of the host-mean aligned profile;
    G3 CV = sum sd / sum mean, p90 / p50 = sum p90 / sum p50, corr = host mean. RULE (filed): the property among G1 (net grey), G2 (peak share), G3 (CV) whose real / FE3 ratio has 95 % lower end > 1.25,
    largest point if several; none -> the readers' reference (the paste) is audited next. No words."""
    me = R.md5(os.path.abspath(__file__)); G_DRY or os.path.exists(CHECKED2) and me in open(CHECKED2).read() or stop(f'CHECKED_EXT2_READEREYE2.txt does not name {me}')          # G11_DRY=<dir>: dry test only, 'real' := V9 - BARE (D9's already-read paint), output to <dir>/g11.txt
    os.path.exists(G_OUT) and stop('AUDIT G has already been read: no second reading'); G_DRY or os.path.exists(f'{R.HERE}/logs/d11_lines.txt') or stop('V11 is not read yet (logs/d11_lines.txt): G runs after it')
    H.pins(); z, K, zi, place, half = R.load(); o_ = R.order(zi, place); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; a12(); st = {'V11': [], 'V1': [], 'PLC': []}; pl_ = []; outk = []
    for i in o_[:280]:
        q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i])
        ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p); d = paint_d11(V, p, k, s, i, ok, p2, own)
        if G_DRY and d['V11'] is not None: d['V11'] = paint_d9(V, p, k, s, i, ok, p2)['V9']
        if d['V1'] is None or d['V11'] is None: continue
        (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); Bf = np.asarray(V[:, y0:y1, x0:x1], np.float64); ky, kx = np.nonzero(Kc); nK = len(ky)
        pn, pq_ = R.paste(V, p, p, k), R.paste(V, p2, p, k); (pn is not None and pq_ is not None and np.array_equal(pn[0], pq_[0]) and np.array_equal(pn[1], pq_[1])) or stop('G placebo: footprint differs')          # (222) placebo: NEAR 1's column (NEAR 1 = the host p) - NEAR 2's, on K at p, clip as V11
        bk = np.asarray(V[:, pn[0], pn[1]]).astype(np.int32); d['PLC'] = (pn[0], pn[1], np.clip(bk + pn[2].astype(np.int32) - pq_[2].astype(np.int32), 0, 255).astype(np.uint8))
        hA = np.random.default_rng([G_SEED, int(i)]).permutation(nK) < nK // 2; hp = np.stack([Bf[zz] - cv2.GaussianBlur(Bf[zz], (0, 0), G_SIG) for zz in range(17)])[:, ky, kx]; pl_.append(str(place[i]))
        for v in ('V11', 'V1', 'PLC'):
            X = Bf.copy(); wy, wx, val = d[v]; X[:, wy - y0, wx - x0] = val; Ad = X - Bf; st[v].append(g_host(Ad[:, ky, kx], hp, hA))
            if v == 'V1': outk.append(float(np.abs(Ad[:, ~Kc]).sum() / max(np.abs(Ad).sum(), 1e-9)))
    pl_ = np.array(pl_); Pn = sorted(set(pl_)); g = np.searchsorted(Pn, pl_); nP = len(Pn)
    W = np.vstack([np.ones(nP), np.random.default_rng(G_BS).multinomial(nP, np.ones(nP) / nP, G_NB).astype(float)])          # row 0 = point
    S = lambda x: W @ np.bincount(g, weights=np.asarray(x, float), minlength=nP); cnt = S(np.ones(len(g)))
    def stats(v):
        L = st[v]; f = lambda key: np.array([r[key] for r in L]); A_ = np.stack([r['ali'] for r in L]); PS = np.stack([np.bincount(g, weights=A_[:, o], minlength=nP) for o in range(33)], 1); Pb = (W @ PS) / cnt[:, None]
        fw = [fwhm(x) for x in Pb]; cr = f('corr'); fin = np.isfinite(cr)
        return dict(G1=S(f('g1')) / cnt, G1abs=S(f('g1a')) / cnt, share=Pb[:, 16] / Pb.sum(1), tot=Pb.sum(1), fwhm=np.array([x[0] for x in fw]), edge=np.mean([x[1] for x in fw[1:]]), prof=Pb[0],
                    CV=S(f('sd')) / S(f('m')), SD=S(f('sd')) / cnt, IQ=S(f('iqr')) / cnt, Q=S(f('p90')) / S(f('p50')), p50=S(f('p50')), corr=S(np.where(fin, cr, 0)) / S(fin.astype(float)), nfin=int(fin.sum()))
    Rl, Fe, Pc = stats('V11'), stats('V1'), stats('PLC'); out = []; P_ = lambda x: (out.append(x), print(x, flush=True)); qq = lambda B: (np.quantile(B[1:], .025), np.quantile(B[1:], .975))
    P_(('[DRY TEST: real := V9 - BARE] ' if G_DRY else '') + f'AUDIT G ((221) f10507b7 4.2), reader-free: real = V11 - BARE, FE3 = V1 - BARE on K, {len(g)} hosts, {nP} places; place bootstrap {G_NB}, seed {G_BS}, 95 %; code {me}')
    def line(nm, key, unit=''):
        r, f_ = Rl[key], Fe[key]; ra = r / f_; bad = float(np.mean(~np.isfinite(ra[1:]) | (f_[1:] <= 0))); lo, hi = qq(ra)
        P_(f'  {nm}: real {r[0]:.4g} [{qq(r)[0]:.4g}, {qq(r)[1]:.4g}]{unit}; FE3 {f_[0]:.4g} [{qq(f_)[0]:.4g}, {qq(f_)[1]:.4g}]{unit}; real / FE3 = {ra[0]:.3f} [{lo:.3f}, {hi:.3f}]' + (f' (draws with FE3 <= 0 or undefined: {bad:.1%})' if bad else '')); return ra[0], lo, hi
    c1 = line('G1 amount, net grey added over K (sum over 17 layers of the mean over K)', 'G1', ' grey')
    line('G1 beside, |grey| added (sum over 17 layers of the mean over K of |.|)', 'G1abs', ' grey')
    P_(f'  G1 beside: FE3 grey outside K / FE3 total |grey| on the canvas, host median {np.median(outk):.3f} (10-90 % {np.percentile(outk, 10):.3f} / {np.percentile(outk, 90):.3f}); V11 adds nothing outside K')
    c2 = line('G2 depth concentration, peak share P(0) / sum P of the cross-fitted aligned profile', 'share')
    line('G2 beside, FWHM (layers) of that profile', 'fwhm'); P_(f'  G2 beside: draws whose FWHM hit the profile edge: real {Rl["edge"]:.1%}, FE3 {Fe["edge"]:.1%}; draws with real profile total <= 0: {np.mean(Rl["tot"][1:] <= 0):.1%}')
    P_('  G2 beside, aligned profile per K px (grey), offsets -4..+4: real ' + ' '.join(f'{x:+.3f}' for x in Rl['prof'][12:21]) + '; FE3 ' + ' '.join(f'{x:+.3f}' for x in Fe['prof'][12:21]))
    c3 = line('G3 lateral spread, CV over K at the peak +-1 (sum sd / sum mean)', 'CV')
    line('G3 beside, p90 / p50 over K (sum p90 / sum p50)', 'Q'); P_(f'  G3 beside: draws with real sum p50 <= 0: {np.mean(Rl["p50"][1:] <= 0):.1%}')
    rc, fc = Rl['corr'], Fe['corr']; P_(f'  G3 tie to the host fine detail (corr over K with BARE - G{G_SIG}(BARE), same layers; host mean): real {rc[0]:+.3f} [{qq(rc)[0]:+.3f}, {qq(rc)[1]:+.3f}] ({Rl["nfin"]} hosts); FE3 {fc[0]:+.3f} [{qq(fc)[0]:+.3f}, {qq(fc)[1]:+.3f}] ({Fe["nfin"]} hosts); real - FE3 {rc[0] - fc[0]:+.3f} [{qq(rc - fc)[0]:+.3f}, {qq(rc - fc)[1]:+.3f}]; real / FE3 {rc[0] / fc[0]:.3f} [{qq(rc / fc)[0]:.3f}, {qq(rc / fc)[1]:.3f}]')
    P_('  PLACEBO ((222) feceddcd): NEAR 1 (= the host p) column - NEAR 2 column on K at p, clip as V11; same hosts, split and draws. real - placebo, paired:')
    def vs(nm, key, fmt='.4g'):
        r, c_ = Rl[key], Pc[key]; df = r - c_; lo, hi = qq(df); P_(f'    {nm}: placebo {c_[0]:{fmt}} [{qq(c_)[0]:{fmt}}, {qq(c_)[1]:{fmt}}]; real {r[0]:{fmt}}; real - placebo {df[0]:+{fmt}} [{lo:+{fmt}}, {hi:+{fmt}}]'); return lo > 0
    k1 = vs('G1 net grey', 'G1'); vs('G1 beside |grey|', 'G1abs'); k2 = vs('G2 peak share', 'share'); P_(f'    G2: draws with placebo profile total <= 0: {np.mean(Pc["tot"][1:] <= 0):.1%}'); vs('G2 beside FWHM', 'fwhm')
    k3a = vs('G3 sd over K at peak +-1 (grey, host mean)', 'SD'); k3b = vs('G3 p90 - p50 over K at peak +-1 (grey, host mean)', 'IQ'); vs('G3 beside CV', 'CV'); vs('G3 beside corr with host fine detail', 'corr', '.3f')
    P_('  COUNTING RULE ((222) amends (221) 4.2; no words): a line counts iff (i) real / FE3 lower end > 1.25 AND (ii) real - placebo lower end > 0 (G3: both sd and p90 - p50, absolute grey)')
    cand = (('G1 (calibrate paint by the grey it adds)', c1, k1), ('G2 (a sharper depth profile at equal total)', c2, k2), ('G3 (lateral detail: PLANT3, TRATIO2)', c3, k3a and k3b))
    for nm, c, kk in cand: P_(f'    {nm}: (i) real / FE3 lower {c[1]:.3f} {">" if c[1] > G_BAR else "<="} {G_BAR}; (ii) real beats placebo: {"yes" if kk else "no"} -> {"COUNTS" if (c[1] > G_BAR and kk) else "does not count"}')
    el = {nm: c for nm, c, kk in cand if c[1] > G_BAR and kk}
    P_(f'  RULE: ' + (f'the next reader test targets {max(el, key=lambda k_: el[k_][0])}' if el else "no G line counts: the readers' reference (the paste) is audited next, before any paint change"))
    open(G_OUT + '.tmp', 'w').write('\n'.join(out) + '\n'); os.replace(G_OUT + '.tmp', G_OUT)
if __name__ == '__main__' and sys.argv[1:] == ['audit_g']: ARM == 'D11' or stop('audit_g is D11 only'); audit_g(); sys.exit(0)
# ---------------------------------------------------------------- IS0A block (lab readereye6): the A3 R-0A reader set, its caches (prep_hug's arithmetic, unchanged), the split guard
def a3_pins():
    R.md5(A3RES).startswith(A3RES_MD5) or stop('RESULT_MAIN.json is not e0c03712'); om = json.load(open(A3RES))['out_md5']
    for n, (hp, hz) in A3PIN.items():
        (om[n + '.pt'] == hp and om[n + '.zip'] == hz) or stop(f'{n}: pin differs from RESULT_MAIN out_md5')
        (R.md5(f'{A3W}/weights/{n}.pt') == hp and R.md5(f'{A3W}/{n}.zip') == hz) or stop(f'{n}: file is not at its pinned md5')
    R.md5(E.T3.stem3.__file__) == STEM3_MD5 or stop('stem3.py is not the one A3 trained with')
def setup_is0a():
    """-> (px, torch, P, names, load) for RSET: A3 = A3 R-0A s1-s3 (env RE_READERS '1,2,3'), loaded strict into the harness's HS net; T3 = readereye's own setup (RE_READERS as before)"""
    if RSET == 'T3': PH.cache_file = H.PH.cache_file; return R.setup(R.readers_env())
    a3_pins(); px, a2, torch = E.frozen(); torch.set_num_threads(int(R.TH)); P = cg5.Pack(E.PACK, 0, 'train'); nms = [n for n in A3PIN if n[-1] in os.environ.get('RE_READERS', '1,2,3').split(',')]
    def load(n):
        R.md5(f'{A3W}/weights/{n}.pt') == A3PIN[n][0] or stop(f'{n} is not the pinned weight'); m = px.build_net(a2.NETS[E.T3.NET]); m.load_state_dict(torch.load(f'{A3W}/weights/{n}.pt', map_location='cpu', weights_only=True), strict=True); return m.eval()
    PH.cache_file = lambda nm, w: f'{IS0A_CACHE}/EFW__{nm}__{w}.npz'; return px, torch, P, nms, load
def no_a3_train(P, ws):
    """(231)(4)(2): no host window in cell 0A's training (A3 R-0A trained on 0A train) and no host place (MANIFEST comp) shared with 0A training"""
    SP = json.load(open(E.SPLIT)); tr = set(SP['cells']['0A']['train']); comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; trp = {comp[x] for x in tr if x in comp}
    for w in sorted(set(ws)): (P.names[w] not in tr and comp[P.names[w]] not in trp and P.names[w] in set(SP['cells']['0A']['test'])) or stop(f'host window {P.names[w]} is in / shares a place with 0A training, or is not 0A test')
def prep():
    """A3 window caches for the RF hosts' windows (PH.windows = prep_hug's list): prep_hug.py's loop, unchanged arithmetic (efree.wpass), written only to is0a_cache/"""
    RSET == 'A3' or stop('prep is for the A3 set only'); H.pins(); px, torch, P, nms, load_ = setup_is0a(); ws = PH.windows(P); no_a3_train(P, ws); os.makedirs(IS0A_CACHE, exist_ok=True)
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); t = time.time(); print(f'is0a prep: {len(ws)} windows, readers {nms}', flush=True)
    for nm in nms:
        m = load_(nm)
        for w in ws:
            f = PH.cache_file(nm, w)
            if os.path.exists(f): continue
            st = px.norm_stats(D_, [P.names[w]], {})[0]; V, S, G, mp, sb = E.wpass(px, m, P, w, st, torch); del G, mp
            np.savez(f + '.tmp.npz', mu=np.stack([x[0].numpy() for x in S]), var=np.stack([x[1].numpy() for x in S]), sb=sb, st=np.array(st)); os.replace(f + '.tmp.npz', f)
        print(f'prep {nm}: {time.time() - t:.0f} s; peak {YC.foot()}', flush=True)
if __name__ == '__main__' and sys.argv[1:] == ['prep']: prep(); sys.exit(0)
if __name__ == '__main__': (check_rf() if ARM == 'RF' else check_d11() if ARM == 'D11' else check_d9() if ARM == 'D9' else check_d7() if ARM == 'D7' else check_d5() if ARM == 'D5' else check_d3() if ARM == 'D3' else check_d1() if ARM == 'D1' else check()) if sys.argv[1:] == ['check'] else run()
