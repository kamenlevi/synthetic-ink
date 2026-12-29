"""
Per site (TRATIO's regions, CORE = outline eroded 4 px): h = train3arms4.height (SIG 2 deciding; 1, 3 beside), relief rho = clip(h - CORE mean h, +-6); per-px layer z_o = round(s) + rint(rho) + o.
(a) flat: rw.py's / tw.py's arithmetic at round(s) + o (bridges to RW.npz / TW.npz exact, else STOP). (b) h: the same arithmetic at z_o (medians over in-volume CORE voxels; texture on the sheet X[z_o]).
Paired statistics D = stat(b) - stat(a): PEAK (max r), FWHM (layers, interpolated), TEX (mean FINE / MIDDLE T over s+1..s+3); places resampled (tratio.est's scheme), 99 %.
Plants on NEAR 1 vs its other NEAR sites: FLAT = mr.py's MR (c R_W m_z w), HUG = the same amounts on the bare host's own rho sheets, TWIN = bare; h re-estimated from the painted volume.
Words ((164); AMEND1 9a3e8a4f / (165) c0cc65d6: the deciding HUG plant is SHARP, R_W's s+0..s+3 mass on h+1 / h+2): HUGS = all three move toward HUG by >= 1/2 |D_H| with the 99 % interval excluding 0 that way; FLAT = each HUG-side 99 % bound within 1/4 |D_H|; else OPEN; no word unless HUG reads
HUGS, FLAT reads FLAT, TWIN at null. Every line pooled, P1, P2 (the painter lab's halves, GHALVES.json). Beside: SIG 1 / 3, h_low, c = 2 plants, MIRROR, two-sided form, (B) coverage, (C) fibre coupling.
Commands: dry (made-up volumes only) | run (the one reading). CPU: nice 17, <= 4 threads; no launch-time taskpolicy -b."""
import argparse, json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/mr', f'{LB}/mr2', f'{LB}/plant3']
import numpy as np, cv2
cv2.setNumThreads(4)
PRE = 'LABS/checks/work/deliver_v8/preregs'
R163, R163_MD5 = f'{PRE}/FILED_SURFACE_COND_EXT.md', 'ffa6f4d1cbfc3a8738f173b9ff6f2934'; R164, R164_MD5 = f'{PRE}/FILED_SURFACE_PF0_EXT.md', '30b5fd42aca82ab017a138f58550deeb'
PF0, PF0_MD5 = f'{HERE}/PF0_SURFACE.md', 'aaa921582ffb0d3ccac3c93b47a96792'; AM1, AM1_MD5 = f'{HERE}/PF0_SURFACE_AMEND1.md', '9a3e8a4f0cde2f5df48bd236e161f31c'; R165, R165_MD5 = f'{PRE}/FILED_SURFACE_AMEND1_EXT.md', 'c0cc65d6fe966ae5747583934e1f5637'
T3A, T3A_MD5 = 'LABS/first_painters/code/proxy4/next/train3arms4.py', '66653fa9a1d70cd35da922c465d77ded'
GH, GH_MD5 = f'{HERE}/out/GHALVES.json', 'c8658f1a5cd3a60cda3e611bf2364686'
RW, RW_MD5 = f'{LB}/mr/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'; TW, TW_MD5 = f'{LB}/mr/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
CHECKED, OUT = f'{HERE}/CHECKED_EXT2_SURFACE.txt', f'{HERE}/out'
OFFS = np.arange(-3, 9); R_W = np.array([0.0183, 0.0205, 0.0096, 0.0479, 0.1283, 0.1440, 0.0769, 0.0166, -0.0122, -0.0241, -0.0339, -0.0090])
SIGS = (2., 1., 3.); MAXD = 6.; SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi); BIAS_BAR = .25; NB, LVL = 4000, (.5, 99.5)
VARS = [(s, lo) for lo in (False, True) for s in SIGS]          # (b) variants: (SIG, h_low); VARS[0] = (2, full) deciding unless the bias switch fires (then (2, low))
TEXO = [list(OFFS).index(o) for o in (1, 2, 3)]; NULLO = [list(OFFS).index(o) for o in (0, 1, 2, 3)]
HUGDIR = np.array([1., -1., -1.])
HUG_S = np.zeros(len(OFFS)); _m = R_W[3:7].sum(); HUG_S[list(OFFS).index(1)] = _m * R_W[4] / (R_W[4] + R_W[5]); HUG_S[list(OFFS).index(2)] = _m * R_W[5] / (R_W[4] + R_W[5])
# AMEND1: the SHARP hugging profile: R_W's mass at s+0..s+3 (.3971) on h+1, h+2 in R_W's ratio (.1867, .2104); R_W-shaped hugging (HUGW) beside          # PEAK up, FWHM down, TEX down
STATN = ('PEAK', 'FWHM', 'TEX')
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5f(p):
    import hashlib; return hashlib.md5(open(p, 'rb').read()).hexdigest()
# ---------------------------------------------------------------- the surface rule (train3arms4.py 66653fa9 height(), layer count and sign as parameters)
def height(B, sig=2., sign=None):
    """= train3arms4.height with SIG = sig on all of B's layers (bridged exactly); sign (+1 / -1) forces the side (h_low takes it from the full stack); -> (h, the side used)"""
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), sig) for x in B]); gr = np.diff(hs, axis=0)
    sg = (1 if hs[:3].mean() < hs[-3:].mean() else -1) if sign is None else sign; G = np.clip(gr if sg > 0 else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3])
    zz = np.arange(len(B), dtype=float); z = (G * (zz[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), sig), sg
def relief(X, C, rr, sig, low):
    """-> (rho, h): rho (canvas) = h - C mean of h, clipped +-MAXD; h_low: the rule on layers 0..rr only, the side taken from the full stack; (None, None) if rr < 4 for h_low"""
    h, sg = height(X, sig)
    if low:
        if rr < 4: return None, None
        h, _ = height(X[:rr + 1], sig, sg)
    return np.clip(h - h[C].mean(dtype=np.float64), -MAXD, MAXD), h
def bands(S, C):
    """realism.py's FINE / MIDDLE on 2-D float32 images S (n, h, w) -> (2, n) log rms over C (tw.band_lrms's arithmetic)"""
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in S]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in S])
    fi = (S - g1)[:, C].astype(np.float64); mi = (g1 - g2)[:, C].astype(np.float64)
    return np.stack([.5 * np.log(np.maximum((fi ** 2).mean(1), 1e-12)), .5 * np.log(np.maximum((mi ** 2).mean(1), 1e-12))])
def tensor(I, C):
    """structure tensor (gradient sigma 1, window sigma 4) -> orientation and coherence on C"""
    g = cv2.GaussianBlur(I.astype(np.float32), (0, 0), 1.); gy, gx = np.gradient(g); J = [cv2.GaussianBlur(a.astype(np.float32), (0, 0), 4.) for a in (gx * gx, gx * gy, gy * gy)]
    th = .5 * np.arctan2(2 * J[1], J[0] - J[2]); co = np.sqrt((J[0] - J[2]) ** 2 + 4 * J[1] ** 2) / np.maximum(J[0] + J[2], 1e-9); return th[C], co[C]
def measure_site(Xu, C, rr, want_rho=False):
    """Xu (17, h, w) uint8 canvas, C CORE mask, rr = round(s) -> dict: a_med (12,), a_tex (2, 12); per variant v: b_med, b_tex, sd of rho, h; (B) mean / var of the h+1..h+2 px values; (C) kappa"""
    Xf = Xu.astype(np.float32); ys, xs = np.nonzero(C); o = dict(a_med=np.full(len(OFFS), np.nan), a_tex=np.full((2, len(OFFS)), np.nan))
    ins = [j for j, d in enumerate(OFFS) if 0 <= rr + d < 17]
    for j in ins: o['a_med'][j] = np.median(Xu[rr + OFFS[j]][C])
    if ins: o['a_tex'][:, ins] = bands(Xf[[rr + OFFS[j] for j in ins]], C)
    o['b_med'] = np.full((len(VARS), len(OFFS)), np.nan); o['b_tex'] = np.full((len(VARS), 2, len(OFFS)), np.nan); o['rho_sd'] = np.full(len(VARS), np.nan); o['h'] = [None] * len(VARS)
    o['cov_a'] = (np.nan, np.nan); o['cov_b'] = (np.nan, np.nan); o['kappa'] = np.nan; H, W = C.shape; yy, xx = np.mgrid[:H, :W]
    for v, (sig, low) in enumerate(VARS):
        rho, hh = relief(Xf, C, rr, sig, low)
        if rho is None: continue
        dz = np.rint(rho).astype(int); o['rho_sd'][v] = float(rho[C].std()); o.setdefault('moved', np.full(len(VARS), np.nan))[v] = float((dz[C] != 0).mean()); o['h'][v] = (rho, hh) if (v == 0 or want_rho) else None; sheets = []
        for j, d in enumerate(OFFS):
            z = rr + dz + d; zc = z[ys, xs]; ok = (zc >= 0) & (zc < 17)
            if ok.mean() < .5: sheets.append(None); continue
            o['b_med'][v, j] = np.median(Xu[zc[ok], ys[ok], xs[ok]]); sheets.append(Xf[np.clip(z, 0, 16), yy, xx])
        jj = [j for j, s_ in enumerate(sheets) if s_ is not None]
        if jj: o['b_tex'][v][:, jj] = bands(np.stack([sheets[j] for j in jj]), C)
        if v == 0:          # beside (B) / (C) on the deciding SIG's full h; (a) beside for (B)
            j1, j2 = list(OFFS).index(1), list(OFFS).index(2)
            if sheets[j1] is not None and sheets[j2] is not None:
                u = (sheets[j1][C].astype(np.float64) + sheets[j2][C]) / 2; o['cov_b'] = (float(u.mean()), float(u.var()))
                lo = [sheets[list(OFFS).index(d)] for d in (-2, -1, 0) if sheets[list(OFFS).index(d)] is not None]
                if lo:
                    ink = (sheets[j1] + sheets[j2]) / 2; ink = ink - cv2.GaussianBlur(ink, (0, 0), SIGF); ti, ci = tensor(ink, C); tf, cf = tensor(np.mean(lo, 0), C); w = ci * cf
                    o['kappa'] = float((w * np.cos(2 * (ti - tf))).sum() / max(w.sum(), 1e-12))
            if 0 <= rr + 2 < 17: ua = (Xu[rr + 1][C].astype(np.float64) + Xu[rr + 2][C]) / 2; o['cov_a'] = (float(ua.mean()), float(ua.var()))
    return o
# ---------------------------------------------------------------- the plants (on a host canvas in window coordinates)
def hug_delta(Xc, Kc, w, s, c, rho0, prof=R_W):
    """HUG: c R_W[o] m_o w at layer round(s) + rint(rho0) + o per px (rho0 = the bare host's relief on this canvas); m_o = the K mean of the bare sheet o; layers outside skipped"""
    D = np.zeros_like(Xc, dtype=np.float32); r = int(round(s)); dz = np.rint(rho0).astype(int); ys, xs = np.nonzero(w > 0); ky, kx = np.nonzero(Kc)
    for d, v in zip(OFFS, prof):
        if v == 0: continue
        zk = r + dz[ky, kx] + int(d); okk = (zk >= 0) & (zk < 17)
        if not okk.any(): continue
        m = float(Xc[zk[okk], ky[okk], kx[okk]].mean(dtype=np.float64)); z = r + dz[ys, xs] + int(d); ok = (z >= 0) & (z < 17)
        D[z[ok], ys[ok], xs[ok]] = c * v * m * w[ys[ok], xs[ok]]
    return D
class Plants:
    """FLAT (mr.py's mr_delta, unchanged), HUG (hug_delta), MR2 (mr2.py's mr2_delta, unchanged; for (C)); rendered clip(rint) as plant3.render"""
    def __init__(self):
        import mr as M, mr2 as M2, plant3 as P3; self.M, self.M2, self.P3, self.T = M, M2, P3, P3.T; self.T.STRICT[0] = False; self.GF, self.GM = M2.gains()
    def edits(self, V, p, k, s):
        """-> {name: (wy, wx, val uint8 (17, n))} in window coordinates, or None if TPLANT's placement asserts refuse this canvas; rho0 (on the paint canvas) returned for the record"""
        H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = self.T.canvas(p, k, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32)
        try: PM, _, _ = self.T.plane_masks(Kc, Wq)
        except self.T.Placement: return None
        w = PM['LETTER'][0].astype(np.float32); sel = w > 0; din = cv2.distanceTransform(np.pad(Kc, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        rho0, _ = relief(Xc, din > 4, int(round(s)), 2., False); out = {}          # relief against the CORE mean (K eroded 4 px, TRATIO's rule), as the measure
        for c in (1, 2):
            D, _ = self.M.mr_delta(Xc, Kc, w, s, c); ii, jj, val, *_ = self.P3.render(Xc, D, sel); out[f'FLAT{c}'] = (y0 + ii, x0 + jj, val)
            D = hug_delta(Xc, Kc, w, s, c, rho0, HUG_S); ii, jj, val, *_ = self.P3.render(Xc, D, sel); out[f'HUG{c}'] = (y0 + ii, x0 + jj, val)
        D = hug_delta(Xc, Kc, w, s, 1, rho0, R_W); ii, jj, val, *_ = self.P3.render(Xc, D, sel); out['HUGW1'] = (y0 + ii, x0 + jj, val)
        D, _ = self.M2.mr2_delta(Xc, Kc, s, 1, self.GF, self.GM); ii, jj, val, *_ = self.P3.render(Xc, D, Kc); out['MR2'] = (y0 + ii, x0 + jj, val)
        return out
def crop(V, box, ed=None):
    y0, y1, x0, x1 = box; X = np.array(V[:, y0:y1, x0:x1], np.uint8)
    if ed is not None:
        wy, wx, val = ed; m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[m] - y0, wx[m] - x0] = val[:, m]
    return X
# ---------------------------------------------------------------- per letter
KINDS = ('REAL', 'TWIN', 'FLAT1', 'HUG1', 'FLAT2', 'HUG2', 'HUGW1')
def letter(V, k, own, near, s, regions, plants):
    """-> dict of site measures: 'own', 'N' (list of bare NEAR sites, not cut), and for NEAR 1: FLAT1 / FLAT2 / HUG1 / HUG2 / MR2; bias lines"""
    H = V.shape[1]; rr = int(round(s)); o = {'own': None, 'N': [], 'paint': {}}
    box, RG, cut = regions(k, own, H)
    if not cut: o['own'] = measure_site(crop(V, box), RG['CORE'], rr)
    for i, p in enumerate(near):
        bx, RGn, cn = regions(k, p, H)
        if cn: continue
        bare = measure_site(crop(V, bx), RGn['CORE'], rr); o['N'].append(bare)
        if len(o['N']) == 1:
            ev = plants.edits(V, p, k, s) if plants is not None else None
            if ev is None: o['paint'] = None; continue
            for nm, ed in ev.items(): o['paint'][nm] = measure_site(crop(V, bx, ed), RGn['CORE'], rr)
            hb = bare['h'][0]; C = RGn['CORE']; ph = lambda nm, i: o['paint'][nm]['h'][0][i][C]
            o['bias'] = {nm: (float(np.abs(ph(nm, 1) - hb[1][C]).mean()) if o['paint'][nm]['h'][0] is not None and hb is not None else np.nan) for nm in ('FLAT1', 'FLAT2', 'HUG1')}
            o['bias_rho'] = {nm: (float(np.abs(ph(nm, 0) - hb[0][C]).mean()) if o['paint'][nm]['h'][0] is not None and hb is not None else np.nan) for nm in ('FLAT1', 'FLAT2', 'HUG1')}
            o['bias_low'] = None
    return o
def per_letter_values(L):
    """L = letter() output -> {kind: dict(db_a (12,), db_b (V, 12), l_a (2, 12), l_b (V, 2, 12))} (log own - mean log refs), plus beside values"""
    def diff(t, refs):
        if t is None or not refs: return None
        with np.errstate(all='ignore'):
            ma = lambda key: np.nanmean(np.stack([r[key] for r in refs]), 0)
            return dict(db_a=np.log(t['a_med']) - np.nanmean(np.log(np.stack([r['a_med'] for r in refs])), 0), db_b=np.log(t['b_med']) - np.nanmean(np.log(np.stack([r['b_med'] for r in refs])), 0),
                        l_a=t['a_tex'] - ma('a_tex'), l_b=t['b_tex'] - ma('b_tex'))
    out = {'REAL': diff(L['own'], L['N'])}; N = L['N']; ok = len(N) >= 2 and L['paint'] is not None
    out['TWIN'] = diff(N[0], N[1:]) if len(N) >= 2 else None
    for nm in ('FLAT1', 'HUG1', 'FLAT2', 'HUG2', 'HUGW1'): out[nm] = diff(L['paint'][nm], N[1:]) if ok else None
    return out
# ---------------------------------------------------------------- statistics (tratio.est's scheme: per-place mean, sqrt(n) x place multiplicity weights; places resampled; many columns, one draw)
class Boot:
    def __init__(self, place, nb=NB, seed=59):
        self.pl, self.g = np.unique(place, return_inverse=True); rng = np.random.default_rng(seed); P = len(self.pl); self.W = np.vstack([np.ones(P)] + [np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(nb)])
    def est(self, X):
        """X (n letters, m columns), NaN = missing -> (1 + nb, m): row 0 the point (= tratio.est's), rows 1.. the resampled"""
        P = len(self.pl); f = np.isfinite(X); n = np.stack([np.bincount(self.g, f[:, j], P) for j in range(X.shape[1])], 1); s = np.stack([np.bincount(self.g, np.where(f[:, j], X[:, j], 0), P) for j in range(X.shape[1])], 1)
        mean = s / np.maximum(n, 1); wt = np.sqrt(n); num = self.W @ (wt * mean); den = self.W @ wt
        with np.errstate(all='ignore'): return num / den
def fwhm(r):
    i = int(np.nanargmax(r)); pk = r[i]
    if not np.isfinite(pk) or pk <= 0: return np.nan
    hf = pk / 2; a = i
    while a - 1 >= 0 and np.isfinite(r[a - 1]) and r[a - 1] >= hf: a -= 1
    L = a - (r[a] - hf) / (r[a] - r[a - 1]) if a - 1 >= 0 and np.isfinite(r[a - 1]) else float(a)
    b = i
    while b + 1 < len(r) and np.isfinite(r[b + 1]) and r[b + 1] >= hf: b += 1
    R = b + (r[b] - hf) / (r[b] - r[b + 1]) if b + 1 < len(r) and np.isfinite(r[b + 1]) else float(b)
    return float(R - L)
def stats_of(db, l):
    """db (B, 12) place-weighted log ratios, l (B, 2, 12) texture -> (B, 3): PEAK, FWHM, TEX"""
    r = np.exp(db) - 1; pk = np.nanmax(r, 1); fw = np.array([fwhm(x) for x in r]); tx = np.nanmean(l[:, :, TEXO].reshape(len(l), -1), 1); return np.stack([pk, fw, tx], 1)
def lines_for(vals, sel, place, v):
    """one kind on the letters sel, (b) variant v -> dict: r_a, r_b (point), T_a, T_b, stats a / b (point), D (B, 3), null lines"""
    ix = np.flatnonzero(sel); Bt = Boot(place[ix]); X = np.concatenate([np.stack([vals[i]['db_a'] for i in ix]), np.stack([vals[i]['db_b'][v] for i in ix]),
                                                                        np.stack([vals[i]['l_a'].ravel() for i in ix]), np.stack([vals[i]['l_b'][v].ravel() for i in ix])], 1)
    E = Bt.est(X); n = len(OFFS); dba, dbb, la, lb = E[:, :n], E[:, n:2 * n], E[:, 2 * n:4 * n].reshape(-1, 2, n), E[:, 4 * n:].reshape(-1, 2, n)
    Sa, Sb = stats_of(dba, la), stats_of(dbb, lb); D = Sb - Sa; nul = lambda x: (float(x[0]), *np.percentile(x[1:], LVL))
    return dict(n=len(ix), places=len(Bt.pl), r_a=np.exp(dba[0]) - 1, r_b=np.exp(dbb[0]) - 1, T_a=la[0], T_b=lb[0], Sa=Sa[0], Sb=Sb[0], D=D,
                null=dict(rise_a=nul(dba[:, NULLO].mean(1)), rise_b=nul(dbb[:, NULLO].mean(1)), tex_a=nul(stats_of(dba, la)[:, 2]), tex_b=nul(stats_of(dbb, lb)[:, 2]),
                          drise=nul(dbb[:, TEXO].mean(1) - dba[:, TEXO].mean(1))))
def ci(D, j): x = D[:, j]; x1 = x[1:][np.isfinite(x[1:])]; return float(x[0]), *(np.percentile(x1, LVL) if len(x1) else (np.nan, np.nan)), int((~np.isfinite(x[1:])).sum())
def word(D, DH):
    """(164): HUGS / FLAT / OPEN for shifts D against the HUG plant's point shifts DH (3,); also MIRROR (beside) and the two-sided form (beside)"""
    hug, flat, mirror, two = [], [], [], []
    for j in range(3):
        p, lo, hi, _ = ci(D, j); s = HUGDIR[j]; q = abs(DH[j]); toward = (s * p >= .5 * q) and ((lo > 0) if s > 0 else (hi < 0)); hugside = hi if s > 0 else -lo
        hug.append(bool(toward)); flat.append(bool(np.isfinite(hugside) and hugside < .25 * q)); mirror.append(bool(-s * p > .25 * q)); two.append(bool(lo > -.25 * q and hi < .25 * q))
    w = 'HUGS THE SURFACE' if all(hug) else ('FLAT' if all(flat) else 'OPEN'); return w, dict(hug=hug, flat=flat, mirror=mirror, two_sided_flat=two)
def hug_reads(D):
    ok = []
    for j in range(3): p, lo, hi, _ = ci(D, j); ok.append(bool(lo > 0) if HUGDIR[j] > 0 else bool(hi < 0))
    return all(ok), ok
def twin_null(nl): return all(lo <= 0 <= hi for _, lo, hi in (nl['rise_a'], nl['rise_b'], nl['tex_a'], nl['tex_b']))
def placebo_tag(D, nl):
    ex = [not (ci(D, j)[1] <= 0 <= ci(D, j)[2]) for j in range(3) if np.isfinite(ci(D, j)[1])]; return any(ex)
def fmt_prof(r): return ' '.join(f'{x:+.4f}' for x in r)
def fmt_ci(t, d=4): return f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
def report(VALS, place, half, v, lab, quiet=False):
    """the deciding block for (b) variant v on pooled / P1 / P2 -> {group: word}"""
    out = {}; sig, low = VARS[v]
    for grp, gsel in (('pooled', np.ones(len(place), bool)), ('P1', half == 1), ('P2', half == 2)):
        res = {}
        for kd in KINDS:
            sel = gsel & np.array([VALS[i] is not None and VALS[i][kd] is not None for i in range(len(VALS))])
            res[kd] = lines_for([VALS[i][kd] if VALS[i] is not None else None for i in range(len(VALS))], sel, place, v) if sel.sum() >= 20 else None
        if any(res[k] is None for k in ('REAL', 'TWIN', 'FLAT1', 'HUG1')): print(f'  [{lab} {grp}] too few letters', flush=True); out[grp] = 'NONE'; continue
        DH = res['HUG1']['D'][0]; hr, hok = hug_reads(res['HUG1']['D']); fw, fd = word(res['FLAT1']['D'], DH); tn = twin_null(res['TWIN']['null']); tag = placebo_tag(res['TWIN']['D'], res['TWIN']['null'])
        if grp == 'pooled' and v == 0 and not quiet and DRYCK is not None:
            DRYCK['hug2'].append(word(res['HUG2']['D'], DH)[0].startswith('HUGS')); DRYCK['flat2'].append(not word(res['FLAT2']['D'], DH)[0].startswith('HUGS')); DRYCK['flat1'].append(fw == 'FLAT')
            rw_ = word(res['REAL']['D'], DH)[0]; DRYCK['realA' if DRYSET[0] == 'A' else 'realB'].append(rw_ != 'FLAT' if DRYSET[0] == 'A' else not rw_.startswith('HUGS'))
        rw, rd = word(res['REAL']['D'], DH); gate = hr and fw == 'FLAT' and tn; W = rw if gate else 'NO WORD (a control misbehaves)'; W += '  [NEAR SITES DIFFER]' if tag else ''; out[grp] = W
        if quiet: print(f'  [{lab} {grp}] word {W}', flush=True); continue
        print(f'  [{lab} {grp}] REAL {res["REAL"]["n"]} letters / {res["REAL"]["places"]} places; plants {res["HUG1"]["n"]} letters', flush=True)
        for kd in KINDS:
            R = res[kd]
            if R is None: continue
            print(f'    {kd:5s} r (a) {fmt_prof(R["r_a"])}\n          r (b) {fmt_prof(R["r_b"])}')
            print(f'          T (a) FINE {fmt_prof(R["T_a"][0])} | MIDDLE {fmt_prof(R["T_a"][1])}\n          T (b) FINE {fmt_prof(R["T_b"][0])} | MIDDLE {fmt_prof(R["T_b"][1])}')
            print('          ' + '; '.join(f'{nm} (a) {R["Sa"][j]:+.4f} (b) {R["Sb"][j]:+.4f} D {fmt_ci(ci(R["D"], j))}' + (f' ({ci(R["D"], j)[3]} draws undefined)' if ci(R["D"], j)[3] else '') for j, nm in enumerate(STATN)))
        print(f'    HUG plant D_H = PEAK {DH[0]:+.4f}, FWHM {DH[1]:+.4f}, TEX {DH[2]:+.4f}; HUG reads HUGS: {hr} {hok}')
        print(f'    FLAT plant: {fw} {json.dumps(fd)}; FLAT2 / HUG2 (c = 2) / HUGW1 (R_W-shaped hugging), beside: {word(res["FLAT2"]["D"], DH)[0] if res["FLAT2"] else "-"} / {word(res["HUG2"]["D"], DH)[0] if res["HUG2"] else "-"} / {word(res["HUGW1"]["D"], DH)[0] if res["HUGW1"] else "-"}')
        nl = res['TWIN']['null']; print(f'    TWIN null: {tn} (mean r s+0..s+3 (a) {fmt_ci(nl["rise_a"])}, (b) {fmt_ci(nl["rise_b"])}; TEX (a) {fmt_ci(nl["tex_a"])}, (b) {fmt_ci(nl["tex_b"])}); '
              f'placebo D (bare vs bare): ' + ', '.join(f'{nm} {fmt_ci(ci(res["TWIN"]["D"], j))}' for j, nm in enumerate(STATN)) + f'; D mean rise s+1..s+3 {fmt_ci(nl["drise"])} -> {"NEAR SITES DIFFER" if tag else "placebo includes 0"}')
        print(f'    REAL: {rw} {json.dumps(rd)}  => {W}', flush=True)
    return out
# ---------------------------------------------------------------- beside (B), (C)
def beside(L_all, place, half, tb):
    print('BESIDE (B) COVERAGE vs THICKNESS (report-only; h+1..h+2 per CORE px, SIG 2 full h; (a) at round(s)+1..+2 beside): mu, variance excess dv, patchiness Pi = dv / mu^2', flush=True)
    rows = []
    for i, L in enumerate(L_all):
        if L is None or L['own'] is None or not L['N']: rows.append(None); continue
        rr = {}
        for ref in ('cov_b', 'cov_a'):
            mL, vL = L['own'][ref]; ns = [n[ref] for n in L['N'] if np.isfinite(n[ref][0])]
            if not np.isfinite(mL) or not ns: rr[ref] = None; continue
            mN = np.mean([a for a, _ in ns]); mu = mL / mN - 1; dv = vL / mN ** 2 - np.mean([b / a ** 2 for a, b in ns]); rr[ref] = (mu, dv)
        rows.append(rr)
    ter = np.full(len(tb), -1); fin = np.isfinite(tb); qs = np.nanpercentile(tb[fin], [100 / 3, 200 / 3]); ter[fin] = np.digitize(tb[fin], qs)
    for grp, gsel in (('pooled', np.ones(len(place), bool)), ('P1', half == 1), ('P2', half == 2)):
        for ref in ('cov_b', 'cov_a'):
            parts = []
            for t, tn in ((0, 'low b'), (1, 'mid b'), (2, 'high b')):
                ix = [i for i in range(len(rows)) if gsel[i] and ter[i] == t and rows[i] is not None and rows[i][ref] is not None]
                if len(ix) < 10: parts.append(f'{tn}: n {len(ix)}'); continue
                E = Boot(place[ix]).est(np.array([rows[i][ref] for i in ix])); mu, dv = E[0]; pi = E[:, 1] / E[:, 0] ** 2; lo, hi = np.percentile(pi[1:], LVL)
                parts.append(f'{tn} (n {len(ix)}): mu {mu:+.4f}, dv {dv:+.5f}, Pi {pi[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
            print(f'  [{grp}] {"(b) h" if ref == "cov_b" else "(a) flat"}: ' + '; '.join(parts), flush=True)
    print('BESIDE (C) FIBRE COUPLING (report-only): kappa = coherence-weighted mean cos 2(theta_ink - theta_fibre), ink = FINE of sheets h+1..h+2, fibre = mean sheet h-2..h+0, on the CORE', flush=True)
    for grp, gsel in (('pooled', np.ones(len(place), bool)), ('P1', half == 1), ('P2', half == 2)):
        ent = {}
        for nm, get in (('REAL', lambda L: L['own']['kappa'] if L['own'] is not None else np.nan), ('NEAR1 bare', lambda L: L['N'][0]['kappa'] if L['N'] else np.nan),
                        ('NEAR1 + MR2', lambda L: L['paint']['MR2']['kappa'] if L['paint'] else np.nan), ('NEAR1 + FLAT1', lambda L: L['paint']['FLAT1']['kappa'] if L['paint'] else np.nan),
                        ('NEAR1 + HUG1', lambda L: L['paint']['HUG1']['kappa'] if L['paint'] else np.nan)):
            x = np.array([get(L) if (L is not None and gsel[i]) else np.nan for i, L in enumerate(L_all)]); ok = np.isfinite(x)
            if ok.sum() < 10: continue
            E = Boot(place[ok]).est(x[ok][:, None])[:, 0]; ent[nm] = E
        d = ' ; '.join(f'{k} {v[0]:+.4f} [{np.percentile(v[1:], .5):+.4f}, {np.percentile(v[1:], 99.5):+.4f}]' for k, v in ent.items())
        print(f'  [{grp}] {d}', flush=True)
# ---------------------------------------------------------------- the driver (shared by dry and run)
def analyse(L_all, place, half, tb, lab, bridge=None):
    VALS = [per_letter_values(L) if L is not None else None for L in L_all]
    if bridge is not None: bridge(VALS)
    bi = np.array([L['bias']['FLAT1'] for L in L_all if L is not None and L.get('paint') and 'bias' in L]); bh = np.array([L['bias']['HUG1'] for L in L_all if L is not None and L.get('paint') and 'bias' in L])
    b2 = np.array([L['bias']['FLAT2'] for L in L_all if L is not None and L.get('paint') and 'bias' in L])
    rsd = lambda key, v: np.nanmean([x for L in L_all if L is not None for x in ([L['own']['rho_sd'][v]] if key == 'own' and L['own'] is not None else [n['rho_sd'][v] for n in L['N']] if key == 'N' else [])])
    print(f'RELIEF: CORE sd of rho (layers), mean over sites: ' + '; '.join(f'SIG {s:g}{" low" if lo else ""}: letters {rsd("own", v):.3f}, NEAR {rsd("N", v):.3f}' for v, (s, lo) in enumerate(VARS)), flush=True)
    mv = lambda key, v: np.nanmean([x for L in L_all if L is not None for x in ([L['own']['moved'][v]] if key == 'own' and L['own'] is not None and 'moved' in L['own'] else [n['moved'][v] for n in L['N'] if 'moved' in n] if key == 'N' else [])])
    print(f'RELIEF: share of CORE px whose layer moves (rint(rho) != 0), mean over sites: ' + '; '.join(f'SIG {s:g}{" low" if lo else ""}: letters {mv("own", v):.3f}, NEAR {mv("N", v):.3f}' for v, (s, lo) in enumerate(VARS)), flush=True)
    br_ = np.array([L['bias_rho']['FLAT1'] for L in L_all if L is not None and L.get('paint') and 'bias_rho' in L])
    bias = float(np.nanmean(bi)); print(f'(163)(c) INK BIAS of h (SIG 2, full): mean over {np.isfinite(bi).sum()} letters of the CORE-mean |h(MR c=1 painted NEAR 1) - h(bare)| = {bias:.4f} layer (bar < {BIAS_BAR}); '
                                       f'beside: MR c=2 {np.nanmean(b2):.4f}, HUG c=1 {np.nanmean(bh):.4f}; relief |rho_p - rho_b| MR c=1 {np.nanmean(br_):.4f}', flush=True)
    vd = 0; bl = np.array([L['bias_low'] for L in L_all if L is not None and L.get('bias_low') is not None], float); blm = float(np.nanmean(bl)) if len(bl) else float('nan')
    print(f'  h_low (layers 0..round(s)) bias on the same MR c=1 plant, always printed: {blm:.4f} layer on {int(np.isfinite(bl).sum())} letters (bar < {BIAS_BAR}; deciding only if the full h fails)', flush=True)
    if not bias < BIAS_BAR:
        vd = VARS.index((2., True)); print(f'  BIAS SWITCH: h_low decides', flush=True)
        blm < BIAS_BAR or stop('h_low fails the bias bar too: STOP, NO WORD (163)(c)')
    print(f'DECIDING (b): SIG {VARS[vd][0]:g}, h {"low" if VARS[vd][1] else "full"}; R_W window s-3..s+8; places resampled ({NB}), 99 %', flush=True)
    W0 = report(VALS, place, half, vd, f'SIG {VARS[vd][0]:g} {"low" if VARS[vd][1] else "full"}')
    print('BESIDE: the other variants (words only; a pooled word that changes across SIG 1 / 3 -> SIG-SENSITIVE)', flush=True); WB = {}
    for v in range(len(VARS)):
        if v == vd: continue
        WB[v] = report(VALS, place, half, v, f'SIG {VARS[v][0]:g} {"low" if VARS[v][1] else "full"}', quiet=True)
    sens = any(WB[v]['pooled'] != W0['pooled'] for v in WB if VARS[v][1] == VARS[vd][1])
    print(f'WORD (pooled decides): {W0["pooled"]}' + ('  [SIG-SENSITIVE]' if sens else '') + (f'  [HALVES DISAGREE: P1 {W0["P1"]}, P2 {W0["P2"]}]' if {W0['P1'].split('  ')[0], W0['P2'].split('  ')[0]} == {'HUGS THE SURFACE', 'FLAT'} else f'  (P1 {W0["P1"]}; P2 {W0["P2"]})'), flush=True)
    beside(L_all, place, half, tb); return W0, sens
def bridge_height(Xs):
    """my height() equals train3arms4.height exactly on full 17-layer canvases (imported read-only by path; module-level code not run: the function's source is exec'd with its constants)"""
    import ast; src = open(T3A).read(); md5f(T3A) == T3A_MD5 or stop('train3arms4.py is not 66653fa9'); tree = ast.parse(src); fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'height'][0]
    ns = dict(np=np, cv2=cv2, SIG=2., ZZ=np.arange(17.)); exec(compile(ast.Module(body=[fn], type_ignores=[]), T3A, 'exec'), ns); mx = 0.
    for X in Xs: mx = max(mx, float(np.abs(ns['height'](X) - height(X, 2.)[0]).max()))
    return mx
# ---------------------------------------------------------------- dry: made-up volumes only
NDW = 24; DRYCK = None; DRYSET = ['']
def dry(a):
    """made-up windows: papyrus whose surface bumps at fibre scale (+-1.5 layers), letters with made-up outlines; REAL = a hugging ink (set A) or a flat ink (set B) at c = 2.
    Checks: height bridge; rho = 0 gives (b) == (a) exactly; HUG reads HUGS, FLAT reads FLAT; set A's REAL reads HUGS, set B's does not."""
    global DRYCK; DRYCK = dict(hug2=[], flat2=[], flat1=[], realA=[], realB=[])
    import tratio as TR; t0 = time.time(); rng = np.random.default_rng(5); Hh = 520; yy, xx = np.mgrid[:Hh, :Hh]
    def window(seed):
        r = np.random.default_rng(seed); sz = 8.3 + sum(r.uniform(.3, .6) * np.sin(2 * np.pi * (np.cos(t) * xx + np.sin(t) * yy) / lam + r.uniform(0, 6.3)) for t, lam in zip(r.uniform(-.3, .3, 6) + np.pi / 2, r.uniform(8, 30, 6)))
        z = np.arange(17)[:, None, None]; V = 70 + 90 / (1 + np.exp((z - sz[None]) * 1.6)) + r.normal(0, 6, (17, Hh, Hh)); return np.clip(np.rint(V), 0, 255).astype(np.uint8), sz
    shapes = [(np.abs(np.mgrid[:50, :40][0] - 25) < 6) | (np.abs(np.mgrid[:50, :40][1] - 20) < 6), np.abs(np.hypot(np.mgrid[:50, :40][0] - 25, np.mgrid[:50, :40][1] - 20) - 15) < 6]
    plants = Plants(); print(f'dry: plants loaded ({time.time() - t0:.0f} s)', flush=True)
    Xs = []; out = {}
    for setn, inkmode in (('A (hugging ink)', 'HUG2'), ('B (flat ink)', 'FLAT2')):
        L_all, place, tb = [], [], []
        for wi in range(NDW):
            V, sz = window(100 + wi); Xs.append(V[:, :150, :150].astype(np.float32)) if len(Xs) < 3 else None
            for li in range(6):
                k = shapes[li % 2]; own = (40 + 70 * (li % 3), 40 + 230 * (li // 3)); near = [(own[0] + 60 * j + 160, own[1]) if own[0] + 60 * j + 160 + 50 < Hh - 30 else (own[0], own[1] + 120 + 60 * j) for j in range(3)]
                near = [(min(p[0], Hh - 80), min(p[1], Hh - 70)) for p in near]; s = float(sz[own[0]:own[0] + 50, own[1]:own[1] + 40].mean()) + rng.normal(0, .2)
                ev = plants.edits(V, own, k, s)
                if ev is None: continue
                Vr = V.copy(); wy, wx, val = ev[inkmode]; Vr[:, wy, wx] = val
                L = letter(Vr, k, own, near, s, TR.regions, plants); L_all.append(L); place.append(f'w{wi}'); tb.append(float(li))
        place = np.array(place); half = np.array([1 if int(p[1:]) % 2 else 2 for p in place]); tb = np.array(tb)
        print(f'--- dry set {setn}: {len(L_all)} made-up letters', flush=True); DRYSET[0] = setn[0]
        W0, sens = analyse(L_all, place, half, tb, setn); out[setn] = W0['pooled']
    # rho = 0 bridge, directly
    V, sz = window(999); k = shapes[0]; import tratio as TR2_; (box, RG, cut) = TR2_.regions(k, (100, 100), Hh); Xu = crop(V, box); C = RG['CORE']; rr = 8
    global relief; keep = relief; relief = lambda X, C_, r_, s_, lo_: (np.zeros(C_.shape, np.float32), np.zeros(C_.shape, np.float32)); o0 = measure_site(Xu, C, rr); relief = keep
    b0 = float(np.nanmax(np.abs(o0['b_med'][0] - o0['a_med']))); t0b = float(np.nanmax(np.abs(o0['b_tex'][0] - o0['a_tex'])))
    hb = bridge_height(Xs[:3]); print(f'dry checks: height() vs train3arms4.height max |d| {hb:.2e} (must be 0); rho = 0: (b) medians vs (a) max |d| {b0:.2e}, texture {t0b:.2e} (must be 0)')
    print(f'dry words (beside): set A (hugging ink c = 2) REAL -> {out["A (hugging ink)"]}; set B (flat ink c = 2) REAL -> {out["B (flat ink)"]}; {time.time() - t0:.0f} s', flush=True)
    print(f'dry AMEND1 acceptance (pooled, SIG 2 full, both sets): HUG2 (sharp hugging, c = 2) reads HUGS: {DRYCK["hug2"]}; FLAT2 (MR, c = 2) not HUGS: {DRYCK["flat2"]}; FLAT1 plant reads FLAT: {DRYCK["flat1"]}; '
          f'set A REAL not FLAT: {DRYCK["realA"]}; set B REAL not HUGS: {DRYCK["realB"]}', flush=True)
    ok = hb == 0 and b0 == 0 and t0b == 0 and all(all(v) for v in DRYCK.values())
    print('DRY ' + ('PASSED' if ok else 'FAILED'), flush=True); ok or sys.exit(1)
# ---------------------------------------------------------------- run: the one reading
def run(a):
    me = md5f(os.path.abspath(__file__)); os.environ.get('SURFACE_SMOKE') or (os.path.exists(CHECKED) and me in open(CHECKED).read()) or stop(f'CHECKED_EXT2_SURFACE.txt does not name this code {me}')
    for f_, m_ in ((R163, R163_MD5), (R164, R164_MD5), (R165, R165_MD5), (PF0, PF0_MD5), (AM1, AM1_MD5), (T3A, T3A_MD5), (GH, GH_MD5), (RW, RW_MD5), (TW, TW_MD5)): md5f(f_) == m_ or stop(f'{f_} is not {m_}')
    os.path.exists(f'{OUT}/RUN_READ') and stop('read once already'); smoke = int(os.environ.get('SURFACE_SMOKE', '0'))          # smoke: the first n letters measured, NOTHING printed but 'smoke ok', no flag
    import tr2 as T2; TR, E, cg5 = T2.TR, T2.E, T2.cg5; T2.pins(); t0 = time.time()
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); Wn = np.load(RW); np.array_equal(sel, Wn['ok']) or stop('letters differ from RW.npz ok')
    P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
    GHm = json.load(open(GH))['place_half']; place_all = np.array([str(p) for p in z['place']]); ix = np.flatnonzero(sel); all(place_all[q] in GHm for q in ix) or stop('a letter place is not in GHALVES')
    rows = [l.rstrip('\n').split('\t') for l in open('LABS/LAB_REALISM_0211/out/LETTERS_LOG.txt') if not l.startswith('#')]; q402 = [int(r[1]) for r in rows if r[0] == 'TR2i']
    (len(q402) == 402 and sel[q402].all()) or stop('LETTERS_LOG TR2i rows are not a subset of the 449')
    plants = Plants(); rr_all = np.rint(np.asarray(z['surf'], float)).astype(int); L_all = []
    for n_, q in enumerate(ix[:smoke] if smoke else ix):
        V = P.sv[int(z['w'][q])]; own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
        L = letter(V, K[q], own, near, float(z['surf'][q]), TR.regions, plants)
        if L.get('paint'):          # h_low's bias on the same MR c = 1 plant (printed if the switch fires)
            H = V.shape[1]; bx, RGn, _ = TR.regions(K[q], [p for p in near if not TR.regions(K[q], p, H)[2]][0], H); C = RGn['CORE']; rb = relief(crop(V, bx).astype(np.float32), C, rr_all[q], 2., True)[1]
            ev = plants.edits(V, [p for p in near if not TR.regions(K[q], p, H)[2]][0], K[q], float(z['surf'][q])); rp = relief(crop(V, bx, ev['FLAT1']).astype(np.float32), C, rr_all[q], 2., True)[1]
            L['bias_low'] = float(np.abs(rp[C] - rb[C]).mean()) if rb is not None and rp is not None else None
        for s_ in [L['own']] + L['N'] + (list(L['paint'].values()) if L['paint'] else []):
            if s_ is not None: s_['h'] = None
        L_all.append(L)
        if n_ % 50 == 0 and not smoke: print(f'  measured {n_ + 1} / {len(ix)} letters, {time.time() - t0:.0f} s', flush=True)
    if smoke: print(f'smoke ok: {len(L_all)} letters measured, {time.time() - t0:.0f} s (no number printed, no flag written)', flush=True); return
    open(f'{OUT}/RUN_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + f' {me}\n')
    place = place_all[ix]; half = np.array([GHm[p] for p in place]); tb = np.asarray(z['b'], float)[ix]
    print(f'lab surface RUN: {len(ix)} TR2 (i) letters (rw.py\'s set; LETTERS_LOG\'s 402 inside), {len(set(place))} places; P1 {int((half == 1).sum())} letters / {len(set(place[half == 1]))} places, '
          f'P2 {int((half == 2).sum())} / {len(set(place[half == 2]))} (GHALVES c8658f1a from the painter lab TR2I_CROPS 347cfc19); code {me}', flush=True)
    def br(VALS):
        R = [V_['REAL'] for V_ in VALS]; okr = np.array([r_ is not None for r_ in R]); dba = np.full((len(R), len(OFFS)), np.nan); la = np.full((len(R), 2, len(OFFS)), np.nan)
        for i, r_ in enumerate(R):
            if r_ is not None: dba[i], la[i] = r_['db_a'], r_['l_a']
        mx = max(abs(np.exp(TR.est(dba[np.isfinite(dba[:, j]), j][None], place[np.isfinite(dba[:, j])])[0]) - 1 - Wn['rw'][j]) for j in range(len(OFFS)))
        tw = np.load(TW)['tw']; mt = max(abs(TR.est(la[np.isfinite(la[:, b, j]), b, j][None], place[np.isfinite(la[:, b, j])])[0] - tw[b, j]) for b in range(2) for j in range(len(OFFS)))
        hb = bridge_height([crop(P.sv[int(z['w'][ix[i]])], TR.regions(K[ix[i]], tuple(int(v) for v in z['own'][ix[i]]), P.sv[int(z['w'][ix[i]])].shape[1])[0]).astype(np.float32) for i in range(0, 40, 8)])
        print(f'BRIDGES: (a) profile vs R_W (RW.npz) max |d| {mx:.2e}; (a) texture vs T_W (TW.npz) max |d| {mt:.2e}; height() vs train3arms4.height max |d| {hb:.2e} (all must be < 1e-9 / 0)', flush=True)
        (mx < 1e-9 and mt < 1e-9 and hb == 0) or stop('a bridge failed')
    analyse(L_all, place, half, tb, 'run', br)
    np.savez(f'{OUT}/SURFACE_RUN.npz', place=place, half=half, idx=ix, meta=json.dumps(dict(code=me, sec=time.time() - t0)))
    print(f'saved {OUT}/SURFACE_RUN.npz md5 {md5f(f"{OUT}/SURFACE_RUN.npz")}; {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'run']); a = p.parse_args(); dict(dry=dry, run=run)[a.cmd](a)
