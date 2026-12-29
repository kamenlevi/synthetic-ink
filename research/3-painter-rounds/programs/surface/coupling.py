"""lab surface COUPLING (PF0_COUPLING.md; the test rules the test rules 5cbd5c26 section 3): does real ink's fine texture couple to the papyrus's own fine texture? h-free; reader-free; CPU.
Per site (TRATIO's regions; CORE = outline eroded 4 px; rr = round(s)): band MIDDLE_z = G1.2 X_z - G3.31 X_z (tw.py's operators) on the site crop; proxy q = MIDDLE_{rr-1} on CORE; y_o = MIDDLE_{rr+o};
slope b_o = cov(q, y_o) / var(q) over CORE. REAL D_o = b_o(own) - mean NEAR b_o; TWIN = NEAR 1 - mean NEAR 2..; FLAT1 = NEAR 1 painted (mr.py mr_delta c 1) - NEAR 1 bare; MR2 beside.
Joint no-intercept LS of the 5-layer mean D (o = 2..6) on T_amt = R_W(o), T_dep = -R_W'(o) per draw (places resampled, tratio.est's weights, 4000, seed 59, 99 %).
Words ((174)): UPPER-FLANK COUPLING DETECTED (beta_dep 99 % wholly > 0) / UNIFORM AMOUNT COUPLING DETECTED (beta_amt excludes 0; sign printed) / NOT DETECTED; dry templates = each set's own observed profile ((174)); gates TWIN and FLAT1 at null else NO WORD.
Commands: dry (made-up volumes only) | run (the one reading). nice 17, <= 4 threads."""
import argparse, json, os, sys, time, math
os.environ.setdefault('OMP_NUM_THREADS', '4'); os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [HERE, f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/mr', f'{LB}/mr2', f'{LB}/plant3']
import numpy as np, cv2
cv2.setNumThreads(4)
PRE = 'LABS/checks/work/deliver_v8/preregs'
R170, R170_MD5 = f'{PRE}/FILED_SURFACE_ROUTE_EXT.md', '5cbd5c2672777184c20e3fbaa6cc14c8'
PF0, PF0_MD5 = f'{HERE}/PF0_COUPLING.md', '8c6dab586d4949029d2537f1f973b204'; R172, R172_MD5 = f'{PRE}/FILED_COUPLING_PF0_EXT.md', '4a288188a3dbb864cbc96fcc81995279'          # (172): YES + (a)-(e)
HP_MD5 = '276eb3e26bc4b199a5daeac5bbaa628c'; GH, GH_MD5 = f'{HERE}/out/GHALVES.json', 'c8658f1a5cd3a60cda3e611bf2364686'
RW, RW_MD5 = f'{LB}/mr/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'; TW, TW_MD5 = f'{LB}/mr/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
CHECKED, OUT = f'{HERE}/CHECKED_EXT2_COUPLING.txt', f'{HERE}/out'
OFFS = np.arange(-3, 9); R_W = np.array([0.0183, 0.0205, 0.0096, 0.0479, 0.1283, 0.1440, 0.0769, 0.0166, -0.0122, -0.0241, -0.0339, -0.0090])
SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi); NB, LVL, Z99 = 4000, (.5, 99.5), 2.5758
DEC = [list(OFFS).index(o) for o in range(2, 7)]
T_AMT = R_W[DEC]; T_DEP = np.array([-(R_W[j + 1] - R_W[j - 1]) / 2 for j in DEC]); TM = np.stack([T_AMT, T_DEP], 1); PINV = np.linalg.pinv(TM)          # (2, 5)
DEC8 = [list(OFFS).index(o) for o in range(2, 9)]          # (172)(c): o = 2..8 with an intercept; -R_W' centred, backward at o = 8 (R_W ends there)
T_DEP8 = np.array([-(R_W[j + 1] - R_W[j - 1]) / 2 if j + 1 < len(R_W) else -(R_W[j] - R_W[j - 1]) for j in DEC8]); PINVI = np.linalg.pinv(np.stack([R_W[DEC8], T_DEP8, np.ones(len(DEC8))], 1))          # (3, 7)
SIGC = 8.; BANDS = ('MIDDLE', 'FINE', 'RAW', 'COARSE'); PROX = (-1, -2)          # deciding: MIDDLE, proxy s-1 (index 0, 0); COARSE = G3.31 - G8 beside ((172)(d))
AMT_PROXY = 0          # (172)(a) declared switch: 1 (s-2) if the dry's z-blurred P reads AMOUNT with the s-1 proxy; set from the dry before the checker's check
def zblur(Xu, sig=1.):
    """(172)(a): Gaussian along z (sigma 1 layer, radius 3, edge layers repeated), rint, clip -> uint8"""
    k = np.exp(-.5 * (np.arange(-3, 4) / sig) ** 2); k /= k.sum(); P = np.concatenate([Xu[:1].repeat(3, 0), Xu, Xu[-1:].repeat(3, 0)]).astype(np.float32)
    Y = sum(w * P[i:i + len(Xu)] for i, w in enumerate(k)); return np.clip(np.rint(Y), 0, 255).astype(np.uint8)
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5f(p):
    import hashlib; return hashlib.md5(open(p, 'rb').read()).hexdigest()
import hugpaint as HP
md5f(HP.__file__) == HP_MD5 or stop(f'hugpaint.py is not {HP_MD5}')
# ---------------------------------------------------------------- measure
def site(Xu, C, rr):
    """Xu (17, h, w) uint8 crop, C CORE, rr = round(s) -> dict: b (3 bands, 2 proxies, 12 offsets) slopes; lr (2: FINE, MIDDLE; 12) log rms (tw.py's, for the bridge); med (12,) CORE medians (rw.py's, bridge)"""
    X = Xu.astype(np.float32); g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in X]); g3 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGC) for x in X])
    Bd = {'MIDDLE': (g1 - g2)[:, C].astype(np.float64), 'FINE': (X - g1)[:, C].astype(np.float64), 'RAW': X[:, C].astype(np.float64), 'COARSE': (g2 - g3)[:, C].astype(np.float64)}
    b = np.full((len(BANDS), len(PROX), len(OFFS)), np.nan); lr = np.full((2, len(OFFS)), np.nan); med = np.full(len(OFFS), np.nan)
    for j, o in enumerate(OFFS):
        z = rr + o
        if 0 <= z < 17:
            med[j] = np.median(Xu[z][C]); lr[0, j] = .5 * np.log(max((Bd['FINE'][z] ** 2).mean(), 1e-12)); lr[1, j] = .5 * np.log(max((Bd['MIDDLE'][z] ** 2).mean(), 1e-12))
    for i, nm in enumerate(BANDS):
        A = Bd[nm] - Bd[nm].mean(1, keepdims=True)
        for pi, po in enumerate(PROX):
            zq = rr + po
            if not 0 <= zq < 17: continue
            q = A[zq]; vq = (q * q).sum()
            if vq <= 0: continue
            for j, o in enumerate(OFFS):
                if 0 <= rr + o < 17: b[i, pi, j] = (q * A[rr + o]).sum() / vq
    return dict(b=b, lr=lr, med=med)
class Plants:
    """FLAT1 (mr.py mr_delta, c = 1, unchanged) and MR2 (mr2.py mr2_delta, c = 1, unchanged) on a host site, rendered as plant3.render; and the dry's inks (hugpaint.delta 'sub')"""
    def __init__(self):
        import mr as M, mr2 as M2, plant3 as P3; self.M, self.M2, self.P3, self.T = M, M2, P3, P3.T; self.T.STRICT[0] = False; self.GF, self.GM = M2.gains()
    def canvas(self, V, p, k):
        H = V.shape[1]; box, Kc, Wq = self.T.canvas(p, k, H); y0, y1, x0, x1 = box; Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32)
        try: PM, _, _ = self.T.plane_masks(Kc, Wq)
        except self.T.Placement: return None
        return box, Kc, PM['LETTER'][0].astype(np.float32), Xc
    def edits(self, V, p, k, s):
        cv_ = self.canvas(V, p, k)
        if cv_ is None: return None
        (y0, y1, x0, x1), Kc, w, Xc = cv_; out = {}
        D, _ = self.M.mr_delta(Xc, Kc, w, s, 1); ii, jj, val, *_ = self.P3.render(Xc, D, w > 0); out['FLAT1'] = (y0 + ii, x0 + jj, val)
        D, _ = self.M2.mr2_delta(Xc, Kc, s, 1, self.GF, self.GM); ii, jj, val, *_ = self.P3.render(Xc, D, Kc); out['MR2'] = (y0 + ii, x0 + jj, val)
        return out
    def ink(self, V, p, k, s, rho_fn, mod_fn, top_fn=None):
        """the dry's inks: hugpaint.delta sub, R_W at c = 1, w = LETTER w x mod; rho_fn / mod_fn (box) -> canvas arrays -> (rows, cols, uint8 vals) or None"""
        cv_ = self.canvas(V, p, k)
        if cv_ is None: return None
        box, Kc, w, Xc = cv_; y0, y1, x0, x1 = box; wm = w * mod_fn(box); D = HP.delta(Xc, Kc, wm, s, 1., rho_fn(box), R_W, OFFS, 'sub')
        if top_fn is not None:          # F_top: the modulation replaced by top_fn on o >= 3 (a top-heavy amount coupling)
            hi = np.where(OFFS >= 3, R_W, 0.); wt = w * top_fn(box); D = HP.delta(Xc, Kc, wm, s, 1., rho_fn(box), R_W - hi, OFFS, 'sub') + HP.delta(Xc, Kc, wt, s, 1., rho_fn(box), hi, OFFS, 'sub'); wm = np.maximum(wm, wt)
        ii, jj, val, *_ = self.P3.render(Xc, D, wm > 0)
        return (y0 + ii, x0 + jj, val)
def crop(V, box, ed=None):
    y0, y1, x0, x1 = box; X = np.array(V[:, y0:y1, x0:x1], np.uint8)
    if ed is not None:
        wy, wx, val = ed; m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[m] - y0, wx[m] - x0] = val[:, m]
    return X
def near_sites(V, k, near, s, regions, plants):
    """-> (list of bare NEAR measures (uncut sites), painted NEAR 1 measures {FLAT1, MR2} or None)"""
    H = V.shape[1]; rr = int(round(s)); N, paint = [], None
    for p in near:
        bx, RG, cut = regions(k, p, H)
        if cut: continue
        N.append(site(crop(V, bx), RG['CORE'], rr))
        if len(N) == 1:
            ev = plants.edits(V, p, k, s)
            if ev is not None: paint = {nm: site(crop(V, bx, ed), RG['CORE'], rr) for nm, ed in ev.items()}
    return N, paint
def columns(own, N, paint):
    """-> {name: dict(b (3, 2, 12) or None, lr, med)} per letter: REAL = own - NEAR mean; TWIN = N1 - mean N2..; FLAT1 / MR2 = painted N1 - bare N1"""
    with np.errstate(all='ignore'):
        mb = lambda L: np.nanmean(np.stack([x['b'] for x in L]), 0)
        out = {'REAL': None if own is None or not N else dict(b=own['b'] - mb(N), lr=own['lr'] - np.nanmean(np.stack([x['lr'] for x in N]), 0),
                                                              med=np.log(own['med']) - np.nanmean(np.log(np.stack([x['med'] for x in N])), 0)),
               'TWIN': dict(b=N[0]['b'] - mb(N[1:])) if len(N) >= 2 else None}
        for nm in ('FLAT1', 'MR2'): out[nm] = dict(b=paint[nm]['b'] - N[0]['b']) if (paint is not None and N) else None
    return out
# ---------------------------------------------------------------- statistics
class Boot:
    """surface.py 74212e2e's Boot (tratio.est's scheme), copied"""
    def __init__(self, place, nb=NB, seed=59):
        self.pl, self.g = np.unique(place, return_inverse=True); rng = np.random.default_rng(seed); P = len(self.pl); self.W = np.vstack([np.ones(P)] + [np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(nb)])
    def est(self, X):
        P = len(self.pl); f = np.isfinite(X); n = np.stack([np.bincount(self.g, f[:, j], P) for j in range(X.shape[1])], 1); s = np.stack([np.bincount(self.g, np.where(f[:, j], X[:, j], 0), P) for j in range(X.shape[1])], 1)
        mean = s / np.maximum(n, 1); wt = np.sqrt(n); num = self.W @ (wt * mean); den = self.W @ wt
        with np.errstate(all='ignore'): return num / den
def tmpl(prof):
    """the two templates from an OBSERVED mean ink profile over OFFS (the run: R_W itself; the dry: each set's own measured profile, rw.py's arithmetic, since R_W is real ink's observed, scanner-blurred profile)
    -> (PINV (2, 5) on o = 2..6; PINVI (3, 7) with intercept on o = 2..8; -prof' centred, backward at o = 8)"""
    prof = np.asarray(prof, float); td = np.array([-(prof[j + 1] - prof[j - 1]) / 2 for j in DEC]); td8 = np.array([-(prof[j + 1] - prof[j - 1]) / 2 if j + 1 < len(prof) else -(prof[j] - prof[j - 1]) for j in DEC8])
    return np.linalg.pinv(np.stack([prof[DEC], td], 1)), np.linalg.pinv(np.stack([prof[DEC8], td8, np.ones(len(DEC8))], 1))
TPL = tmpl(R_W); assert np.allclose(TPL[0], PINV) and np.allclose(TPL[1], PINVI)
def betas(Dm, tp=None):
    """Dm (draws, 12) mean D profile -> (draws, 2): (beta_amt, beta_dep); a draw with a NaN deciding layer -> NaN"""
    return Dm[:, DEC] @ (tp or TPL)[0].T
def ci(x):
    x1 = x[1:][np.isfinite(x[1:])]; lo, hi = np.percentile(x1, LVL) if len(x1) else (np.nan, np.nan); return float(x[0]), float(lo), float(hi), float(np.std(x1)) if len(x1) else np.nan
def fci(t, d=4): return f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]'
def power(t): return float(0.5 * (1 + math.erf((abs(t[0]) / t[3] - Z99) / math.sqrt(2)))) if t[3] > 0 else np.nan
def read(cols, place, sel, nm, bi=0, pi=0, tp=None):
    """-> dict: prof (12 x ci), amt, dep (ci tuples) for column nm, band bi, proxy pi on letters sel"""
    X = np.full((int(sel.sum()), len(OFFS)), np.nan)
    for r, c in enumerate([c for c, s_ in zip(cols, sel) if s_]):
        if c[nm] is not None: X[r] = c[nm]['b'][bi, pi]
    B = Boot(place[sel]); E = B.est(X); bt = betas(E, tp); bi_ = E[:, DEC8] @ (tp or TPL)[1].T; f = np.isfinite(bt[1:]).all(1)
    return dict(prof=[ci(E[:, j]) for j in range(len(OFFS))], amt=ci(bt[:, 0]), dep=ci(bt[:, 1]), n=int(np.isfinite(X[:, DEC]).all(1).sum()), r=float(np.corrcoef(bt[1:][f].T)[0, 1]) if f.sum() > 2 else np.nan,
                amtI=ci(bi_[:, 0]), depI=ci(bi_[:, 1]), icp=ci(bi_[:, 2]))
def null(r): return r['amt'][1] <= 0 <= r['amt'][2] and r['dep'][1] <= 0 <= r['dep'][2]
def words(rd, ra):
    """rd: the depth read (proxy s-1), ra: the amount read (proxy AMT_PROXY); (172)(c): a DETECTED that disappears in the o = 2..8 intercept fit is withheld, tagged INTERCEPT-SENSITIVE"""
    w = []; sgn = lambda t: t[1] > 0 or t[2] < 0
    if rd['dep'][1] > 0: w.append('UPPER-FLANK COUPLING DETECTED (the ink\'s upper part rises or thickens where the papyrus is brighter; following the bumps is one possible cause)' if rd['depI'][1] > 0 else 'UPPER-FLANK WITHHELD [INTERCEPT-SENSITIVE]')          # (174)(1): renamed
    if sgn(ra['amt']):
        same = sgn(ra['amtI']) and np.sign(ra['amtI'][0]) == np.sign(ra['amt'][0])
        w.append(f'UNIFORM AMOUNT COUPLING DETECTED ({"+" if ra["amt"][0] > 0 else "-"})' if same else 'UNIFORM AMOUNT WITHHELD [INTERCEPT-SENSITIVE]')
    return w or ['NOT DETECTED']
def line(tag, r): return (f'{tag}: beta_amt {fci(r["amt"])} (se {r["amt"][3]:.4f}); beta_dep {fci(r["dep"])} (se {r["dep"][3]:.4f}); corr(amt, dep) {r["r"]:+.2f}; n {r["n"]}; '
                              f'with intercept on 2..8: amt {fci(r["amtI"])}, dep {fci(r["depI"])}, icp {fci(r["icp"])}')
def analyse(cols, place, half, lab, real='REAL', amt_proxy=None, tp=None):
    """-> dict(w words, R depth read (MIDDLE, s-1), Ra amount read (MIDDLE, proxy amt_proxy), R1 / R2 the s-1 / s-2 reads, gate); prints pooled + halves + gates + beside"""
    rd = lambda *a_, **k_: read(*a_, tp=tp, **k_); ap = AMT_PROXY if amt_proxy is None else amt_proxy; allsel = np.ones(len(place), bool); R1 = rd(cols, place, allsel, real); R2 = rd(cols, place, allsel, real, 0, 1); Ra = (R1, R2)[ap]
    Tw = rd(cols, place, allsel, 'TWIN'); F1 = rd(cols, place, allsel, 'FLAT1'); g = [('TWIN', null(Tw)), ('FLAT1', null(F1))]
    if ap:
        Tw2 = rd(cols, place, allsel, 'TWIN', 0, 1); F12 = rd(cols, place, allsel, 'FLAT1', 0, 1); g += [('TWIN s-2 amt', Tw2['amt'][1] <= 0 <= Tw2['amt'][2]), ('FLAT1 s-2 amt', F12['amt'][1] <= 0 <= F12['amt'][2])]
    gate = all(x for _, x in g); w = words(R1, Ra) if gate else ['NO WORD (gate: ' + ', '.join(n_ for n_, x in g if not x) + ' not at null)']
    halves = {h: (rd(cols, place, half == h, real), rd(cols, place, half == h, real, 0, ap)) for h in (1, 2)}; tags = []
    for h, (rh, rha) in halves.items():
        if (R1['dep'][1] > 0 and rh['dep'][2] < 0) or (Ra['amt'][1] > 0 and rha['amt'][2] < 0) or (Ra['amt'][2] < 0 and rha['amt'][1] > 0): tags.append(f'HALVES DISAGREE (P{h})')
    print(f'  [{lab}] D_o ({real}, MIDDLE, proxy s-1), o = -3..8 (7..8 printed for (172)(c)): ' + ' '.join(f'{o:+d}:{t[0]:+.4f}' for o, t in zip(OFFS, R1['prof'])), flush=True)
    pw = lambda r: f'; power (|beta| / se): amt {power(r["amt"]):.2f}, dep {power(r["dep"]):.2f}; 80 %-power beta {(Z99 + .8416) * r["dep"][3]:.4f} (dep), {(Z99 + .8416) * r["amt"][3]:.4f} (amt)'
    print('  ' + line(f'[{lab}] {real} pooled, proxy s-1 (depth{"" if ap else " and amount"})', R1) + pw(R1))
    print('  ' + line(f'[{lab}] {real} pooled, proxy s-2 ({"amount, by the (172)(a) switch" if ap else "beside"})', R2) + pw(R2))
    for h, (rh, rha) in halves.items(): print('  ' + line(f'[{lab}] {real} P{h} s-1', rh) + ('  ||  ' + line(f'P{h} s-2', rha) if ap else ''))
    print('  ' + line(f'[{lab}] TWIN (gate)', Tw) + f' -> {"null" if null(Tw) else "NOT NULL"}'); print('  ' + line(f'[{lab}] FLAT1 (gate)', F1) + f' -> {"null" if null(F1) else "NOT NULL"}')
    if ap: print(f'  [{lab}] s-2 amount gates: ' + ', '.join(f'{n_} {"null" if x else "NOT NULL"}' for n_, x in g[2:]))
    print('  ' + line(f'[{lab}] MR2 (beside)', rd(cols, place, allsel, 'MR2')))
    for bi, pi, nm in ((1, 0, 'FINE band, proxy s-1'), (2, 0, 'unfiltered, proxy s-1'), (3, 0, 'COARSE G3.31 - G8, proxy s-1')): print('  ' + line(f'[{lab}] beside {nm}', rd(cols, place, allsel, real, bi, pi)))
    print(f'  [{lab}] WORD: {" + ".join(w)}{"  [" + "; ".join(tags) + "]" if tags else ""}', flush=True)
    return dict(w=w, R=R1, Ra=Ra, R1=R1, R2=R2, gate=gate, Tw=Tw, F1=F1)
# ---------------------------------------------------------------- dry: made-up volumes only
NDW = 24; INKS = ('H', 'P', 'F', 'Fm', 'D', 'N', 'HF', 'Ftop'); HH = 520          # HF beside ((172)(b)); Ftop beside ((174)(1)): no acceptance role
def _field(r, sig):
    g = cv2.GaussianBlur(r.normal(0, 1, (HH, HH)).astype(np.float32), (0, 0), sig); return g / g.std()
def _window(seed, model, fsd):
    r = np.random.default_rng(seed); yy, xx = np.mgrid[:HH, :HH]; z = np.arange(17)[:, None, None]
    coarse = sum(r.uniform(.3, .6) * np.sin(2 * np.pi * (np.cos(t) * xx + np.sin(t) * yy) / lam + r.uniform(0, 6.3)) for t, lam in zip(r.uniform(-.3, .3, 6) + np.pi / 2, r.uniform(8, 30, 6)))
    fine = _field(r, 1.5) * fsd; sz = (8.3 + coarse + fine).astype(np.float32)
    fib = sum(np.sin(2 * np.pi * (np.cos(t) * yy + np.sin(t) * xx) / lam + r.uniform(0, 6.3)) for t, lam in zip(r.uniform(-.15, .15, 3), r.uniform(5, 8, 3))) + _field(r, 1.)
    fib = (fib / fib.std()).astype(np.float32); edge = 1.6 if model == 'W' else 1.
    if model == 'W': N = r.normal(0, 6, (17, HH, HH)).astype(np.float32)
    else: N = np.stack([cv2.GaussianBlur(r.normal(0, 1, (HH, HH)).astype(np.float32), (0, 0), 2.) for _ in range(17)]); N *= 30 / N.std()
    V = 70 + 90 / (1 + np.exp((z - sz[None]) * edge)) * (1 + .12 * fib[None]) + N
    return np.clip(np.rint(V), 0, 255).astype(np.uint8), sz, fib, _field(r, 1.5), _field(r, 1.5) * .6          # patch field g, random-depth field
def _dry_set(key):
    """one dry set (model, zb, fsd), measured in a 1-thread worker -> (cols {ink: [per-letter columns]}, place)"""
    cv2.setNumThreads(1); import tratio as TR; plants = Plants(); model, zb, fsd = key; Hh = HH; ex = np.exp
    shapes = [(np.abs(np.mgrid[:50, :40][0] - 25) < 6) | (np.abs(np.mgrid[:50, :40][1] - 20) < 6), np.abs(np.hypot(np.mgrid[:50, :40][0] - 25, np.mgrid[:50, :40][1] - 20) - 15) < 6]
    rng = np.random.default_rng(5); cols = {i: [] for i in INKS}; place = []
    for wi in range(NDW):
        V, sz, fib, g, rd = _window(1000 * (model == 'C') + int(fsd * 10) * 100 + wi, model, fsd); Vh = zblur(V) if zb else V          # (172)(a): the bare host blurred along z (NEAR, plants)
        for li in range(6):
            k = shapes[li % 2]; own = (40 + 70 * (li % 3), 40 + 230 * (li // 3)); near = [(own[0] + 60 * j + 160, own[1]) if own[0] + 60 * j + 160 + 50 < Hh - 30 else (own[0], own[1] + 120 + 60 * j) for j in range(3)]
            near = [(min(p[0], Hh - 80), min(p[1], Hh - 70)) for p in near]; smean = float(sz[own[0]:own[0] + 50, own[1]:own[1] + 40].mean()); s = smean + rng.normal(0, .2); rr = int(round(s))
            N, paint = near_sites(Vh, k, near, s, TR.regions, plants)
            bx, RG, cut = TR.regions(k, own, Hh)
            if cut or len(N) < 2 or paint is None: continue
            sl = lambda A: (lambda b: A[b[0]:b[1], b[2]:b[3]]); zero = lambda b: np.zeros((b[1] - b[0], b[3] - b[2]), np.float32); one = lambda b: np.ones((b[1] - b[0], b[3] - b[2]), np.float32)
            rel = lambda b: sl(sz)(b) - smean
            spec = {'H': (rel, one), 'P': (zero, lambda b: ex(.5 * sl(g)(b) - .125)), 'F': (zero, lambda b: np.clip(1 + .5 * sl(fib)(b), 0, None)),
                    'Fm': (zero, lambda b: np.clip(1 - .5 * sl(fib)(b), 0, None)), 'D': (sl(rd), one), 'N': (zero, one), 'HF': (rel, lambda b: np.clip(1 + .5 * sl(fib)(b), 0, None)), 'Ftop': (zero, one, lambda b: np.clip(1 + 1. * sl(fib)(b), 0, None))}
            ed = {i: plants.ink(V, own, k, s, *spec[i]) for i in INKS}          # painted on the unblurred volume, then blurred with it ((172)(a))
            if any(v is None for v in ed.values()): continue
            for i in INKS:
                X = crop(V, bx, ed[i]); cols[i].append(columns(site(zblur(X) if zb else X, RG['CORE'], rr), N, paint))
            place.append(f'w{wi}')
    return cols, np.array(place)
def own_profile(cols, place):
    """the set's observed mean ink profile, rw.py's arithmetic (exp of the place-weighted mean CORE-median log ratio, letter vs NEAR, minus 1); the dry's analogue of R_W"""
    X = np.stack([c['REAL']['med'] for c in cols]); return np.exp(Boot(place, nb=0).est(X)[0]) - 1
def dry(a):
    import multiprocessing as mp; t0 = time.time(); keys = [(m, zb, f) for m in ('W', 'C') for zb in (0, 1) for f in (.3, .6)]
    with mp.get_context('fork').Pool(4) as pool: built = dict(zip(keys, pool.map(_dry_set, keys)))
    print(f'dry: 8 sets measured in 4 one-thread workers, {time.time() - t0:.0f} s', flush=True); res = {}; store = {}; TPLS = {}
    for key in keys:
        cols, place = built[key]; model, zb, fsd = key; half = np.array([1 if int(p[1:]) % 2 else 2 for p in place])
        print(f'--- dry model {model} ({"white sd 6, edge 1.6" if model == "W" else "corr30 s2, edge 1.0"}){", Z-BLURRED sigma 1 layer" if zb else ""}, fine relief sd {fsd}: '
              f'{len(place)} made-up letters, {len(set(place))} windows', flush=True)
        for i in INKS:
            pr = own_profile(cols[i], place); TPLS[key + (i,)] = tp = tmpl(pr)
            print(f'  [{model}{" zblur" if zb else ""} {fsd} ink {i}] templates from this set\'s own observed profile (R_W analogue) o = -3..8: ' + ' '.join(f'{x:+.4f}' for x in pr), flush=True)
            res[key + (i,)] = analyse(cols[i], place, half, f'{model}{" zblur" if zb else ""} {fsd} ink {i}', amt_proxy=0, tp=tp)
        store[key] = (cols, place)
    sw = any(not (res[(m, 1, f, 'P')]['R1']['amt'][1] <= 0 <= res[(m, 1, f, 'P')]['R1']['amt'][2]) for m in ('W', 'C') for f in (.3, .6))
    print(f'(172)(a) SWITCH: z-blurred P reads AMOUNT with the s-1 proxy: {sw} -> the AMOUNT word is decided with the {"s-2" if sw else "s-1"} proxy (set AMT_PROXY = {int(sw)} before the checker\'s check)', flush=True)
    acc = {}; ap = int(sw)
    for key, (cols, place) in store.items():
        for i in INKS:
            r = res[key + (i,)]; gate = r['gate']
            if ap:
                al = np.ones(len(place), bool); Tw2 = read(cols[i], place, al, 'TWIN', 0, 1, TPLS[key + (i,)]); F12 = read(cols[i], place, al, 'FLAT1', 0, 1, TPLS[key + (i,)]); gate = gate and Tw2['amt'][1] <= 0 <= Tw2['amt'][2] and F12['amt'][1] <= 0 <= F12['amt'][2]
            acc[key + (i,)] = (words(r['R1'], (r['R1'], r['R2'])[ap]), gate)
    print('DRY WORDS under the declared amount proxy: ' + '; '.join(f'{k_[0]}{"z" if k_[1] else ""} {k_[2]} {k_[3]}: {" + ".join(v[0])}' for k_, v in acc.items()), flush=True)
    hugd = lambda w: any(x.startswith('UPPER-FLANK COUPLING DETECTED') for x in w); hugany = lambda w: any(x.startswith('UPPER-FLANK') for x in w)
    amt = lambda w, sg: any(x.startswith('UNIFORM AMOUNT COUPLING DETECTED') and f'({sg})' in x for x in w); amtany = lambda w: any(x.startswith('UNIFORM AMOUNT') for x in w)
    def accept(acc):
        return dict(gates_null_every_set=all(v[1] for v in acc.values()), P_F_Fm_D_N_never_upper_flank=not any(hugany(v[0]) for k_, v in acc.items() if k_[3] in ('P', 'F', 'Fm', 'D', 'N')),
                    F_reads_amount_plus=all(amt(v[0], '+') for k_, v in acc.items() if k_[3] == 'F'), Fm_never_positive_amount=not any(amt(v[0], '+') or (amtany(v[0]) and not amt(v[0], '-')) for k_, v in acc.items() if k_[3] == 'Fm'),
                    P_D_N_never_amount=not any(amtany(v[0]) for k_, v in acc.items() if k_[3] in ('P', 'D', 'N')), H_upper_flank_in_a_model=any(hugd(v[0]) for k_, v in acc.items() if k_[3] == 'H'))
    chk = accept(acc)
    print('DRY Fm power lines ((174)(2): a NOT DETECTED is power, not failure): ' + '; '.join(f'{k_[0]}{"z" if k_[1] else ""} {k_[2]}: {" + ".join(v[0])}' for k_, v in acc.items() if k_[3] == 'Fm'), flush=True)
    print('DRY beside, Ftop (top-heavy amount; no role): ' + '; '.join(f'{k_[0]}{"z" if k_[1] else ""} {k_[2]}: {" + ".join(v[0])}' for k_, v in acc.items() if k_[3] == 'Ftop'), flush=True)
    accR = {}          # the checker: the filed R_W-template acceptance, beside, no role
    for key, (cols, place) in store.items():
        al = np.ones(len(place), bool)
        for i in INKS:
            r1 = read(cols[i], place, al, 'REAL'); r2 = read(cols[i], place, al, 'REAL', 0, 1); g = null(read(cols[i], place, al, 'TWIN')) and null(read(cols[i], place, al, 'FLAT1')); accR[key + (i,)] = (words(r1, (r1, r2)[ap]), g)
    print('DRY beside (filed R_W templates, no role): ' + ', '.join(f'{k_} {v}' for k_, v in accept(accR).items()) + ' | ' + '; '.join(f'{k_[0]}{"z" if k_[1] else ""} {k_[2]} {k_[3]}: {" + ".join(v[0])}' for k_, v in accR.items() if k_[3] in ('F', 'H')), flush=True)
    print('DRY POWER (s-1 depth; amount on the declared proxy): ' + '; '.join(f'{m}{"z" if zb else ""} sd {f}: H dep {power(res[(m, zb, f, "H")]["R1"]["dep"]):.2f}, HF dep {power(res[(m, zb, f, "HF")]["R1"]["dep"]):.2f} (beside), '
          f'F amt {power((res[(m, zb, f, "F")]["R1"], res[(m, zb, f, "F")]["R2"])[ap]["amt"]):.2f}' for m in ('W', 'C') for zb in (0, 1) for f in (.3, .6)), flush=True)
    print('DRY acceptance: ' + ', '.join(f'{k_} {v}' for k_, v in chk.items()), flush=True)
    print('DRY ' + ('PASSED' if all(chk.values()) else 'FAILED') + f'; {time.time() - t0:.0f} s', flush=True)
# ---------------------------------------------------------------- run: the one reading
_G = {}
def _run_one(q):
    """one real letter in a 1-thread worker -> its columns (as the sequential loop)"""
    cv2.setNumThreads(1); P, z, K, TR, plants = _G['P'], _G['z'], _G['K'], _G['TR'], _G['plants']
    V = P.sv[int(z['w'][q])]; own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; s = float(z['surf'][q]); H = V.shape[1]
    N, paint = near_sites(V, K[q], near, s, TR.regions, plants); bx, RG, cut = TR.regions(K[q], own, H)
    return columns(None if cut else site(crop(V, bx), RG['CORE'], int(round(s))), N, paint)
def run(a):
    me = md5f(os.path.abspath(__file__)); smoke = int(os.environ.get('COUPLING_SMOKE', '0'))
    smoke or (os.path.exists(CHECKED) and me in open(CHECKED).read()) or stop(f'{CHECKED} does not name this code {me}')
    for f_, m_ in ((R170, R170_MD5), (PF0, PF0_MD5), (R172, R172_MD5), (GH, GH_MD5), (RW, RW_MD5), (TW, TW_MD5)): md5f(f_) == m_ or stop(f'{f_} is not {m_}')
    os.path.exists(f'{OUT}/COUPLING_READ') and stop('read once already')
    import tr2 as T2; TR, E, cg5 = T2.TR, T2.E, T2.cg5; T2.pins(); t0 = time.time()
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); Wn = np.load(RW); np.array_equal(sel, Wn['ok']) or stop('letters differ from RW.npz ok')
    P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
    GHm = json.load(open(GH))['place_half']; place_all = np.array([str(p) for p in z['place']]); ix = np.flatnonzero(sel); all(place_all[q] in GHm for q in ix) or stop('a letter place is not in GHALVES')
    _G.update(P=P, z={k_: np.asarray(z[k_]) for k_ in ('w', 'own', 'near', 'surf')}, K=K, TR=TR, plants=Plants());          # npz members read before the fork (a shared lazy NpzFile breaks)
    import multiprocessing as mp; nw = int(os.environ.get('COUPLING_WORKERS', '8'))          # the lead 15:0x: up to 8 threads at nice 15
    with mp.get_context('fork').Pool(nw) as pool: cols = pool.map(_run_one, [int(q) for q in (ix[:smoke] if smoke else ix)], chunksize=4)          # order kept
    if smoke: print(f'smoke ok: {len(cols)} letters measured, {time.time() - t0:.0f} s (no number printed, no flag written)', flush=True); return
    open(f'{OUT}/COUPLING_READ', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + f' {me}\n')
    place = place_all[ix]; half = np.array([GHm[p] for p in place])
    # bridges: CORE medians -> R_W (RW.npz), MIDDLE / FINE log rms -> T_W (TW.npz), on the REAL letters
    dba = np.full((len(ix), len(OFFS)), np.nan); la = np.full((len(ix), 2, len(OFFS)), np.nan)
    for i, c in enumerate(cols):
        if c['REAL'] is not None: dba[i], la[i] = c['REAL']['med'], c['REAL']['lr']
    mx = max(abs(np.exp(TR.est(dba[np.isfinite(dba[:, j]), j][None], place[np.isfinite(dba[:, j])])[0]) - 1 - Wn['rw'][j]) for j in range(len(OFFS)))
    tw = np.load(TW)['tw']; mt = max(abs(TR.est(la[np.isfinite(la[:, b, j]), b, j][None], place[np.isfinite(la[:, b, j])])[0] - tw[b, j]) for b in range(2) for j in range(len(OFFS)))
    print(f'COUPLING RUN: {len(ix)} TR2 (i) letters, {len(set(place))} places; P1 {int((half == 1).sum())} / P2 {int((half == 2).sum())} (GHALVES c8658f1a); code {me}', flush=True)
    print(f'BRIDGES: CORE medians vs R_W max |d| {mx:.2e}; FINE / MIDDLE log rms vs T_W max |d| {mt:.2e} (both must be < 1e-9)', flush=True); (mx < 1e-9 and mt < 1e-9) or stop('a bridge failed')
    out = analyse(cols, place, half, 'run'); w = out['w']
    np.savez(f'{OUT}/COUPLING_RUN.npz', place=place, half=half, idx=ix, b=np.stack([[c[nm]['b'] if c[nm] is not None else np.full((len(BANDS), len(PROX), len(OFFS)), np.nan) for nm in ('REAL', 'TWIN', 'FLAT1', 'MR2')] for c in cols]),
             meta=json.dumps(dict(code=me, sec=time.time() - t0, word=w)))
    print(f'saved {OUT}/COUPLING_RUN.npz md5 {md5f(f"{OUT}/COUPLING_RUN.npz")}; {time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'run']); a = p.parse_args(); dict(dry=dry, run=run)[a.cmd](a)
