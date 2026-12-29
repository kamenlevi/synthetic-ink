"""
A paired two-alternative classifier two-sample test. For each real faint letter (TRATIO's EDIT-FREE fold-0 letters and TR2 (i)'s letters), with f(site) = 24 features on the
outline's CORE at layers round(s)-3..+4 (log mean, log rms FINE = x - G1.2 x, log rms MIDDLE = G1.2 x - G3.31 x), a line A vs B gives d = f(A) - f(B) per letter; a logistic rule
without intercept (features scaled by their training rms, L2 1/2 |w|^2, both orientations) is fitted leave-one-place-out and a held-out letter is correct when w.d > 0.
Lines: NO PAINT (REAL vs NEAR 1), each arm (REAL vs arm(NEAR 1)), FLOOR NEAR (NEAR 2-3 vs NEAR 1), FLOOR RING (own ring vs the same ring at NEAR 1).
Arms on NEAR 1, copied from lab bench plant3.py c88eadd2 ((142)): ADD, MULT, SHIFT (+ HALF_UP / HALF_DOWN beside) with R_Z x1; MX = TRATIO's bridge (iii) MX paint (efree.paint_of).
Gate: NO PAINT above both floors (99 %), else METER BLIND. Words: arm - NO PAINT and MULT / SHIFT / MX - ADD, 99 % Bonferroni over 7, places resampled.
Commands: dry (made-up input only) | rzp ((144)'s R_Z' on TRATIO's letters, reader-free, before any accuracy) | run (features, manipulation check, MX bridge, then the one reading; refuses a second run).
CPU: nice 17, <= 4 threads, <= 4 GB; no launch-time taskpolicy -b; no GPU."""
import argparse, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tratio as TR
E, T, np, cv2, cg5, YC = TR.E, TR.T, TR.np, TR.cv2, TR.cg5, TR.YC
cv2.setNumThreads(1)
OUT = f'{HERE}/out'; PRE = 'LABS/checks/work/deliver_v8/preregs'
R143, R143_MD5 = f'{PRE}/FILED_FASTER_MM_REALISM_EXT.md', '2b54420b4cf819aa48ad24bde511855b'
R_PF0, R_PF0_MD5 = f'{PRE}/FILED_REALISM_EXT.md', '01bade1459c2c4eb6f9cdadb4fc87af9'          # the test rules on PF0_REALISM: YES, with the cross-fit of the paint size by halves
PF0, PF0_MD5 = f'{HERE}/PF0_REALISM.md', '34044baf3c7f9fed89ffb63609d9b2f0'
AM1, AM1_MD5 = f'{HERE}/PF0_REALISM_AMEND1.md', 'a923beaaa4dec18bb3114d7e0a35d66e'          # AMEND1: (144)'s cross-fit as built; the ring floor at 8-20 px (the judge rules)
R146, R146_MD5 = f'{PRE}/FILED_REALISM_RING_EXT.md', '5644f7a963134ab6969bfcafa2545PLACE_A'          # the test rules on AMEND1: the ring floor at 8-20 px
CHECKED = f'{HERE}/CHECKED_EXT2_REALISM.txt'
TR_MD5, TR2_MD5 = 'decf15d2e252ca119fc9e47b863fa342', '560c8351fdc9f525d8402448fa4b5a01'
P3_CHECKED, P3_MD5 = f'{LB}/plant3/CHECKED_EXT2_PLANT3.txt', 'b37b145aed2700414062ea18409e4679'          # (144) rider: the arms must equal the the checker-CHECKED plant3.py of (iii); asserted at run
RZ_NPZ, RZ_MD5 = f'{LB}/plant3/out/RZ.npz', '2314233e3e178e86c54a568609087ac8'
TRNPZ, TRNPZ_MD5 = f'{LB}/tratio/out/TRATIO.npz', '95023da3fa9fbd321f6e64df25PLACE_G2c3'
R_Z = np.array([0.1283, 0.1440, 0.0769, 0.0166])          # lab bench rz.py on TR2 (i)'s 449 letters, s+1..s+4 (plant3/logs/rz.log); FIXED; paints TRATIO's letters (0B TEST)
RZP_NPZ, RZP_MD5 = f'{HERE}/out/RZP.npz', '3e36e4f48b07fb9d9187e55f4eae1de7'          # (144): R_Z' = rz.py's rule on TRATIO's letters; paints TR2 (i)'s letters (0B TRAIN). Pinned after `rzp`, before any accuracy
R_ZP = np.array([0.1284, 0.1635, 0.1216, 0.0711])          # logs/rzp.log; FIXED before any accuracy
OFFS, L4, M, SIGF, SIGM, MINPX, CLIPMAX = np.arange(-3, 5), np.arange(1, 5), 48, 1.2, E.S25, 20, .01
RING_IN = 8          # AMEND1: the ring floor uses TRATIO's ring beyond 8 px (8-20 px), out of reach of every band's blur (2.4 sigma of 3.31 px), so ink at the outline cannot reach it
NZ = len(OFFS); GROUPS = ('MEAN', 'FINE', 'MIDDLE'); NB, SEED = 20000, 59
NDEC = 7; LV = .01 / NDEC; PCB = (100 * LV / 2, 100 - 100 * LV / 2); PC99 = (.5, 99.5)
ARMS = ('ADD', 'MULT', 'SHIFT', 'HALF_UP', 'HALF_DOWN', 'MX'); DEC_ARMS = ('ADD', 'MULT', 'SHIFT', 'MX'); PAIRS = (('MULT', 'ADD'), ('SHIFT', 'ADD'), ('MX', 'ADD'))
TOL_RISE, TOL_H_ADD, TOL_H_MULT = .01, .01, .02
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    TR.pins(); E.md5f(TR.__file__) == TR_MD5 or stop('tratio.py is not decf15d2'); E.md5f(R143) == R143_MD5 or stop('the test rules is not 2b54420b')
    E.md5f(RZ_NPZ) == RZ_MD5 or stop('RZ.npz is not 2314233e'); np.array_equal(np.round(np.load(RZ_NPZ)['rz'], 4), R_Z) or stop('R_Z differs from RZ.npz')
    E.md5f(TRNPZ) == TRNPZ_MD5 or stop('TRATIO.npz is not 95023da3'); E.md5f(PF0) == PF0_MD5 or stop('PF0_REALISM.md is not the filed one'); E.md5f(AM1) == AM1_MD5 or stop('AMEND1 is not the filed one')
def pins_rzp():
    RZP_MD5 and R_ZP is not None or stop('R_Z\' is not pinned (run `rzp` first, then pin its md5 and values)'); E.md5f(RZP_NPZ) == RZP_MD5 or stop('RZP.npz is not the pinned one')
    np.array_equal(np.round(np.load(RZP_NPZ)['rz'], 4), R_ZP) or stop('R_ZP differs from RZP.npz')
def p3_check():
    """(144) rider: plant3.py must be the the checker-CHECKED (iii) code, and its arm_deltas must equal this file's arms on a made-up canvas (exact)"""
    sys.path.insert(0, f'{LB}/plant3'); import plant3 as P3; p3 = E.md5f(P3.__file__); ck = os.path.exists(P3_CHECKED) and p3 in open(P3_CHECKED).read()
    r2 = np.random.default_rng(5); Xc = np.rint(r2.uniform(30, 200, (17, 120, 130))).astype(np.float32); Kc = np.zeros((120, 130), bool); Kc[40:80, 50:85] = True; w = plane_w(Kc); s = 7.6
    D3 = P3.arm_deltas(Xc, Kc, w, s); Dm = arm_deltas(Xc, Kc, w, s, np.asarray(P3.R_Z)); dm = max(float(np.abs(Dm[a_] - D3[b_]).max()) for a_, b_ in (('ADD', 'ADD_1'), ('MULT', 'MULT_1'), ('SHIFT', 'SHIFT_1'), ('HALF_UP', 'HALF_UP'), ('HALF_DOWN', 'HALF_DOWN')))
    np.array_equal(np.asarray(P3.R_Z), R_Z) or stop('plant3.R_Z is not R_Z'); return p3, ck, dm, w, Xc, Dm
def checked():
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_REALISM.txt does not name this code {me}')
    R_PF0 and os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5 or stop('the judge\'s the test rules on PF0_REALISM is not pinned')
    os.path.exists(R146) and E.md5f(R146) == R146_MD5 or stop('the judge\'s the test rules on AMEND1 is not pinned'); return me
# ---------------------------------------------------------------- features
def feats(X, R, zz):
    """X (17, h, w) float32 canvas, R region mask, zz the 8 layers -> (24,): log mean, log rms FINE, log rms MIDDLE per layer (layer order zz)"""
    Xz = X[zz]; g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in Xz]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in Xz])
    m = Xz[:, R].astype(np.float64); fi = (Xz - g1)[:, R].astype(np.float64); mi = (g1 - g2)[:, R].astype(np.float64)
    return np.concatenate([np.log(np.maximum(m.mean(1), 1e-6)), .5 * np.log(np.maximum((fi ** 2).mean(1), 1e-12)), .5 * np.log(np.maximum((mi ** 2).mean(1), 1e-12))])
def fname(j): return f'{GROUPS[j // NZ]} s{OFFS[j % NZ]:+d}'
# ---------------------------------------------------------------- arms (plant3.py c88eadd2's arm_deltas / shifted / render, copied; dose x1; w = TPLANT's LETTER plane weight)
def shifted(X, d):
    Y = np.empty_like(X)
    if d == 1: Y[1:] = X[:-1]; Y[0] = X[0]
    else: Y[:-1] = X[1:]; Y[-1] = X[-1]
    return Y
def plane_w(K): return T.wout(T.dout(K) <= T.CORE).astype(np.float32)          # 1 on K + 2 px, falling linearly to 0 over 4 px outside it (tplant.plane_masks' LETTER)
def arm_deltas(Xc, Kc, w, s, rz=R_Z):
    zs = int(round(s)) + L4; A = np.zeros_like(Xc); Mu = np.zeros_like(Xc)
    for j, z in enumerate(zs): A[z] = rz[j] * float(Xc[z][Kc].mean(dtype=np.float64)) * w; Mu[z] = rz[j] * w * Xc[z]
    up = shifted(Xc, 1); dn = shifted(Xc, -1)
    D = dict(ADD=A, MULT=Mu, SHIFT=w[None] * (up - Xc), HALF_UP=w[None] * (.5 * up - .5 * Xc), HALF_DOWN=w[None] * (.5 * dn - .5 * Xc)); return {k: v.astype(np.float32) for k, v in D.items()}
def render(Xc, D):
    raw = Xc + D; ed = D != 0; ne = int(ed.sum()); cl = int((ed & ((raw < -.5) | (raw > 255.5))).sum()); return np.clip(np.rint(raw), 0, 255).astype(np.float32), (cl / ne if ne else 0.)
def canv(V, k, p):
    H = V.shape[1]; (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H, M); return np.asarray(V[:, y0:y1, x0:x1], np.float32), RG, cut, (y0, y1, x0, x1)
def hms(X, C, zs): f = T.fine(X[zs[0]:zs[-1] + 1]); return np.array([(f[i][C].astype(np.float64) ** 2).mean() for i in range(len(zs))])
# ---------------------------------------------------------------- one letter
def letter(V, okr, k, s, own, near, mxf=None, real=None, rz=R_Z):
    """-> features per site / arm (dict name -> (24,)), clip fractions, the manipulation check, the MX bridge value. near: NEAR sites not cut (order kept), >= 1.
    real(X, RG) -> an edited own canvas (dry run only: made-up ink)."""
    zz = int(round(s)) + OFFS; zs = int(round(s)) + L4; Xo, RGo, cut, bo = canv(V, k, own); cut and stop('own site cut')          # each site its own canvas and its own cropped masks:
    if real is not None: Xo = real(Xo, RGo)                                                                                         # the same px set translated (sites are not cut)
    X1, RG1, cut1, b1 = canv(V, k, near[0]); cut1 and stop('NEAR 1 cut'); C = RG1['CORE']; F = dict(REAL=feats(Xo, RGo['CORE'], zz), N1=feats(X1, C, zz))
    if len(near) >= 2: F['N23'] = np.mean([(lambda c_: feats(c_[0], c_[1]['CORE'], zz))(canv(V, k, p)) for p in near[1:]], 0)
    FM = TR.masks(k, M); full = FM['RING'].sum()
    if okr is not None and RGo['RING'].sum() == full and RG1['RING'].sum() == full:
        def okfull(p):          # okr on the full (unclipped) mask canvas of a site, False outside the window
            o = np.zeros(FM['K'].shape, bool); oy, ox = p[0] - M, p[1] - M; H = okr.shape[0]; y0, x0 = max(0, oy), max(0, ox); y1, x1 = min(H, oy + o.shape[0]), min(H, ox + o.shape[1]); o[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = okr[y0:y1, x0:x1]; return o
        dK = cv2.distanceTransform((~FM['K']).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); Rf = FM['RING'] & (dK > RING_IN) & okfull(own) & okfull(near[0])
        if Rf.sum() >= MINPX:
            crop = lambda p, b: Rf[b[0] - (p[0] - M):b[1] - (p[0] - M), b[2] - (p[1] - M):b[3] - (p[1] - M)]; F['RING_OWN'] = feats(Xo, crop(own, bo), zz); F['RING_N1'] = feats(X1, crop(near[0], b1), zz)
    w = plane_w(RG1['K']); CL = {}; MN = {}; m0 = np.array([X1[z][C].mean(dtype=np.float64) for z in zs]); ms0 = hms(X1, C, zs)
    for a, D in arm_deltas(X1, RG1['K'], w, s, rz).items():
        Y, CL[a] = render(X1, D); F[a] = feats(Y, C, zz)
        if a in ('ADD', 'MULT'): MN[a] = (np.array([Y[z][C].mean(dtype=np.float64) for z in zs]) / m0 - 1, float(np.exp(.5 * np.log(hms(Y, C, zs).mean() / ms0.mean()))))
    MN['exp_MULT'] = float(np.exp(.5 * np.log((((1 + rz) ** 2) * ms0).mean() / ms0.mean()))); MN['real'] = np.array([Xo[z][RGo['CORE']].mean(dtype=np.float64) for z in zs]) / m0 - 1
    br = np.nan
    if mxf is not None:
        Y = mxf(X1, (b1[0], b1[2])); F['MX'] = feats(Y, C, zz); ed = Y != X1; CL['MX'] = float(((Y == 0) | (Y == 255))[ed].mean()) if ed.any() else 0.
        zb, _ = TR.band_layers(s); h0 = T.fine(X1); h1 = T.fine(Y); br = .5 * (np.log((h1[:, C] ** 2).mean(1)[zb].mean()) - np.log((h0[:, C] ** 2).mean(1)[zb].mean()))   # TRATIO's PAINT[:, 0] form
    return F, CL, MN, br
# ---------------------------------------------------------------- the classifier and the statistics
def fit(X, iters=100):
    """argmin 2 sum log(1 + exp(-X w)) + 1/2 |w|^2 (both orientations of each pair; no intercept), Newton"""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        m = X @ w; p = 1 / (1 + np.exp(m)); g = -2 * X.T @ p + w
        if np.sqrt(g @ g) < 1e-8: break
        Hs = 2 * (X * (p * (1 - p))[:, None]).T @ X + np.eye(X.shape[1]); w -= np.linalg.solve(Hs, g)
    return w
def heldout(D, place):
    """leave one place out -> held-out correctness per letter (1 if w.d > 0, .5 at a tie)"""
    c = np.full(len(D), np.nan)
    for pl in np.unique(place):
        te = place == pl; tr = ~te; sc = np.sqrt((D[tr] ** 2).mean(0)); sc[sc == 0] = 1; w = fit(D[tr] / sc); mm = (D[te] / sc) @ w; c[te] = (mm > 0) + .5 * (mm == 0)
    return c
def boot(v, place, pc, nb=NB, seed=SEED, extra=None):
    """mean of v over letters (each weighted 1), places resampled; -> (point, lo, hi, places, letters). extra: a second vector -> the ratio sum(v)/sum(extra) is resampled instead"""
    ok = np.isfinite(v) if extra is None else np.isfinite(v) & np.isfinite(extra); v, place = v[ok], place[ok]; pl, g = np.unique(place, return_inverse=True); m = len(pl)
    S = np.bincount(g, v, m); N = np.bincount(g, None, m) if extra is None else np.bincount(g, extra[ok], m); idx = np.random.default_rng(seed).integers(0, m, (nb, m))
    with np.errstate(all='ignore'): B = S[idx].sum(1) / N[idx].sum(1)
    lo, hi = np.nanpercentile(B, pc); return float(S.sum() / N.sum()), float(lo), float(hi), m, int(ok.sum())
def fe(e, p=3): return f'{e[0]:+.{p}f} [{e[1]:+.{p}f}, {e[2]:+.{p}f}] ({e[3]} places, {e[4]} letters)'
def aword(e): return ('GAP CLOSED SHOWN' if e[2] < 0 else 'NO GAP CLOSED SHOWN') + (' [WIDER GAP THAN NO PAINT]' if e[1] > 0 else '')
def pword(e, x, y): return f'{x} CLOSER TO REAL THAN {y} SHOWN' if e[2] < 0 else f'{y} CLOSER TO REAL THAN {x} SHOWN' if e[1] > 0 else 'NO DIFFERENCE SHOWN'
def lines(F, place, CL=None, arms=DEC_ARMS, beside=('HALF_UP', 'HALF_DOWN'), pairs=PAIRS, groups=None, diag=True, out=print):
    """the reading. F: name -> (n, 24) features (nan rows = absent). Returns the words and estimates (dict) for the dry run's checks."""
    D = {'NO PAINT': F['REAL'] - F['N1'], 'FLOOR NEAR': F.get('N23', np.full_like(F['N1'], np.nan)) - F['N1'], 'FLOOR RING': F.get('RING_OWN', np.full_like(F['N1'], np.nan)) - F.get('RING_N1', np.nan)}
    for a in tuple(arms) + tuple(beside): D[a] = F['REAL'] - F[a]
    fin = {k: np.isfinite(v).all(1) for k, v in D.items()}; base = fin['NO PAINT'].copy()
    for a in tuple(arms) + tuple(beside):
        if fin[a].sum() > .9 * fin['NO PAINT'].sum(): base &= fin[a]          # arms present on (nearly) every letter define the base set; a subset arm (MX) is read on its own subset
    cache = {}
    def C(nm, sub, cols=None):
        key = (nm, sub.tobytes(), None if cols is None else tuple(cols))
        if key not in cache:
            ok = sub & fin[nm]; c = np.full(len(sub), np.nan); X = D[nm][ok] if cols is None else D[nm][ok][:, cols]; c[ok] = heldout(X, place[ok]); cache[key] = c
        return cache[key]
    sub = {a: base & fin[a] for a in D}; R = dict(words={}, est={}); n0 = int(base.sum())
    out(f'LETTERS: {n0} in the base set ({len(set(place[base]))} places); floors: NEAR on {int((base & fin["FLOOR NEAR"]).sum())}, RING on {int((base & fin["FLOOR RING"]).sum())}; '
        + ', '.join(f'{a} on {int(sub[a].sum())}' for a in tuple(arms) + tuple(beside)))
    acc = {nm: boot(C(nm, sub[nm]), place, PC99) for nm in D if sub[nm].any()}
    for nm, e in acc.items(): out(f'  ACCURACY (held-out, 99 %): {nm:11s} {fe(e)}'); R['est'][f'acc {nm}'] = e
    # the gate
    gate = True
    for fl in ('FLOOR NEAR', 'FLOOR RING'):
        s_ = sub[fl]; e = boot(C('NO PAINT', base)[s_] - C(fl, s_)[s_], place[s_], PC99) if s_.any() else (np.nan,) * 5; R['est'][f'gate {fl}'] = e; ok = e[1] > 0; gate &= bool(ok)
        out(f'  GATE: NO PAINT - {fl}, paired, 99 %: {fe(e)} -> ' + ('above' if ok else 'NOT above'))
        f0 = C(fl, s_)[s_]; ef = boot(f0 - .5, place[s_], PC99) if s_.any() else (np.nan,) * 5; R['est'][f'{fl} - 50%'] = ef; out(f'    {fl} - 50 %: {fe(ef)}')
    R['gate'] = gate; out('  POSITIVE CONTROL ' + ('PASSES: words follow' if gate else 'FAILS: METER BLIND, no words; every line below is printed only'))
    def vs(x, y, s_, pc):
        cx, cy = C(x, s_), C(y, s_); return boot(cx[s_] - cy[s_], place[s_], pc)
    for a in arms:
        if not sub[a].any(): continue
        s_ = sub[a]; e = vs(a, 'NO PAINT', s_, PCB); R['est'][f'{a} - NO PAINT'] = e; wd = aword(e) if gate else 'METER BLIND'; R['words'][a] = wd
        tail = ''
        if CL is not None and a in CL:
            keep = s_ & (np.nan_to_num(CL[a], nan=0) <= CLIPMAX); e2 = boot((C(a, s_) - C('NO PAINT', s_))[keep], place[keep], PCB); w2 = aword(e2) if gate else 'METER BLIND'
            tail = f'; without {int((s_ & ~keep).sum())} letters over 1 % clipped: {fe(e2)} -> {w2}' + (' [CLIP-SENSITIVE]' if w2 != wd else '')
        sh = []
        for fl in ('FLOOR NEAR', 'FLOOR RING'):
            t_ = s_ & sub[fl]
            if t_.any():
                np_, ax, fx = C('NO PAINT', s_), C(a, s_), C(fl, sub[fl]); es = boot((np_ - ax)[t_], place[t_], PC99, extra=(np_ - fx)[t_]); sh.append(f'{fl} {es[0]:.2f} [{es[1]:.2f}, {es[2]:.2f}]')
        out(f'  DECIDING {a} - NO PAINT ({100 - 2 * PCB[0]:.3f} %, Bonferroni over {NDEC}): {fe(e)} -> {wd}{tail}; share of the gap closed (99 %): ' + '; '.join(sh))
    for x, y in pairs:
        if not (sub[x].any() and sub[y].any()): continue
        s_ = sub[x] & sub[y]; e = vs(x, y, s_, PCB); R['est'][f'{x} - {y}'] = e; wd = pword(e, x, y) if gate else 'METER BLIND'; R['words'][f'{x} - {y}'] = wd
        tail = ''
        if CL is not None and x in CL and y in CL:
            keep = s_ & (np.nan_to_num(CL[x], nan=0) <= CLIPMAX) & (np.nan_to_num(CL[y], nan=0) <= CLIPMAX); e2 = boot((C(x, s_) - C(y, s_))[keep], place[keep], PCB); w2 = pword(e2, x, y) if gate else 'METER BLIND'
            tail = f'; without {int((s_ & ~keep).sum())} clipped letters: {fe(e2)} -> {w2}' + (' [CLIP-SENSITIVE]' if w2 != wd else '')
        out(f'  DECIDING {x} - {y} (paired, on {int(s_.sum())} letters{"; both refitted on this subset" if not np.array_equal(s_, base) else ""}): {fe(e)} -> {wd}{tail}')
    for a in beside:
        if sub[a].any(): e = vs(a, 'NO PAINT', sub[a], PC99); R['est'][f'{a} - NO PAINT'] = e; out(f'  beside, no word: {a} - NO PAINT (99 %): {fe(e)}')
    if 'HALF_UP' in beside and 'HALF_DOWN' in beside: e = vs('HALF_UP', 'HALF_DOWN', base, PC99); out(f'  beside, no word: HALF_UP - HALF_DOWN (99 %): {fe(e)}')
    rk = sorted([a for a in tuple(arms) + tuple(beside) + ('NO PAINT',) if sub[a].any()], key=lambda a: acc[a][0]); out('  RANKING by held-out accuracy (lower = closer to real; MX on its subset): ' + ' < '.join(f'{a} {acc[a][0]:.3f}' for a in rk))
    msub = [a for a in arms if sub[a].any() and not np.array_equal(sub[a], base)]
    for a in msub:
        s_ = sub[a]; out(f'  beside, on {a}\'s subset ({int(s_.sum())} letters), refitted: ' + '; '.join(f'{b} {fe(boot(C(b, s_)[s_], place[s_], PC99))}' for b in ('NO PAINT',) + tuple(x for x in tuple(arms) + tuple(beside) if sub[x].any() and x != a) + (a,)))
    if groups is not None:
        for gn, gv in groups.items():
            for g_ in sorted(set(gv[base].tolist())):
                s_ = base & (gv == g_); out(f'  beside, {gn} {g_} alone (no refit; 99 %): ' + '; '.join([f'NO PAINT - {fl} {fe(boot((C("NO PAINT", base) - C(fl, sub[fl]))[s_ & sub[fl]], place[s_ & sub[fl]], PC99))}' for fl in ('FLOOR NEAR', 'FLOOR RING') if (s_ & sub[fl]).any()]
                    + [f'{a} - NO PAINT {fe(boot((C(a, sub[a]) - C("NO PAINT", sub[a]))[s_ & sub[a]], place[s_ & sub[a]], PC99))}' for a in tuple(arms) + tuple(beside) if (s_ & sub[a]).any()]
                    + [f'{x} - {y} {fe(boot((C(x, sub[x] & sub[y]) - C(y, sub[x] & sub[y]))[s_ & sub[x] & sub[y]], place[s_ & sub[x] & sub[y]], PC99))}' for x, y in pairs if (s_ & sub[x] & sub[y]).any()]))
    if groups is not None and 'set' in groups and set(groups['set'][base].tolist()) == {'TRATIO', 'TR2i'}:
        # (146): how each arm's gap closed differs by half (painted with R_Z vs R_Z'); places differ between the halves, so each half is resampled on its own (seeds 59 / 60)
        h1, h2 = 'TRATIO', 'TR2i'          # TRATIO's letters (0B TEST) carry R_Z; TR2 (i)'s (0B TRAIN) carry R_Z'
        def draws(v, pl, seed, extra=None):
            ok_ = np.isfinite(v) if extra is None else np.isfinite(v) & np.isfinite(extra); v, pl = v[ok_], pl[ok_]; u, g = np.unique(pl, return_inverse=True); m = len(u)
            S = np.bincount(g, v, m); N = np.bincount(g, None, m) if extra is None else np.bincount(g, extra[ok_], m); idx = np.random.default_rng(seed).integers(0, m, (NB, m))
            with np.errstate(all='ignore'): return S.sum() / N.sum(), S[idx].sum(1) / N[idx].sum(1)
        out(f'  BY HALF ((146); no refit; 99 %; each half resampled on its own): {h1} painted with R_Z {R_Z.tolist()}, {h2} with R_Z\' {R_ZP.tolist() if R_ZP is not None else None}')
        for a in tuple(arms) + tuple(beside):
            seg = []; pts = {}
            for hf, sd in ((h1, 59), (h2, 60)):
                s_ = sub[a] & (groups['set'] == hf)
                if not s_.any(): continue
                dv = (C(a, sub[a]) - C('NO PAINT', sub[a]))[s_]; pt, B = draws(dv, place[s_], sd); pts[hf] = (pt, B); lo, hi = np.nanpercentile(B, PC99)
                sh = []
                for fl in ('FLOOR NEAR', 'FLOOR RING'):
                    t_ = s_ & sub[fl]
                    if t_.any(): np_, ax, fx = C('NO PAINT', sub[a]), C(a, sub[a]), C(fl, sub[fl]); es = boot((np_ - ax)[t_], place[t_], PC99, extra=(np_ - fx)[t_]); sh.append(f'{fl} {es[0]:.2f} [{es[1]:.2f}, {es[2]:.2f}]')
                seg.append(f'{hf}: {a} - NO PAINT {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] ({int(s_.sum())} letters), share closed ' + ', '.join(sh))
            if len(pts) == 2: dd = pts[h1][1] - pts[h2][1]; lo, hi = np.nanpercentile(dd, PC99); seg.append(f'{h1} - {h2}: {pts[h1][0] - pts[h2][0]:+.3f} [{lo:+.3f}, {hi:+.3f}]' + (' (the halves differ)' if lo > 0 or hi < 0 else ''))
            out(f'    {a}: ' + '; '.join(seg))
    if diag:
        out('  DIAGNOSTICS, report-only (refit leave-one-place-out on the same letters; drop = full accuracy - accuracy without):')
        for a in ('NO PAINT',) + tuple(arms):
            if not sub[a].any(): continue
            s_ = sub[a]; full = np.nanmean(C(a, s_)[s_]); allc = np.arange(3 * NZ)
            occ = [full - np.nanmean(C(a, s_, [c for c in allc if c % NZ != j])[s_]) for j in range(NZ)]
            dropg = [full - np.nanmean(C(a, s_, [c for c in allc if c // NZ != g])[s_]) for g in range(3)]; only = [np.nanmean(C(a, s_, [c for c in allc if c // NZ == g])[s_]) for g in range(3)]
            out(f'    {a}: full {full:.3f}; occlusion by layer ' + ', '.join(f's{o:+d} {v:+.3f}' for o, v in zip(OFFS, occ)) + '; band ablation (drop) ' + ', '.join(f'{g} {v:+.3f}' for g, v in zip(GROUPS, dropg))
                + '; each group alone ' + ', '.join(f'{g} {v:.3f}' for g, v in zip(GROUPS, only)))
            d = D[a][s_]; pl = place[s_]; rows = []
            for j in range(3 * NZ):
                e = boot(d[:, j], pl, PC99); sd = d[:, j].std()
                if e[1] > 0 or e[2] < 0: rows.append(f'{fname(j)} {e[0]:+.3f} ({e[0] / sd:+.2f} sd)')
            out(f'      where REAL - {a if a != "NO PAINT" else "NEAR 1"} differs (per-feature mean of d, 99 % excludes 0): ' + ('; '.join(rows) if rows else 'none'))
    return R
# ---------------------------------------------------------------- real letters
def gather(P):
    """both letter sets -> a list of dicts (set, idx, w, k, s, own, near (not cut), place, scroll, item)"""
    import tr2 as T2
    E.md5f(T2.__file__) == TR2_MD5 or stop('tr2.py is not 560c8351')
    ef, Kef = E.load_props(type('A', (), dict(out=TR.EF))); z2, K2 = T2.load_letters('i', T2.LET_MD5['i']); L, drop = [], dict(layers=0, own_cut=0, no_near=0, small_core=0)
    for nm, z, K in (('TRATIO', ef, Kef), ('TR2i', z2, K2)):
        set(z['scroll'].tolist()) <= {'PHerc0139', 'PHerc0814'} or stop('a letter outside 0139 / 0814'); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
        for q in range(len(K)):
            w = int(z['w'][q]); H = P.sv[w].shape[1]; k = K[q]; s = float(z['surf'][q]); r = int(round(s)); own = tuple(int(v) for v in z['own'][q])
            if r + OFFS[0] < 0 or r + OFFS[-1] > 16: drop['layers'] += 1; continue
            if TR.regions(k, own, H, M)[2]: drop['own_cut'] += 1; continue
            if TR.masks(k, M)['CORE'].sum() < MINPX: drop['small_core'] += 1; continue
            near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0 and not TR.regions(k, tuple(int(v) for v in p), H, M)[2]]
            if not near: drop['no_near'] += 1; continue
            L.append(dict(set=nm, idx=q, w=w, k=k, s=s, own=own, near=near, place=str(z['place'][q]), scroll=str(z['scroll'][q]), item=int(z['item'][q]) if nm == 'TRATIO' else -1))
    sp = {l['place'] for l in L if l['set'] == 'TRATIO'} & {l['place'] for l in L if l['set'] == 'TR2i'}; sp and stop(f'the two letter sets share {len(sp)} places (PF0 s1)')
    return L, drop
def rzp(a):
    """(144): R_Z' = plant3/rz.py's rule on TRATIO's letters (EDIT-FREE fold 0, 0B TEST): per letter and layer z in round(s)+1..+4, db_z = log median CT over the letter's CORE
    minus the mean over its NEAR sites (not cut) of log median CT over the same core shape; r'_z = exp(place-weighted db_z) - 1 (tratio.est, sqrt(n) per place), rounded to 4 places.
    Letters: as TR2 (i)'s l4: own not cut, >= 1 NEAR not cut, a CORE of >= 20 px, all four layers inside the volume. Reader-free; before any accuracy."""
    pins(); os.path.exists(RZP_NPZ) and stop('RZP.npz exists already'); print(f'realism.py {E.md5f(os.path.abspath(__file__))}: rzp', flush=True); MZ, db, ok, rz = rz_compute()
    print('R_ZP = ' + json.dumps([round(float(x), 4) for x in rz])); os.makedirs(OUT, exist_ok=True); np.savez(RZP_NPZ, MZ=MZ, db=db, ok=ok, rz=np.array(rz)); print(f'saved {RZP_NPZ} md5 {E.md5f(RZP_NPZ)}')
def rzpcheck(a):
    """the checker (h): replay R_Z' with this code; MZ, db, ok and rz must equal the pinned RZP.npz exactly (nothing is written)"""
    pins(); pins_rzp(); print(f'realism.py {E.md5f(os.path.abspath(__file__))}: rzpcheck against RZP.npz {RZP_MD5}', flush=True); MZ, db, ok, rz = rz_compute(); Z = np.load(RZP_NPZ)
    same = all(np.array_equal(x, Z[k_], equal_nan=True) for x, k_ in ((MZ, 'MZ'), (db, 'db'), (ok, 'ok'), (np.array(rz), 'rz'))); print(f'R_ZP replayed = {json.dumps([round(float(x), 4) for x in rz])}; MZ, db, ok, rz equal to RZP.npz exactly: {same}')
    (same and np.array_equal(np.round(np.array(rz), 4), R_ZP)) or stop('R_Z\' not reproduced')
def rz_compute():
    P = cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(type('A', (), dict(out=TR.EF))); n = len(K)
    import tr2 as T2; T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())]); rr = np.rint(np.asarray(z['surf'], float)).astype(int); MZ = np.full((n, 4, 4), np.nan); ok = np.zeros(n, bool)
    for q in range(n):
        V = P.sv[int(z['w'][q])]; H = V.shape[1]; k = K[q]; own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; z4 = rr[q] + L4
        if z4.max() > 16 or TR.regions(k, own, H)[2] or TR.masks(k)['CORE'].sum() < TR.MINPX or not [p for p in near if not TR.regions(k, p, H)[2]]: continue
        ok[q] = True
        for i, p in enumerate([own] + near):
            (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H)
            if cut: continue
            va = np.asarray(V[:, y0:y1, x0:x1])[:, RG['CORE']]; MZ[q, i] = [np.median(va[zz]) for zz in z4]
    with np.errstate(all='ignore'): LM = np.log(MZ); db = LM[:, 0] - np.nanmean(LM[:, 1:], 1)
    place = z['place']; rz = []
    for j in range(4):
        o = ok & np.isfinite(db[:, j]); e = TR.est(db[o, j][None], place[o]); rz.append(np.exp(e[0]) - 1)
        print(f'  s+{j + 1}: db {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] (99 %, {e[3]} places, {o.sum()} letters) -> r\' = {np.exp(e[0]) - 1:+.4f}   (R_Z from TR2 (i): {R_Z[j]:+.4f})')
    o = ok & np.isfinite(db).all(1); e = TR.est(db[o].mean(1)[None], place[o]); print(f'  the four layers averaged: db {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] -> r\' {np.exp(e[0]) - 1:+.4f} (R_Z: {R_Z.mean():+.4f} mean)')
    return MZ, db, ok, rz
def bridge_mx(BR, ix, TZ):
    """MX bridge: this file's MX log g* (BR) against TRATIO.npz paint[:, 0] (TZ) where both exist; ix = the TRATIO index of each letter (-1: none) -> (letters compared, largest |difference|)"""
    okb = (ix >= 0) & np.isfinite(BR); okb &= np.isfinite(np.where(ix >= 0, TZ[np.maximum(ix, 0)], np.nan)); return int(okb.sum()), (float(np.abs(BR[okb] - TZ[ix[okb]]).max()) if okb.any() else np.nan)
def manip(RISE, HR, CL, sets, out=print):
    """the manipulation check per half against that half's own r_z ((144)): -> the list of failures (printed)"""
    fail = []
    for hf, rz in (('TRATIO', R_Z), ('TR2i', R_ZP)):
        o = sets == hf
        if not o.any(): continue
        rA, rM = np.nanmean(RISE['ADD'][o], 0), np.nanmean(RISE['MULT'][o], 0); hA = float(np.exp(np.nanmean(np.log(HR['ADD'][o])))); hM = float(np.exp(np.nanmean(np.log(HR['MULT'][o])))); hE = float(np.exp(np.nanmean(np.log(HR['exp_MULT'][o]))))
        fl = [f'{hf} {x}' for x, c in (('ADD rise', np.abs(rA - rz).max() > TOL_RISE), ('MULT rise', np.abs(rM - rz).max() > TOL_RISE), ('ADD h', abs(hA - 1) > TOL_H_ADD), ('MULT h', abs(hM / hE - 1) > TOL_H_MULT)) if c]; fail += fl
        out(f'MANIPULATION CHECK {hf} (NEAR 1 CORE, s+1..s+4, mean over {int(np.isfinite(HR["ADD"][o]).sum())} letters; its r_z {rz.tolist()}): ADD rise ' + ' '.join(f'{v:+.4f}' for v in rA) + f', h {hA:.4f}; MULT rise ' + ' '.join(f'{v:+.4f}' for v in rM)
            + f', h {hM:.4f} (expected {hE:.4f}); real ink over NEAR 1 (mean CT ratio - 1, printed only) ' + ' '.join(f'{v:+.4f}' for v in np.nanmean(RISE['real'][o], 0))
            + '; clipped (share of letters over 1 %): ' + ', '.join(f'{k_} {np.nanmean(CL[k_][o] > CLIPMAX):.3f}' for k_ in CL if np.isfinite(CL[k_][o]).any()) + (f' -> FAILED {fl}' if fl else ' -> PASSED'))
    return fail
def manip_gate(fail): fail and stop(f'manipulation check failed: {fail}')
def run(a):
    me = checked(); pins(); pins_rzp(); p3, ck, dm, _, _, _ = p3_check(); print(f'ARMS: plant3.py {p3}, named in CHECKED_EXT2_PLANT3.txt: {ck}; arm_deltas vs this file\'s arms, largest |difference| {dm:.1e}', flush=True)
    (ck and dm == 0 and p3 == P3_MD5) or stop('(144) rider: the arms are not the the checker-CHECKED plant3.py b37b145a\'s'); f = f'{OUT}/RE_RUN.npz'; os.path.exists(f) and stop('the one reading exists already (out/RE_RUN.npz)'); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    px = E.A.frozen()[1]; P = cg5.Pack(E.PACK, 0, 'train'); L, drop = gather(P); n = len(L)
    with open(f'{OUT}/LETTERS_LOG.txt', 'w') as fh:
        fh.write(f'# lab realism meter training data (realism.py {me}): set, index in its letter file, window, place, scroll, 0A item\n')
        for l in L: fh.write(f'{l["set"]}\t{l["idx"]}\t{P.names[l["w"]]}\t{l["place"]}\t{l["scroll"]}\t{l["item"]}\n')
    print(f'realism.py {me}; {n} letters ({sum(l["set"] == "TRATIO" for l in L)} TRATIO, {sum(l["set"] == "TR2i" for l in L)} TR2 (i)), {len(set(l["place"] for l in L))} places; left out {drop}; letters logged in out/LETTERS_LOG.txt md5 {E.md5f(f"{OUT}/LETTERS_LOG.txt")}', flush=True)
    import items3, diag_ct as Q1, reach as RC; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; kl = T.kl_law()
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    NAMES = ('REAL', 'N1', 'N23', 'RING_OWN', 'RING_N1') + ARMS; F = {k_: np.full((n, 3 * NZ), np.nan) for k_ in NAMES}; CL = {k_: np.full(n, np.nan) for k_ in ARMS}
    RISE = {k_: np.full((n, 4), np.nan) for k_ in ('ADD', 'MULT', 'real')}; HR = {k_: np.full(n, np.nan) for k_ in ('ADD', 'MULT', 'exp_MULT')}; BR = np.full(n, np.nan)
    for w in sorted(set(l['w'] for l in L)):
        V = P.sv[w]; okr = TR.ok_ring(P, w); st = None
        for i in [i for i, l in enumerate(L) if l['w'] == w]:
            l = L[i]; mxf = None
            if l['item'] >= 0:
                st = px.norm_stats(D_, [P.names[w]], {})[0] if st is None else st; r_ = I[l['item']]; Kt, Mt = items3.masks(P, r_); int(r_[3]) == w or stop('paint item in another window')
                e = E.paint_of((q0, Mt), l['item'], st[1], l['scroll'], Kt); dk = int(np.random.default_rng([8861, int(l['idx'])]).choice(19, p=kl[l['scroll']])) - 9; ek = E.mv(e, dk); ty, tx = np.nonzero(Kt); p1 = l['near'][0]
                def mxf(X, o, ek=ek, ty=ty, tx=tx, p1=p1):
                    ya, xa = p1[0] - ty.min() - o[0], p1[1] - tx.min() - o[1]; return np.clip(np.rint(X + RC.put(ek, X.shape[1:], ya, xa)), 0, 255).astype(np.float32)
            Fq, cl, mn, br = letter(V, okr, l['k'], l['s'], l['own'], l['near'], mxf, rz=R_Z if l['set'] == 'TRATIO' else R_ZP)
            for k_, v in Fq.items(): F[k_][i] = v
            for k_, v in cl.items(): CL[k_][i] = v
            RISE['ADD'][i], HR['ADD'][i] = mn['ADD']; RISE['MULT'][i], HR['MULT'][i] = mn['MULT']; HR['exp_MULT'][i] = mn['exp_MULT']; RISE['real'][i] = mn['real']; BR[i] = br
    print(f'features: {time.time() - t0:.0f} s; peak {YC.foot()}', flush=True)
    # MX bridge: TRATIO's PAINT[:, 0] (MX on N1, log g* at the band layers) reproduced exactly where both exist
    TZ = np.load(TRNPZ, allow_pickle=True)['paint'][:, 0]; ix = np.array([l['idx'] if l['set'] == 'TRATIO' else -1 for l in L]); nb_, dif = bridge_mx(BR, ix, TZ)
    print(f'BRIDGE MX: TRATIO\'s bridge (iii) MX log g* on NEAR 1 recomputed on {nb_} letters: largest |difference| {dif:.2e} (must be < 1e-6)', flush=True); (nb_ > 0 and dif < 1e-6) or stop('MX is not TRATIO\'s MX')
    # manipulation check, before any accuracy
    print(f'PAINT SIZE ((144) cross-fit): TRATIO\'s letters (0B TEST) painted with R_Z {R_Z.tolist()} (from TR2 (i), RZ.npz {RZ_MD5[:8]}); TR2 (i)\'s letters (0B TRAIN) with R_Z\' {R_ZP.tolist()} (from TRATIO\'s, RZP.npz {RZP_MD5[:8]})', flush=True)
    manip_gate(manip(RISE, HR, CL, np.array([l['set'] for l in L])))
    meta = dict(code=me, drop=drop, n=n, letters_log=E.md5f(f'{OUT}/LETTERS_LOG.txt'))
    np.savez(f + '.tmp.npz', **{f'F_{k_}': v for k_, v in F.items()}, **{f'CL_{k_}': v for k_, v in CL.items()}, place=np.array([l['place'] for l in L]), set=np.array([l['set'] for l in L]), scroll=np.array([l['scroll'] for l in L]),
             idx=np.array([l['idx'] for l in L]), rise=np.stack([RISE[k_] for k_ in ('ADD', 'MULT', 'real')]), hr=np.stack([HR[k_] for k_ in ('ADD', 'MULT', 'exp_MULT')]), br=BR, meta=json.dumps(meta)); os.replace(f + '.tmp.npz', f)
    print(f'saved out/RE_RUN.npz md5 {E.md5f(f)}; THE ONE READING follows (PF0_REALISM {PF0_MD5[:8]}; words at {100 - 2 * PCB[0]:.3f} % two-sided, places resampled {NB}, seed {SEED})', flush=True)
    place = np.array([l['place'] for l in L]); grp = dict(set=np.array([l['set'] for l in L]), scroll=np.array([l['scroll'] for l in L]))
    lines(F, place, CL, groups=grp); print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. A ranking of paint forms by how much of real faint ink\'s difference from bare papyrus they reproduce in these 24 features, '
                                         'as a linear rule sees it; not a certificate of indistinguishability, and not a selector ((112)\'s bar is).', flush=True)
# ---------------------------------------------------------------- dry run: made-up input only
def made_up(seed, n_pl=40, per=12, ink=None):
    """made-up places (one 17 x 512 x 512 volume each), outlines and sites -> F, place, CL, own-ink note. ink(Xo, RG, rng) edits the own canvas (made-up real ink)."""
    rng = np.random.default_rng(seed); prof = np.r_[np.full(9, 120.), np.linspace(110, 60, 4), np.full(4, 60.)]; NAMES = ('REAL', 'N1', 'N23', 'RING_OWN', 'RING_N1') + ARMS + ('TRUE', 'TRUE2', 'ADDK')
    n = n_pl * per; F = {k_: np.full((n, 3 * NZ), np.nan) for k_ in NAMES}; CL = {k_: np.full(n, np.nan) for k_ in ARMS}; place = np.repeat(np.arange(n_pl).astype(str), per); s = 7.6; i = 0
    sets = np.repeat(np.where(np.arange(n_pl) % 2 == 0, 'TRATIO', 'TR2i'), per); RISE = {k_: np.full((n, 4), np.nan) for k_ in ('ADD', 'MULT', 'real')}; HR = {k_: np.full(n, np.nan) for k_ in ('ADD', 'MULT', 'exp_MULT')}; BR = np.full(n, np.nan)
    for pl in range(n_pl):
        sh = rng.normal(0, 1, (17, 512, 512)).astype(np.float32); cm = rng.normal(0, 1, (512, 512)).astype(np.float32)
        nz = np.stack([cv2.GaussianBlur(.6 * cm + .8 * x, (0, 0), 1.3) for x in sh]); nz /= nz.std(); V = np.clip(np.rint(prof[:, None, None] * rng.uniform(.8, 1.2) * (1 + .15 * nz)), 0, 255).astype(np.uint8)
        for j in range(per):
            cy, cx = 40 + 112 * (j // 4), 40 + 112 * (j % 4); a_, b_ = rng.integers(7, 13, 2); yy, xx = np.mgrid[:2 * a_ + 1, :2 * b_ + 1]; k = ((yy - a_) / a_) ** 2 + ((xx - b_) / b_) ** 2 <= 1
            own = (cy, cx); near = [(cy, cx + 50), (cy + 50, cx), (cy + 50, cx + 50)]; u = [rng.uniform(.5, 1.5) for _ in range(3)]
            def real(X, RG, u=u[0]): return ink(X, RG, u) if ink is not None else X
            def mxf(X, o, k=k, p1=near[0]):          # a made-up MX: +15 grey on the outline at s+1..s+3 (TRATIO half only, as the real MX)
                Y = X.copy(); y0, x0 = p1[0] - o[0], p1[1] - o[1]
                for z in int(round(s)) + np.arange(1, 4): t_ = Y[z, y0:y0 + k.shape[0], x0:x0 + k.shape[1]]; t_[k] += 15
                return np.clip(np.rint(Y), 0, 255)
            Fq, cl, mn, br = letter(V, np.ones(V.shape[1:], bool), k, s, own, near, mxf if sets[i] == 'TRATIO' else None, real, rz=R_Z if sets[i] == 'TRATIO' else R_ZP)
            RISE['ADD'][i], HR['ADD'][i] = mn['ADD']; RISE['MULT'][i], HR['MULT'][i] = mn['MULT']; HR['exp_MULT'][i] = mn['exp_MULT']; RISE['real'][i] = mn['real']; BR[i] = br
            for k_, v in Fq.items(): F[k_][i] = v
            for k_, v in cl.items(): CL[k_][i] = v
            X1, RG1, _, _ = canv(V, k, near[0]); zz = int(round(s)) + OFFS; Cc = RG1['CORE']
            if ink is not None:
                F['TRUE'][i] = feats(ink(X1, RG1, u[1]), Cc, zz); F['TRUE2'][i] = feats(ink(X1, RG1, u[2]), Cc, zz); F['ADDK'][i] = feats(ink(X1, RG1, u[1], add=True), Cc, zz)
            i += 1
    return F, place, CL, sets, RISE, HR, BR
def dry(a):
    pins(); me = E.md5f(os.path.abspath(__file__)); print(f'realism.py {me}: DRY RUN on made-up input only', flush=True); t0 = time.time(); ok = []
    # 1. the logistic rule against a closed form: paired Gaussian d ~ N(mu, I), the best rule's accuracy is Phi(|mu|)
    from math import erf
    rng = np.random.default_rng(3); mu = np.array([.3, -.2, .1, 0, 0]); X = rng.normal(0, 1, (8000, 5)) + mu; pl = np.repeat(np.arange(40), 200); c = heldout(X, pl); ph = .5 * (1 + erf(np.linalg.norm(mu) / np.sqrt(2)))
    print(f'  logistic, paired Gaussian (8000 letters, 40 places, |mu| {np.linalg.norm(mu):.3f}): held-out accuracy {c.mean():.4f}, closed form {ph:.4f}'); ok.append(abs(c.mean() - ph) < .015)
    c0 = heldout(rng.normal(0, 1, (8000, 5)), pl); e0 = boot(c0 - .5, pl.astype(str), PC99); print(f'  logistic, null Gaussian: accuracy - 50 % {fe(e0)}'); ok.append(e0[1] <= 0 <= e0[2])
    # 2. the arms against plant3.py's arm_deltas, on a made-up canvas; SHIFT integer-exact; features against a whole-volume computation
    p3, ck, dm, w, Xc, Dm = p3_check()
    s = 7.6
    Y, _ = render(Xc, Dm['SHIFT']); one = w == 1; se = float(np.abs(Y[1:, one] - Xc[:-1, one]).max())
    print(f'  arms vs plant3.py {p3} arm_deltas (x1), largest |difference| {dm:.2e} (must be 0; plant3.py named in CHECKED_EXT2_PLANT3.txt: {ck}, required at run); SHIFT on w = 1 px integer-exact: max |d| {se:.1e}'); ok += [dm == 0, se == 0]
    V = np.clip(np.rint(np.random.default_rng(6).uniform(20, 220, (17, 300, 300))), 0, 255).astype(np.uint8); k = np.ones((20, 26), bool); p = (120, 130); Xs, RG, cut, b = canv(V, k, p); zz = int(round(s)) + OFFS
    f1 = feats(Xs, RG['CORE'], zz); Vf = V.astype(np.float32); g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in Vf[zz]]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in Vf[zz]]); Rw = np.zeros(V.shape[1:], bool); Rw[b[0]:b[1], b[2]:b[3]] = RG['CORE']
    f2 = np.concatenate([np.log(Vf[zz][:, Rw].mean(1)), .5 * np.log(((Vf[zz] - g1)[:, Rw] ** 2).mean(1)), .5 * np.log(((g1 - g2)[:, Rw] ** 2).mean(1))]); dfe = float(np.abs(f1 - f2).max())
    print(f'  features vs an independent whole-volume computation: largest |difference| {dfe:.1e} (< 1e-4)'); ok.append(dfe < 1e-4)
    # 2b. the tags, on made-up features: W (twice NO PAINT's gap) must read WIDER GAP; C closes the gap only on letters marked clipped, so it must read CLIP-SENSITIVE
    r3 = np.random.default_rng(9); n3 = 800; mu = np.full(3 * NZ, .25); nz3 = lambda: r3.normal(0, 1, (n3, 3 * NZ)); half = np.arange(n3) < n3 // 2
    G = dict(N1=nz3(), N23=nz3(), RING_OWN=nz3(), RING_N1=nz3(), REAL=mu + nz3(), W=-mu + nz3()); G['C'] = np.where(half[:, None], mu + nz3(), nz3()); CL3 = dict(W=np.zeros(n3), C=np.where(half, 1., 0.))
    txt = []; pl3 = np.repeat(np.arange(40).astype(str), 20); R3 = lines(G, pl3, CL3, arms=('W', 'C'), beside=(), pairs=(('C', 'W'),), groups=dict(set=np.where(half, 'TRATIO', 'TR2i')), diag=False, out=lambda x: (txt.append(x), print('    ' + x)))
    c4 = [R3['gate'], 'WIDER GAP THAN NO PAINT' in R3['words'].get('W', ''), any('DECIDING C - NO PAINT' in t and 'CLIP-SENSITIVE' in t for t in txt), any(t.startswith('  BY HALF') for t in txt)]
    print(f'  tags: gate {c4[0]}; W reads WIDER GAP {c4[1]}; C reads CLIP-SENSITIVE {c4[2]}; per-half block printed {c4[3]}'); ok += c4
    # 3. made-up letters: planted multiplicative ink on K (x (1 + 3 r_z u), u ~ U(.5, 1.5) per letter); TRUE = the same form, independent u; ADDK = its mean as a smooth addition
    def ink(X, RG, u, add=False):
        Y = X.copy(); K = RG['K']
        for j, z in enumerate(int(round(7.6)) + L4): Y[z][K] = (Y[z][K] + 3 * R_Z[j] * u * Y[z][K].mean()) if add else Y[z][K] * (1 + 3 * R_Z[j] * u)
        return np.clip(np.rint(Y), 0, 255)
    for name, ik in (('PLANTED', ink), ('NULL (no ink)', None)):
        F, place, CL, sets, RISE, HR, BR = made_up(11 if ik else 12, ink=ik); print(f'  made-up set {name}: {len(place)} letters, 40 places; {time.time() - t0:.0f} s', flush=True)
        R = lines(F, place, CL, arms=('ADD', 'MULT', 'SHIFT', 'MX', 'TRUE', 'ADDK') if ik else ('ADD', 'MULT', 'SHIFT', 'MX'), pairs=(('ADDK', 'TRUE'), ('TRUE2', 'TRUE'), ('MULT', 'ADD'), ('MX', 'ADD')) if ik else (('MULT', 'ADD'), ('MX', 'ADD')), groups=dict(set=sets),
                  beside=('HALF_UP', 'HALF_DOWN', 'TRUE2') if ik else ('HALF_UP', 'HALF_DOWN'), diag=bool(ik), out=lambda x: print('    ' + x))
        fl = [R['est'][f'{f_} - 50%'] for f_ in ('FLOOR NEAR', 'FLOOR RING')]; fnull = all(e[1] <= 0 <= e[2] for e in fl)
        if ik:
            c1 = [R['gate'], R['words'].get('TRUE') == 'GAP CLOSED SHOWN', R['words'].get('ADDK - TRUE') == 'TRUE CLOSER TO REAL THAN ADDK SHOWN', R['words'].get('TRUE2 - TRUE') == 'NO DIFFERENCE SHOWN', fnull]
            print(f'  PLANTED checks: gate passes {c1[0]}; TRUE closes the gap {c1[1]}; ADDK - TRUE found (TRUE closer) {c1[2]}; TRUE2 - TRUE no difference {c1[3]}; floors at 50 % {c1[4]}'); ok += c1
            # the R_Z' path and the manipulation stop: each half painted with its own r_z passes; the halves' labels swapped must fail and stop
            f0 = manip(RISE, HR, CL, sets, out=lambda x: print('    ' + x)); f1 = manip(RISE, HR, CL, np.where(sets == 'TRATIO', 'TR2i', 'TRATIO'), out=lambda x: None)
            try: manip_gate(f1); stopped = False
            except SystemExit: stopped = True
            mxs = np.isfinite(F['MX']).all(1); nb_, d0 = bridge_mx(BR, np.where(mxs, np.arange(len(BR)), -1), BR.copy()); _, d1 = bridge_mx(BR, np.where(mxs, np.arange(len(BR)), -1), BR + 1e-5)
            c3 = [f0 == [], bool(f1), stopped, nb_ == int(mxs.sum()) > 0 and d0 == 0 and d1 > 1e-6, mxs.sum() == (sets == 'TRATIO').sum(), 'MX' in R['words'] and 'MX - ADD' in R['words']]
            print(f'  R_Z\' / MX checks: halves pass with their own r_z {c3[0]}; swapped labels fail {c3[1]} and stop {c3[2]}; MX bridge exact and catches 1e-5 {c3[3]}; MX on the TRATIO half only {c3[4]}; MX and MX - ADD worded (subset refit) {c3[5]}'); ok += c3
        else:
            c2 = [not R['gate'], fnull, R['est']['gate FLOOR NEAR'][1] <= 0, R['est']['gate FLOOR RING'][1] <= 0]
            print(f'  NULL checks: meter blind (no ink to find) {c2[0]}; floors at 50 % {c2[1]}; NO PAINT not above either floor {c2[2] and c2[3]}'); ok += c2
    print(f'DRY RUN {"PASSED" if all(ok) else "FAILED"} ({sum(ok)} of {len(ok)} checks); {time.time() - t0:.0f} s; peak {YC.foot()}', flush=True); all(ok) or sys.exit(1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'rzp', 'rzpcheck', 'run']); a = p.parse_args(); dict(dry=dry, rzp=rzp, rzpcheck=rzpcheck, run=run)[a.cmd](a)
