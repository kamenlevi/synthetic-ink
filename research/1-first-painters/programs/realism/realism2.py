"""
A small paired CNN (paircritic.py) tells each real faint letter from the SAME outline on NEAR 1, unpainted (NO PAINT) or painted (MR2, MR, MX, IDENTITY), on 80 x 80 crops at
layers round(s)-3..+8; floors NEAR 2 vs NEAR 1 and the 8-20 px ring; 5 place folds, 5 seeds; words at 99 % Bonferroni over 5; the logistic bridge (realism.lines) first.
Paint: the painter lab's mr2paint.delta (d3d1e854) through lab bench's the checker-CHECKED meter_mr2.py (10405b29), the GATE gains, cross-fitted by halves. MX: realism.py's.
Diagnosis (report-only, PER HALF ((160)); only TR2 (i)'s lines are 'for the painter lab'): swap-occlusion by layer / region / band / along-stroke; PATCH / EDGE / TEXTURE in (135)'s form.
Commands: dry (made-up input only) | run (the one reading; refuses a second) | release ((159)'s critic 1: weights trained on TR2 (i)'s letters only).
CPU: nice 17, one process, 4 threads, <= 4 GB; no launch-time taskpolicy -b; no GPU."""
import argparse, json, os, sys, time, warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; sys.path[:0] = [HERE, f'{LB}/mr2', f'{LB}/mr']
import meter_mr2 as M2
MM, RM = M2.MM, M2.RM; E, T, TR, np, cg5, YC, cv2 = RM.E, RM.T, RM.TR, RM.np, RM.cg5, RM.YC, RM.cv2
import importlib.util as _IU; _sp = _IU.spec_from_file_location("paircritic", f"{HERE}/paircritic.py"); CR = _IU.module_from_spec(_sp); _sp.loader.exec_module(CR); import torch          # loaded by path: the painter lab has its own critic.py on sys.path
OUT, LOGS = f'{HERE}/out2', f'{HERE}/logs'; PRE = RM.PRE
PF0, PF0_MD5 = f'{HERE}/PF0_REALISM2.md', '2d1701f45bc15c1fef9aa124b70e8bc5'
R160, R160_MD5 = f'{PRE}/FILED_REALISM2_EXT.md', 'b745b177ec8c58961280803a32d681fb'; R159, R159_MD5 = f'{PRE}/FILED_LEARNED_INK_COND_EXT.md', '395d3a4e744572eac0313adae1b8f999'
M2_MD5, MR2M, MR2M_MD5 = '10405b29d7922de5020b40727c4018a7', f'{LB}/mr2/meter_out/MR2M_RUN.npz', '4699c738dec2407d45de8ffcfa60b943'
BENCH, BENCH_MD5 = 'LABS/first_painters/data/teach/MIXREAD_scores.npz', 'e90eefb4a356db8899250d2e15207fe2'          # the bench's letters' places (superset of B's 40)
CHECKED = f'{HERE}/CHECKED_EXT2_REALISM2.txt'
OFFS2 = np.arange(-3, 9); CROP = 80; MINS = 20; NB, SEED = 20000, 59; NDEC = 5; PCB = (100 * .01 / NDEC / 2, 100 - 100 * .01 / NDEC / 2); PC99 = (.5, 99.5)
ARMS = ('MR2', 'MR', 'MX'); STATS = ['PATCH logCV', 'PATCH gaps'] + [f'EDGE {a}..{b}' for a, b in zip(('-inf', -6, -4, -2, 0, 2, 4, 6), (-6, -4, -2, 0, 2, 4, 6, 8))] + [f'TEXTURE s+{o}' for o in range(5)]
EDGES = np.array([-np.inf, -6, -4, -2, 0, 2, 4, 6, 8]); OCC = [f'layer s{o:+d}' for o in OFFS2] + ['region CORE', 'region EDGE', 'region OUTER', 'band FINE', 'band MIDDLE', 'band COARSE', 'stroke END', 'stroke JUNCTION', 'stroke MID']
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    E.md5f(M2.__file__) == M2_MD5 or stop('meter_mr2.py is not 10405b29'); M2.pins(); E.md5f(MR2M) == MR2M_MD5 or stop('MR2M_RUN.npz is not 4699c738')
    E.md5f(PF0) == PF0_MD5 or stop('PF0_REALISM2 is not the filed one'); E.md5f(R160) == R160_MD5 or stop('the test rules'); E.md5f(R159) == R159_MD5 or stop('the test rules'); E.md5f(BENCH) == BENCH_MD5 or stop('MIXREAD_scores')
def checked():
    me, cr = E.md5f(os.path.abspath(__file__)), E.md5f(CR.__file__); t = open(CHECKED).read() if os.path.exists(CHECKED) else ''
    (me in t and cr in t) or stop(f'CHECKED_EXT2_REALISM2.txt does not name realism2.py {me} and paircritic.py {cr}'); return me, cr
def boot(v, place, pc, extra=None): return RM.boot(v, place, pc, NB, SEED, extra)
fe = RM.fe
# ---------------------------------------------------------------- geometry (full mask canvas of TR.masks(k, RM.M): K at [M:M+kh, M:M+kw]; a site p puts its (0, 0) at window (p - M))
_G = {}
def zhang_suen(K):
    S = np.pad(K.astype(np.uint8), 1)
    while True:
        ch = False
        for it in (0, 1):
            P = [np.roll(np.roll(S, -dy, 0), -dx, 1) for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            B = sum(P); A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            c1 = (P[0] * P[2] * P[4] == 0) if it == 0 else (P[0] * P[2] * P[6] == 0); c2 = (P[2] * P[4] * P[6] == 0) if it == 0 else (P[0] * P[4] * P[6] == 0)
            d = (S == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if d.any(): S[d] = 0; ch = True
        if not ch: return S[1:-1, 1:-1].astype(bool)
def geom(k):
    """(cached per outline) full-canvas masks: K, CORE, din, dout, skeleton, the crop box, region / stroke label maps"""
    key = (k.shape, k.tobytes())
    if key in _G: return _G[key]
    FM = TR.masks(k, RM.M); K = FM['K']; din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sk = zhang_suen(K); nb = cv2.filter2D(sk.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk; ends = sk & (nb <= 1.5); br = sk & (nb >= 2.5)
    dist = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) if m.any() else np.full(K.shape, np.inf, np.float32)
    de, db = dist(ends), dist(br); reg = np.zeros(K.shape, np.int8); reg[K & (din > 4)] = 1; reg[(K & (din <= 4)) | (~K & (dout <= 3))] = 2; reg[~K & (dout > 3) & (dout <= 8)] = 3
    strk = np.zeros(K.shape, np.int8); strk[K] = 3; strk[K & (db <= 6)] = 2; strk[K & (de <= 6)] = 1
    ty, tx = RM.M + k.shape[0] // 2 - CROP // 2, RM.M + k.shape[1] // 2 - CROP // 2; c = lambda a: a[ty:ty + CROP, tx:tx + CROP]
    g = dict(FM=FM, K=K, CORE=FM['CORE'], din=din, dout=dout, sk=sk, ty=ty, tx=tx, Kc=c(K), D8c=c(dout <= 8), regc=c(reg), strkc=c(strk), sd=dout - din, skin=sk & (din > 2))
    _G.clear(); _G[key] = g; return g
def full(Xc, b, p, k):
    """a window-clipped canvas (realism.canv: rows b[0]:b[1], cols b[2]:b[3] of the window) -> the full canvas of site p, nan outside the window"""
    g = geom(k); F = np.full((Xc.shape[0],) + g['K'].shape, np.nan, np.float32); oy, ox = p[0] - RM.M, p[1] - RM.M; F[:, b[0] - oy:b[1] - oy, b[2] - ox:b[3] - ox] = Xc; return F
def crop_of(F, k, s, cz):
    """full canvas -> the CNN's crop: (12, 80, 80) channels at round(s) + OFFS2 (critic.crop_channels' normalisation), and the in-window mask"""
    g = geom(k); r = int(round(s)); src = np.nan_to_num(F, nan=0.); X, _ = CR.crop_channels(src, 0, 0, g['ty'] + CROP // 2, g['tx'] + CROP // 2, r + OFFS2, cz, CROP, CR.RECIPE['scale'])
    ins = np.isfinite(F[:, g['ty']:g['ty'] + CROP, g['tx']:g['tx'] + CROP]).all(0); X[:, ~ins] = 0; return X.astype(np.float16), ins
def other_full(lab, own, k):
    """other labels near the letter's own site (dilated 4 px: a 9 x 9 ellipse), on the full canvas; translated unchanged to every site"""
    g = geom(k); H, W = lab.shape; oy, ox = own[0] - RM.M, own[1] - RM.M; o = np.zeros(g['K'].shape, bool); y0, x0 = max(0, oy), max(0, ox); y1, x1 = min(H, oy + o.shape[0]), min(W, ox + o.shape[1])
    o[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = np.asarray(lab[y0:y1, x0:x1]) > 0; o &= ~g['K']; return cv2.dilate(o.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
def rstats(F, k, s, oth):
    """reader-free statistics of one site's full canvas (raw CT, nan outside the window): PATCH logCV, PATCH gaps, EDGE (8 bins), TEXTURE s+0..s+4 -> (15,)"""
    g = geom(k); r = int(round(s)); zi = [z for z in (r + 1, r + 2, r + 3) if 0 <= z < 17]; out = np.full(len(STATS), np.nan)
    if not zi: return out
    I = np.nanmean(F[zi], 0); fin = np.isfinite(I); I0 = np.where(fin, I, np.nanmean(I) if fin.any() else 0.).astype(np.float32); Ib = cv2.GaussianBlur(I0, (0, 0), 2.)
    v = Ib[g['skin'] & fin & ~oth]
    if len(v) >= 10 and v.mean() > 0: out[0] = np.log(v.std() / v.mean()); out[1] = float((v < .85 * np.median(v)).mean())
    for j in range(8):
        m = (g['sd'] > EDGES[j]) & (g['sd'] <= EDGES[j + 1]) & fin & ~oth
        if m.sum() >= 5: out[2 + j] = np.log(max(float(I[m].mean()), 1e-6))
    for j in range(5):
        z = r + j
        if 0 <= z < 17:
            x = F[z]; f_ = np.isfinite(x); x0 = np.where(f_, x, np.nanmean(x)).astype(np.float32); bd = cv2.GaussianBlur(x0, (0, 0), RM.SIGM) - cv2.GaussianBlur(x0, (0, 0), 8.); m = g['CORE'] & f_
            if m.sum() >= MINS: out[10 + j] = .5 * np.log(max(float((bd[m].astype(np.float64) ** 2).mean()), 1e-12))
    return out
# ---------------------------------------------------------------- one letter
def build_letter(V, cz, okr, lab, k, s, own, near, arms, real=None):
    """-> dict: crops (name -> (12, 80, 80) f16), K, S, SR (ring support or None), stats (name -> (15,)), feats (name -> (24,)), clip (name -> share), extra (name -> anything the arm returns).
    arms: name -> fn(X1, RG1, b1) -> (Y canvas, clip share, extra). real(Xo, RGo) -> the own canvas edited (dry run only)."""
    g = geom(k); zz = int(round(s)) + RM.OFFS; Xo, RGo, cut, bo = RM.canv(V, k, own); cut and stop('own site cut')
    if real is not None: Xo = real(Xo, RGo)
    X1, RG1, cut1, b1 = RM.canv(V, k, near[0]); cut1 and stop('NEAR 1 cut'); C = RG1['CORE']; oth = other_full(lab, own, k)
    o = dict(crops={}, stats={}, feats=dict(REAL=RM.feats(Xo, RGo['CORE'], zz), N1=RM.feats(X1, C, zz)), clip={}, extra={}); ins = {}
    Fo, F1 = full(Xo, bo, own, k), full(X1, b1, near[0], k); o['crops']['REAL'], ins['REAL'] = crop_of(Fo, k, s, cz); o['crops']['N1'], ins['N1'] = crop_of(F1, k, s, cz)
    o['stats']['REAL'], o['stats']['N1'] = rstats(Fo, k, s, oth), rstats(F1, k, s, oth); st23 = []
    for j, p in enumerate(near[1:3]):
        Xn, RGn, cn, bn = RM.canv(V, k, p); Fn = full(Xn, bn, p, k); st23.append(rstats(Fn, k, s, oth))
        if j == 0: o['crops']['N2'], ins['N2'] = crop_of(Fn, k, s, cz)
    o['stats']['N23'] = np.nanmean(st23, 0) if st23 else np.full(len(STATS), np.nan); o['stats']['N2'] = st23[0] if st23 else np.full(len(STATS), np.nan)
    o['stats']['NEAR'] = np.nanmean([o['stats']['N1']] + st23, 0)          # (135): the mean over the letter's NEAR sites (N1 .. N3)
    for a, fn in arms.items():
        r_ = fn(X1, RG1, b1)
        if r_ is None: continue
        Y, o['clip'][a], o['extra'][a] = r_; Fy = full(Y, b1, near[0], k); o['crops'][a], _ = crop_of(Fy, k, s, cz); o['stats'][a] = rstats(Fy, k, s, oth); o['feats'][a] = RM.feats(Y, C, zz)
    S = g['D8c'] & ~oth[g['ty']:g['ty'] + CROP, g['tx']:g['tx'] + CROP] & ins['REAL'] & ins['N1'] & (ins['N2'] if 'N2' in ins else True); o['K'], o['S'] = g['Kc'], S
    FMf = g['FM']; full_ = FMf['RING'].sum(); o['SR'] = None
    if okr is not None and RGo['RING'].sum() == full_ and RG1['RING'].sum() == full_:
        def okfull(p):
            q = np.zeros(g['K'].shape, bool); oy, ox = p[0] - RM.M, p[1] - RM.M; H = okr.shape[0]; y0, x0 = max(0, oy), max(0, ox); y1, x1 = min(H, oy + q.shape[0]), min(okr.shape[1], ox + q.shape[1]); q[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = okr[y0:y1, x0:x1]; return q
        Rf = FMf['RING'] & (g['dout'] > RM.RING_IN) & okfull(own) & okfull(near[0]); SR = Rf[g['ty']:g['ty'] + CROP, g['tx']:g['tx'] + CROP] & ins['REAL'] & ins['N1']
        if SR.sum() >= MINS: o['SR'] = SR
    return o
def window_cz(V, pap):
    pap = np.asarray(pap).astype(bool); return np.array([np.log1p(float(np.median(V[z][pap] if pap.any() else V[z]))) for z in range(V.shape[0])])
# ---------------------------------------------------------------- the reading
def accs(c): return np.nanmean(c, 1)
def aword(e): return ('GAP CLOSED SHOWN' if e[2] < 0 else 'NO GAP CLOSED SHOWN') + (' [WIDER GAP THAN NO PAINT]' if e[1] > 0 else '')
def pword(e, x, y): return f'{x} CLOSER TO REAL THAN {y} SHOWN' if e[2] < 0 else f'{y} CLOSER TO REAL THAN {x} SHOWN' if e[1] > 0 else 'NO DIFFERENCE SHOWN'
def run_lines(D, place, lines, R, out, seeds=None):
    """D: name -> (n, 12, 80, 80) crops; lines: name -> (A, B, support key, letter mask) -> results per line (critic.crossval on that line's letters; nan elsewhere)"""
    res = {}
    for nm, (a, b, sk, sub) in lines.items():
        t0 = time.time(); i = np.flatnonzero(sub); out(f'    LINE {nm}: {a} vs {b}, support {sk}, {len(i)} letters, {len(set(place[i]))} places')
        r = CR.crossval(D[a][i], D[b][i], D['K'][i], D[sk][i], place[i], R, seeds, log=out); n = len(place); C = np.full((n, r['correct'].shape[1]), np.nan); G = C.copy(); C[i] = r['correct']; G[i] = r['margin']
        res[nm] = dict(correct=C, margin=G, idx=i, fold=r['fold'], states=r['states'], epochs=r['epochs']); out(f'    LINE {nm}: held-out accuracy {np.nanmean(C[i]):.3f} (seeds ' + ', '.join(f'{np.nanmean(C[i, j]):.3f}' for j in range(C.shape[1])) + f'); {time.time() - t0:.0f} s')
    return res
def reading(res, place, groups, CL, out, word_arms=ARMS, pairs=(('MR2', 'MR'), ('MR2', 'MX'))):
    """the gate, the IDENTITY stop, the words and the beside lines from the held-out correctness of each line -> dict of words / estimates"""
    c = {nm: accs(r['correct']) for nm, r in res.items()}; W = dict(words={}, est={}); fin = {nm: np.isfinite(v) for nm, v in c.items()}
    for nm in c: e = boot(c[nm], place, PC99); W['est'][f'acc {nm}'] = e; out(f'  ACCURACY (held-out, mean over seeds, 99 %): {nm:14s} {fe(e)}')
    if 'IDENTITY' in c:
        e = W['est']['acc IDENTITY']; ok = e[1] <= .5 <= e[2]; W['identity_ok'] = ok; out(f'  IDENTITY STOP: 99 % interval {"contains" if ok else "EXCLUDES"} 50 % -> ' + ('passes' if ok else 'STOP: the meter reads the renderer; no words'))
    gate = True
    for fl in ('FLOOR NEAR', 'FLOOR RING'):
        s_ = fin['NO PAINT'] & fin[fl]; e = boot(c['NO PAINT'][s_] - c[fl][s_], place[s_], PC99); ok = e[1] > 0; gate &= bool(ok); W['est'][f'gate {fl}'] = e; out(f'  GATE: NO PAINT - {fl}, paired, 99 %: {fe(e)} -> ' + ('above' if ok else 'NOT above'))
        e2 = boot(c[fl][fin[fl]] - .5, place[fin[fl]], PC99); out(f'    {fl} - 50 %: {fe(e2)}')
    W['gate'] = gate; hi = max(('FLOOR NEAR', 'FLOOR RING'), key=lambda f_: W['est'][f'acc {f_}'][0]); W['higher'] = hi
    blind = not gate or not W.get('identity_ok', True); out('  POSITIVE CONTROL ' + ('PASSES' if gate else 'FAILS: METER BLIND, no words') + f'; the HIGHER floor is {hi} ({W["est"][f"acc {hi}"][0]:.3f})')
    def base_of(x): return f'NO PAINT|{x}' if f'NO PAINT|{x}' in c else 'NO PAINT'
    for a in word_arms:
        if a not in c: continue
        npn = base_of(a); s_ = fin[a] & fin[npn]; e = boot(c[a][s_] - c[npn][s_], place[s_], PCB); wd = 'METER BLIND' if blind else aword(e); W['words'][a] = wd; W['est'][f'{a} - NO PAINT'] = e
        keep = s_ & (np.nan_to_num(CL.get(a, np.zeros(len(place))), nan=0) <= RM.CLIPMAX); e2 = boot(c[a][keep] - c[npn][keep], place[keep], PCB); w2 = 'METER BLIND' if blind else aword(e2)
        t_ = s_ & fin[hi]; es = boot((c[npn] - c[a])[t_], place[t_], PC99, extra=(c[npn] - c[hi])[t_]) if t_.any() else (np.nan,) * 5
        out(f'  DECIDING {a} - {npn} ({100 - 2 * PCB[0]:.1f} %, Bonferroni over {NDEC}): {fe(e)} -> {wd}; without {int((s_ & ~keep).sum())} letters over 1 % clipped: {fe(e2)} -> {w2}' + (' [CLIP-SENSITIVE]' if w2 != wd else '')
            + f'; share of the gap closed against the higher floor ({hi}, 99 %): {es[0]:.2f} [{es[1]:.2f}, {es[2]:.2f}]')
        eb = boot(c[a][t_] - c[hi][t_], place[t_], PC99) if t_.any() else (np.nan,) * 5; W['est'][f'{a} - higher floor'] = eb; out(f'    beside, no word: {a} - {hi} (is it still told from real?), 99 %: {fe(eb)}')
    for x, y in pairs:
        xx = f'{x}|{y}' if f'{x}|{y}' in c else x
        if xx not in c or y not in c: continue
        s_ = fin[xx] & fin[y]; e = boot(c[xx][s_] - c[y][s_], place[s_], PCB); wd = 'METER BLIND' if blind else pword(e, x, y); W['words'][f'{x} - {y}'] = wd; W['est'][f'{x} - {y}'] = e
        out(f'  DECIDING {x} - {y} (paired, {int(s_.sum())} letters{"; " + xx + " refitted on the subset" if xx != x else ""}; {100 - 2 * PCB[0]:.1f} %): {fe(e)} -> {wd}')
    for gn, gv in groups.items():
        for g_ in sorted(set(gv.tolist())):
            m = gv == g_; seg = [f'{nm} {fe(boot(c[nm][m & fin[nm]], place[m & fin[nm]], PC99))}' for nm in c if (m & fin[nm]).any()]
            seg += [f'{a} - {base_of(a)} {fe(boot((c[a] - c[base_of(a)])[m & fin[a] & fin[base_of(a)]], place[m & fin[a] & fin[base_of(a)]], PC99))}' for a in word_arms if a in c and (m & fin[a] & fin[base_of(a)]).any()]
            out(f'  beside, {gn} {g_} alone (no refit, 99 %): ' + '; '.join(seg))
    for nm, r in res.items(): pa = np.nanmean(r['correct'], 0); out(f'  seed spread {nm}: ' + ', '.join(f'{v:.3f}' for v in pa) + f' (range {np.nanmax(pa) - np.nanmin(pa):.3f})')
    return W
# ---------------------------------------------------------------- diagnosis: swap-occlusion
def bands(X):
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), 1.2) for x in X]); g3 = np.stack([cv2.GaussianBlur(x, (0, 0), RM.SIGM) for x in X]); return X - g1, g1 - g3, g3
def occlusion(r, XA, XB, K, S, REG, STK, R):
    """for each held-out letter of the line, with its own fold's nets (all seeds): margin f(A) - f(B), and the margin with each OCC part of A replaced by B's -> (n,), (n, len(OCC))"""
    n = len(XA); m0 = np.full(n, np.nan); mo = np.full((n, len(OCC)), np.nan); L = XA.shape[1]
    for fo in np.unique(r['fold']):
        te = np.flatnonzero(r['fold'] == fo); sts = [v for (f_, s_), v in r['states'].items() if f_ == fo]; idx = r['idx'][te]
        A = XA[idx].astype(np.float32); B = XB[idx].astype(np.float32); Kt, St = K[idx], S[idx]; sb = CR.score(sts, B, Kt, St, R); m0[idx] = CR.score(sts, A, Kt, St, R) - sb
        def variant(j):          # built one at a time (memory), in OCC's order
            if j < L: A2 = A.copy(); A2[:, j] = B[:, j]; return A2
            if j < L + 3: return np.where((REG[idx] == j - L + 1)[:, None], B, A)
            if j < L + 6:
                q = j - L - 3; return A - np.stack([bands(a)[q] for a in A]) + np.stack([bands(b)[q] for b in B])
            return np.where((STK[idx] == j - L - 5)[:, None], B, A)
        for j in range(len(OCC)): mo[idx, j] = CR.score(sts, variant(j), Kt, St, R) - sb
    return m0, mo
def occ_lines(nm, m0, mo, place, groups, out):
    """per half (and pooled, labelled), the share of the mean margin each part carries: sum(m0 - m_part) / sum(m0), places resampled, 99 %"""
    for lab_, m in [(f'{g_}', groups['set'] == g_) for g_ in ('TR2i', 'TRATIO')] + [('POOLED', np.ones(len(place), bool))]:
        ok = m & np.isfinite(m0)
        if not ok.any(): continue
        tag = 'for the painter lab' if lab_ == 'TR2i' else 'report-only, never a design input'; seg = []
        for j, o in enumerate(OCC):
            e = boot((m0 - mo[:, j])[ok], place[ok], PC99, extra=m0[ok]); seg.append(f'{o} {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]')
        out(f'    WHERE {nm}, {lab_} ({int(ok.sum())} letters; {tag}); mean margin {np.mean(m0[ok]):+.3f}; share carried: ' + '; '.join(seg))
def stat_lines(ST, place, groups, arms, out):
    """(135)'s form: l = REAL - mean NEAR (N1, N2, N3), placebo p = N1 - mean(N2, N3); gap g = REAL - X(N1) per arm; tratio.est, 99 %, PER HALF"""
    for hf in ('TR2i', 'TRATIO'):
        m = groups['set'] == hf; tag = 'for the painter lab' if hf == 'TR2i' else 'report-only, never a design input'; out(f'    STATISTICS {hf} ({int(m.sum())} letters; {tag}):')
        nearm = ST['NEAR']
        for j, nmj in enumerate(STATS):
            seg = []
            for lab_, v in [('l = REAL - NEAR', ST['REAL'][:, j] - nearm[:, j]), ('placebo N1 - N23', ST['N1'][:, j] - ST['N23'][:, j])] + [(f'g = REAL - {a}', ST['REAL'][:, j] - ST[a][:, j]) for a in arms if a in ST]:
                ok = m & np.isfinite(v)
                if ok.sum() < 10: continue
                e = TR.est(v[ok][None], place[ok]); seg.append(f'{lab_} {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]' + (' *' if e[1] > 0 or e[2] < 0 else '') + (f' (x{np.exp(e[0]):.3f})' if 'gaps' not in nmj else ''))
            out(f'      {nmj}: ' + '; '.join(seg))
        for a in arms:
            if a not in ST: continue
            ok = m & np.isfinite(ST['REAL'][:, 0]) & np.isfinite(ST[a][:, 0])
            if ok.any(): cvr, cva = np.exp(TR.est(ST['REAL'][ok, 0][None], place[ok])[0]), np.exp(TR.est(ST[a][ok, 0][None], place[ok])[0]); out(f'      PATCH size for {a} ({tag}): CV REAL {cvr:.4f}, CV {a} {cva:.4f} -> multiplicative field rms on the rise at sigma 2 px: sqrt(max(0, CV_R^2 - CV_X^2)) = {np.sqrt(max(0., cvr ** 2 - cva ** 2)):.4f}')
# ---------------------------------------------------------------- real letters
def real_arms(P_, half, mxf, ex):
    offs, vals, GF, GM, _ = P_[half]; r_of = lambda s: int(round(s))
    def mr2(X1, RG1, b1, s):
        D = M2.mr2_delta(X1, RG1['K'], s, offs, vals, GF, GM); Y, cl = RM.render(X1, D); return Y, cl, None
    def mr(X1, RG1, b1, s):
        D = M2.PM2.delta(X1, RG1['K'], r_of(s), 1., vals, int(offs[0]), np.ones(len(vals)), np.ones(len(vals)))[0]; Y, cl = RM.render(X1, D); return Y, cl, None
    def ident(X1, RG1, b1, s):
        D = M2.PM2.delta(X1, RG1['K'], r_of(s), 0., vals, int(offs[0]), GF, GM)[0]; Y, cl = RM.render(X1, D); return Y, cl, None
    def mx(X1, RG1, b1, s):
        if mxf is None: return None
        Y = mxf(X1, (b1[0], b1[2])); ed = Y != X1; return Y, (float(((Y == 0) | (Y == 255))[ed].mean()) if ed.any() else 0.), None
    return dict(MR2=mr2, MR=mr, IDENTITY=ident, MX=mx)
def manip_extra(X1, RG1, Y, s, offs, C):
    sys.path.insert(0, f'{LB}/mr'); import tw as TWm
    r = int(round(s)); js = [j for j, o in enumerate(offs) if 0 <= r + int(o) < 17]; zi = [r + int(offs[j]) for j in js]; rise = np.full(len(offs), np.nan); rise[js] = [Y[z][C].mean(dtype=np.float64) / X1[z][C].mean(dtype=np.float64) - 1 for z in zi]
    bd = np.full((2, len(offs)), np.nan); bd[:, js] = TWm.band_lrms(Y[zi], C) - TWm.band_lrms(X1[zi], C); return rise, bd
def gather_build(P, L, P_, out, which=None):
    """every letter of L (or the indices `which`) -> arrays. Returns D (crops / masks), ST (stats), F (24 features), CL, RISE / BD for MR2, RISE_MR"""
    import items3, diag_ct as Q1, reach as RC
    px = E.A.frozen()[1]; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; kl = T.kl_law()
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    n = len(L); which = range(n) if which is None else which; NAMES = ('REAL', 'N1', 'N2', 'MR2', 'MR', 'IDENTITY', 'MX')
    D = {k_: np.zeros((n, len(OFFS2), CROP, CROP), np.float16) for k_ in NAMES}; HAS = {k_: np.zeros(n, bool) for k_ in NAMES}
    D['K'] = np.zeros((n, CROP, CROP), bool); D['S'] = np.zeros((n, CROP, CROP), bool); D['SR'] = np.zeros((n, CROP, CROP), bool); D['REG'] = np.zeros((n, CROP, CROP), np.int8); D['STK'] = np.zeros((n, CROP, CROP), np.int8)
    ST = {k_: np.full((n, len(STATS)), np.nan) for k_ in ('REAL', 'N1', 'N2', 'N23', 'NEAR', 'MR2', 'MR', 'MX')}; F = {k_: np.full((n, 3 * RM.NZ), np.nan) for k_ in ('REAL', 'N1', 'MR2', 'MR', 'IDENTITY', 'MX')}
    CL = {k_: np.full(n, np.nan) for k_ in ('MR2', 'MR', 'IDENTITY', 'MX')}; RISE, BD, RISE_MR = [None] * n, [None] * n, [None] * n; wl = sorted(set(L[i]['w'] for i in which)); t0 = time.time()
    for w in wl:
        V = P.sv[w]; okr = TR.ok_ring(P, w); lab = np.asarray(P.lab[w]); cz = window_cz(V, P.pap[w]); st = None
        for i in [i for i in which if L[i]['w'] == w]:
            l = L[i]; mxf = None
            if l['item'] >= 0:
                st = px.norm_stats(D_, [P.names[w]], {})[0] if st is None else st; r_ = I[l['item']]; Kt, Mt = items3.masks(P, r_); int(r_[3]) == w or stop('paint item in another window')
                e = E.paint_of((q0, Mt), l['item'], st[1], l['scroll'], Kt); dk = int(np.random.default_rng([8861, int(l['idx'])]).choice(19, p=kl[l['scroll']])) - 9; ek = E.mv(e, dk); ty, tx = np.nonzero(Kt); p1 = l['near'][0]
                def mxf(X, o, ek=ek, ty=ty, tx=tx, p1=p1):
                    ya, xa = p1[0] - ty.min() - o[0], p1[1] - tx.min() - o[1]; return np.clip(np.rint(X + RC.put(ek, X.shape[1:], ya, xa)), 0, 255).astype(np.float32)
            A = real_arms(P_, l['set'], mxf, None); s = l['s']; arms = {a: (lambda X1, RG1, b1, f=f, s=s: f(X1, RG1, b1, s)) for a, f in A.items()}
            o = build_letter(V, cz, okr, lab, l['k'], s, l['own'], l['near'], arms)
            for k_, v in o['crops'].items(): D[k_][i] = v; HAS[k_][i] = True
            D['K'][i], D['S'][i] = o['K'], o['S']; g = geom(l['k']); D['REG'][i], D['STK'][i] = g['regc'], g['strkc']
            if o['SR'] is not None: D['SR'][i] = o['SR']
            for k_, v in o['stats'].items():
                if k_ in ST: ST[k_][i] = v
            for k_, v in o['feats'].items(): F[k_][i] = v
            for k_, v in o['clip'].items(): CL[k_][i] = v
            X1, RG1, _, b1 = RM.canv(V, l['k'], l['near'][0]); offs = P_[l['set']][0]
            Y = arms['MR2'](X1, RG1, b1)[0]; RISE[i], BD[i] = manip_extra(X1, RG1, Y, s, offs, RG1['CORE']); Y = arms['MR'](X1, RG1, b1)[0]; RISE_MR[i] = manip_extra(X1, RG1, Y, s, offs, RG1['CORE'])[0]
    out(f'crops, statistics and features: {len(list(which))} letters in {len(wl)} windows, {time.time() - t0:.0f} s; peak {YC.foot()}')
    return D, HAS, ST, F, CL, RISE, BD, RISE_MR
def bench_disjoint(L, sets=('TR2i',)):
    b = set(np.load(BENCH, allow_pickle=True)['place'].tolist()); s = {l['place'] for l in L if l['set'] in sets}; return len(s & b), len(s), len(b)
def run(a):
    me, cr = checked(); pins(); f = f'{OUT}/RE2_RUN.npz'; os.path.exists(f) and stop('the one reading exists already (out2/RE2_RUN.npz)'); os.makedirs(OUT, exist_ok=True); t0 = time.time(); R = dict(CR.RECIPE)
    torch.set_num_threads(4); P_ = M2.prof(); P = cg5.Pack(E.PACK, 0, 'train'); L, drop = RM.gather(P); n = len(L); Z = np.load(MM.RE_RUN); Zm = np.load(MR2M)
    same = n == len(Z['idx']) and np.array_equal(np.array([l['set'] for l in L]), Z['set']) and np.array_equal(np.array([l['idx'] for l in L]), Z['idx']) and np.array_equal(np.array([l['place'] for l in L]), Z['place'])
    print(f'realism2.py {me} + paircritic.py {cr} (PF0_REALISM2 {PF0_MD5[:8]}, filed (160) {R160_MD5[:8]}): {n} letters, {len(set(l["place"] for l in L))} places; the meter\'s letters in order: {same}; TR2 (i) places shared with the bench: {bench_disjoint(L)[0]}', flush=True)
    same or stop('other letters'); place = np.array([l['place'] for l in L]); sets = np.array([l['set'] for l in L]); grp = dict(set=sets, scroll=np.array([l['scroll'] for l in L]))
    # 1. the logistic bridge (realism.lines via meter_mr2.reading, unchanged) on the saved features, before anything else
    print('LOGISTIC BRIDGE (realism.lines on RE_RUN + MR2M_RUN, as gate (b) read it):', flush=True); FF = {k[2:]: Z[k] for k in Z.files if k.startswith('F_')}; FF['MR'] = np.load(M2.MRM)['F_MR']; FF['MR2'] = Zm['F_MR2']
    CC = {k[3:]: Z[k] for k in Z.files if k.startswith('CL_')}; CC['MR'] = np.load(M2.MRM)['CL_MR']; CC['MR2'] = Zm['CL_MR2']; txt = []
    Rl, _ = M2.reading(FF, place, CC, grp, out=lambda x: (txt.append(x), print('    ' + x[:400])))
    got = dict(NP=round(Rl['est']['acc NO PAINT'][0], 3), FN=round(Rl['est']['acc FLOOR NEAR'][0], 3), FR=round(Rl['est']['acc FLOOR RING'][0], 3), MR2=round(Rl['est']['acc MR2'][0], 3), MX=round(Rl['est']['acc MX'][0], 3), D=tuple(round(x, 3) for x in Rl['est']['MR2 - NO PAINT'][:3]))
    want = dict(NP=.613, FN=.495, FR=.535, MR2=.570, MX=.596, D=(-.043, -.103, .012)); print(f'LOGISTIC BRIDGE: got {got}; want {want} -> {"EXACT" if got == want else "DIFFERS"}', flush=True); got == want or stop('the logistic bridge does not reproduce the filed numbers')
    # 2. crops, features, statistics; feature bridges; manipulation
    D, HAS, ST, F, CL, RISE, BD, RISE_MR = gather_build(P, L, P_, lambda x: print(x, flush=True))
    br = {k_: float(np.nanmax(np.abs(F[k_] - ref))) for k_, ref in (('REAL', Z['F_REAL']), ('N1', Z['F_N1']), ('MR2', Zm['F_MR2']), ('MX', Z['F_MX']))}; pat = all(np.array_equal(np.isfinite(F[k_]), np.isfinite(ref)) for k_, ref in (('REAL', Z['F_REAL']), ('N1', Z['F_N1']), ('MR2', Zm['F_MR2']), ('MX', Z['F_MX'])))
    print(f'FEATURE BRIDGES (24 features recomputed by this code vs RE_RUN / MR2M_RUN): largest |d| {br}; same finite pattern {pat} (must be 0 / True)', flush=True); (all(v == 0 for v in br.values()) and pat) or stop('feature bridge failed')
    TZ = np.load(RM.TRNPZ, allow_pickle=True)['paint'][:, 0]; print('MX: painted on', int(HAS['MX'].sum()), 'letters (TRATIO half); its features equal RE_RUN F_MX (bridged above, which carries realism.py\'s MX bridge to TRATIO.npz)', flush=True)
    fl, bfl, off = M2.manip(RISE, BD, sets, P_); fl and stop(f'MR2 manipulation check failed: {fl}'); flm = MM.manip_mr(RISE_MR, sets); flm and stop(f'MR (unit gains, mask K) manipulation check failed: {flm}')
    ide = float(max(np.abs(D['IDENTITY'][i].astype(np.float32) - D['N1'][i].astype(np.float32)).max() for i in range(n))); print(f'IDENTITY renders byte-equal to NEAR 1 in the crops: largest |d| {ide:.1e}', flush=True)
    # 3. the CNN lines
    base = D['S'].reshape(n, -1).sum(1) >= MINS; hasn2 = HAS['N2'] & base; hasr = D['SR'].reshape(n, -1).sum(1) >= MINS; hasr &= base; mx = HAS['MX'] & base
    print(f'CNN ({sum(p.numel() for p in CR.Net(len(OFFS2), R["width"]).parameters())} parameters; recipe {json.dumps(R)}): base {int(base.sum())} letters, FLOOR NEAR {int(hasn2.sum())}, FLOOR RING {int(hasr.sum())}, MX {int(mx.sum())}', flush=True)
    lines = {'IDENTITY': ('IDENTITY', 'N1', 'S', base)}; res = run_lines(D, place, lines, R, lambda x: print(x, flush=True))
    e = boot(accs(res['IDENTITY']['correct']), place, PC99); (e[1] <= .5 <= e[2]) or stop(f'IDENTITY {fe(e)} excludes 50 %: the meter reads the renderer')
    lines = {'FLOOR NEAR': ('N2', 'N1', 'S', hasn2), 'FLOOR RING': ('REAL', 'N1', 'SR', hasr), 'NO PAINT': ('REAL', 'N1', 'S', base), 'MR2': ('REAL', 'MR2', 'S', base), 'MR': ('REAL', 'MR', 'S', base),
             'MX': ('REAL', 'MX', 'S', mx), 'NO PAINT|MX': ('REAL', 'N1', 'S', mx), 'MR2|MX': ('REAL', 'MR2', 'S', mx)}
    res.update(run_lines(D, place, lines, R, lambda x: print(x, flush=True)))
    print('PERMUTATION NULL (NO PAINT\'s letters, A / B swapped for a random half of each place; 10 permutations, 1 seed each), printed as chance:', flush=True); i = np.flatnonzero(base)
    pn = CR.perm_null(D['REAL'][i], D['N1'][i], D['K'][i], D['S'][i], place[i], R, 10, 100, log=lambda x: print(x, flush=True)); print(f'  null accuracy mean {pn.mean():.3f}, sd {pn.std(ddof=1):.3f}, 99th percentile {np.percentile(pn, 99):.3f}, max {pn.max():.3f}', flush=True)
    # 4. the reading
    print(f'THE ONE READING (PF0_REALISM2 {PF0_MD5[:8]}; words at {100 - 2 * PCB[0]:.1f} % two-sided, Bonferroni over {NDEC}; places resampled {NB}, seed {SEED}):', flush=True)
    W = reading(res, place, grp, CL, lambda x: print(x, flush=True))
    # 5. diagnosis (report-only, per half; only TR2 (i)'s lines are for the painter lab)
    print('DIAGNOSIS (report-only; PER HALF; only TR2 (i)\'s lines are labelled for the painter lab; pooled and TRATIO lines are report-only, never a design input):', flush=True); OC = {}
    for nm, b_ in (('NO PAINT', 'N1'), ('MR2', 'MR2'), ('MR', 'MR'), ('MX', 'MX')):
        m0, mo = occlusion(res[nm], D['REAL'], D[b_], D['K'], D['S'], D['REG'], D['STK'], R); OC[nm] = (m0, mo); occ_lines(nm, m0, mo, place, grp, lambda x: print(x, flush=True))
    stat_lines(ST, place, grp, ('N1', 'MR2', 'MR', 'MX'), lambda x: print(x, flush=True))
    lg = {}
    for nm in ('MR', 'IDENTITY'): s_ = np.isfinite(F[nm]).all(1); c_ = RM.heldout((F['REAL'] - F[nm])[s_], place[s_]); lg[nm] = boot(c_, place[s_], PC99); print(f'  beside, the logistic recipe on {nm} (24 features): {fe(lg[nm])}', flush=True)
    sv = {f'C_{k_}': v['correct'] for k_, v in res.items()}; sv.update({f'G_{k_}': v['margin'] for k_, v in res.items()}); sv.update({f'ST_{k_}': v for k_, v in ST.items()}); sv.update({f'OC0_{k_}': v[0] for k_, v in OC.items()}); sv.update({f'OC_{k_}': v[1] for k_, v in OC.items()})
    np.savez(f + '.tmp.npz', **sv, **{f'CL_{k_}': v for k_, v in CL.items()}, place=place, set=sets, scroll=grp['scroll'], idx=np.array([l['idx'] for l in L]), perm=pn, meta=json.dumps(dict(code=me, critic=cr, recipe=R, words=W['words'], higher=W['higher'], gate=W['gate']))); os.replace(f + '.tmp.npz', f)
    stt = [st for nm in res for st in res[nm]['states'].values()]; keys = [f'{nm}|{fo}|{sd}' for nm in res for (fo, sd) in res[nm]['states']]; ms = CR.save_states(f'{OUT}/RE2_STATES.npz', stt, dict(keys=keys, recipe=R, code=me, note='report-only meter nets; trained on BOTH halves (TRATIO = bench letters): never for the painter lab'))
    print(f'saved out2/RE2_RUN.npz md5 {E.md5f(f)}; out2/RE2_STATES.npz md5 {ms} (report-only, never for PAINTERS); {time.time() - t0:.0f} s; peak {YC.foot()}. A ranking and an ERROR GATE; not a certificate of realism, not a selector.', flush=True)
def release(a):
    """(159)'s critic 1: the recipe trained on TR2 (i)'s letters ONLY (REAL vs NO PAINT, and REAL vs MR2), all their places (inner fold for stopping), 5 seeds; weights + md5s"""
    me, cr = checked(); pins(); os.makedirs(OUT, exist_ok=True); R = dict(CR.RECIPE); torch.set_num_threads(4); P_ = M2.prof(); P = cg5.Pack(E.PACK, 0, 'train'); L, drop = RM.gather(P)
    nb, ns, nbt = bench_disjoint(L); nb == 0 or stop(f'TR2 (i) shares {nb} places with the bench'); idx = [i for i, l in enumerate(L) if l['set'] == 'TR2i']; print(f'release: {len(idx)} TR2 (i) letters, {ns} places, none of the bench\'s {nbt}', flush=True)
    D, HAS, ST, F, CL, RISE, BD, RISE_MR = gather_build(P, L, P_, lambda x: print(x, flush=True), which=idx); i = np.array(idx); place = np.array([L[j]['place'] for j in idx]); i = i[D['S'][i].reshape(len(i), -1).sum(1) >= MINS]; place = np.array([L[j]['place'] for j in i])
    for nm, b in (('NOPAINT', 'N1'), ('MR2', 'MR2')):
        f = f'{OUT}/CRITIC1_TR2I_{nm}.npz'; os.path.exists(f) and stop(f'{f} exists'); st = CR.train_final(D['REAL'][i], D[b][i], D['K'][i], D['S'][i], place, R)
        m = CR.save_states(f, st, dict(recipe=R, code=me, critic=cr, line=f'REAL vs {nm} (NEAR 1)', letters='TR2 (i) only', n=len(i), places=sorted(set(place.tolist())), crop=dict(size=CROP, layers=OFFS2.tolist(), norm='(log1p(x) - log1p(median papyrus of the window at z)) / 0.2', M='outline K', S='K dilated 8 px minus other labels (4 px) at the own site, in-window')))
        print(f'saved {f} md5 {m}', flush=True)
# ---------------------------------------------------------------- dry run: made-up input only
def made_up(seed, n_pl, per, ink):
    """made-up places (17 x 384 x 384), stroke outlines (2-3 thick segments), sites; ink(kind, X, K, rng) -> X edited. -> L-like list, volumes"""
    rng = np.random.default_rng(seed); prof = np.r_[np.full(9, 120.), np.linspace(110, 60, 4), np.full(4, 60.)]; Vs, L = [], []
    for pl in range(n_pl):
        sh = rng.normal(0, 1, (17, 384, 384)).astype(np.float32); cm = rng.normal(0, 1, (384, 384)).astype(np.float32); nz = np.stack([cv2.GaussianBlur(.6 * cm + .8 * x, (0, 0), 1.3) for x in sh]); nz /= nz.std()
        Vs.append(np.clip(np.rint(prof[:, None, None] * rng.uniform(.8, 1.2) * (1 + .15 * nz)), 0, 255).astype(np.uint8))
        for j in range(per):
            k = np.zeros((44, 44), np.uint8)
            for _ in range(rng.integers(2, 4)): p0, p1 = rng.integers(4, 40, 2), rng.integers(4, 40, 2); cv2.line(k, (int(p0[1]), int(p0[0])), (int(p1[1]), int(p1[0])), 1, int(rng.integers(6, 10)))
            k = k.astype(bool); ys, xs = np.nonzero(k); k = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            cy, cx = 30 + 90 * (j // 4), 20 + 90 * (j % 4); pos = [(cy, cx), (cy + 45, cx), (cy, cx + 45), (cy + 45, cx + 45)]; pos = [pos[q] for q in rng.permutation(4)]; own, near = pos[0], pos[1:]          # roles shuffled per letter: no fixed site geometry
            L.append(dict(w=pl, k=k, s=7.6, own=own, near=near, place=f'P{pl:02d}', set='TR2i' if pl % 2 else 'TRATIO', scroll='made-up', u=rng.uniform(.7, 1.3, 4), sd=rng.integers(1 << 30, size=4)))
    return Vs, L
def ink_kind(kind, X, K, u, sd):
    """made-up ink on a canvas: a multiplicative rise at s+1..s+4 of r = .35 u [.6, 1, .7, .3]; edge graded (K blurred sigma 2 px) or hard (K); patchiness: x (1 + a field), sigma 3 px, rms .6"""
    graded, patch = kind in ('REAL', 'TRUE', 'EDGE_ONLY'), kind in ('REAL', 'TRUE', 'PATCH_ONLY'); Kf = K.astype(np.float32); w = np.clip(cv2.GaussianBlur(Kf, (0, 0), 2.) * 1.3, 0, 1) if graded else Kf
    if patch: f = cv2.GaussianBlur(np.random.default_rng(sd).normal(0, 1, K.shape).astype(np.float32), (0, 0), 3.); f = np.clip(.6 * f / f.std(), -.9, 3); w = w * (1 + f)
    Y = X.copy()
    for j, z in enumerate(8 + np.arange(1, 5)): Y[z] = Y[z] * (1 + .35 * u * (.6, 1, .7, .3)[j] * w)
    return np.clip(np.rint(Y), 0, 255).astype(np.float32)
def dry(a):
    pins(); me = E.md5f(os.path.abspath(__file__)); print(f'realism2.py {me} + paircritic.py {E.md5f(CR.__file__)}: DRY RUN on made-up input only (2 seeds, disclosed)', flush=True); t0 = time.time(); ok = []; R = dict(CR.RECIPE, seeds=(0, 1)); torch.set_num_threads(4)
    # unit checks: crop geometry, skeleton, statistics on a made-up canvas
    k = np.zeros((30, 40), bool); k[10:20, 2:38] = True; g = geom(k); sk = g['sk']; okk = sk.sum() > 20 and (sk & ~g['K']).sum() == 0 and abs(np.argwhere(sk)[:, 0].mean() - (RM.M + 14.5)) < 1.5
    print(f'  skeleton of a 10 x 36 bar: {int(sk.sum())} px inside K, centred {okk}; region map codes {np.unique(g["regc"]).tolist()}; stroke codes {np.unique(g["strkc"]).tolist()}'); ok += [okk, set(np.unique(g['strkc']).tolist()) >= {0, 1, 3}]
    V = np.full((17, 200, 200), 100, np.uint8); X, ins = CR.crop_channels(V.astype(np.float32), 0, 0, 100, 100, 8 + OFFS2, np.full(17, np.log1p(100.)), 80, .2); ok.append(np.abs(X).max() == 0 and ins.all()); print(f'  crop of a flat window at its own median: all 0 {np.abs(X).max() == 0}')
    for nm_, ink_set, checks in (('PLANTED', ('REAL',), True), ('NO INK', (), False)):
        Vs, L = made_up(21 if checks else 22, 30, 12, None); n = len(L); D = {}; ST = {}; place = np.array([l['place'] for l in L]); sets = np.array([l['set'] for l in L])
        names = ('REAL', 'N1', 'N2', 'IDENTITY', 'UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE')
        for k_ in names: D[k_] = np.zeros((n, 12, CROP, CROP), np.float16)
        for k_ in ('K', 'S', 'SR'): D[k_] = np.zeros((n, CROP, CROP), bool)
        D['REG'] = np.zeros((n, CROP, CROP), np.int8); D['STK'] = np.zeros((n, CROP, CROP), np.int8); ST = {k_: np.full((n, len(STATS)), np.nan) for k_ in ('REAL', 'N1', 'N2', 'N23', 'NEAR', 'UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE')}
        for i, l in enumerate(L):
            V = Vs[l['w']]; cz = window_cz(V, np.ones(V.shape[1:], bool)); okr = np.ones(V.shape[1:], bool); lab = np.zeros(V.shape[1:], np.uint8)
            real = (lambda X, RG, l=l: ink_kind('REAL', X, RG['K'], l['u'][0], int(l['sd'][0]))) if checks else None
            arms = dict(IDENTITY=lambda X1, RG1, b1: (RM.render(X1, np.zeros_like(X1))[0], 0., None))
            for j, kd in enumerate(('UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE')): arms[kd] = (lambda X1, RG1, b1, kd=kd, l=l: (ink_kind(kd, X1, RG1['K'], l['u'][1], int(l['sd'][1])), 0., None))
            o = build_letter(V, cz, okr, lab, l['k'], l['s'], l['own'], l['near'], arms, real)
            for k_, v in o['crops'].items(): D[k_][i] = v
            for k_, v in o['stats'].items():
                if k_ in ST: ST[k_][i] = v
            D['K'][i], D['S'][i] = o['K'], o['S']; g = geom(l['k']); D['REG'][i], D['STK'][i] = g['regc'], g['strkc']
            if o['SR'] is not None: D['SR'][i] = o['SR']
        print(f'  made-up set {nm_}: {n} letters, 30 places; {time.time() - t0:.0f} s', flush=True); allm = np.ones(n, bool)
        lines = {'IDENTITY': ('IDENTITY', 'N1', 'S', allm), 'FLOOR NEAR': ('N2', 'N1', 'S', allm), 'FLOOR RING': ('REAL', 'N1', 'SR', D['SR'].reshape(n, -1).sum(1) >= MINS), 'NO PAINT': ('REAL', 'N1', 'S', allm)}
        if checks: lines.update({kd: ('REAL', kd, 'S', allm) for kd in ('UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE')})
        res = run_lines(D, place, lines, R, lambda x: print('  ' + x, flush=True))
        W = reading(res, place, dict(set=sets), {}, lambda x: print('    ' + x, flush=True), word_arms=('UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE') if checks else (), pairs=(('TRUE', 'UNIFORM'),) if checks else ())
        idok = W.get('identity_ok', False); c = {nm: accs(r['correct']) for nm, r in res.items()}
        if checks:
            hi = W['higher']; seen = {kd: W['est'][f'{kd} - higher floor'][1] > 0 for kd in ('UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE')}
            c1 = [W['gate'], idok, seen['UNIFORM'], seen['EDGE_ONLY'], seen['PATCH_ONLY'], not seen['TRUE'], W['words'].get('TRUE') == 'GAP CLOSED SHOWN']
            print(f'  PLANTED checks: gate {c1[0]}; IDENTITY at 50 % {c1[1]}; told from real beyond the higher floor: UNIFORM {c1[2]}, EDGE_ONLY {c1[3]}, PATCH_ONLY {c1[4]}; TRUE not {c1[5]}; TRUE GAP CLOSED SHOWN {c1[6]}', flush=True); ok += c1
            pm = lambda a_, j: (lambda v, o_: TR.est(v[o_][None], place[o_]) if o_.sum() >= 10 else (np.nan,) * 4)(ST['REAL'][:, j] - ST[a_][:, j], np.isfinite(ST['REAL'][:, j] - ST[a_][:, j]))
            ep, ee = pm('EDGE_ONLY', 0), [pm('PATCH_ONLY', j) for j in range(2, 10)]; ep2 = pm('PATCH_ONLY', 0); ee2 = [pm('EDGE_ONLY', j) for j in range(2, 10)]
            c2 = [ep[1] > 0, any(e[1] > 0 or e[2] < 0 for e in ee), ep2[1] <= 0 <= ep2[2]]
            print(f'  STATISTICS: PATCH logCV gap REAL - EDGE_ONLY {ep[0]:+.3f} [{ep[1]:+.3f}, {ep[2]:+.3f}] found {c2[0]}; EDGE gap REAL - PATCH_ONLY found in a bin {c2[1]} ('
                  + ', '.join(f'{e[0]:+.3f}' for e in ee) + f'); PATCH gap REAL - PATCH_ONLY {ep2[0]:+.3f} [{ep2[1]:+.3f}, {ep2[2]:+.3f}] includes 0 {c2[2]}; EDGE gaps REAL - EDGE_ONLY ' + ', '.join(f'{e[0]:+.3f}' for e in ee2), flush=True); ok += c2
            stat_lines(ST, place, dict(set=sets), ('N1', 'UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY', 'TRUE'), lambda x: print('  ' + x[:600], flush=True))
            for nm in ('UNIFORM', 'EDGE_ONLY', 'PATCH_ONLY'): m0, mo = occlusion(res[nm], D['REAL'], D[nm], D['K'], D['S'], D['REG'], D['STK'], R); occ_lines(nm, m0, mo, place, dict(set=sets), lambda x: print('  ' + x, flush=True))
            pn = CR.perm_null(D['REAL'], D['N1'], D['K'], D['S'], place, R, 2, 100); print(f'  permutation null (2 permutations): {pn.round(3).tolist()}', flush=True); ok.append(bool(np.all(np.abs(pn - .5) < .08)))
        else:
            c2 = [not W['gate'], idok, all(W['est'][f'acc {fl}'][1] <= .5 <= W['est'][f'acc {fl}'][2] for fl in ('FLOOR NEAR', 'FLOOR RING')), W['est']['acc NO PAINT'][1] <= .5 <= W['est']['acc NO PAINT'][2]]
            print(f'  NO-INK checks: meter blind {c2[0]}; IDENTITY 50 % {c2[1]}; floors at 50 % {c2[2]}; NO PAINT at 50 % {c2[3]}', flush=True); ok += c2
    # the critic API: save / load / score round trip
    st = res['NO PAINT']['states'][(0, 0)]; f = f'{OUT}/dry_states.npz'; os.makedirs(OUT, exist_ok=True); m = CR.save_states(f, [st], dict(t='dry')); S2, _ = CR.load_states(f); x = D['REAL'][:20].astype(np.float32)
    rt = np.array_equal(CR.score([st], x, D['K'][:20], D['S'][:20]), CR.score(S2, x, D['K'][:20], D['S'][:20])); print(f'  critic save / load / score round trip exact {rt} (md5 {m})'); ok.append(rt); os.remove(f)
    print(f'DRY RUN {"PASSED" if all(ok) else "FAILED"} ({sum(ok)} of {len(ok)} checks); {time.time() - t0:.0f} s; peak {YC.foot()}', flush=True); all(ok) or sys.exit(1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'run', 'release']); a = p.parse_args(); dict(dry=dry, run=run, release=release)[a.cmd](a)
