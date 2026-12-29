"""lab bench REAL-INK TEXTURE RATIO (PF0_TRATIO.md; the test rules be6e27c9 section 2 a-i). No reader. For EDIT-FREE's fold-0 faint letters:
g*(letter) = rms of h = x - G1.2 x (tplant.fine, the plants' operator) over the letter's CORE (outline eroded 4 px) at the surface layers round(s) +- 3,
against the same core shape at its NEAR sites. Deciding, as the test rules section 4: l = log rms(letter core) - mean over NEAR sites of log rms(NEAR core);
placebo null check p = log rms(N1) - mean log rms(N2, N3) (if its 99 % interval excludes 0, every word is tagged NEAR SITES DIFFER); the filed d and pooled g* printed beside.
Words on l (read_mix.est's weighting and resampling at 99 %): REAL DAMPING SHOWN / RAISED TEXTURE SHOWN / NO DAMPING SHOWN (+-5 % measured) / OPEN.
Printed: whole outline, edge band, bare ring, by layer, EDIT-FREE's bands on the core; bridges: (i) EDIT-FREE's TEX_FINE / TEX_MID reproduced (else STOP),
(ii) the plants' LETTER curve (TPLANT_LINES d73dd3d2) read at g*, (iii) today's paints MX / MS painted onto N1, measured the same way.
Commands: dry (made-up input only) | run (the one reading; prints the lines). CPU, nice 17, <= 4 threads."""
import argparse, json, os, re, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/efree', f'{LB}/tplant', f'{LB}/halo']
import efree as E, tplant as T, numpy as np, cv2
cg5, YC = E.cg5, E.YC; EF = f'{LB}/efree/out'; PROPS_MD5 = 'e2f4ae182b7b6586a7fab3e7e3a6d973'; LINES, LINES_MD5 = f'{LB}/tplant/TPLANT_LINES.txt', 'd73dd3d20904581e68a6742c249005d1'
R133, R133_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', 'be6e27c98745c01b0181dcb4ce8cb1bc'
R_PF0, R_PF0_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', 'f412a4fcd96a5b0c0254afa74768b1cd'      # the test rules on PF0_TRATIO
TP_ITEMS, TP_ITEMS_MD5 = f'{LB}/tplant/out/TP_ITEMS.npz', 'fa549180407440db1e968c5bf618d5d0'
CHECKED = f'{HERE}/CHECKED_EXT2_TRATIO.txt'; REACH_MD5, TPLANT_MD5 = '753ed922a02774617cd59b3a38fdb0ff', '9761afdeadfb33f76b59c6930f0b626a'
ERODE, EDGE, RING, BAND, MINPX, LO, HI = 4, 2, (2, 20), 3, 20, np.log(.95), np.log(1.05)
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    E.pins(); E.md5f(f'{EF}/EF_PROPS.npz') == PROPS_MD5 or stop('other EDIT-FREE properties'); E.md5f(LINES) == LINES_MD5 or stop('TPLANT_LINES is not d73dd3d2')
    E.md5f(T.__file__) == TPLANT_MD5 or stop('tplant.py is not 9761afde'); E.md5f(f'{LB}/efree/reach.py') == REACH_MD5 or stop('reach.py is not 753ed922'); E.md5f(TP_ITEMS) == TP_ITEMS_MD5 or stop('TP_ITEMS is not fa549180')
def not_h1(z, P):
    """H1A / H1B by name: fold 1's 'train' windows of cells 1A and 1B (window names only, no CT); no letter may sit in one"""
    SP = json.load(open(E.SPLIT)); h1 = set(SP['cells']['1A']['train']) | set(SP['cells']['1B']['train']); nm = {P.names[int(w)] for w in set(z['w'].tolist())}
    (nm & h1) and stop(f'{len(nm & h1)} letter windows are H1A / H1B windows'); return len(nm), len(h1)
def filed():
    E.md5f(R133) == R133_MD5 or stop('the test rules is not be6e27c9')
    os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5 or stop('the test rules is not f412a4fc')
# ---------------------------------------------------------------- regions and the measure
_MK = {}
def masks(k, m=28):
    """the region masks on the UNCLIPPED canvas (box + m), from k alone, so every site gets the same shape translated: CORE, K, EDGE (|signed distance| <= 2), RING (2-20 px outside)"""
    key = (k.shape, k.tobytes(), m)
    if key not in _MK:
        Kf = np.zeros((k.shape[0] + 2 * m, k.shape[1] + 2 * m), bool); Kf[m:m + k.shape[0], m:m + k.shape[1]] = k
        din = cv2.distanceTransform(np.pad(Kf, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~Kf).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _MK.clear(); _MK[key] = dict(CORE=din > ERODE, K=Kf, EDGE=(Kf & (din <= EDGE)) | (~Kf & (dout <= EDGE)), RING=~Kf & (dout > RING[0]) & (dout <= RING[1]))
    return _MK[key]
def regions(k, p, H, m=28):
    """canvas (box + m, window-clipped): slices, the masks cropped to it, and whether the CORE or K lost px at the window edge (such a site is not the same shape: callers drop it)"""
    F = masks(k, m); oy, ox = p[0] - m, p[1] - m; y0, x0 = max(0, oy), max(0, ox); y1, x1 = min(H, oy + F['K'].shape[0]), min(H, ox + F['K'].shape[1])
    RG = {nm: R[y0 - oy:y1 - oy, x0 - ox:x1 - ox] for nm, R in F.items()}; cut = RG['CORE'].sum() != F['CORE'].sum() or RG['K'].sum() != F['K'].sum()
    return (y0, y1, x0, x1), RG, cut
def band_layers(s): r = int(round(s)); z = np.arange(max(0, r - BAND), min(17, r + BAND + 1)); return z, len(z) < 2 * BAND + 1
def ms_site(X, R, z, h=None):
    """mean squares of h (per layer, (17,)) over region R; and EDIT-FREE's three bands' mean squares over R at layers z"""
    h = T.fine(X) if h is None else h; per = (h[:, R] ** 2).mean(1)
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), E.S63) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), E.S25) for x in X]); bd = (X - g1, g1 - g2, g2 - g2.mean((1, 2), keepdims=True))
    return per, np.array([(b[z][:, R] ** 2).mean() for b in bd])
def site(V, p, k, s, extra=None):
    """per region: (per-layer ms (17,), band-layer pooled ms, EDIT-FREE band ms (3,)); px counts. extra(X, sl) -> an edited X (bridges)"""
    H = V.shape[1]; (y0, y1, x0, x1), RG, _ = regions(k, p, H); X = np.asarray(V[:, y0:y1, x0:x1], np.float32)
    if extra is not None: X = extra(X, (y0, x0))
    z, cut = band_layers(s); h = T.fine(X); out = {}
    for nm, R in RG.items():
        if R.sum() < MINPX: out[nm] = None; continue
        per, eb = ms_site(X, R, z, h); out[nm] = (per, float(per[z].mean()), eb)
    return out, cut, (y0, x0), RG
def ok_ring(P, w):
    lab = np.asarray(P.lab[w]); oth = cv2.dilate((lab > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool); vz = (np.asarray(P.sv[w]) == 0).mean(0)
    return np.asarray(P.pap[w]).astype(bool) & ~oth & (vz < .01)
# ---------------------------------------------------------------- statistics (read_mix.est cd485b4b, copied; percentiles as a parameter)
def est(val, place, nb=4000, pc=(.5, 99.5)):
    pl, g = np.unique(place, return_inverse=True); rng = np.random.default_rng(59); f = lambda V, wp: (lambda pv: (np.sqrt(np.bincount(g, minlength=len(pl))) * wp * pv).sum() / (np.sqrt(np.bincount(g, minlength=len(pl))) * wp).sum())(np.bincount(g, V, len(pl)) / np.maximum(np.bincount(g, minlength=len(pl)), 1))
    v = f(np.nanmean(val, 0), np.ones(len(pl))); B = [f(np.nanmean(val[rng.integers(0, len(val), len(val))], 0), np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl))) for _ in range(nb)]; lo, hi = np.percentile(B, pc); return float(v), float(lo), float(hi), len(pl)
def word(e):
    v, lo, hi, _ = e
    if hi < 0 and np.exp(v) <= .95: return 'REAL DAMPING SHOWN'
    if lo > 0 and np.exp(v) >= 1.05: return 'RAISED TEXTURE SHOWN'
    if lo >= LO and hi <= HI: return 'NO DAMPING SHOWN'
    return 'OPEN'
def curves():
    """the plants' LETTER - BARE point estimates (source places), cells 0 and 1, parsed from TPLANT_LINES; 0 at g = 1"""
    t = open(LINES).read(); c0 = [(float(g), float(v)) for g, v in re.findall(r'^  g (\d\.\d\d): LETTER - BARE: source places ([+-]\d\.\d+)', t, re.M)]
    c1 = [(float(g), float(v)) for g, v in re.findall(r'^    g (\d\.\d\d): LETTER - BARE ([+-]\d\.\d+)', t, re.M)]; len(c0) == 6 and len(c1) == 6 or stop('TPLANT_LINES not parsed (12 numbers)')
    return {c: (np.array(sorted([g for g, _ in L] + [1.])), np.array([v for _, v in sorted(L + [(1., 0.)])])) for c, L in ((0, c0), (1, c1))}
def nominal(g, cal):
    """a MEASURED ratio mapped to the plants' nominal dose through the calibration"""
    if cal is None: return 'calibration not monotone'
    gn, ge = cal; return 'beyond the plants\' doses' if not (ge.min() <= g <= ge.max()) else f'{np.interp(g, ge, gn):.2f}'
def at_curve(C, g, cal):
    """the plants' curve read at a MEASURED ratio g: mapped to the nominal dose through the calibration (measured g_eff per nominal dose, monotone), then interpolated"""
    if cal is None: return 'calibration not monotone'
    gn, ge = cal
    if not (ge.min() <= g <= ge.max()): return 'beyond the plants\' doses'
    return f'{np.interp(np.interp(g, ge, gn), *C):+.4f} (nominal g {np.interp(g, ge, gn):.2f})'
def calibrate(P):
    """reader-free: on TPLANT's 200 bare hosts (TP_ITEMS fa549180), the measured ratio rms(h) on the outline's CORE at the host's band layers, LETTER g vs BARE, rendered
    exactly as scored (tplant.versions) -> (nominal doses incl. 1, geometric-mean g_eff, 10-90 % spread over hosts, hosts used, hosts with the band cut, monotone)"""
    zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=EF))); R = {g: [] for g in T.DOSES}; ncut = 0
    for h in H_:
        V = P.sv[h['hw']]; k = K[h['q']]; ev, _, _ = T.versions(V, h, k); (y0, y1, x0, x1), RG, ct = regions(k, h['at'], V.shape[1]); X = np.asarray(V[:, y0:y1, x0:x1], np.float32); zb, _ = band_layers(h['s'])
        if ct or RG['CORE'].sum() < MINPX: continue
        ncut += band_layers(h['s'])[1]; b = (T.fine(X)[zb][:, RG['CORE']] ** 2).mean()
        for g in T.DOSES:
            Xg = X.copy(); wy, wx, val = ev[f'LETTER_{g:.2f}']; m = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); Xg[:, wy[m] - y0, wx[m] - x0] = val[:, m]
            R[g].append(.5 * np.log((T.fine(Xg)[zb][:, RG['CORE']] ** 2).mean() / b))
    gn = np.array(sorted(list(T.DOSES) + [1.])); ge = np.array([1. if g == 1 else float(np.exp(np.mean(R[g]))) for g in gn])
    sp = {g: np.percentile(np.exp(R[g]), [10, 90]) for g in T.DOSES}; return gn, ge, sp, len(R[T.DOSES[0]]), ncut, bool(np.all(np.diff(ge) > 0))
# ---------------------------------------------------------------- the one run
def run(a):
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_TRATIO.txt does not name this code {me}'); filed(); pins(); px = E.A.frozen()[1]; P = cg5.Pack(E.PACK, 0, 'train'); z, K = E.load_props(type('A', (), dict(out=EF))); n = len(K); t0 = time.time()
    set(z['scroll'].tolist()) <= {'PHerc0139', 'PHerc0814'} or stop('a letter outside 0139 / 0814'); nh = not_h1(z, P)
    gn, ge, sp, ncal, ncut, mono = calibrate(P); cal = (gn, ge) if mono else None
    print(f'CALIBRATION (reader-free, before any word; TPLANT\'s {ncal} hosts, {ncut} with the band cut at the volume edge): the plants\' nominal dose g -> the measured ratio on the CORE, geometric mean [10-90 % over hosts]: '
          + ', '.join(f'{a_:.2f} -> {b_:.3f}' + (f' [{sp[a_][0]:.3f}, {sp[a_][1]:.3f}]' if a_ != 1 else '') for a_, b_ in zip(gn, ge)) + ('' if mono else '; calibration not monotone (bridge (ii) prints only that)'), flush=True)
    import items3, diag_ct as Q1, reach as RC; q0 = Q1.lean(np.load(f'{os.environ["LE_DIALS"]}/unit.npy'))[0]; I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; kl = T.kl_law()
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)])))
    REG = ('CORE', 'K', 'EDGE'); G = {r: np.full(n, np.nan) for r in REG}; GP = {r: np.full(n, np.nan) for r in REG}; LR = {r: np.full((n, 4), np.nan) for r in REG}; RINGG = np.full(n, np.nan); LAY = np.full((n, 17), np.nan); EB = np.full((n, 3), np.nan)
    TEX = np.full((n, 2), np.nan); PAINT = np.full((n, 2), np.nan); CUT = np.zeros(n, bool); drop = dict(own_cut=0, near_cut=0, no_core=0, no_near=0, no_placebo=0, no_ring=0, no_item=0)
    for w in sorted(set(z['w'].tolist())):
        V = P.sv[w]; st = px.norm_stats(D_, [P.names[w]], {})[0]; okr = ok_ring(P, w)
        for q in np.flatnonzero(z['w'] == w):
            k = K[q]; s = float(z['surf'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; sc = str(z['scroll'][q])
            # bridge (i): EDIT-FREE's TEX_FINE / TEX_MID with efree.site_feats itself (band energies do not depend on s or iqr)
            lf = E.site_feats(V, tuple(z['own'][q]), k, s, 1.)[1]; nf = [E.site_feats(V, p, k, s, 1.)[1] for p in near]
            if nf: TEX[q] = np.log(lf.sum(1) / np.mean(nf, 0).sum(1))[:2]
            if regions(k, tuple(int(v) for v in z['own'][q]), V.shape[1])[2]: drop['own_cut'] += 1; continue
            nn = len(near); near = [p for p in near if not regions(k, p, V.shape[1])[2]]; drop['near_cut'] += nn - len(near)      # NEAR sites cut at the window edge are not the same shape: dropped, order kept
            if not near: drop['no_near'] += 1; continue
            L_, cut, (ly, lx), RGL = site(V, tuple(z['own'][q]), k, s); CUT[q] = cut; NS = [site(V, p, k, s)[0] for p in near]; zb, _ = band_layers(s)
            if L_['CORE'] is None: drop['no_core'] += 1; continue
            for r in REG:
                if L_[r] is None or any(x_[r] is None for x_ in NS): continue
                LR[r][q, :1 + len(NS)] = [.5 * np.log(L_[r][1])] + [.5 * np.log(x_[r][1]) for x_ in NS]      # each site's own log rms over its own core (same px) at the band layers
                G[r][q] = .5 * (np.log(L_[r][1]) - np.log(np.mean([x_[r][1] for x_ in NS])))
                if len(NS) >= 2: GP[r][q] = .5 * (np.log(NS[0][r][1]) - np.log(np.mean([x_[r][1] for x_ in NS[1:]])))
            if len(NS) < 2: drop['no_placebo'] += 1
            if any(x_['CORE'] is None for x_ in NS): stop('a NEAR core is None although the letter\'s is not (same shape)')
            nm_ = np.mean([x_['CORE'][0] for x_ in NS], 0); LAY[q] = np.roll(np.pad(.5 * np.log(L_['CORE'][0] / nm_), 8, constant_values=np.nan), 8 - int(round(s)))[8:25]
            EB[q] = .5 * np.log(L_['CORE'][2] / np.mean([x_['CORE'][2] for x_ in NS], 0))
            Rg = RGL['RING'] & okr[ly:ly + RGL['RING'].shape[0], lx:lx + RGL['RING'].shape[1]]
            if Rg.sum() >= MINPX: X_ = np.asarray(V[:, ly:ly + Rg.shape[0], lx:lx + Rg.shape[1]], np.float32); h_ = T.fine(X_); RINGG[q] = .5 * (np.log((h_[zb][:, RGL['CORE']] ** 2).mean()) - np.log((h_[zb][:, Rg] ** 2).mean()))
            else: drop['no_ring'] += 1
            # bridge (iii): today's paints on bare N1 (the letter's own 0A item; box on box as REACH; one seeded depth-law draw), against N2, N3, minus N1 as it is
            if int(z['item'][q]) < 0 or len(NS) < 2: drop['no_item'] += int(z['item'][q]) < 0; continue
            r_ = I[int(z['item'][q])]; Kt, Mt = items3.masks(P, r_); int(r_[3]) == w or stop('paint item in another window'); e = E.paint_of((q0, Mt), int(z['item'][q]), st[1], sc, Kt)
            dk = int(np.random.default_rng([8861, int(q)]).choice(19, p=kl[sc])) - 9; ek = E.mv(e, dk); ty, tx = np.nonzero(Kt); p1 = near[0]
            for j, mode in enumerate(('MX', 'MS')):
                def paint(X, o, ek=ek, mode=mode):
                    ya, xa = p1[0] - ty.min() - o[0], p1[1] - tx.min() - o[1]; ee = ek if mode == 'MX' else RC.warp(ek, RC.height(RC.tile(V, o[0] + ya, o[1] + xa)), Mt)
                    return np.clip(np.rint(X + RC.put(ee, X.shape[1:], ya, xa)), 0, 255).astype(np.float32)
                Pn = site(V, p1, k, s, paint)[0]
                if Pn['CORE'] is not None: PAINT[q, j] = .5 * (np.log(Pn['CORE'][1]) - np.log(NS[0]['CORE'][1]))
    # bridge (i): STOP unless EDIT-FREE is reproduced
    pi = [list(z['props']).index(x) for x in ('TEX_FINE', 'TEX_MID')]; ref = np.array(z['X'][:, pi], float); okb = np.isfinite(ref).all(1); dif = float(np.nanmax(np.abs(TEX[okb] - ref[okb])))
    mtxt = f'{np.nanmean(TEX[:, 0]):+.3f} / {np.nanmean(TEX[:, 1]):+.3f}'; print(f'BRIDGE (i): EDIT-FREE TEX_FINE / TEX_MID recomputed on {okb.sum()} letters: largest |difference| {dif:.2e} (must be < 1e-6); means {mtxt} (EDIT-FREE printed +.004 / +.002)', flush=True)
    (dif < 1e-6 and mtxt == '+0.004 / +0.002') or stop('EDIT-FREE not reproduced: audit before any line')
    place, scroll = z['place'], z['scroll']; C = curves(); d = G['CORE'] - GP['CORE']      # d: the filed statistic, printed beside
    ELL = {r: LR[r][:, 0] - np.nanmean(LR[r][:, 1:], 1) for r in REG}; PLC = {r: LR[r][:, 1] - np.nanmean(LR[r][:, 2:], 1) for r in REG}      # the test rules: l and the placebo p (nanmean over the sites a letter has; p needs >= 2)
    ell = ELL['CORE']; ok = np.isfinite(ell); e = est(ell[ok][None], place[ok]); okp = np.isfinite(PLC['CORE']); ep = est(PLC['CORE'][okp][None], place[okp]); differ = ep[1] > 0 or ep[2] < 0
    tag = ' [NEAR SITES DIFFER: the judge rules on the reading]' if differ else ''; wd = word(e) + tag; drop['l_not_finite_total'] = int((~ok).sum()); drop['p_not_finite_total'] = int((~okp).sum())
    nm3 = lambda v: ', '.join(nominal(np.exp(x), cal) for x in v)
    print(f'REAL-INK TEXTURE RATIO (fileds (133), (135); no reader): {ok.sum()} of {n} EDIT-FREE fold-0 faint letters, {len(set(place[ok]))} places; h = x - G1.2 x (the plants\' operator), layers round(s) +- 3 '
          f'({CUT.sum()} letters with the band cut at the volume edge); letter windows {nh[0]}, none in H1A / H1B ({nh[1]} windows); CORE = outline eroded {ERODE} px; reference = the same core px at each NEAR site, each site its own log rms (filed (135)); read_mix.est weighting, places resampled, 99 % two-sided; left out {drop}')
    print(f'  NULL CHECK, the placebo p = log rms(N1) - mean log rms(N2, N3), CORE: {ep[0]:+.4f} [{ep[1]:+.4f}, {ep[2]:+.4f}] ({ep[3]} places, {okp.sum()} letters) -> ' + ('its 99 % interval EXCLUDES 0: NEAR SITES DIFFER' if differ else 'its 99 % interval includes 0'))
    print(f'  DECIDING: l = log rms(letter CORE) - mean over NEAR sites of log rms(NEAR CORE): {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] ({e[3]} places) -> measured ratio exp(l) {np.exp(e[0]):.3f} [{np.exp(e[1]):.3f}, {np.exp(e[2]):.3f}] '
          f'(nominal dose {nm3(e[:3])}) -> {wd}')
    for j in (1, 2, 3):
        x_ = LR['CORE'][:, 0] - LR['CORE'][:, j]; o = np.isfinite(x_); ee = est(x_[o][None], place[o]); print(f'  beside, no word: l against NEAR {j} alone: {ee[0]:+.4f} [{ee[1]:+.4f}, {ee[2]:+.4f}] -> ratio {np.exp(ee[0]):.3f} ({o.sum()} letters)')
    for nm_, x_ in (('the filed d = log g*(letter) - log g*(placebo), pooled', d), ('log g*(letter) alone, pooled (filed)', G['CORE']), ('log g*(placebo) alone, pooled (filed)', GP['CORE']), ('l on the whole outline K', ELL['K']), ('l on the edge band (+-2 px)', ELL['EDGE']),
                    ('letter CORE vs its own bare ring (2-20 px from the stroke; papyrus at least 4 px from any label, so in effect about 4-20 px)', RINGG)):
        o = np.isfinite(x_); ee = est(x_[o][None], place[o]); print(f'  beside, no word: {nm_}: {ee[0]:+.4f} [{ee[1]:+.4f}, {ee[2]:+.4f}] -> ratio {np.exp(ee[0]):.3f} ({o.sum()} letters)')
    print('  beside: log ratio letter / NEAR on the CORE by layer, s-8 .. s+8 (mean over letters): ' + ', '.join(f'{v:+.3f}' for v in np.nanmean(LAY, 0)))
    print('  beside: EDIT-FREE\'s bands on the CORE at the band layers, log rms ratio letter / NEAR (FINE, MIDDLE, COARSE): ' + ', '.join(f'{v:+.4f}' for v in np.nanmean(EB, 0)))
    for sc in sorted(set(scroll)):
        o = ok & (scroll == sc); ee = est(ell[o][None], place[o]); print(f'  per scroll, no word: {sc}: l {ee[0]:+.4f} [{ee[1]:+.4f}, {ee[2]:+.4f}] ({ee[3]} places, {o.sum()} letters); share of letters with l < 0: {np.mean(ell[o] < 0):.0%}')
    gs = [np.exp(e[0]), np.exp(e[1]), np.exp(e[2])]; od = np.isfinite(d); gd = np.exp(est(d[od][None], place[od])[0])
    print(f'  BRIDGE (ii), the plants\' LETTER - BARE curve (TPLANT_LINES d73dd3d2, source places, linear in nominal g, through the calibration) read at exp(l) {gs[0]:.3f} [{gs[1]:.3f}, {gs[2]:.3f}]: cell 0 ' + ' ['.join([at_curve(C[0], gs[0], cal), ', '.join(at_curve(C[0], g, cal) for g in gs[1:])]) + ']'
          + '; cell 1 ' + ' ['.join([at_curve(C[1], gs[0], cal), ', '.join(at_curve(C[1], g, cal) for g in gs[1:])]) + f']; at the filed exp(d) {gd:.3f}: cell 0 {at_curve(C[0], gd, cal)}, cell 1 {at_curve(C[1], gd, cal)}; beside real INTACT +.025 [+.006, +.044] (EDIT-FREE). '
          'It assumes real ink damps the whole outline as the plants\' edit did; it only sizes, no word uses it')
    for j, mode in enumerate(('MX', 'MS')):
        o = np.isfinite(PAINT[:, j]); ee = est(PAINT[o, j][None], place[o]); print(f'  BRIDGE (iii), printed only: today\'s paint {mode} on bare N1, log g*(painted N1) - log g*(N1): {ee[0]:+.4f} [{ee[1]:+.4f}, {ee[2]:+.4f}] -> ratio {np.exp(ee[0]):.3f} ({o.sum()} letters)')
    print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. The CT only: a word says what real ink\'s surface detail in this band is against nearby bare papyrus, not that the readers use it.', flush=True)
    os.makedirs(f'{HERE}/out', exist_ok=True); np.savez(f'{HERE}/out/TRATIO.npz', ell=ell, plc=PLC['CORE'], lr=np.stack([LR[r] for r in REG]), d=d, G=np.stack([G[r] for r in REG]), GP=np.stack([GP[r] for r in REG]), ring=RINGG, lay=LAY, eb=EB, tex=TEX, paint=PAINT, cut=CUT, meta=json.dumps(dict(code=me, drop=drop, cal=[gn.tolist(), ge.tolist()], mono=mono, words=wd)))
# ---------------------------------------------------------------- dry run: made-up input only
def dry(a):
    pins(); z0, _ = E.load_props(type('A', (), dict(out=EF))); nh = not_h1(z0, cg5.Pack(E.PACK, 0, 'train')); print(f'EF_PROPS letters sit in {nh[0]} windows, none of H1A / H1B\'s {nh[1]} (names only)')
    px = E.A.frozen()[1]; P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); yy, xx = np.mgrid[:60, :50]; k = (np.abs(yy - 30) < 8) | (np.abs(xx - 25) < 8)   # a thick made-up cross
    for wn in dict.fromkeys(str(x) for x in J['w']):
        w = P.names.index(wn); ok = px.allow_of(P.t[w], P.pap[w]); sites = [(y, x) for y in range(96, 820, 24) for x in range(96, 820, 24) if ok[y - 40:y + 100, x - 40:x + 90].all()][:4]
        if len(sites) == 4: break
    len(sites) == 4 or stop('no 4 bare made-up sites'); V = P.sv[w]; s = 8.; print(f'code {E.md5f(os.path.abspath(__file__))}; made-up thick cross on bare papyrus of {wn} (1A training), 4 made-up sites')
    base = site(V, sites[0], k, s)[0]; err, recs, ells = [], [], []; NS = [site(V, p, k, s)[0] for p in sites[1:]]; lrn = [.5 * np.log(x_['CORE'][1]) for x_ in NS]
    for g in (.70, 1.00, 1.30):
        def plant(X, o, g=g):
            Kc = np.zeros(X.shape[1:], bool); Kc[sites[0][0] - o[0]:sites[0][0] - o[0] + k.shape[0], sites[0][1] - o[1]:sites[0][1] - o[1] + k.shape[1]] = k; zb, _ = band_layers(s); zz = np.zeros(17); zz[zb] = 1
            return np.clip(np.rint(X + (g - 1) * zz[:, None, None] * Kc[None] * T.fine(X)), 0, 255).astype(np.float32)
        pl = site(V, sites[0], k, s, plant)[0]; rec = float(np.sqrt(pl['CORE'][1] / base['CORE'][1]))
        Xw = np.asarray(V, np.float32).copy(); (y0, y1, x0, x1), RG, _ = regions(k, sites[0], V.shape[1]); Xw[:, y0:y1, x0:x1] = plant(Xw[:, y0:y1, x0:x1], (y0, x0)); zb, _ = band_layers(s)     # independent: h over the whole window
        hw0 = np.stack([x - cv2.GaussianBlur(x, (0, 0), 1.2) for x in np.asarray(V, np.float32)]); hw1 = np.stack([x - cv2.GaussianBlur(x, (0, 0), 1.2) for x in Xw]); Rw = np.zeros(V.shape[1:], bool); Rw[y0:y1, x0:x1] = RG['CORE']
        ind = float(np.sqrt((hw1[zb][:, Rw] ** 2).mean() / (hw0[zb][:, Rw] ** 2).mean())); err.append(abs(rec - ind)); recs.append(rec); ells.append(.5 * np.log(pl['CORE'][1]) - np.mean(lrn))
        print(f'  planted nominal g {g:.2f} on the outline: measured on the CORE {rec:.4f} (independent whole-window computation {ind:.4f}); on K {np.sqrt(pl["K"][1] / base["K"][1]):.3f}; l against sites 2-4 {ells[-1]:+.4f}')
    lsh = [x - ells[1] for x in ells]; print(f'  l(g) - l(1) {lsh[0]:+.4f}, {lsh[2]:+.4f} equals log(measured) {np.log(recs[0]):+.4f}, {np.log(recs[2]):+.4f}: {max(abs(lsh[0] - np.log(recs[0])), abs(lsh[2] - np.log(recs[2]))) < 1e-9}')
    plc = lrn[0] - np.mean(lrn[1:]); plp = .5 * (np.log(NS[0]['CORE'][1]) - np.log(np.mean([x_['CORE'][1] for x_ in NS[1:]]))); C = curves(); cal = (np.array([.5, 1., 1.5]), np.array([.775, 1., 1.225]))      # a made-up calibration, for the parser check only
    rs = np.random.default_rng(7).normal(0, .1, (20000, 4)); lm = (rs[:, 0] - rs[:, 1:].mean(1)).mean(); pm = (rs[:, 0] - .5 * np.log(np.exp(2 * rs[:, 1:]).mean(1))).mean()
    print(f'  made-up null (20000 letters, 4 alike sites, sd .1 in log rms): mean l {lm:+.4f}; the filed pooled log g* {pm:+.4f} (the Jensen bias toward damping that (135) removes)')
    print(f'  bare placebo through l (made-up site 2 vs sites 3, 4): p {plc:+.3f}; the filed pooled log g* {plp:+.3f} (printed only); curves parsed: cell 0 {C[0][1].round(4).tolist()}, cell 1 {C[1][1].round(4).tolist()}; a made-up calibration (.5 -> .775, 1.5 -> 1.225), read at measured .874: cell 0 {at_curve(C[0], .874, cal)}, cell 1 {at_curve(C[1], .874, cal)}')
    e = est(np.random.default_rng(1).normal(-.1, .05, (1, 40)), np.repeat(np.arange(8), 5)); print(f'  est at 99 % on made-up d (-.1, sd .05, 8 places): {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}] -> {word(e)}; words of made-up intervals: ' + ', '.join(f'{v}: {word(v)}' for v in ((-.1, -.15, -.06, 8), (.1, .06, .15, 8), (0., -.03, .03, 8), (-.02, -.08, .04, 8))))
    print(f'  effective slope of the measured ratio per nominal dose: {(recs[2] - recs[0]) / .6:.3f} (the plants\' g is NOT the measured h-ratio: h = x - G1.2 x is not idempotent; hence the calibration in run); peak {YC.foot()}')
    a_ = regions(k, (V.shape[1] - 30, V.shape[1] - 30), V.shape[1]); b_ = regions(k, sites[1], V.shape[1]); print(f'  regions: a site whose box runs 30 px past the window corner is cut: {a_[2]} (CORE {a_[1]["CORE"].sum()} of {b_[1]["CORE"].sum()} px); an inner site: {b_[2]}; the inner CORE equals masks(k) translated: {np.array_equal(b_[1]["CORE"], masks(k)["CORE"])}')
    (a_[2] and not b_[2] and np.array_equal(b_[1]['CORE'], masks(k)['CORE'])) or stop('regions: the translated-shape check failed')
    print(f'  nominal() at measured .874 through the made-up calibration: {nominal(.874, cal)}; with no monotone calibration: {nominal(.874, None)} / {at_curve(C[0], .874, None)}')
    (abs(lm) < .003 and pm < -.003 and max(abs(lsh[0] - np.log(recs[0])), abs(lsh[2] - np.log(recs[2]))) < 1e-9) or stop('l failed its made-up checks')
    (max(err) < 1e-3 and recs[0] < 1 < recs[2] and abs(recs[1] - 1) < 1e-9) or stop('the measure disagrees with the independent computation, or is not monotone')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'run']); a = p.parse_args(); dict(dry=dry, run=run)[a.cmd](a)
