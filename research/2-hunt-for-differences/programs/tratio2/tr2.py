"""
The measure is TRATIO's, imported from tratio.py decf15d2 (pinned): h = x - G1.2 x per layer (tplant.fine) on the letter's CORE (outline eroded 4 px), the same core px at each
NEAR site, each site its own log rms ((135)); l = log rms(letter) - mean over NEAR sites of log rms; placebo p = log rms(N1) - mean log rms(N2, N3). Every line, by-layer lines
included, is in this form (mean of per-site log rms), never pooled mean squares.
(i) LAYERS, run FIRST: teacher-faint letters of cell 0B's TRAIN windows (fold 0's other half: fold 1's training side is all H1A / H1B), no window or place of TRATIO's letters.
    DECIDING: l4 on the pooled layers round(s)+1 .. round(s)+4 (all four inside the volume); placebo p4 at the same layers is the null check.
(ii) STRENGTH, run SECOND: both halves of fold 0's training side (cell 0B's TEST and TRAIN windows), every teacher bin; groups = teacher bins (median teacher value vs px.CUTS 208 / 226).
    DECIDING ((140) Q6): D = within-place mean l(NON-FAINT: mid + strong) - mean l(FAINT) at the band layers round(s) +- 3, places with both; power printed first.
    Beside: STRONG - FAINT, MIDDLE - FAINT, the within-place trend over the three bins, b / bs tertile forms, brightness-normalised, by layer.
Saturation guard ((140) 2): every word is re-read without letters whose own or any NEAR core has > 1 % voxels at 255 in the deciding layers; a changed word is tagged SATURATION-SENSITIVE.
Commands: select WHICH (i | iiall: letters, surfaces, b, bs; no h measured) | dry (made-up input only) | power (no h) | run1 | run2 (the one reading of each).
CPU: nice 17, <= 4 threads; no launch-time taskpolicy -b."""
import argparse, json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [f'{LB}/tratio']
import tratio as TR
E, T, np, cv2, cg5, YC = TR.E, TR.T, TR.np, TR.cv2, TR.cg5, TR.YC
PRE = 'LABS/checks/work/deliver_v8/preregs'
R138, R138_MD5 = f'{PRE}/FILED_TRATIO_READ_EXT.md', 'ca3f8d5e907074991e668c8ffc0605c6'
R_PF0, R_PF0_MD5 = f'{PRE}/FILED_TR2_EXT.md', '09ae43717b659f3e225a562a7428bc72'      # the test rules on PF0_TR2
LET_MD5 = {'i': '0c3bb45b9a317c8c8e0ad7e9ba2e49df', 'iiall': 'a6533644f33631cff3d3e67eaf320ef9'}      # the filed letter files
SATMAX = .01
TR_MD5, TRNPZ, TRNPZ_MD5 = 'decf15d2e252ca119fc9e47b863fa342', f'{LB}/tratio/out/TRATIO.npz', '95023da3fa9fbd321f6e64df25PLACE_G2c3'
CHECKED, OUT = f'{HERE}/CHECKED_EXT2_TR2.txt', f'{HERE}/out'
OFFS, L4, BANDO = np.arange(-3, 5), np.arange(1, 5), np.arange(-3, 4)
GROUPS = ('FAINT', 'MIDDLE', 'STRONG')
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    TR.pins(); E.md5f(TR.__file__) == TR_MD5 or stop('tratio.py is not decf15d2'); E.md5f(TRNPZ) == TRNPZ_MD5 or stop('TRATIO.npz is not 95023da3')
    E.md5f(R138) == R138_MD5 or stop('the test rules is not ca3f8d5e'); TR.filed()      # (133) be6e27c9 and (135) f412a4fc
def checked(a):
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_TR2.txt does not name this code {me}')
    R_PF0 and os.path.exists(R_PF0) and E.md5f(R_PF0) == R_PF0_MD5 or stop('no test rules on PF0_TR2 pinned'); return me
# ---------------------------------------------------------------- letters (efree.letters 13cf7d7a, copied; every teacher bin kept for (ii), the other half of fold 0 for (i))
def letters(px, which):
    SP = json.load(open(E.SPLIT)); SH = json.load(open(E.SHARES)); keep = {n for n in SH['rows'] if n not in SH['dropped']}; te, tr = set(SP['cells']['0B']['test']), set(SP['cells']['0B']['train'])
    tw, other = {'ii': (sorted(te & keep), tr), 'i': (sorted(tr & keep), te), 'iiall': (sorted((te | tr) & keep), set())}[which]
    t1b = set(SP['cells']['1B']['train']); sel = set(json.load(open(E.LIST_ea1))['windows']); v2 = {w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part'] == 'TEST'}; rs = {s for L in json.load(open(E.RES))['reserved'].values() for s in L}
    comp = {q['win']: q['comp'] for q in json.load(open(f'{E.PACK}/MANIFEST_V5.json'))['windows']}; otp = {comp[x] for x in other if x in comp}; P = cg5.Pack(E.PACK, 0, 'train')
    I = np.load(f'{E.INK0A}/ITEMS3_0A.npz')['items']; item = {}
    for q, r in enumerate(I): item.setdefault(int(r[2]), q)
    L, C = [], dict(windows=0, components=0, other_scroll=0, small=0, not_faint=0, empty=0, place_in_other_half=0, no_near=0, no_d=0, used=0, excluded_windows=0)
    g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))][1:]
    for w, n in enumerate(P.names):
        if n not in tw: continue
        seg = P.segs[w]
        if n in t1b or n in sel or seg in v2 or seg in rs: C['excluded_windows'] += 1; continue
        C['windows'] += 1; v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); t = np.asarray(P.t[w]); vz = (v == 0).mean(0).astype(np.float32); HW = lab.shape
        bad = cv2.dilate(((lab > 0) | (t >= 64)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool) | ~pap
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            C['components'] += 1; K = (lab == int(P.comps[j, 1])) & pap
            if P.w[w]['sample'] not in ('PHerc0139', 'PHerc0814'): C['other_scroll'] += 1; continue
            if K.sum() < 100: C['small'] += 1; continue
            tb = int(np.digitize(np.median(t[lab == int(P.comps[j, 1])]), px.CUTS))
            if which == 'i' and tb != 0: C['not_faint'] += 1; continue
            if vz[K].mean() >= .01: C['empty'] += 1; continue
            if comp[n] in otp: C['place_in_other_half'] += 1; continue
            ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); k = K[y0:ys.max() + 1, x0:xs.max() + 1]; dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            def site(dy, dx):
                a, b = y0 + dy, x0 + dx
                if a < 0 or b < 0 or a + k.shape[0] > HW[0] or b + k.shape[1] > HW[1]: return None
                s = (slice(a, a + k.shape[0]), slice(b, b + k.shape[1])); d = dk[s][k]
                if bad[s][k].any() or vz[s][k].mean() >= .01: return None
                return d.min(), (a, b)
            near, D, used = [], None, [(int(y0), int(x0))]; kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
            def apart(p, q):
                da, db = q[0] - p[0], q[1] - p[1]; h, w_ = k.shape
                if abs(da) >= h + 8 or abs(db) >= w_ + 8: return True
                o = np.zeros((h + 16 + 2 * abs(da), w_ + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w_ + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w_] = k; return not (o & z).any()
            for dy, dx in OFF:
                q = site(int(dy), int(dx))
                if q is None or q[0] < 8 or not all(apart(u, q[1]) for u in used[1:]): continue
                if q[0] <= 64 and len(near) < 3: near.append(q[1]); used.append(q[1])
                elif 64 < q[0] <= 160 and D is None: D = q[1]; used.append(q[1])
                if len(near) == 3 and D is not None: break
            if not near: C['no_near'] += 1; continue
            C['no_d'] += D is None; L.append(dict(w=w, n=n, place=comp[n], scroll=P.w[w]['sample'], j=j, k=k, own=(int(y0), int(x0)), near=near, D=D, item=item.get(j, -1), tb=tb)); C['used'] += 1
    return P, L, C
def select(a):
    """letters, their surface s (EDIT-FREE's: steepest rise of the NEAR sites' mean profile) and b (EDIT-FREE's B = bright_proof's b); no h is measured. Saved for the run."""
    pins(); px = E.A.frozen()[1]; t0 = time.time(); P, L, C = letters(px, a.which); print(f'selection ({a.which}): {C}; {time.time() - t0:.0f} s', flush=True)
    D_ = type('D', (), dict(V=staticmethod(lambda nm: P.sv[P.names.index(nm)]), P=staticmethod(lambda nm: P.pap[P.names.index(nm)]))); S, B, BS = [], [], []
    for l in L:
        V = P.sv[l['w']]; iqr = px.norm_stats(D_, [l['n']], {})[0][1]; k = l['k']
        nf = np.mean([E.site_feats(V, p, k, 8., iqr)[0] for p in l['near']], 0); s_ = float(E.surface(nf)); S.append(s_); zs = [z_ for z_ in range(17) if abs(z_ - s_) <= 1.5] or [int(round(s_))]
        BS.append(float(((E.site_feats(V, l['own'], k, s_, iqr)[0] - nf) / iqr)[zs].mean()))      # surface brightness bs: letter minus NEAR mean CT on the outline at |z - s| <= 1.5, window spread (EDIT-FREE's dprof at its zs)
        B.append(float((E.at(V, l['own'], k).mean() - E.at(V, l['D'], k).mean()) / iqr) if l['D'] is not None else np.nan)
    os.makedirs(OUT, exist_ok=True); f = f'{OUT}/TR2_LETTERS_{a.which}.npz'
    np.savez(f + '.tmp.npz', surf=S, b=B, bs=BS, tb=[l['tb'] for l in L], w=[l['w'] for l in L], name=np.array([l['n'] for l in L]), place=np.array([l['place'] for l in L]), scroll=np.array([l['scroll'] for l in L]),
             j=[l['j'] for l in L], item=[l['item'] for l in L], own=[l['own'] for l in L], near=np.array([(l['near'] + [(-1, -1)] * 3)[:3] for l in L]), D=np.array([l['D'] if l['D'] is not None else (-1, -1) for l in L]),
             K=np.array([np.packbits(l['k']) for l in L], dtype=object), kshape=np.array([l['k'].shape for l in L]), meta=json.dumps(dict(code=E.md5f(os.path.abspath(__file__)), which=a.which, sel=C)), allow_pickle=True)
    os.replace(f + '.tmp.npz', f); tb = np.array([l['tb'] for l in L])
    print(f'{len(L)} letters, {len(set(l["place"] for l in L))} places, {len(set(l["w"] for l in L))} windows ({dict(zip(*np.unique([l["scroll"] for l in L], return_counts=True)))}); teacher bins faint / mid / strong '
          f'{[int((tb == i).sum()) for i in range(3)]}; with a donor site (b) {int(np.isfinite(B).sum())}; saved {f} md5 {E.md5f(f)} (no h measured); peak {YC.foot()}', flush=True)
def load_letters(which, md5=None):
    f = f'{OUT}/TR2_LETTERS_{which}.npz'; md5 is None or E.md5f(f) == md5 or stop(f'TR2_LETTERS_{which} is not at its pinned md5')
    z = np.load(f, allow_pickle=True); K = [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool) for p, sh in zip(z['K'], z['kshape'])]; return z, K
def no_h1(names):
    SP = json.load(open(E.SPLIT)); h1 = set(SP['cells']['1A']['train']) | set(SP['cells']['1B']['train']); nm = set(names)
    (nm & h1) and stop(f'{len(nm & h1)} letter windows are H1A / H1B windows'); return len(nm), len(h1)
# ---------------------------------------------------------------- the measure, per site (TRATIO's own functions)
def measure(P, z, K):
    """per letter: per-layer mean squares of h over the CORE for the letter and its NEAR sites (n, 4, 17); the median CT of each site's core at the band layers (MED[..., 0]) and at
    round(s)+1..+4 (MED[..., 1], nan if any of those layers is outside the volume); the share of core voxels at 255 per layer (n, 4, 17);
    drops as TRATIO (own_cut, near_cut, no_near, no_core). Returns LPm, MED, SATL, meas (geometric: a usable letter core and >= 1 NEAR site), drop"""
    n = len(K); LPm = np.full((n, 4, 17), np.nan, np.float32); MED = np.full((n, 4, 2), np.nan); SAT = np.full((n, 4, 17), np.nan); meas = np.zeros(n, bool); drop = dict(own_cut=0, near_cut=0, no_near=0, no_core=0)
    for w in sorted(set(z['w'].tolist())):
        V = P.sv[w]; H = V.shape[1]
        for q in np.flatnonzero(z['w'] == w):
            k = K[q]; s = float(z['surf'][q]); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
            if TR.regions(k, own, H)[2]: drop['own_cut'] += 1; continue
            nn = len(near); near = [p for p in near if not TR.regions(k, p, H)[2]]; drop['near_cut'] += nn - len(near)
            if not near: drop['no_near'] += 1; continue
            L_ = TR.site(V, own, k, s)[0]
            if L_['CORE'] is None: drop['no_core'] += 1; continue
            zb = TR.band_layers(s)[0]; meas[q] = True
            for i, p in enumerate([own] + near):
                o = L_ if i == 0 else TR.site(V, p, k, s)[0]; o['CORE'] is None and stop('a NEAR core is None although the letter\'s is not (same shape)'); LPm[q, i] = o['CORE'][0]
                (y0, y1, x0, x1), RG, _ = TR.regions(k, p, H); va = np.asarray(V[:, y0:y1, x0:x1])[:, RG['CORE']]; MED[q, i, 0] = float(np.median(va[zb])); SAT[q, i] = (va == 255).mean(1)
                z4 = int(round(s)) + L4; MED[q, i, 1] = float(np.median(va[z4])) if z4.max() < 17 else np.nan
    return LPm, MED, SAT, meas, drop
def lrms(LPm, rr, offs, need_all=False):
    """each site's own log rms of h pooled over the layers round(s) + offs inside the volume (n, 4); with need_all, a letter missing any of those layers gets nan"""
    out = np.full(LPm.shape[:2], np.nan)
    for q in range(len(LPm)):
        zz = rr[q] + offs; zi = zz[(zz >= 0) & (zz < 17)]
        if len(zi) == 0 or (need_all and len(zi) < len(zz)): continue
        out[q] = .5 * np.log(LPm[q][:, zi].mean(1).astype(np.float64))      # as TRATIO: the float32 per-layer mean squares averaged in float32, the log in float64
    return out
def ell(S):
    """l = site 0 - mean of the NEAR sites present; p = NEAR 1 - mean of NEAR 2-3 (needs >= 2 NEAR sites)"""
    with np.errstate(all='ignore'):
        l = S[:, 0] - np.nanmean(S[:, 1:], 1); p = S[:, 1] - np.nanmean(S[:, 2:], 1)
    return l, p
# ---------------------------------------------------------------- statistics
est, word = TR.est, TR.word
def dest(v, grp, place, a='STRONG', b='FAINT', nb=4000, pc=(.5, 99.5)):
    """within-place difference: per place with >= 1 letter of each group, mean v(a) - mean v(b); places weighted by sqrt(n_a n_b / (n_a + n_b)); places resampled (seed 59), 99 % two-sided"""
    ok = np.isfinite(v); pl = sorted(set(place[ok & (grp == a)]) & set(place[ok & (grp == b)])); d, wt = [], []
    for p_ in pl:
        A_, B_ = v[ok & (grp == a) & (place == p_)], v[ok & (grp == b) & (place == p_)]; d.append(A_.mean() - B_.mean()); wt.append(np.sqrt(len(A_) * len(B_) / (len(A_) + len(B_))))
    d, wt = np.array(d), np.array(wt); m = len(pl)
    if m == 0: return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(59); Bs = []
    for _ in range(nb):
        c = np.bincount(rng.integers(0, m, m), minlength=m); Bs.append((wt * c * d).sum() / (wt * c).sum())
    lo, hi = np.percentile(Bs, pc); return float((wt * d).sum() / wt.sum()), float(lo), float(hi), m
def word2(e):
    """(ii)'s words ((140) Q6), on D = within-place l(NON-FAINT) - l(FAINT), the band on the measured ratio exp(D)"""
    v, lo, hi, _ = e
    if hi < 0 and np.exp(v) <= .95: return 'NON-FAINT DAMPS MORE SHOWN'
    if lo > 0 and np.exp(v) >= 1.05: return 'NON-FAINT RAISES MORE SHOWN'
    if lo >= TR.LO and hi <= TR.HI: return 'NO STRENGTH DIFFERENCE SHOWN'
    return 'OPEN'
def satflag(SATL, rr, offs):
    """(140) 2: letters whose own or any NEAR core has > 1 % of voxels at 255 over the layers round(s) + offs inside the volume"""
    f = np.zeros(len(SATL), bool)
    for q in range(len(SATL)):
        zz = rr[q] + offs; zi = zz[(zz >= 0) & (zz < 17)]
        if not len(zi): continue
        v = SATL[q][:, zi].mean(1); v = v[np.isfinite(v)]; f[q] = len(v) > 0 and v.max() > SATMAX
    return f
def trend(v, tb, place, nb=4000, pc=(.5, 99.5)):
    """beside: the within-place slope of l on the teacher bin (0, 1, 2), pooled over places (sum of within-place covariances / sum of variances); places resampled (seed 59), 99 %"""
    ok = np.isfinite(v); pl = np.unique(place[ok]); sxy, sxx = [], []
    for p_ in pl:
        o = ok & (place == p_); x = tb[o] - tb[o].mean(); y = v[o] - v[o].mean(); sxy.append((x * y).sum()); sxx.append((x * x).sum())
    sxy, sxx = np.array(sxy), np.array(sxx); m = len(pl); rng = np.random.default_rng(59); B = []
    for _ in range(nb):
        c = np.bincount(rng.integers(0, m, m), minlength=m); B.append((c * sxy).sum() / max((c * sxx).sum(), 1e-12))
    lo, hi = np.percentile(B, pc); return float(sxy.sum() / sxx.sum()), float(lo), float(hi), int((sxx > 0).sum())
def power(grp, place, a, b, nsim=100):
    """the 99 % half-width of the within-place difference a - b expected on these letters' places and groups, with TRATIO's within-place letter spread of l (its 462 letters,
    residuals from their place means, scaled by sqrt(n / (n - 1))) drawn onto every letter; median over nsim draws, 1000 resamplings each. No h of these letters is used."""
    TZ = np.load(TRNPZ, allow_pickle=True); ef, _ = E.load_props(type('A', (), dict(out=TR.EF))); v, pl = TZ['ell'], ef['place']; R = []
    for p_ in sorted(set(pl[np.isfinite(v)].tolist())):
        x = v[np.isfinite(v) & (pl == p_)]
        if len(x) > 1: R += list((x - x.mean()) * np.sqrt(len(x) / (len(x) - 1)))
    R = np.array(R); rng = np.random.default_rng(71); hw = []
    for _ in range(nsim): e = dest(rng.choice(R, len(grp)), grp, place, a, b, nb=1000); hw.append((e[2] - e[1]) / 2)
    h = float(np.median(hw))
    return (f'99 % half-width of D about +-{h:.3f} on {e[3]} places with both groups (noise: TRATIO\'s within-place letter spread of l, sd {R.std():.3f}, {nsim} draws). So: NO STRENGTH DIFFERENCE SHOWN needs '
            + (f'|D| <= {np.log(1.05) - h:.3f}' if h < np.log(1.05) else 'a half-width under .049: out of reach') + f'; NON-FAINT DAMPS MORE SHOWN needs D <= {-max(h, -np.log(.95)):.3f} (ratio {np.exp(-max(h, -np.log(.95))):.3f}); '
            f'NON-FAINT RAISES MORE SHOWN needs D >= {max(h, np.log(1.05)):.3f}')
def power_cmd(a):
    pins(); z, _ = load_letters('iiall', LET_MD5['iiall']); tb = np.asarray(z['tb']); grp = np.where(tb == 0, 'FAINT', 'NONFAINT'); print('POWER, (ii) as ruled by (140), on the selection (all letters taken as measured; no h): ' + power(grp, z['place'], 'NONFAINT', 'FAINT'))
    g3 = np.array(GROUPS)[np.clip(tb, 0, 2)]; print('  beside: STRONG - FAINT alone: ' + power(g3, z['place'], 'STRONG', 'FAINT').split('. So')[0])
def bridge0(P):
    """bridge (0): TRATIO's l and p on its letters, through this file's measure(); STOP unless equal to TRATIO.npz within 1e-9"""
    ef, Kef = E.load_props(type('A', (), dict(out=TR.EF))); LPm, _, _, _, _ = measure(P, ef, Kef); l, p = ell(lrms(LPm, np.rint(np.asarray(ef['surf'], float)).astype(int), BANDO)); TZ = np.load(TRNPZ, allow_pickle=True)
    dl = np.nanmax(np.abs(l - TZ['ell'])); dp = np.nanmax(np.abs(p - TZ['plc'])); fin = np.array_equal(np.isfinite(l), np.isfinite(TZ['ell'])) and np.array_equal(np.isfinite(p), np.isfinite(TZ['plc']))
    print(f'BRIDGE (0): TRATIO\'s l and p on its {np.isfinite(TZ["ell"]).sum()} letters, through this measure(): largest |difference| {dl:.2e} / {dp:.2e} (must be < 1e-9), same letters finite: {fin}', flush=True)
    (dl < 1e-9 and dp < 1e-9 and fin) or stop('bridge (0): TRATIO not reproduced')
def word1(e):
    """(i)'s words, on l4 (layers s+1..s+4), the band on the measured ratio exp(l4)"""
    return {'RAISED TEXTURE SHOWN': 'LAYER RAISE CONFIRMED (RAISED TEXTURE SHOWN at s+1..s+4)', 'NO DAMPING SHOWN': 'NO LAYER RAISE SHOWN (within +-5 %)',
            'REAL DAMPING SHOWN': 'DAMPING SHOWN at s+1..s+4', 'OPEN': 'OPEN'}[word(e)]
def est2(val, place, nb=4000, pc=(.5, 99.5)):
    """beside only: a two-stage bootstrap (places, then letters within each drawn place), same weighting"""
    ok = np.isfinite(val); val, place = val[ok], place[ok]; pl = np.unique(place); idx = [np.flatnonzero(place == p_) for p_ in pl]; rng = np.random.default_rng(61); B = []
    for _ in range(nb):
        s_, w_ = 0., 0.
        for i in rng.integers(0, len(pl), len(pl)):
            ii = rng.choice(idx[i], len(idx[i])); s_ += np.sqrt(len(ii)) * val[ii].mean(); w_ += np.sqrt(len(ii))
        B.append(s_ / w_)
    return np.percentile(B, pc)
def tertiles(b, meas):
    """FAINT / MIDDLE / STRONG by b: cuts at the 1/3 and 2/3 quantiles of b over the measured letters with a b (geometry only decides who is measured)"""
    o = meas & np.isfinite(b); c = np.percentile(b[o], [100 / 3, 200 / 3]); g = np.full(len(b), '', dtype=object)
    g[o & (b < c[0])] = 'FAINT'; g[o & (b >= c[0]) & (b < c[1])] = 'MIDDLE'; g[o & (b >= c[1])] = 'STRONG'; return g.astype(str), c
f4 = lambda e: f'{e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]'; rt = lambda e: f'{np.exp(e[0]):.3f} [{np.exp(e[1]):.3f}, {np.exp(e[2]):.3f}]'
# ---------------------------------------------------------------- (ii): strength ((140): teacher bins; NON-FAINT - FAINT decides; b and bs tertiles beside)
def run2(a):
    """(ii) on fold 0's training side, both halves (letters 'iiall'), every teacher bin. Runs only after (i)'s one reading (TR2_i.npz must exist): (i)'s fresh faint letters are among these."""
    me = checked(a); pins(); os.path.exists(f'{OUT}/TR2_i.npz') or stop('(ii) runs after (i)\'s reading'); os.path.exists(f'{OUT}/TR2_ii.npz') and stop('(ii) has already been read: no second run')
    t0 = time.time(); z, K = load_letters('iiall', LET_MD5['iiall']); P = cg5.Pack(E.PACK, 0, 'train'); n = len(K)
    set(z['scroll'].tolist()) <= {'PHerc0139', 'PHerc0814'} or stop('a letter outside 0139 / 0814'); nh = no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
    # bridge (S): the teacher-faint letters of 0B's TEST windows are EDIT-FREE's / TRATIO's 512, in order; those of 0B's TRAIN windows are (i)'s letters, same sites, s, b and bs
    ef, _ = E.load_props(type('A', (), dict(out=TR.EF))); tb = np.asarray(z['tb']); nm = np.asarray(z['name']); efn = set(ef['name'].tolist()); fi = np.flatnonzero((tb == 0) & np.isin(nm, list(efn)))
    same = len(fi) == len(ef['w']) and all(np.array_equal(np.asarray(z[x])[fi], np.asarray(ef[x])) for x in ('w', 'j', 'own', 'near', 'D', 'item')) and np.allclose(np.asarray(z['surf'])[fi], ef['surf'], atol=1e-9, rtol=0)
    bi = list(ef['props']).index('B'); sameb = np.allclose(np.asarray(z['b'])[fi], ef['X'][:, bi].astype(float), atol=1e-9, rtol=0, equal_nan=True)
    zi, _ = load_letters('i', LET_MD5['i']); ii_ = np.flatnonzero((tb == 0) & ~np.isin(nm, list(efn)))
    same1 = len(ii_) == len(zi['w']) and all(np.array_equal(np.asarray(z[x])[ii_], np.asarray(zi[x])) for x in ('w', 'j', 'own', 'near', 'D', 'surf', 'bs')) and np.allclose(np.asarray(z['b'])[ii_], zi['b'], equal_nan=True, atol=0, rtol=0)
    print(f'BRIDGE (S): the {len(fi)} teacher-faint letters of 0B\'s TEST windows equal EDIT-FREE\'s EF_PROPS letters (window, component, sites, item, s): {same}; b equals EDIT-FREE\'s B: {sameb}; '
          f'the {len(ii_)} teacher-faint letters of 0B\'s TRAIN windows equal (i)\'s letters: {same1}', flush=True); (same and sameb and same1) or stop('bridge (S) failed')
    gn, ge, sp, ncal, ncut, mono = TR.calibrate(P); ref = json.loads(str(np.load(TRNPZ, allow_pickle=True)['meta']))['cal']; cal = (gn, ge) if mono else None
    np.allclose(gn, ref[0]) and np.allclose(ge, ref[1], atol=1e-12, rtol=0) or stop('the calibration differs from TRATIO\'s')
    print(f'CALIBRATION (TRATIO\'s, recomputed, equal to TRATIO.npz to 1e-12; {ncal} hosts): ' + ', '.join(f'{x:.2f} -> {y:.3f}' for x, y in zip(gn, ge)), flush=True)
    LPm, MED, SATL, meas, drop = measure(P, z, K); rr = np.rint(np.asarray(z['surf'], float)).astype(int); place, scroll, b, bs = z['place'], z['scroll'], np.asarray(z['b'], float), np.asarray(z['bs'], float)
    Sb = lrms(LPm, rr, BANDO); l, p = ell(Sb); ok = np.isfinite(l); drop['no_placebo'] = int((ok & ~np.isfinite(p)).sum())
    # bridge (0): TRATIO's l and p reproduced on its letters
    TZ = np.load(TRNPZ, allow_pickle=True); dl = np.nanmax(np.abs(l[fi] - TZ['ell'])); dp = np.nanmax(np.abs(p[fi] - TZ['plc'])); fin = np.array_equal(np.isfinite(l[fi]), np.isfinite(TZ['ell'])) and np.array_equal(np.isfinite(p[fi]), np.isfinite(TZ['plc']))
    print(f'BRIDGE (0): TRATIO\'s l and p on its {np.isfinite(TZ["ell"]).sum()} letters reproduced: largest |difference| {dl:.2e} / {dp:.2e} (must be < 1e-9), same letters finite: {fin}', flush=True); (dl < 1e-9 and dp < 1e-9 and fin) or stop('bridge (0): TRATIO not reproduced')
    g3 = np.where(ok, np.array(GROUPS)[np.clip(tb, 0, 2)], ''); gNF = np.where(ok, np.where(tb == 0, 'FAINT', 'NONFAINT'), '')     # teacher bins (median teacher value on the component, px.CUTS 208 / 226)
    sat = satflag(SATL, rr, BANDO) & ok; gb, cb = tertiles(b, ok); gs_, cs = tertiles(bs, ok)
    print(f'POWER (before any word; (140) Q6): {power(gNF, place, "NONFAINT", "FAINT")}', flush=True)
    print(f'STRENGTH (teacher bins): measured letters FAINT / MIDDLE / STRONG {[int((g3 == g_).sum()) for g_ in GROUPS]} on {[len(set(place[g3 == g_])) for g_ in GROUPS]} places; NON-FAINT {int((gNF == "NONFAINT").sum())}; '
          f'b mean {[round(float(np.nanmean(b[g3 == g_])), 3) for g_ in GROUPS]}, bs mean {[round(float(np.nanmean(bs[g3 == g_])), 3) for g_ in GROUPS]}; b tertile cuts {cb.round(3).tolist()}, bs tertile cuts {cs.round(3).tolist()}; '
          f'left out {drop}; letter windows {nh[0]}, none in H1A / H1B', flush=True)
    eD = dest(l, gNF, place, 'NONFAINT'); epD = dest(p, gNF, place, 'NONFAINT'); differ = epD[1] > 0 or epD[2] < 0
    gNFg = np.where(sat, '', gNF); eDg = dest(l, gNFg, place, 'NONFAINT'); epDg = dest(p, gNFg, place, 'NONFAINT'); sens = word2(eDg) != word2(eD)
    wd = word2(eD) + (' [NEAR SITES DIFFER BY STRENGTH: the judge rules on the reading]' if differ else '') + (' [SATURATION-SENSITIVE: the judge rules on the reading]' if sens else '')
    print(f'STRENGTH TEXTURE RATIO (fileds (138) (ii), (140); no reader): {ok.sum()} measured letters of fold 0\'s training side (cell 0B\'s TEST and TRAIN windows), {len(set(place[ok]))} places; h = x - G1.2 x, CORE, layers round(s) +- 3; '
          'each site its own log rms; 99 % two-sided, places resampled, weight sqrt(n1 n2 / (n1 + n2))')
    print(f'  NULL CHECK, the placebo within places, p(NON-FAINT) - p(FAINT): {f4(epD)} ({epD[3]} places) -> ' + ('its 99 % interval EXCLUDES 0' if differ else 'its 99 % interval includes 0'))
    print(f'  DECIDING: D = within-place mean l(NON-FAINT) - mean l(FAINT), teacher bins: {f4(eD)} ({eD[3]} places with both) -> measured ratio exp(D) {rt(eD)} -> {wd}', flush=True)
    print(f'  SATURATION GUARD ((140) 2): without the {int(sat.sum())} letters whose own or a NEAR core has > 1 % voxels at 255 in the band layers ({int((sat & (gNF == "NONFAINT")).sum())} NON-FAINT, {int((sat & (gNF == "FAINT")).sum())} FAINT): '
          f'D {f4(eDg)} ({eDg[3]} places) -> ratio {rt(eDg)} -> {word2(eDg)}; placebo {f4(epDg)} -> ' + ('the word CHANGES: SATURATION-SENSITIVE' if sens else 'the word holds'), flush=True)
    for g_ in GROUPS:
        o = ok & (g3 == g_); e = est(l[o][None], place[o]); op_ = np.isfinite(p) & (g3 == g_); e_p = est(p[op_][None], place[op_]); sb_ = np.array([np.nanmean(SATL[q][:, [z_ for z_ in rr[q] + BANDO if 0 <= z_ < 17]], 1) for q in np.flatnonzero(o)])
        print(f'  beside, no word: {g_}: l {f4(e)} -> ratio {rt(e)} ({e[3]} places, {o.sum()} letters) -> as (135) would word it: {word(e)}; placebo p {f4(e_p)}; core voxels at 255 in the band layers: letter {np.nanmean(sb_[:, 0]):.2%}, NEAR {np.nanmean(sb_[:, 1:]):.2%}; letters over 1 %: {int((sat & o).sum())}')
    for a_ in ('STRONG', 'MIDDLE'):
        e = dest(l, g3, place, a_); e_p = dest(p, g3, place, a_); print(f'  beside, no word: within-place l({a_}) - l(FAINT): {f4(e)} ({e[3]} places) -> ratio {rt(e)}; placebo {f4(e_p)}')
    e = trend(l, np.where(ok, tb, -1).astype(float), np.where(ok, place, '')); e_p = trend(p, np.where(ok, tb, -1).astype(float), np.where(ok, place, ''))
    print(f'  beside, no word: within-place trend of l over the three bins (per bin step, faint 0 / mid 1 / strong 2): {f4(e)} ({e[3]} places with > 1 bin); placebo {f4(e_p)}')
    for nm_, gg in (('bright_proof\'s b', gb), ('surface brightness bs', gs_)):
        e = dest(l, gg, place); print(f'  beside, no word: by {nm_} tertiles, within-place l(top third) - l(bottom third): {f4(e)} ({e[3]} places) -> ratio {rt(e)}; placebo {f4(dest(p, gg, place))}')
    Sn = Sb - np.log(MED[..., 0]); ln, _ = ell(Sn); e = dest(ln, gNF, place, 'NONFAINT')
    print(f'  beside, no word: brightness-normalised (each site\'s log rms of h minus the log median CT of its own core at the band layers): D {f4(e)} ({e[3]} places) -> ratio {rt(e)}; '
          + ', '.join(f'{g_} l {f4(est(ln[ok & (g3 == g_)][None], place[ok & (g3 == g_)]))}' for g_ in GROUPS) + '; core median CT letter / NEAR: ' + ', '.join(f'{g_} {np.nanmean(MED[ok & (g3 == g_), 0, 0]):.1f} / {np.nanmean(MED[ok & (g3 == g_), 1:, 0]):.1f}' for g_ in GROUPS))
    S4 = lrms(LPm, rr, L4, True); l4, p4 = ell(S4); e = dest(l4, gNF, place, 'NONFAINT')
    print(f'  beside, no word: layers s+1..s+4 pooled: D {f4(e)} ({e[3]} places); ' + ', '.join(f'{g_} l {f4(est(l4[np.isfinite(l4) & (g3 == g_)][None], place[np.isfinite(l4) & (g3 == g_)]))}' for g_ in GROUPS) + f'; placebo D {f4(dest(p4, gNF, place, "NONFAINT"))}')
    lay = {}
    for o_ in OFFS:
        Sz = lrms(LPm, rr, np.array([o_]), True); lz, pz = ell(Sz); lay[int(o_)] = (dest(lz, gNF, place, 'NONFAINT'), dest(pz, gNF, place, 'NONFAINT'), *(est(lz[np.isfinite(lz) & (gNF == g_)][None], place[np.isfinite(lz) & (gNF == g_)]) for g_ in ('NONFAINT', 'FAINT')))
    print('  beside, no word, by layer (each layer its own per-site log rms; 99 % per layer, uncorrected): ' + '; '.join(f's{o_:+d}: D {f4(v[0])}, placebo D {v[1][0]:+.4f}, NON-FAINT l {v[2][0]:+.4f}, FAINT l {v[3][0]:+.4f}' for o_, v in lay.items()))
    for sc in sorted(set(scroll)):
        e = dest(l, np.where(scroll == sc, gNF, ''), place, 'NONFAINT'); print(f'  per scroll, no word: {sc}: D {f4(e)} ({e[3]} places)')
    te = set(json.load(open(E.SPLIT))['cells']['0B']['test'])
    for half, inn in (('0B TEST (TRATIO\'s windows)', True), ('0B TRAIN ((i)\'s windows)', False)):
        e = dest(l, np.where(np.isin(nm, list(te)) == inn, gNF, ''), place, 'NONFAINT'); print(f'  per half, no word: {half}: D {f4(e)} ({e[3]} places)')
    C = TR.curves()
    for g_ in ('NONFAINT', 'STRONG'):
        o = ok & ((gNF if g_ == 'NONFAINT' else g3) == g_); gs = [np.exp(x) for x in est(l[o][None], place[o])[:3]]
        print(f'  BRIDGE (ii), the plants\' LETTER - BARE curve (cells 0, 1; through the calibration) read at {g_}\'s exp(l) {gs[0]:.3f} [{gs[1]:.3f}, {gs[2]:.3f}]: cell 0 ' + ', '.join(TR.at_curve(C[0], g, cal) for g in gs)
              + '; cell 1 ' + ', '.join(TR.at_curve(C[1], g, cal) for g in gs) + '; it only sizes, no word uses it')
    print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. The CT only: a word says how non-faint ink\'s surface detail in this band differs from faint ink\'s, each against nearby bare papyrus; not what the readers use.', flush=True)
    np.savez(f'{OUT}/TR2_ii.npz', LPm=LPm, MED=MED, SATL=SATL, meas=meas, l=l, p=p, g3=g3, gNF=gNF, sat=sat, gb=gb, gbs=gs_, meta=json.dumps(dict(code=me, drop=drop, word=wd, D=eD, placeboD=epD, guard=eDg)))
# ---------------------------------------------------------------- (i): layers
def run1(a):
    me = checked(a); pins(); os.path.exists(f'{OUT}/TR2_i.npz') and stop('(i) has already been read: no second run'); t0 = time.time(); z, K = load_letters('i', LET_MD5['i']); P = cg5.Pack(E.PACK, 0, 'train'); ef, _ = E.load_props(type('A', (), dict(out=TR.EF)))
    set(z['scroll'].tolist()) <= {'PHerc0139', 'PHerc0814'} or stop('a letter outside 0139 / 0814'); nh = no_h1([P.names[int(w)] for w in set(z['w'].tolist())]); (np.asarray(z['tb']) == 0).all() or stop('a letter not teacher-faint')
    set(z['name'].tolist()) & set(ef['name'].tolist()) and stop('a window of TRATIO\'s letters'); set(z['place'].tolist()) & set(ef['place'].tolist()) and stop('a place of TRATIO\'s letters')
    bridge0(P)      # the checker (1): measure() reproduces TRATIO before (i)'s letters are measured
    LPm, MED, SATL, meas, drop = measure(P, z, K); rr = np.rint(np.asarray(z['surf'], float)).astype(int); place, scroll = z['place'], z['scroll']
    S4 = lrms(LPm, rr, L4, True); l4, p4 = ell(S4); ok = np.isfinite(l4); okp = np.isfinite(p4); drop['layers_cut'] = int((meas & ~ok).sum()); drop['no_placebo'] = int((ok & ~okp).sum())
    sat = satflag(SATL, rr, L4) & ok
    e = est(l4[ok][None], place[ok]); ep = est(p4[okp][None], place[okp]); differ = ep[1] > 0 or ep[2] < 0
    og = ok & ~sat; eg = est(l4[og][None], place[og]); epg = est(p4[okp & ~sat][None], place[okp & ~sat]); sens = word1(eg) != word1(e)
    wd = word1(e) + (' [NEAR SITES DIFFER: the judge rules on the reading]' if differ else '') + (' [SATURATION-SENSITIVE: the judge rules on the reading]' if sens else '')
    print(f'LAYER CONFIRMATION (fileds (138) (i), (140); no reader): {ok.sum()} of {len(K)} teacher-faint letters of cell 0B\'s TRAIN windows (fold 0\'s other half), {len(set(place[ok]))} places, {nh[0]} windows; none of TRATIO\'s '
          f'windows or places, none in H1A / H1B; h = x - G1.2 x, CORE, layers round(s)+1 .. +4 pooled (all four inside the volume); each site its own log rms; 99 % two-sided, places resampled; left out {drop}')
    print(f'  NULL CHECK, the placebo p4 = log rms(N1) - mean log rms(N2, N3) at the same layers: {f4(ep)} ({ep[3]} places, {okp.sum()} letters) -> ' + ('its 99 % interval EXCLUDES 0: NEAR SITES DIFFER' if differ else 'its 99 % interval includes 0'))
    print(f'  DECIDING: l4 = log rms(letter CORE) - mean over NEAR sites of log rms(NEAR CORE), layers s+1..s+4: {f4(e)} ({e[3]} places) -> measured ratio exp(l4) {rt(e)} -> {wd}', flush=True)
    print(f'  SATURATION GUARD ((140) 2): without the {int(sat.sum())} letters whose own or a NEAR core has > 1 % voxels at 255 at s+1..s+4: l4 {f4(eg)} ({eg[3]} places, {og.sum()} letters) -> ratio {rt(eg)} -> {word1(eg)}; '
          f'placebo {f4(epg)} -> ' + ('the word CHANGES: SATURATION-SENSITIVE' if sens else 'the word holds') + f'; core voxels at 255 at s+1..s+4: letter {np.nanmean([SATL[q, 0, rr[q] + L4].mean() for q in np.flatnonzero(ok)]):.2%}', flush=True)
    lo2, hi2 = est2(l4, place); print(f'  beside, no word: two-stage bootstrap (letters also resampled within places): [{lo2:+.4f}, {hi2:+.4f}] -> ratio [{np.exp(lo2):.3f}, {np.exp(hi2):.3f}]')
    for j in (1, 2, 3):
        x_ = S4[:, 0] - S4[:, j]; o = np.isfinite(x_); ee = est(x_[o][None], place[o]); print(f'  beside, no word: l4 against NEAR {j} alone: {f4(ee)} ({o.sum()} letters)')
    Sb = lrms(LPm, rr, BANDO); lb, pb = ell(Sb); o = np.isfinite(lb); print(f'  beside, no word: band level (round(s) +- 3, TRATIO\'s): l {f4(est(lb[o][None], place[o]))}; placebo {f4(est(pb[np.isfinite(pb)][None], place[np.isfinite(pb)]))}')
    lay = []
    for o_ in OFFS:
        Sz = lrms(LPm, rr, np.array([o_]), True); lz, pz = ell(Sz); oz, opz = np.isfinite(lz), np.isfinite(pz); lay.append(f's{o_:+d}: l {f4(est(lz[oz][None], place[oz]))}, placebo {est(pz[opz][None], place[opz])[0]:+.4f}')
    print('  beside, no word, by layer (each layer its own per-site log rms, 99 % per layer, uncorrected): ' + '; '.join(lay))
    Sn = S4 - np.log(MED[..., 1]); ln, _ = ell(Sn); o = np.isfinite(ln); print(f'  beside, no word: brightness-normalised l4 (minus the log median CT of each site\'s own core at s+1..s+4): {f4(est(ln[o][None], place[o]))}')
    for sc in sorted(set(scroll)):
        o = ok & (scroll == sc); ee = est(l4[o][None], place[o]); print(f'  per scroll, no word: {sc}: l4 {f4(ee)} ({ee[3]} places, {o.sum()} letters); share with l4 < 0: {np.mean(l4[o] < 0):.0%}')
    print(f'  {time.time() - t0:.0f} s; peak {YC.foot()}. The CT only: a word says whether faint ink\'s detail at s+1..s+4 exceeds nearby bare papyrus\'s, not that the readers use it.', flush=True)
    np.savez(f'{OUT}/TR2_i.npz', LPm=LPm, MED=MED, SATL=SATL, meas=meas, l4=l4, p4=p4, sat=sat, meta=json.dumps(dict(code=me, drop=drop, word=wd, l4=e, placebo=ep, guard=eg)))
# ---------------------------------------------------------------- dry run: made-up input only
def dry(a):
    pins(); print(f'code {E.md5f(os.path.abspath(__file__))}'); P = cg5.Pack(E.PACK, 1, 'train'); J = np.load(f'{LB}/judge/items/ITEMS.npz'); yy, xx = np.mgrid[:60, :50]; k = (np.abs(yy - 30) < 8) | (np.abs(xx - 25) < 8)
    px = E.A.frozen()[1]
    for wn in dict.fromkeys(str(x) for x in J['w']):
        w = P.names.index(wn); okm = px.allow_of(P.t[w], P.pap[w]); sites = [(y, x) for y in range(96, 820, 24) for x in range(96, 820, 24) if okm[y - 40:y + 100, x - 40:x + 90].all()][:4]
        if len(sites) == 4: break
    len(sites) == 4 or stop('no 4 bare made-up sites'); V = P.sv[w]; H = V.shape[1]; s = 8.; r = 8; print(f'made-up thick cross on bare papyrus of {wn} (TRATIO\'s dry window), 4 made-up sites, made-up s = {s}')
    def prof(Xfn=None):
        LP = np.full((1, 4, 17), np.nan)
        for i, p in enumerate(sites): LP[0, i] = TR.site(V, p, k, s, Xfn if i == 0 else None)[0]['CORE'][0]
        return LP
    base = prof(); res = {}
    # 1. a plant on layers s+1..s+4 only: l4 moves by exactly log(measured ratio on those layers); layers outside are untouched; the band moves less
    for g in (.70, 1.00, 1.30):
        def plant(X, o, g=g):
            Kc = np.zeros(X.shape[1:], bool); Kc[sites[0][0] - o[0]:sites[0][0] - o[0] + k.shape[0], sites[0][1] - o[1]:sites[0][1] - o[1] + k.shape[1]] = k; zz = np.zeros(17); zz[r + L4] = 1
            return np.clip(np.rint(X + (g - 1) * zz[:, None, None] * Kc[None] * T.fine(X)), 0, 255).astype(np.float32)
        LP = prof(plant); rr = np.array([r]); l4 = ell(lrms(LP, rr, L4, True))[0][0]; lb = ell(lrms(LP, rr, BANDO))[0][0]; lz = [ell(lrms(LP, rr, np.array([o_]), True))[0][0] for o_ in OFFS]
        Xw = np.asarray(V, np.float32).copy(); (y0, y1, x0, x1), RG, _ = TR.regions(k, sites[0], H); Xw[:, y0:y1, x0:x1] = plant(Xw[:, y0:y1, x0:x1], (y0, x0)); Rw = np.zeros(V.shape[1:], bool); Rw[y0:y1, x0:x1] = RG['CORE']
        hw0 = np.stack([x - cv2.GaussianBlur(x, (0, 0), 1.2) for x in np.asarray(V, np.float32)]); hw1 = np.stack([x - cv2.GaussianBlur(x, (0, 0), 1.2) for x in Xw]); ind = .5 * np.log((hw1[r + L4][:, Rw] ** 2).mean() / (hw0[r + L4][:, Rw] ** 2).mean())
        res[g] = (l4, lb, lz, ind); print(f'  planted nominal g {g:.2f} on s+1..s+4 only: l4 {l4:+.4f}, band l {lb:+.4f}; by layer s-3..s+4 ' + ', '.join(f'{v:+.4f}' for v in lz) + f'; independent whole-window log ratio on s+1..s+4 {ind:+.4f}')
    sh = [res[g][0] - res[1.][0] for g in (.70, 1.30)]; outside = max(abs(res[g][2][i] - res[1.][2][i]) for g in (.70, 1.30) for i in range(4)); okd = max(abs(sh[0] - res[.70][3]), abs(sh[1] - res[1.30][3]))
    bandless = all(abs(res[g][1] - res[1.][1]) < abs(res[g][0] - res[1.][0]) for g in (.70, 1.30))
    print(f'  l4(g) - l4(1) {sh[0]:+.4f}, {sh[1]:+.4f} equals the independent computation within {okd:.1e}; layers s-3..s are untouched (largest change {outside:.1e}); the band moves less than l4: {bandless}')
    (okd < 1e-3 and outside < 1e-9 and sh[0] < 0 < sh[1] and bandless) or stop('the layer measure failed its made-up checks')
    # 2. brightness: a uniform +10 grey on site 0's canvas leaves l unchanged and moves the normalised form by -log(median ratio)
    LP = prof(lambda X, o: np.clip(X + 10, 0, 255)); rr = np.array([r]); dl = ell(lrms(LP, rr, BANDO))[0][0] - ell(lrms(base, rr, BANDO))[0][0]
    (y0, y1, x0, x1), RG, _ = TR.regions(k, sites[0], H); vals = np.asarray(V[:, y0:y1, x0:x1])[TR.band_layers(s)[0]][:, RG['CORE']]; m0 = np.median(vals); m1 = np.median(np.clip(vals.astype(float) + 10, 0, 255))
    print(f'  a uniform +10 grey on the letter site: l changes by {dl:+.1e}; the normalised form would move by {-np.log(m1 / m0):+.4f} (median {m0:.0f} -> {m1:.0f})'); abs(dl) < 1e-4 or stop('brightness check failed')
    # 3. the within-place difference and its words, on made-up letters
    rng = np.random.default_rng(3); place = np.repeat(np.arange(30), 12); grp = rng.choice(np.array(GROUPS), len(place)); grp[place == 29] = 'STRONG'
    for D in (-.08, 0., +.08):
        v = rng.normal(0, .15, len(place)) + rng.normal(0, .05, 30)[place] + D * (grp == 'STRONG'); e = dest(v, grp, place)
        print(f'  made-up D {D:+.2f} (30 places, one with STRONG only): {f4(e)} ({e[3]} places with both) -> {word2(e)}'); (e[3] == 29 and e[1] < D < e[2]) or stop('dest failed on made-up input')
    print('  words of made-up intervals: ' + ', '.join(f'{v}: {word2(v)} / {word1(v)}' for v in ((-.1, -.15, -.06, 8), (.1, .06, .15, 8), (0., -.03, .03, 8), (-.02, -.08, .04, 8), (.03, .01, .06, 8))))
    # 4. tertiles on made-up b
    bb = rng.normal(0, 1, 300); bb[:9] = np.nan; mm = np.ones(300, bool); mm[9:20] = False; g_, c_ = tertiles(bb, mm); cnt = [int((g_ == x).sum()) for x in GROUPS]
    print(f'  tertiles on made-up b (300 letters, 9 without b, 11 not measured): cuts {c_.round(3).tolist()}, counts {cnt}, unassigned {int((g_ == "").sum())}'); (sum(cnt) == 280 and max(cnt) - min(cnt) <= 1) or stop('tertiles failed')
    # 5. the saturation flag and the three-bin trend, on made-up input
    SL = np.zeros((4, 4, 17)); SL[1, 2, 9] = .05; SL[2, 0, 3] = .5; SL[3, 3] = np.nan; fl = satflag(SL, np.array([8, 8, 8, 8]), L4)
    print(f'  saturation flag on made-up shares (letter 1: a NEAR core 5 % at s+1 -> 1.25 % over s+1..s+4; letter 2: 50 % but at s-5 only): {fl.tolist()}'); fl.tolist() == [False, True, False, False] or stop('satflag failed')
    tbm = rng.integers(0, 3, len(place)).astype(float); v = rng.normal(0, .1, len(place)) + rng.normal(0, .1, 30)[place] - .03 * tbm; e = trend(v, tbm, place)
    print(f'  within-place trend on made-up letters (true -.03 per bin, place effects sd .1): {f4(e)} ({e[3]} places)'); e[1] < -.03 < e[2] or stop('trend failed')
    print(f'  peak {YC.foot()}')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['select', 'dry', 'power', 'run1', 'run2']); p.add_argument('which', nargs='?', choices=['i', 'iiall']); a = p.parse_args()
    dict(select=select, dry=dry, power=power_cmd, run1=run1, run2=run2)[a.cmd](a)
