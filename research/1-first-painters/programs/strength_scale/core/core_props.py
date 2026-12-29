"""lab core (PREREG_CORE.md): what real 0814 ink carries in the stroke CORE that today's paint lacks, against two bare controls.
Report-only, CPU, no reader. Letters, masks, sides and paint come from lab fitfix's loader (fit_paintv_sm.py 9d138add, imported read-only).

       core_props.py synthetic OUT.json                     gate G4 on synthetic crops (no real data)
       core_props.py analyse OUT.json NPZ_0B NPZ_1A NPZ_1B    words (a) and (b), prints (NPZ_0B may be '-': 0139 is print-only)
v2 (15:4x, before any real number): analyse accepts '-' for 0B; measure() and the word rules unchanged.
v3 (15:4x, after G1 FAILED on 1B, before any property was read): --limit defaults to 700 = fit_paintv.py's / fit_paintv_sm.py's own default (first 700 components
   of the seeded order); v1/v2 passed None (all components: 206 letters on 1B, not fit_paintv's 177). G1 then demands the exact letter list.
v4 (PREREG_AMENDMENT_1.md): cells mix both scrolls, so letters are grouped by their own scroll (the loader's per-letter sc) and m is set by the
   letter's scroll (8 px PHerc0814, 12 px PHerc0139, the test rules); scroll and margin stored per letter; analyse pools by scroll."""
FULL = 700
import argparse, hashlib, json, os, sys, time
import numpy as np, cv2
FIT, FIT_MD5 = 'LABS/LAB_PURITY_0211/fitfix/code', '9d138addcbe6728deece26ee8d53f847'
HALO = 'LABS/LAB_HALO_0211/runs'
TODAYL = {'0B': 'aa99aa4b7b98fc1c73b64e8aa11e32c7', '1A': '07366dc4907fbb5b9b3bf8d5c0d1c560', '1B': 'a0bf819f8dd4287c64ec4d6edd648c81'}
S = 'LABS/first_painters/'
PACK, SPLIT, INK = f'{S}/data/cgen5/pack', f'{S}/data/a3speed/kit_real_v3/SPLIT3.json', 'DISK/prizes_renders/the painter lab/a3main'
MS = {'PHerc0814': 8, 'PHerc0139': 12}                                 # the test rules section 6, by the letter's scroll (amendment 1)
ORDER = ('1B', '1A', '0B')                                             # dedup across cells keeps the first in this order
PROPS = ('LEVEL', 'SPREAD', 'SKEW', 'SPECK', 'FINE', 'LAYERS', 'DEPTH', 'FIBRE')
COMBOS = ('REAL_CORE', 'OWN_CORE', 'HOST_CORE', 'TODAY_CORE', 'REAL_RING', 'OWN_RING', 'REAL_RING2', 'OWN_RING2')
NB, SEED, MINPX = 2000, 9101, 30
blur = lambda a, s: a if s == 0 else np.stack([cv2.GaussianBlur(np.ascontiguousarray(x), (0, 0), s, borderType=cv2.BORDER_REFLECT) for x in a])   #


def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def fields(Xn, w):
    """per side crop: q0-weighted image m, its 1-4 px band, and the structure-tensor coherence of m"""
    m = np.tensordot(w, Xn, 1).astype(np.float32); b1 = blur(m[None], 1.)[0]; band = b1 - blur(m[None], 4.)[0]
    gx, gy = cv2.Sobel(b1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b1, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(np.ascontiguousarray(v), (0, 0), 3) for v in (gx * gx, gy * gy, gx * gy))
    coh = (np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)) ** 2
    return m, band, coh


def props(Xn, F, Z):
    """the eight filed properties of one side over region Z (NaN if Z < 30 px)"""
    if Z.sum() < MINPX: return [np.nan] * 8
    m, band, coh = F; x = m[Z].astype(np.float64); mu, sd = x.mean(), x.std()
    skew = float(((x - mu) ** 3).mean() / sd ** 3) if sd > 0 else np.nan
    zd, zr = Z[:-2, :] & Z[2:, :], Z[:, :-2] & Z[:, 2:]
    a = np.concatenate([m[:-2, :][zd], m[:, :-2][zr]]).astype(np.float64); b = np.concatenate([m[2:, :][zd], m[:, 2:][zr]]).astype(np.float64)
    speck = float(np.corrcoef(a, b)[0, 1]) if len(a) >= MINPX and a.std() > 0 and b.std() > 0 else np.nan
    fine = float(np.sqrt((band[Z].astype(np.float64) ** 2).mean()))
    k = Xn[:, Z].astype(np.float64); k = k - k.mean(1, keepdims=True); C = k @ k.T; dg = np.sqrt(np.diag(C))
    layers = float((np.diag(C, 1) / (dg[:-1] * dg[1:])).mean()) if (dg > 0).all() else np.nan
    depth = float(Xn[10:17][:, Z].mean() - Xn[0:7][:, Z].mean())
    return [float(mu), float(sd), skew, speck, fine, layers, depth, float(coh[Z].mean())]


def letter_values(sides, w, core, ring, ring2):
    """sides: dict REAL / OWN / HOST / TODAY -> normalised (17, 160, 160) float32 -> array (8 combos, 8 props)"""
    Fd = {k: fields(v, w) for k, v in sides.items()}
    reg = dict(CORE=core, RING=ring, RING2=ring2)
    return np.array([props(sides[c.split('_')[0]], Fd[c.split('_')[0]], reg[c.split('_')[1]]) for c in COMBOS], np.float64)


# ------------------------------------------------------------------------------------------------------------ measure
def measure(a):
    c = a.cell; assert c in ORDER and md5f(f'{FIT}/fit_paintv_sm.py') == FIT_MD5, 'REFUSED: other cell or FITFIX code changed'
    assert md5f(f'{HALO}/todayL_{c}.npz') == TODAYL[c], 'REFUSED: lab halo todayL changed'
    sys.path.insert(0, FIT); import fit_paintv_sm as FS
    t0 = time.time(); ns = argparse.Namespace(pack=PACK, ink=INK, split=SPLIT, limit=a.limit)
    L, gp, fit, sc, seg, _ = FS.load(ns, c, own=True); w = np.asarray(FS.w, np.float32)
    x0 = np.random.default_rng(1).standard_normal((2, 40, 40)).astype(np.float32); assert np.allclose(blur(x0, 2.), FS.V.blur(x0, 2.)), 'blur differs from paintv'
    Z = np.load(f'{HALO}/todayL_{c}.npz'); zi = {int(v): j for j, v in enumerate(Z['item'])}
    items = [int(x['i']) for x in L]; g1 = dict(items_equal=(items == [int(v) for v in Z['item']]) if a.limit == FULL else all(i in zi for i in items), limit=a.limit)
    dr, dt, fin = [], [], 0; tot = 0
    for x in L:
        j = zi.get(int(x['i']))
        if j is None: continue
        y = x['B'].copy(); y[:, x['M']] = np.clip(np.rint(y[:, x['M']].astype(np.float32) + x['e']), 0, 255).astype(np.uint8); x['Y'] = y
        ok = x['al'] & x['bl']
        with np.errstate(all='ignore'): r_m, t_m = np.array(FS.num(x['X'], x['K'], x['sd'], ok, x['s'])), np.array(FS.num(y, x['K'], x['sd'], ok, x['h']))
        R0, T0 = Z['REAL_m'][j], Z['TODAY_m'][j]; both = np.isfinite(r_m) & np.isfinite(R0); bt = np.isfinite(t_m) & np.isfinite(T0); tot += 2 * len(R0); fin += both.sum() + bt.sum()
        dr.append(float(np.max(np.abs(r_m[both] - R0[both]))) if both.any() else 0.); dt.append(float(np.max(np.abs(t_m[bt] - T0[bt]))) if bt.any() else 0.)
    g1.update(max_abs_REAL=max(dr), max_abs_TODAY=max(dt), finite_share=fin / max(tot, 1), letters_compared=len(dr)); g1['pass'] = bool(g1['items_equal'] and g1['max_abs_REAL'] <= 1e-6 and g1['max_abs_TODAY'] <= 1e-6 and g1['finite_share'] >= .95)
    print(f"{c}: G1 {'PASS' if g1['pass'] else 'FAIL'} {g1} ({time.time() - t0:.0f} s)", flush=True)
    out, keep = [], []; left = {s_: dict(no_own=0, small=0, nan=0) for s_ in MS}
    for k, x in enumerate(L):
        lf = left[str(sc[k])]; mg = MS[str(sc[k])]
        if x.get('om') is None: lf['no_own'] += 1; continue
        ok = x['al'] & x['bl'] & x['om']; sd = x['sd']; core = ok & (sd < -3); ring = ok & (sd > mg) & (sd <= mg + 8); ring2 = ok & (sd > mg + 8) & (sd <= mg + 16)
        if core.sum() < MINPX or ring.sum() < MINPX: lf['small'] += 1; continue
        n = lambda X, st: (X.astype(np.float32) - st[0]) / st[1]
        y = x.get('Y')
        if y is None: y = x['B'].copy(); y[:, x['M']] = np.clip(np.rint(y[:, x['M']].astype(np.float32) + x['e']), 0, 255).astype(np.uint8)
        v = letter_values(dict(REAL=n(x['X'], x['s']), OWN=n(x['Xo'], x['s']), HOST=n(x['B'], x['h']), TODAY=n(y, x['h'])), w, core, ring, ring2)
        if not np.isfinite(v[:6]).all(): lf['nan'] += 1; continue
        out.append(v); keep.append(k)
    F = np.array(out); kk = np.array(keep, int)
    np.savez_compressed(a.out, F=F, item=np.array([L[k]['i'] for k in kk]), place=np.array([str(seg[k]) for k in kk]), comp=np.array([L[k]['comp'] for k in kk]), win=np.array([L[k]['win'] for k in kk]),
                        cell=np.array(c), scroll=np.array([str(sc[k]) for k in kk]), margin=np.array([MS[str(sc[k])] for k in kk], np.int16), letters_loaded=np.array(len(L)),
                        loaded_by_scroll=np.array(json.dumps({s_: int((np.asarray(sc) == s_).sum()) for s_ in MS})), left=np.array(json.dumps(left)), g1=np.array(json.dumps(g1)), code=np.array(md5f(os.path.abspath(__file__))),
                        fitfix=np.array(FIT_MD5), todayL=np.array(TODAYL[c]), w=w, limit=np.array(a.limit))
    print(f'{c}: {len(L)} letters loaded, {len(kk)} kept, left out {left}; {time.time() - t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------------------ analyse
def diffs(F):
    """per letter (n, 8 props): dC, dR, dT, gap, s, dR2"""
    g = lambda c: F[:, COMBOS.index(c)]
    dC, dR, dT = g('REAL_CORE') - g('OWN_CORE'), g('REAL_RING') - g('OWN_RING'), g('TODAY_CORE') - g('HOST_CORE')
    return dict(dC=dC, dR=dR, dT=dT, gap=dC - dT, s=dC - dR - dT, dCR=dC - dR, dR2=g('REAL_RING2') - g('OWN_RING2'))


def boot(D, place, nb=NB, seed=SEED):
    """place bootstrap of letter means: per quantity (8 props) -> point, draws (nb, 8); NaN-aware per letter"""
    P = np.unique(place, return_inverse=True)[1]; npl = P.max() + 1; rng = np.random.default_rng(seed); cnt = np.stack([np.bincount(rng.integers(0, npl, npl), minlength=npl) for _ in range(nb)])
    out = {}
    for k, v in D.items():
        ok = np.isfinite(v); s = np.stack([np.bincount(P, np.where(ok[:, j], v[:, j], 0), npl) for j in range(v.shape[1])], 1); n = np.stack([np.bincount(P, ok[:, j].astype(float), npl) for j in range(v.shape[1])], 1)
        with np.errstate(all='ignore'): out[k] = (s.sum(0) / n.sum(0), (cnt @ s) / (cnt @ n))
    return out, npl


def rng_(draws, q): a = (100 - q) / 2; return np.nanpercentile(draws, [a, 100 - a], axis=0)


def words(B):
    """(a) words and (b) marks per property from the bootstrap dict"""
    W = {}
    for j, p in enumerate(PROPS):
        r = {k: (float(B[k][0][j]), *map(float, rng_(B[k][1][:, j], 99.4)[:, ...])) for k in ('gap', 'dR', 's', 'dC', 'dCR', 'dT')}
        ex = lambda k, sg: (r[k][1] > 0) if sg > 0 else (r[k][2] < 0)
        g0 = r['gap']; inz = lambda k: r[k][1] <= 0 <= r[k][2]
        if inz('gap'): wd = 'NO GAP'
        else:
            sg = 1 if g0[1] > 0 else -1; dr_in, s_in = ex('dR', sg), ex('s', sg); dr_against = inz('dR') or ex('dR', -sg)
            wd = 'BOTH' if dr_in and s_in else 'PAPYRUS' if dr_in and inz('s') else 'INK' if s_in and dr_against else 'OPEN'
        mark = bool(wd in ('INK', 'BOTH') and not inz('dC') and not inz('dCR') and ((r['dC'][1] > 0) == (g0[1] > 0)) and ((r['dCR'][1] > 0) == (g0[1] > 0)))
        with np.errstate(all='ignore'): sh = B['dR'][1][:, j] / B['gap'][1][:, j]
        share = [float(B['dR'][0][j] / B['gap'][0][j]), *map(float, np.nanpercentile(sh, [2.5, 97.5]))] if wd != 'NO GAP' else None
        W[p] = dict(word=wd, mark=mark, ranges994=r, share_dR_over_gap=share, r95={k: [float(B[k][0][j]), *map(float, rng_(B[k][1][:, j], 95)[:, ...])] for k in B})
    return W


def pool_scroll(Zs, scroll):
    """every letter of one scroll from the present cells; a (window, component) in more than one cell is kept once (ORDER: 1B, 1A, 0B)"""
    seen, Fs, Ps, Cs, dup = set(), [], [], [], 0
    for c in ORDER:
        if c not in Zs: continue
        Z = Zs[c]
        for j in np.flatnonzero(Z['scroll'] == scroll):
            key = (str(Z['win'][j]), int(Z['comp'][j]))
            if key in seen: dup += 1; continue
            seen.add(key); Fs.append(Z['F'][j]); Ps.append(str(Z['place'][j])); Cs.append(c)
    return np.array(Fs), np.array(Ps), np.array(Cs), dup


def analyse(a):
    Zs = {c: np.load(p) for c, p in zip(('0B', '1A', '1B'), a.npz) if p != '-'}; O = dict(cells={}, code=md5f(os.path.abspath(__file__)), measure_code={c: str(Z['code']) for c, Z in Zs.items()})
    for c, Z in Zs.items(): O['cells'][c] = dict(g1=json.loads(str(Z['g1'])), left=json.loads(str(Z['left'])), kept=int(len(Z['F'])), kept_by_scroll={s_: int((Z['scroll'] == s_).sum()) for s_ in MS},
                                                 loaded=int(Z['letters_loaded']), loaded_by_scroll=json.loads(str(Z['loaded_by_scroll'])), places=int(len(np.unique(Z['place']))), limit=int(Z['limit']))
    O['G1_all_pass'] = all(v['g1']['pass'] for v in O['cells'].values()) and len(Zs) == 3
    F, pl, cl, dup = pool_scroll(Zs, 'PHerc0814'); O['pool_0814'] = dict(letters=int(len(F)), places=int(len(np.unique(pl))), duplicates_dropped=dup, per_cell={c: int((cl == c).sum()) for c in ORDER})
    B, npl = boot(diffs(F), pl); O['words_0814'] = words(B)
    lv = O['words_0814']['LEVEL']['r95']; O['G2_ink_visible'] = bool(lv['dC'][1] > 0); O['G3_paint_present'] = bool(lv['dT'][1] > 0)
    sd_own = np.nanstd(F[:, COMBOS.index('OWN_CORE')], 0); O['own_core_sd'] = dict(zip(PROPS, map(float, sd_own)))
    O['prints'] = {}; O['print_sizes'] = {}
    for c in ('1A', '1B', '0B'):
        m = cl == c
        if m.sum() >= 2 and len(np.unique(pl[m])) >= 2: BB, _ = boot(diffs(F[m]), pl[m]); O['prints'][f'c{c}_0814'] = words(BB)
        O['print_sizes'][f'c{c}_0814'] = dict(letters=int(m.sum()), places=int(len(np.unique(pl[m]))))
    D2 = diffs(F); D2 = dict(dC=D2['dC'], dR=D2['dR2'], dT=D2['dT'], gap=D2['gap'], s=D2['dC'] - D2['dR2'] - D2['dT'], dCR=D2['dC'] - D2['dR2']); BB, _ = boot(D2, pl); O['prints']['ring2_0814'] = words(BB)
    F9, p9, c9, d9 = pool_scroll(Zs, 'PHerc0139'); O['pool_0139'] = dict(letters=int(len(F9)), places=int(len(np.unique(p9))), duplicates_dropped=d9, per_cell={c: int((c9 == c).sum()) for c in ORDER})
    if len(F9) >= 2: BB, _ = boot(diffs(F9), p9); O['prints']['all_0139'] = words(BB)
    json.dump(O, open(a.out, 'w'), indent=1, default=float); print(json.dumps({p: (v['word'], v['mark']) for p, v in O['words_0814'].items()}))


# ------------------------------------------------------------------------------------------------------------ synthetic (G4)
def synthetic(a):
    """planted: DEPTH in the real core only (INK); LAYERS at the letter's place, core and ring alike (PAPYRUS); SKEW not planted (NO GAP)"""
    rng = np.random.default_rng(4242); n, npl = 240, 24; w = np.exp(-0.5 * ((np.arange(17) - 8) / 3.) ** 2).astype(np.float32); w /= w.sum()
    K = np.zeros((160, 160), np.uint8); cv2.rectangle(K, (40, 70), (120, 92), 1, -1); K = K.astype(bool)
    sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
    mg = 8; core = sd < -3; ring = (sd > mg) & (sd <= mg + 8); ring2 = (sd > mg + 8) & (sd <= mg + 16)
    def pap(rho):
        b0 = blur(rng.standard_normal((1, 160, 160)).astype(np.float32), 1.5)[0]; b0 /= b0.std(); N = blur(rng.standard_normal((17, 160, 160)).astype(np.float32), 1.5); N /= N.std((1, 2), keepdims=True)
        return (np.sqrt(rho) * b0[None] + np.sqrt(1 - rho) * N).astype(np.float32)
    ink = np.zeros(17, np.float32); ink[10:17] = .6; paint = np.full(17, float(w @ ink), np.float32)   # same q0 level, ink deep only
    out, place = [], []
    for i in range(n):
        X = pap(.7); X[:, K] += ink[:, None]; Xo = pap(.3); B = pap(.3); Y = B.copy(); Y[:, K] += paint[:, None]
        out.append(letter_values(dict(REAL=X, OWN=Xo, HOST=B, TODAY=Y), w, core, ring, ring2)); place.append(f'p{i % npl}')
    F, pl = np.array(out), np.array(place); B_, _ = boot(diffs(F), pl); W = words(B_)
    exp = dict(DEPTH='INK', LAYERS='PAPYRUS', SKEW='NO GAP'); ok = all(W[k]['word'] == v for k, v in exp.items())
    O = dict(G4_pass=ok, expected=exp, got={p: W[p]['word'] for p in PROPS}, marks={p: W[p]['mark'] for p in PROPS}, detail=W, code=md5f(os.path.abspath(__file__)))
    json.dump(O, open(a.out, 'w'), indent=1, default=float); print(f"G4 {'PASS' if ok else 'FAIL'}: got {O['got']}; marks {O['marks']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='mode', required=True)
    m = s.add_parser('measure'); m.add_argument('cell'); m.add_argument('out'); m.add_argument('--limit', type=int, default=FULL)
    y = s.add_parser('synthetic'); y.add_argument('out')
    z = s.add_parser('analyse'); z.add_argument('out'); z.add_argument('npz', nargs=3)
    a = p.parse_args(); {'measure': measure, 'synthetic': synthetic, 'analyse': analyse}[a.mode](a)
