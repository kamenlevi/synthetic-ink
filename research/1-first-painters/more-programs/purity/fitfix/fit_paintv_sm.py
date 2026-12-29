"""lab fitfix drop-in for the painter lab's fit_paintv.py 099a8457: the test rules's return path (the test rules 1365d4d3) + the painter lab's 12:40 needs.
Report-only lab code; the painter lab files it. Same command line and printed output as fit_paintv.py, plus:
  --mask old|same|same3  old = as filed (REAL through al; BLANK, TODAY, P1, P3, P4 through bl) | same = EVERY side through al & bl (default)
                         | same3 = every side, the own-window bare control too, through al & bl & om
  --ref host|own         the law's aims (REAL's effect) against BLANK at the painter's host (as filed), or against the bare spot in the
                         letter's OWN window (needs same3); paints are always measured against their own host
  --scroll all|PHerc0814|PHerc0139   the cell's letters of that scroll (their FIT / CHECK halves are the cell's)
  --runall DUMP.npz      every configuration in one process (old/all; same x all/0814/0139; same3+own x all/0814/0139), per-letter values dumped
Unchanged from fit_paintv: the letter loop (its lines 5-12, seeds 78 / 7801 / 7802), num(), line(), the shrinkage (7804), the law, the 4 tuning rounds (7803), the table.
Two additions (PREREG.md): num() gives NaN when the 16-34 px reference ring has <= 30 pixels (only possible under same / same3; the letter filter
keeps >= 150 there under old); a law is fitted only for >= 30 letters and >= 6 places in FIT.
OWN = the letter's outline at the NEAREST bare place in its own source window: lab halo halo_ctrl.py's MOVED rule, first draw (seed [7810, i, 0]).
Loader: only the needed painted items, as main4so.Ink reads them (lab halo today_light.py's way; gate4.Ink's full load peaks over 4 GB):
ITEMS3 rows, items3.outline(), the md5-checked D_A3 chunk slice, gate4.Ink.level's formula, the dials' per-scroll t / ts / floor.
Its correctness is tested end to end by the regression: --mask old reproduces the painter lab's fit_c.log and LAW_c.json exactly (check_r0.py).

       (LE_DIALS = the painter lab's dials folder, as for fit_paintv)"""
import argparse, hashlib, json, os, sys, time
H = os.path.dirname(os.path.abspath(__file__)); FN = H if os.path.exists(f'{H}/fit_paintv.py') else 'LABS/first_painters/code/proxy4/next'; F4 = os.path.dirname(FN)
import cv2, numpy as np
FIT_MD5 = '099a845718955981eae6c25f5c5da5f7'; UNIT, V2D, LAWS = 'e86df84be059ccf3b7feed08273bd655', '389b632c04c7b681a8009713cf0ca376', 'fe30d6a4ce5b68ffb905a63b9f6b32ef'
ANN = ((30, 60), (60, 90), (90, 120), (120, 160), (160, 200)); RINGS = ((2, 4), (4, 8), (8, 14)); BANDS7 = tuple((k, k + 2) for k in range(0, 14, 2)); MIN_N, MIN_PL = 30, 6     # BANDS7: (85)'s 2-px bands for the ink margin (amendment 2)
PC_LAW = dict(halo_s=.31, halo_far=.6)                                                       # positive control: P3's own halo term at the smallest filed size
SCROLLS = ('PHerc0814', 'PHerc0139')
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
assert md5f(f'{FN}/fit_paintv.py') == FIT_MD5, 'REFUSED: fit_paintv.py is not 099a8457'
sys.path[:0] = [FN, F4]; import paintv as V, a3data as A, items3, diag_ct as DC
w = None                                                                                      # ink depth weights (gate4.Ink.q0), set by load()
# ---- fit_paintv.py 099a8457 lines 8, 14-17, 26 (num: + the 16-34 ring guard; far: sd as an argument) ----
def far(T, pp, sd): return pp & (cv2.distanceTransform((~((T > 64) & (sd > 4))).astype(np.uint8), cv2.DIST_L2, 5) > 8)      # papyrus at least 8 px from any OTHER labelled ink
def num(X, K, sd, ok, st):
    X = (X.astype(np.float32) - st[0]) / st[1]; N = ok & (sd >= 16) & (sd <= 34); m = np.tensordot(w, X, 1); b = [V.blur(m[None], s)[0] for s in (0, 1, 2, 4, 8)]; nn = N.sum() > 30
    o = [float(np.log((b[i] - b[i + 1])[K].var() / (b[i] - b[i + 1])[N].var())) if nn else np.nan for i in range(4)]
    for lo, hi in ((2, 8), (8, 14)): z = ok & (sd > lo) & (sd <= hi); o.append(float(m[z].mean() - m[N].mean()) if z.sum() > 30 and nn else np.nan)
    k = X[:, K]; k = k - k.mean(1, keepdims=True); C = k @ k.T; C = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); return o + [float(np.diag(C, 1).mean()), float(m[K].mean() - m[N].mean()) if nn else np.nan]
def line(T, B, ok): d = np.nanmean(T[ok], 0) - np.nanmean(B[ok], 0); s = np.nanvar(T[ok], 0) - np.nanvar(B[ok], 0); return d, np.sign(s) * np.sqrt(np.abs(s))
# ---------------------------------------------------------------------------------------------------------------------
def prof_bands(bands):
    """band means (sd in (lo, hi]) minus the 16-34 px ring mean (num()'s halo convention); NaN for bands of <= 30 px"""
    def f(X, K, sd, ok, st):
        X = (X.astype(np.float32) - st[0]) / st[1]; N = ok & (sd >= 16) & (sd <= 34); m = np.tensordot(w, X, 1)
        if N.sum() <= 30: return [np.nan] * len(bands)
        return [float(m[z].mean() - m[N].mean()) if z.sum() > 30 else np.nan for z in (ok & (sd > lo) & (sd <= hi) for lo, hi in bands)]
    return f
prof, prof7 = prof_bands(RINGS), prof_bands(BANDS7)
def own_spot(i, r, K, sd, Ts, Ps, kp):
    """lab halo halo_ctrl.py place(rng, 'MOVED') unchanged, draw k = 0: nearest bare place beside the letter in its own window"""
    rng = np.random.default_rng([7810, i, 0]); H_, W_ = Ts.shape
    for t in range(750):
        lo_, hi_ = ANN[t // 150]; rho, th = rng.uniform(lo_, hi_), rng.uniform(0, 2 * np.pi); y, x = int(r[4]) + int(round(rho * np.sin(th))), int(r[5]) + int(round(rho * np.cos(th)))
        if not (0 <= y <= H_ - 160 and 0 <= x <= W_ - 160): continue
        Tc, Pc = Ts[y:y + 160, x:x + 160], Ps[y:y + 160, x:x + 160]
        if ((Tc >= 64) & (sd <= 4)).any() or Pc[K].mean() < kp: continue
        ok = far(Tc, Pc, sd)
        if (ok & (sd >= 16) & (sd <= 34)).sum() < 150 or (ok & (sd >= 2) & (sd <= 8)).sum() < 150: continue
        return y, x, ok
    return None
def load(a, c, own=True):
    """fit_paintv lines 4-12 with the light loader -> letters L (fit_paintv's order), places g, FIT split, scrolls"""
    global w
    f = int(c[0]); cg5, px, a2, run = A.frozen(); t0 = time.time(); D = A.Data(a.pack, f); d = f'{a.ink}/ink_{c}'
    J = json.load(open(f'{d}/INK.json')); PJ = json.load(open(f'{d}/A3_{c}/PAINT_A3_{c}.json')); n = PJ['items']
    assert not J['dry'] and not PJ['dry'] and PJ['complete'] and n == 5120 and J['split_md5'] == A.md5f(a.split) and A.md5f(f'{d}/LAWS.json') == LAWS, 'REFUSED: not the painted set main4so.Ink accepts'
    e_ = os.environ['LE_DIALS']; assert A.md5f(f'{e_}/unit.npy') == UNIT and A.md5f(f'{e_}/V2.json') == V2D, 'REFUSED: other dials'; DV = json.load(open(f'{e_}/V2.json')); w = DC.lean(np.load(f'{e_}/unit.npy'))[0]
    I = np.load(f'{d}/ITEMS3_{c}.npz')['items']; assert len(I) == n; P = items3.cg5.Pack(a.pack, f, 'train'); assert P.names == D.names; print(f'{c}: loaded in {time.time() - t0:.0f} s', flush=True)
    cut = lambda x, y, z: np.array(x[..., y:y + 160, z:z + 160]); first = {}
    for i in np.random.default_rng([78, A.CELLS.index(c)]).permutation(len(I)): first.setdefault(int(I[i, 2]), int(i))
    Cd = []
    for i in list(first.values())[:a.limit]:                                                  # fit_paintv lines 6-9
        r = I[i]; s, h = P.names[r[3]], P.names[r[6]]; K, M, _ = items3.outline(P, r); X, B = cut(D.V(s), r[4], r[5]), cut(D.V(h), r[7], r[8]); sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
        al, bl = far(cut(D.T(s), r[4], r[5]), cut(D.P(s), r[4], r[5]), sd), far(cut(D.T(h), r[7], r[8]), cut(D.P(h), r[7], r[8]), sd)
        if K.sum() < 150 or min((al & (sd >= 16) & (sd <= 34)).sum(), (bl & (sd >= 16) & (sd <= 34)).sum(), (al & (sd >= 2) & (sd <= 8)).sum()) < 150: continue
        Cd.append(dict(i=i, r=r, s_=s, h_=h, X=X, B=B, K=K, M=M, sd=sd, al=al, bl=bl))
    ch = {}
    def delta(i):                                                                             # main4so.Ink's painted item i (D_A3 chunks of 128, md5-checked)
        a0 = (i // 128) * 128; b = f'D_A3_{c}_{a0:05d}.npz'
        if b not in ch:
            ch.clear(); assert A.md5f(f'{d}/A3_{c}/{b}') == PJ['files'][b], 'REFUSED: painted file changed'; y = np.load(f'{d}/A3_{c}/{b}'); assert int(y['first']) == a0 and y['d'].dtype == np.int16; ch[b] = (y['d'], y['off'])
        dd, of = ch[b]; j = i - a0; return dd[:, of[j]:of[j + 1]].copy()
    for x in sorted(Cd, key=lambda x: x['i']):                                                # chunk by chunk; the list keeps fit_paintv's order
        q = delta(x['i']); assert q.shape == (17, x['M'].sum()) and x['K'].sum() == x['r'][9]; x['e0'] = q
    ch.clear(); L, g, sc = [], [], []
    for x in Cd:                                                                              # fit_paintv lines 10-12
        i, r, s, h = x['i'], x['r'], x['s_'], x['h_']; e = np.asarray(x.pop('e0') / 128., np.float32); lv = float((w @ e)[x['K'][x['M']]].mean() / float(px.norm_stats(D, [h])[0][1]))   # gate4.Ink.level
        if lv <= 1e-2: continue
        scr = P.w[r[3]]['sample']; gr = np.random.default_rng([7801, i]); v = DV['S'][scr]; e = e * np.clip(max(v['t'] + v['ts'] * gr.standard_normal(), DV['floor']) / lv, 0, 12)
        L.append(dict(i=i, s=px.norm_stats(D, [s])[0], h=px.norm_stats(D, [h])[0], X=x['X'], B=x['B'], K=x['K'], M=x['M'], sd=x['sd'], al=x['al'], bl=x['bl'], e=e, win=s, host=h, comp=int(r[2]), yx=(int(r[4]), int(r[5])))); g.append(D.seg[s]); sc.append(scr)
    del Cd
    if own:                                                                                   # OWN: nearest bare place in the letter's own window (the painter lab's need 2)
        for x in L:
            Ts, Ps = D.T(x['win']), D.P(x['win']); kp = float(Ps[x['yx'][0]:x['yx'][0] + 160, x['yx'][1]:x['yx'][1] + 160][x['K']].mean()); q = own_spot(x['i'], (None, None, None, None, x['yx'][0], x['yx'][1]), x['K'], x['sd'], Ts, Ps, kp)
            if q is None: x['om'] = None; x['oyx'] = (-1, -1); continue
            y, z, ok = q; x['Xo'] = cut(D.V(x['win']), y, z); x['om'] = ok; x['oyx'] = (y, z)
    gp = np.unique(g, return_inverse=True)[1]; fit = np.isin(gp, np.random.default_rng(7802).permutation(gp.max() + 1)[::2])
    print(f'{c}: {len(L)} letters built in {time.time() - t0:.0f} s' + (f', own-window spot for {sum(x["om"] is not None for x in L)}' if own else ''), flush=True)
    return L, gp, fit, np.array(sc), np.array([str(D.seg[x['win']]) for x in L]), t0
def msk(x, side, mode):
    if mode == 'old': return x['al'] if side == 'REAL' else x['bl']
    if mode == 'same': return x['al'] & x['bl']
    return x['al'] & x['bl'] & x['om']
def kind(L, n, law, mode, f=num):
    """fit_paintv's kind() with the mask of the mode; OWN = own-window bare spot, PC = REAL plus a known halo (positive control)"""
    o = []
    for x in L:
        if n == 'REAL': o.append(f(x['X'], x['K'], x['sd'], msk(x, 'REAL', mode), x['s'])); continue
        if n == 'OWN': o.append(f(x['Xo'], x['K'], x['sd'], msk(x, 'OWN', mode), x['s'])); continue
        if n == 'PC':
            hz = V.apply('P3', PC_LAW, x['X'], x['K'], x['M'], np.zeros((x['X'].shape[0], int(x['M'].sum())), np.float32), float(x['s'][1]), w, np.random.default_rng([7809, x['i']])); y = x['X'].copy(); y[:, x['M']] = np.clip(np.rint(y[:, x['M']].astype(np.float32) + hz), 0, 255).astype(np.uint8)
            o.append(f(y, x['K'], x['sd'], msk(x, 'REAL', mode), x['s'])); continue
        y = x['B'].copy()
        if n != 'BLANK': e = x['e'] if n == 'TODAY' else V.apply(n[:2], law, x['B'], x['K'], x['M'], x['e'], float(x['h'][1]), w, np.random.default_rng([7803, x['i'], ord(n[1])])); y[:, x['M']] = np.clip(np.rint(y[:, x['M']].astype(np.float32) + e), 0, 255).astype(np.uint8)
        o.append(f(y, x['K'], x['sd'], msk(x, n, mode), x['h']))
    return np.array(o, np.float64)
NAMES = [f'grain {l}-{h_}' for l, h_ in V.BANDS] + ['halo 2-8', 'halo 8-14', 'layers together', 'strength']
def fit_law(L, g, fit, sc, mode, ref, R, B, T, O, c, t0, out):
    """fit_paintv lines 27-37 for the letters L (R, B, T, O = their precomputed REAL / BLANK / TODAY / OWN values); prints its block -> law, P1 / P3 / P4 values"""
    Ref = B if ref == 'host' else O; (rm, rs), (tm, ts) = line(R, Ref, fit), line(T, B, fit)
    se = np.std([line(R, Ref, np.flatnonzero(fit)[np.concatenate([np.flatnonzero(g[fit] == q) for q in np.random.default_rng([7804, k]).choice(np.unique(g[fit]), len(np.unique(g[fit])))])])[0][:4] for k in range(400)], 0); raw = rm[:4].copy(); rm[:4] = raw * np.maximum(1 - (se / np.where(raw == 0, 1e-9, raw)) ** 2, 0)      # a mean that is no larger than its own error becomes 0 (positive-part shrinkage, places redrawn)
    law = dict(grain_m=rm[:4].tolist(), grain_s=np.maximum(rs[:4], 0).tolist(), halo_s=float(np.sqrt(max(max(rs[4], 0) ** 2 - max(ts[4], 0) ** 2, 0))), halo_far=float(np.clip(max(rs[5], 0) / max(rs[4], 1e-3), 0, 1)), layers_a=.15); aim = {k: np.array(law[k]) for k in ('grain_m', 'grain_s')}; hs = law['halo_s']
    for _ in range(4):                                                                                  # the numbers are set so that the PAINTED letters show the real effect, not so that the dial equals it
        m, s = line(kind(L, 'P1', law, mode), B, fit); law['grain_m'] = (np.array(law['grain_m']) + .8 * (aim['grain_m'] - m[:4])).tolist(); law['grain_s'] = np.clip(np.array(law['grain_s']) * np.clip(aim['grain_s'] / np.maximum(s[:4], .02), .5, 2), 0, 1.5).tolist()
        d = line(kind(L, 'P4', law, mode), B, fit)[0][6]; law['layers_a'] = float(np.clip(law['layers_a'] * np.sqrt(np.clip(min(rm[6], -1e-4) / min(d, -1e-4), .25, 4)), 0, 1)); s = line(kind(L, 'P3', law, mode), B, fit)[1][4]; law['halo_s'] = float(np.clip(law['halo_s'] * np.clip(rs[4] / max(s, .02), .5, 2), 0, 1)) if hs else 0.
    out(f'{c}: {len(L)} letters, {len(np.unique(g))} places, FIT {fit.sum()} / CHECK {(~fit).sum()}, scrolls {dict(zip(*np.unique(sc, return_counts=True)))}, {time.time() - t0:.0f} s\n   mean grain change measured {raw.round(3).tolist()}, its error {se.round(3).tolist()}, used {rm[:4].round(3).tolist()}\n   law {json.dumps({k: np.round(v, 3).tolist() for k, v in law.items()})}')
    Z = dict(REAL=R, TODAY=T) | {n: kind(L, n, law, mode) for n in ('P1', 'P3', 'P4')}
    if ref == 'own': Z['OWN'] = O
    for nm, ok in (('FIT', fit), ('CHECK', ~fit)):
        out(f'   {nm}: effect against bare papyrus, mean (spread between letters)'); out('      ' + ' ' * 6 + ''.join(f'{n:>18s}' for n in NAMES))
        for n, t in Z.items(): m, s = line(t, B, ok); out(f'      {n:6s}' + ''.join(f'{x:+10.3f} ({y:+.2f})' for x, y in zip(m, s)))
        if ref == 'own': m, s = line(R, O, ok); out(f'      {"R-OWN":6s}' + ''.join(f'{x:+10.3f} ({y:+.2f})' for x, y in zip(m, s)))
    return law, Z
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'out')]; p.add_argument('--limit', type=int, default=700); p.add_argument('--mask', choices=['old', 'same', 'same3'], default='same'); p.add_argument('--ref', choices=['host', 'own'], default='host')
    p.add_argument('--scroll', choices=['all', *SCROLLS], default='all'); p.add_argument('--runall', default=None); p.add_argument('--filed', default='LABS/first_painters/data/teach/paintv'); a = p.parse_args()
    assert not (a.ref == 'own' and a.mask != 'same3'), 'REFUSED: --ref own needs --mask same3 (the own-window spot read through the same pixels)'
    cv2.setNumThreads(1); c = a.cell; code = {f: md5f(f'{FN}/{f}') for f in ('paintv.py', 'fit_paintv.py')} | {'fit_paintv_sm.py': md5f(os.path.abspath(__file__))}
    L, g, fit, sc, place, t0 = load(a, c, own=bool(a.runall) or a.mask == 'same3')
    log = []; out = lambda s: (print(s, flush=True), log.append(s))
    def group(mode, scroll):
        sel = np.ones(len(L), bool) if scroll == 'all' else sc == scroll
        if mode == 'same3': sel &= np.array([x['om'] is not None for x in L])
        return np.flatnonzero(sel)
    def run(mode, ref, scroll, cache):
        ix = group(mode, scroll); Ls = [L[j] for j in ix]; gs, fs = g[ix], fit[ix]
        if mode not in cache:                                                                   # per mask: every side for every letter that has it
            al = group(mode, 'all'); La = [L[j] for j in al]; Q = {n: kind(La, n, None, mode) for n in ('REAL', 'BLANK', 'TODAY')}
            if mode == 'same3': Q['OWN'] = kind(La, 'OWN', None, mode)
            cache[mode] = (al, Q)
        al, Q = cache[mode]; pos = np.searchsorted(al, ix); R, B, T = Q['REAL'][pos], Q['BLANK'][pos], Q['TODAY'][pos]; O = Q['OWN'][pos] if 'OWN' in Q else None
        out(f'=== CONFIG mask={mode} ref={ref} scroll={scroll}')
        if len(Ls) < MIN_N or len(np.unique(gs[fs])) < MIN_PL: out(f'{c}: {len(Ls)} letters, {len(np.unique(gs))} places, FIT places {len(np.unique(gs[fs]))}: too few for a law (>= {MIN_N} letters, >= {MIN_PL} FIT places)'); return None, None, ix
        law, Z = fit_law(Ls, gs, fs, sc[ix], mode, ref, R, B, T, O, c, t0, out); return law, Z, ix
    if not a.runall:
        law, Z, ix = run(a.mask, a.ref, a.scroll, {})
        json.dump(dict(cell=c, law=law, letters=len(ix), split=A.md5f(a.split), code=code, mask=a.mask, ref=a.ref, scroll=a.scroll), open(a.out, 'w'), indent=1); out(f'   {time.time() - t0:.0f} s'); return
    filed = json.load(open(f'{a.filed}/LAW_{c}.json'))['law']; cache = {}; laws = {}; Dm = {}
    for mode, ref, scroll in [('old', 'host', 'all')] + [('same', 'host', s) for s in ('all', *SCROLLS)] + [('same3', 'own', s) for s in ('all', *SCROLLS)]:
        law, Z, ix = run(mode, ref, scroll, cache); k = f'{mode}|{ref}|{scroll}'; laws[k] = dict(law=law, letters=len(ix))
        if Z is not None:
            for n in ('P1', 'P3', 'P4'): Dm[f'{k}|{n}'] = Z[n]
            Dm[f'{k}|ix'] = ix
        out(f'   {time.time() - t0:.0f} s')
    for mode in ('old', 'same', 'same3'):                                                       # per mask, every letter: the filed laws painted again, the positive control, the ring means
        al, Q = cache[mode]; La = [L[j] for j in al]; Dm[f'{mode}|ix'] = al
        for n, v in Q.items(): Dm[f'{mode}|{n}'] = v
        for n in ('P1', 'P3', 'P4'): Dm[f'{mode}|{n}f'] = kind(La, n, filed, mode)
        Dm[f'{mode}|PC'] = kind(La, 'PC', None, mode); Dm[f'{mode}|n_ring'] = np.array([[(msk(x, 'REAL', mode) & (x['sd'] > lo) & (x['sd'] <= hi)).sum() for lo, hi in RINGS] + [(msk(x, 'REAL', mode) & (x['sd'] >= 16) & (x['sd'] <= 34)).sum()] for x in La])
        for n in ('REAL', 'BLANK', 'TODAY', 'PC') + (('OWN',) if mode == 'same3' else ()): Dm[f'{mode}|prof_{n}'] = kind(La, n, None, mode, f=prof)
        for n in ('REAL', 'BLANK', 'TODAY') + (('OWN',) if mode == 'same3' else ()): Dm[f'{mode}|prof7_{n}'] = kind(La, n, None, mode, f=prof7)
        Dm[f'{mode}|n_band7'] = np.array([[(msk(x, 'REAL', mode) & (x['sd'] > lo) & (x['sd'] <= hi)).sum() for lo, hi in BANDS7] for x in La])
        out(f'   per-letter values for mask {mode}: {len(al)} letters, {time.time() - t0:.0f} s')
    np.savez_compressed(a.runall, **Dm, item=np.array([x['i'] for x in L]), comp=np.array([x['comp'] for x in L]), place=place, g=g, fit=fit, scroll=sc, win=np.array([x['win'] for x in L]), host=np.array([x['host'] for x in L]),
                        oyx=np.array([x.get('oyx', (-1, -1)) for x in L]), cell=np.array(c), names=np.array(NAMES), code=np.array(json.dumps(code)), filed=np.array(json.dumps(filed)), laws=np.array(json.dumps(laws)))
    json.dump(dict(cell=c, laws=laws, letters=len(L), split=A.md5f(a.split), code=code, dump=a.runall), open(a.out, 'w'), indent=1); open(a.out[:-5] + '.log', 'w').write('\n'.join(log) + '\n'); out(f'   {time.time() - t0:.0f} s')
if __name__ == '__main__': main()
