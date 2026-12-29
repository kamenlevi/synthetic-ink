"""lab gapfill, the test rules the test rules 0d6b991d: is real faint ink 'a smooth bright film with a rough top'? Reader-free, CPU, one reading.
Sample: TR2 (i)'s 449 letters (l4 finite in TR2_i.npz = RW.npz ok = TW.npz ok), never B; P1 / P2 = surface/out/GHALVES.json c8658f1a (printed, no word); pooled decides.
Per letter and site (own = the letter; placebo = its first NEAR site not cut, NEAR 1), on a window-clipped canvas (box + 40 px):
  CORE = TRATIO's CORE (K eroded > 4 px); RING = TRATIO's RING beyond 8 px (8 < d_out <= 20 px from K) AND tratio.ok_ring (papyrus, >= 4 px from any label, < 1 % zero voxels), the same shape at every site;
  per integer layer z = 0..16: FINE = x - G1.2 x and MIDDLE = G1.2 x - G3.31 x (tw.py 6b375a83's band_lrms arithmetic) -> log rms over CORE and over RING; brightness log mean and log median of CT over CORE and RING.
  FRACTIONAL s (sub-layer, never rint): each per-layer log statistic is linearly interpolated at t = s + o between floor(t) and floor(t)+1 (both inside 0..16), o = -3..+6.
  Delta X(o) = X(CORE) - X(RING); dCV_b(o) = Delta log rms_b(o) - Delta log mean(o)  (b = FINE, MIDDLE); beside: the median-brightness version.
Statistic: tratio.est (read_mix.est: sqrt(n) per place, places resampled, 4000 draws, 99 %). Windows per letter: BULK = mean dCV over o = +1, +2; TOP = mean over o = +3, +4, +5 (letters with all layers).
Words per band (PF0_GAPFILL.md): SMOOTH BULK if BULK's 99 % interval lies wholly below 0; ROUGH TOP if TOP's lies wholly above 0; else NOT SHOWN.
  Placebo (NEAR 1's own core vs its own ring) runs the same pipeline; if the placebo shows the same word in the same band, that band's word is decided on letter - placebo (paired) instead.
Bridges (else STOP): own CORE FINE / MIDDLE log rms at round(s) + o equal TW.npz LR[:, 0] (|d| <= 1e-5), own CORE log median at round(s) + o equals log RW.npz MZ[:, 0] exactly.
--dry: plants on NEAR 2 (no word, no letter or placebo value printed): a smooth bright film (+10 % of the core mean) and a rough skin (core detail x 1.3) at layers floor(s)+1..floor(s)+3.
CPU, nice >= 15, 4 threads, no reader, no GPU."""
import os, sys, json, time, argparse
os.environ.setdefault('OMP_NUM_THREADS', '4')
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tr2 as T2
import cv2
cv2.setNumThreads(4)
TR, E, np, cg5 = T2.TR, T2.E, T2.np, T2.cg5
HERE = f'{LB}/gapfill'; OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_GAPFILL.txt'
OFFS = np.arange(-3, 7); M, RING_IN, MINPX = 40, 8, TR.MINPX; SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi)
BANDS = ('FINE', 'MIDDLE'); BULK, TOP = (1, 2), (3, 4, 5)
R181, R181_MD5 = 'LABS/checks/work/deliver_v8/preregs/the test rules', '0d6b991d2253fe101c3cccd517e04010'
RW, RW_MD5 = f'{LB}/mr/out/RW.npz', 'ad299587fc9505a282c3ba544493933d'; TW, TW_MD5 = f'{LB}/mr/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
GH, GH_MD5 = f'{LB}/surface/out/GHALVES.json', 'c8658f1a5cd3a60cda3e611bf2364686'
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def pins():
    T2.pins()
    for f_, m_ in ((R181, R181_MD5), (RW, RW_MD5), (TW, TW_MD5), (GH, GH_MD5)): E.md5f(f_) == m_ or stop(f'{f_} is not {m_}')
# ---------------------------------------------------------------- geometry
_G = {}
def geom(k):
    key = (k.shape, k.tobytes())
    if key not in _G:
        F = TR.masks(k, M); dout = cv2.distanceTransform((~F['K']).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _G.clear(); _G[key] = dict(K=F['K'], CORE=F['CORE'].copy(), RING=F['RING'] & (dout > RING_IN))
    return _G[key]
def canvas(k, p, H, W):
    """-> slices, CORE and RING crops, cut (CORE or K lost px at the window edge), ring_cut (RING lost px)"""
    g = geom(k); oy, ox = p[0] - M, p[1] - M; y0, x0 = max(0, oy), max(0, ox); y1, x1 = min(H, oy + g['K'].shape[0]), min(W, ox + g['K'].shape[1])
    c = lambda A: A[y0 - oy:y1 - oy, x0 - ox:x1 - ox]; C, Kc, R = c(g['CORE']), c(g['K']), c(g['RING'])
    return (y0, y1, x0, x1), C, R, (C.sum() != g['CORE'].sum() or Kc.sum() != g['K'].sum()), R.sum() != g['RING'].sum()
# ---------------------------------------------------------------- the measure
def layer_stats(X, C, R):
    """X (17, h, w) float32 -> (2 regions CORE / RING, 4 stats lrmsF / lrmsM / log mean / log median, 17)"""
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in X]); out = np.full((2, 4, X.shape[0]), np.nan)
    for i, Rg in enumerate((C, R)):
        fi = (X - g1)[:, Rg].astype(np.float64); mi = (g1 - g2)[:, Rg].astype(np.float64); v = X[:, Rg].astype(np.float64)
        out[i, 0] = .5 * np.log(np.maximum((fi ** 2).mean(1), 1e-12)); out[i, 1] = .5 * np.log(np.maximum((mi ** 2).mean(1), 1e-12))
        with np.errstate(divide='ignore'): out[i, 2] = np.log(v.mean(1)); out[i, 3] = np.log(np.median(v, 1))
    out[~np.isfinite(out)] = np.nan; return out
def at_frac(A, s):
    """A (..., 17) per integer layer -> (..., len(OFFS)) at t = s + o, linear between floor(t) and floor(t) + 1 (nan outside 0..16)"""
    out = np.full(A.shape[:-1] + (len(OFFS),), np.nan)
    for j, o in enumerate(OFFS):
        t = s + o; z0 = int(np.floor(t)); f = t - z0
        if z0 < 0 or z0 > 16 or (f > 0 and z0 + 1 > 16): continue
        out[..., j] = A[..., z0] if f == 0 else (1 - f) * A[..., z0] + f * A[..., z0 + 1]
    return out
def site_stats(V, okr, k, p, plant=None, s=None):
    H, W = V.shape[1], V.shape[2]; (y0, y1, x0, x1), C, R, cut, rcut = canvas(k, p, H, W)
    if cut: return None, 'cut'
    if C.sum() < MINPX: return None, 'core < 20 px'
    Rg = R & okr[y0:y1, x0:x1]
    if rcut or Rg.sum() < MINPX: return None, 'ring cut or < 20 px'
    X = np.asarray(V[:, y0:y1, x0:x1], np.float32)
    if plant is not None: X = plant(X, C, (y0, y1, x0, x1), p, k, s)
    return layer_stats(X, C, Rg), 'ok'
# ---------------------------------------------------------------- letters
def letters():
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])
    np.array_equal(sel, np.load(RW)['ok']) or stop('letters differ from RW.npz ok'); np.array_equal(sel, np.load(TW)['ok']) or stop('letters differ from TW.npz ok')
    GHm = {str(a): b for a, b in json.load(open(GH))['place_half'].items()}; place = np.array([str(p) for p in z['place']])
    all(place[q] in GHm for q in np.flatnonzero(sel)) or stop('a place is not in GHALVES'); half = np.array([GHm.get(p, 0) for p in place])
    return z, K, sel, place, half
def sites(z, q, k, H, W):
    own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
    return own, [p for p in near if not canvas(k, p, H, W)[3]], near
# ---------------------------------------------------------------- statistics
def est(v, ok, place): return TR.est(v[ok][None], place[ok]) if ok.sum() >= 20 and len(set(place[ok])) >= 5 else (np.nan,) * 4
def f4(e): return f'{e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]' if np.isfinite(e[0]) else 'n/a'
def wmean(A, offs): j = [list(OFFS).index(o) for o in offs]; return A[..., j].mean(-1)      # nan unless every layer is there
def word(e, kind):
    if not np.isfinite(e[0]): return 'NOT SHOWN'
    if kind == 'BULK': return 'SMOOTH BULK' if e[2] < 0 else 'NOT SHOWN'
    return 'ROUGH TOP' if e[1] > 0 else 'NOT SHOWN'
# ---------------------------------------------------------------- run
def measure_all(P, z, K, sel, plant=None, which=('own', 'n1'), limit=None):
    """-> S (n, 2 sites own / N1, 2 regions, 4 stats, 17) per integer layer; drops"""
    n = len(K); S = np.full((n, 2, 2, 4, 17), np.nan); drop = {}; ws = sorted(set(z['w'][sel].tolist())); done = 0
    for w in ws:
        V = P.sv[w]; okr = TR.ok_ring(P, w); H, W = V.shape[1], V.shape[2]
        for q in np.flatnonzero(sel & (z['w'] == w)):
            if limit is not None and done >= limit: break
            k = K[q]; s = float(z['surf'][q]); own, nc, _ = sites(z, q, k, H, W); done += 1
            tgt = dict(own=own, n1=nc[0] if nc else None, n2=nc[1] if len(nc) > 1 else None)
            for i, nm in enumerate(which):
                p = tgt[nm]
                if p is None: drop[f'{nm}: no site'] = drop.get(f'{nm}: no site', 0) + 1; continue
                r, why = site_stats(V, okr, k, p, plant, s)
                if r is None: drop[f'{nm}: {why}'] = drop.get(f'{nm}: {why}', 0) + 1; continue
                S[q, i] = r
    return S, drop
def derived(S, s):
    """S (n, 2, 2, 4, 17) -> D (n, 2 sites, 4 stats, offs) = CORE - RING at fractional s + o"""
    D = np.full((S.shape[0], 2, 4, len(OFFS)), np.nan)
    for q in range(S.shape[0]):
        if np.isfinite(s[q]): D[q] = at_frac(S[q, :, 0] - S[q, :, 1], float(s[q]))
    return D
def bridges(S, z, sel):
    """own CORE FINE / MIDDLE log rms at round(s) + o vs TW.npz LR[:, 0]; own CORE median at round(s) + o vs RW.npz MZ[:, 0]"""
    Tw, Rw = np.load(TW), np.load(RW); allof = list(Tw['allof']); rr = np.rint(np.asarray(z['surf'], float)).astype(int); dt, dm, nt, nm_ = 0., 0., 0, 0
    for q in np.flatnonzero(sel & np.isfinite(S[:, 0, 0, 0, 0])):
        for o in OFFS:
            zz = rr[q] + o
            if not 0 <= zz < 17: continue
            j = allof.index(int(o)); a = Tw['LR'][q, 0, :, j]
            if np.isfinite(a).all(): dt = max(dt, float(np.abs(S[q, 0, 0, :2, zz] - a).max())); nt += 1
            b = Rw['MZ'][q, 0, j]
            if np.isfinite(b): dm = max(dm, abs(float(S[q, 0, 0, 3, zz]) - float(np.log(b)))); nm_ += 1
    return dt, nt, dm, nm_
def report(D, sel, place, half, site, tag):
    """per-layer lines and the window estimates for one site (0 own, 1 placebo) -> {(band, window): est}"""
    lines = []; res = {}; d = D[:, site]
    lines.append(f'{tag}: per layer o at fractional s + o (CORE - RING; 99 %, places resampled; letters / places):')
    for j, o in enumerate(OFFS):
        ok = sel & np.isfinite(d[:, :, j]).all(1); e = [est(d[:, x, j], ok, place) for x in range(4)]
        cv = [est(d[:, b, j] - d[:, 2, j], ok, place) for b in (0, 1)]; cvm = [est(d[:, b, j] - d[:, 3, j], ok, place) for b in (0, 1)]
        lines.append(f'  s{o:+d} ({ok.sum()} / {len(set(place[ok]))}): dlrms FINE {f4(e[0])} MIDDLE {f4(e[1])}; dlog mean {f4(e[2])}, dlog median {f4(e[3])} | '
                     f'dCV FINE {f4(cv[0])} MIDDLE {f4(cv[1])} | beside, median brightness: dCV FINE {f4(cvm[0])} MIDDLE {f4(cvm[1])}')
        lines.append(f'      P1 / P2 (no word): dCV FINE {f4(est(d[:, 0, j] - d[:, 2, j], ok & (half == 1), place))} / {f4(est(d[:, 0, j] - d[:, 2, j], ok & (half == 2), place))}; '
                     f'MIDDLE {f4(est(d[:, 1, j] - d[:, 2, j], ok & (half == 1), place))} / {f4(est(d[:, 1, j] - d[:, 2, j], ok & (half == 2), place))}')
    for kind, offs in (('BULK', BULK), ('TOP', TOP)):
        for b, nb in enumerate(BANDS):
            v = wmean(d[:, b] - d[:, 2], offs); vm = wmean(d[:, b] - d[:, 3], offs); ok = sel & np.isfinite(v) & np.isfinite(vm)
            e = est(v, ok, place); res[(nb, kind)] = (e, v, ok)
            lines.append(f'  {tag} {kind} s{offs[0]:+d}..s{offs[-1]:+d} {nb}: mean dCV {f4(e)} ({ok.sum()} letters, {e[3]} places) -> {word(e, kind)}; '
                         f'P1 {f4(est(v, ok & (half == 1), place))}, P2 {f4(est(v, ok & (half == 2), place))} (no word); beside, median brightness {f4(est(vm, ok, place))}')
    return lines, res
def run(a):
    me = E.md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_GAPFILL.txt does not name this code {me}')
    f_out = f'{OUT}/GAPFILL.npz'; os.path.exists(f_out) and stop('GAPFILL.npz exists: no second run')
    pins(); t0 = time.time(); z, K, sel, place, half = letters(); P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())])
    print(f'lab gapfill (filed (181) 0d6b991d), code {me}: TR2 (i) {int(sel.sum())} letters, {len(set(place[sel]))} places (P1 {int((sel & (half == 1)).sum())}, P2 {int((sel & (half == 2)).sum())})', flush=True)
    S, drop = measure_all(P, z, K, sel); print(f'measured in {time.time() - t0:.0f} s; drops: {json.dumps(drop)}', flush=True)
    dt, nt, dm, nm_ = bridges(S, z, sel); print(f'BRIDGE own CORE FINE / MIDDLE log rms at round(s) + o vs TW.npz: largest |d| {dt:.2e} on {nt} letter-layers (<= 1e-5); own CORE log median vs log RW.npz MZ: largest |d| {dm:.2e} on {nm_} (must be 0)', flush=True)
    (dt <= 1e-5 and dm == 0 and nt > 1000 and nm_ > 1000) or stop('bridge failed')
    s = np.where(sel, np.asarray(z['surf'], float), np.nan); D = derived(S, s)
    lo, ro = report(D, sel, place, half, 0, 'LETTER (own core vs own ring)'); lp, rp = report(D, sel, place, half, 1, 'PLACEBO (NEAR 1 core vs its own ring)'); print('\n'.join(lo + lp), flush=True)
    print('WORDS (pooled decides; per band):', flush=True); words = {}
    for (nb, kind), (e, v, ok) in ro.items():
        w_ = word(e, kind); ep, vp, okp = rp[(nb, kind)]; pw = word(ep, kind); both = ok & okp; ed = est(v - vp, both, place)
        if w_ != 'NOT SHOWN' and pw == w_: w2 = word(ed, kind); line = f'placebo ALSO shows it ({f4(ep)}) -> decided on letter - placebo {f4(ed)} ({both.sum()} letters): {w2}'; w_ = w2
        else: line = f'placebo {f4(ep)} -> {pw}; beside, letter - placebo {f4(ed)} ({both.sum()} letters)'
        words[f'{nb} {kind}'] = w_; print(f'  {nb:6s} {kind}: {w_}   (letter {f4(e)}; {line})', flush=True)
    os.makedirs(OUT, exist_ok=True); tmp = f'{OUT}/GAPFILL.tmp.npz'
    np.savez(tmp, S=S, D=D, sel=sel, place=place, half=half, offs=OFFS, bands=np.array(BANDS), meta=json.dumps(dict(code=me, drop=drop, words=words, bridge=[dt, nt, dm, nm_])))
    os.replace(tmp, f_out); print(f'saved {f_out} md5 {E.md5f(f_out)}; {time.time() - t0:.0f} s', flush=True)
def dry(a):
    """plants on NEAR 2 (never the letter, never the placebo site's values): prints planted - bare only"""
    pins(); z, K, sel, place, half = letters(); P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())])
    def film(X, C, b, p, k, s):
        Y = X.copy(); g = geom(k); oy, ox = p[0] - M, p[1] - M; Kc = g['K'][b[0] - oy:b[1] - oy, b[2] - ox:b[3] - ox].astype(np.float32); Kc = cv2.GaussianBlur(Kc, (0, 0), 1.)
        for zz in range(int(np.floor(s)) + 1, int(np.floor(s)) + 4):
            if 0 <= zz < 17: Y[zz] += .1 * float(X[zz][C].mean()) * Kc
        return Y
    def skin(X, C, b, p, k, s):
        Y = X.copy(); g = geom(k); oy, ox = p[0] - M, p[1] - M; Kc = g['K'][b[0] - oy:b[1] - oy, b[2] - ox:b[3] - ox].astype(np.float32); Kc = cv2.GaussianBlur(Kc, (0, 0), 1.)
        for zz in range(int(np.floor(s)) + 1, int(np.floor(s)) + 4):
            if 0 <= zz < 17: g8 = cv2.GaussianBlur(X[zz], (0, 0), 8.); Y[zz] = X[zz] + .3 * Kc * (X[zz] - g8)
        return Y
    s = np.where(sel, np.asarray(z['surf'], float), np.nan); B, _ = measure_all(P, z, K, sel, None, ('n2',), a.limit); Db = derived(B, s)
    for nm, pl, expect in (('FILM (+10 % of core mean, K blurred 1 px)', film, 'dlog mean ~ +.095, dlrms ~ 0, dCV ~ -.095 where both straddling layers are planted'),
                           ('SKIN (detail beyond G8 x 1.3 on K)', skin, 'dlog mean ~ 0, dlrms ~ +.26, dCV ~ +.26 where both straddling layers are planted')):
        Pd, _ = measure_all(P, z, K, sel, pl, ('n2',), a.limit); Dp = derived(Pd, s); dd = Dp[:, 0] - Db[:, 0]; ok = np.isfinite(dd).all((1, 2))
        print(f'DRY {nm} on NEAR 2 of {ok.sum()} letters (planted - bare, median over letters; expect {expect}):', flush=True)
        for j, o in enumerate(OFFS):
            m = np.median(dd[ok, :, j], 0); print(f'  s{o:+d}: dlrms FINE {m[0]:+.4f} MIDDLE {m[1]:+.4f}; dlog mean {m[2]:+.4f}; dCV FINE {m[0] - m[2]:+.4f} MIDDLE {m[1] - m[2]:+.4f}', flush=True)
        for kind, offs in (('BULK', BULK), ('TOP', TOP)):
            v = [wmean(dd[:, b] - dd[:, 2], offs) for b in (0, 1)]; print(f'  window {kind}: median dCV FINE {np.nanmedian(v[0][ok]):+.4f} MIDDLE {np.nanmedian(v[1][ok]):+.4f}', flush=True)
    # interpolation self-test: at_frac on a ramp returns the ramp
    A = np.arange(17.); r = at_frac(A, 5.3); print(f'DRY at_frac ramp at s 5.3: {r.tolist()} (expect s + o)', flush=True); np.allclose(r, 5.3 + OFFS) or stop('at_frac')
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); ap.add_argument('--limit', type=int, default=80); a = ap.parse_args()
    dry(a) if a.dry else run(a)
