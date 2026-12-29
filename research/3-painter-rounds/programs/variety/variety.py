"""
REAL: the teacher-labelled faint letters of both Paris4 halves, per-letter values as filed: T_P4_VC_P4A.json 9dc74c58 (1 351 letters), T_P4_VC_P4B.json cd2ef462 (1 264) (fe3host/methodB.py bcf84ffc 'targets VC',
  basics.py 9ab417d2 real(): x = own - NEAR 1, placebo pl = NEAR 2 - NEAR 1, frame s = tr2's surface). Outlines for the diversity rows: rebuilt here from the P4 pack's VC teacher (t_0.npy) by methodB's chain
  (cg5 L75 components of t >= 128, & papyrus), matched to each filed letter by (window, area, box h, box w); a letter with no unique match is left out of the diversity rows only (count printed).
PAINTED: exactly as Round 2 trains: the painter lab train3c6.py 2b10a508 build() = train3p4r2.py 6dacd7bb build(..., 'T1R0') (imported unchanged, md5 asserted) + c6dial (F per role, no draw), seed 511, cell 0B.
  Pair i of batch k = z.paint.duo(default_rng([sm, 8686, k, i])), as MixB / MixD draw it (L2 / L4's pairs 0-1 are the same draws). Self-check: z.at(k), k = 0..2, LOG entries equal the direct draws byte for byte.
  Arms on the SAME draws: T (F = f_cell('T') = 1.6279), U (F 1.36 = M0); C6 = P_FE3 0.505 (RESULT_C6 P*), F_T (letters identical to T by construction; asserted; only the context rows use it).
  Per painted letter (view a = Ka on ua, view b = Kb on ub): difftable.py 1b560b63 view_stats (imported, unchanged), frames E4 (= the painter's s4) and E3 (efree surface of the bare host under K, real's frame analogue);
  shape rows on the letter's own component (Kown, as TABLE v2.1); strength k_FE3 = F x sE / KREF_H from the dial log; the law's f and depth shift from a pass-through wrapper on ink.use.
ROWS (each by half; graded against PRE-FILED bands, see PF0_VARIETY.md):
  CLEAN rows (no site noise): graded statistic = the 5-95 % range (W90); SD and IQR beside.  K area, K box h, K box w, stroke width (shape[0,1,2,5]); orientation (shape[4]): axial circular SD (deg); grey at s+1 in CORE.
  NOISY rows (letter - NEAR 1 on real): graded statistic = the noise-corrected SD = sqrt(max(var x - var pl, 0)) over letters with a placebo; painted: plain SD (exact host, no site noise). A real row is
    MEASURABLE only if the 99 % place-bootstrap lower bound of (var x - var pl) > 0; else 'not measurable per letter' (no grade). Rows: core dose; depth o = -1..+4 (frame s); EDGE 9 bins; dCV FINE / MIDDLE at s+1, s+2.
  CONTEXT: share of letters with other ink in the K + 24 px canvas (T, U, C6), graded on the share itself.
  DIVERSITY (outlines): shape distance = 1 - soft IoU of the outlines centred on their centroids (192 px canvas, 4 x 4 block means); per subsample of N0 = 400 letters (200 subsamples, seed 280):
    near-copy share (nearest-neighbour distance < 0.10), median NN distance, distinct outlines; pairwise distance median and 5 / 95 % (5 000 random pairs). Interval = subsample 2.5-97.5 %.
VERDICT per graded row: GREEN = painted point inside real's 99 % band [lo, hi] (4 000 place draws, seed 59, percentile); RED = outside by <= M; MATERIAL = outside by > M; M = 0.5 x (hi - lo) (frozen in BANDS_VARIETY.json).
  Diversity rows: band = real's subsample interval, M = half its width. Papyrus-dependent rows (grey, dose, depth, EDGE, dCV) are graded against P4B (Round 2's hosts) only, P4A beside; the others against each half.
CONTROLS (real only, before any painted number): NULL = places of a half split at random (seed 280) into two halves; half 1's point vs half 2's band, rebuilt on half 2 with its own M: must not be MATERIAL.
  PLANTED = a copy of the half's letters with ONE row's spread halved (clean: x' = med + .5 (x - med); noisy: x' = mean + c (x - mean), c so that the corrected SD halves, pl unchanged; diversity: half the
  letters replaced by copies of other letters): must be MATERIAL. A row whose null or planted control fails is 'checker cannot grade' and never reads RED.
  CROSS-HALF (beside): real P4A's point vs P4B's band (and back); if they differ by more than M the row is marked 'band too tight' (the test rules (c)).

       variety.py smoke                 builds the painter, draws 2 pairs per arm, prints counts and keys (never a statistic)
       variety.py paint [--nk 1000 --k0 K0 --k1 K1]   ONE reading, sharded by k: draws k in [K0, K1) -> out/PAINT_VARIETY_kK0_K1.json / _canon.npy (refuses unless CHECKED names this code and the bands)
       variety.py table                 grades -> out/TABLE_VARIETY.json / .txt (refuses unless PAINT and BANDS exist)
CPU only, nice >= 15, <= 6 threads (the lead 11:3x)."""
import os, sys, json, time, argparse, hashlib, resource
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('PROXY_GB', '4')
LB = 'LABS/'; FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'; HERE = f'{LB}/variety'; OUT = f'{HERE}/out'
CHECKED = f'{HERE}/CHECKED_EXT2_VARIETY.txt'; BANDS = f'{OUT}/BANDS_VARIETY.json'
SMOKE = os.environ.get('VARIETY_SMOKE_OUT')          # code test of paint -> table only: k >= 90 000, output to a scratch folder, its numbers are never read
if SMOKE: OUT = SMOKE
PAINT = f'{OUT}/PAINT_VARIETY'
P4PACK = 'DISK/paris4_places/build/pack'; IDX = f'{LB}/p4build/P4_INDEX.json'
TF = {'P4A': (f'{LB}/fe3host/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4'), 'P4B': (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3')}
PIN = {IDX: 'a06690308c52b2755722f2bf3a5814db', f'{LB}/difftable/difftable.py': '1b560b6327e3d17584551c0b7872dca0', f'{NX}/train3c6.py': '2b10a50834c9365a51bc0eb4ed271364',
       f'{NX}/c6dial.py': 'fe209731e053ca66d95b4d8b25dc95ba', f'{NX}/train3p4r2.py': '6dacd7bbde82519cd08b5fc5d94c5de9', f'{P4PACK}/STORES.json': None}
ARGS = dict(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', kit=f'{FA}/data/teach/paris4/kits/kit_P4A',
            items=f'{FA}/data/teach/paris4/items', hosts=f'{LB}/p4mirror/big/HOSTS_P4M.npz', cfile=f'{LB}/p4mirror/out/C_PUBF_M.json', r10=f'{FA}/data/teach/paris4/r2/R10.json')
SEED, CELL, P_C6, F_M0 = 511, '0B', 0.505, 1.36
NB, BSEED, CSEED, N0, NSUB, NEAR_COPY, NPAIRS = 4000, 59, 280, 400, 200, 0.10, 5000
OFFS = list(range(-3, 9)); DEPTH_O = (-1, 0, 1, 2, 3, 4); BN = ['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11']
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
import numpy as np, cv2
cv2.setNumThreads(4)
# ---------------------------------------------------------------- rows: (name, kind, papyrus-dependent, real extractor -> (x, pl or None), painted extractor(view row) -> x)
def _sh(j): return lambda o: (o['shape'][j], None)
def _nz(key, idx=None):
    def f(o):
        x, p = o.get(key), o.get('pl_' + key)
        g = (lambda v: np.nan if v is None else float(np.asarray(v, float)[idx] if idx is not None else v))
        return g(x), (g(p) if p is not None else np.nan)
    return f
def _pf(key, idx=None, frame='E3'):
    def f(v):
        d = v.get(frame) if v['frames'].get(frame, -1) >= 0 else None          # view_stats: frames = {frame: layer}; the frame's statistics at v[frame]
        if d is None: return np.nan
        x = d[key]; return float(np.asarray(x, float)[idx]) if idx is not None else float(x)
    return f
ROWS = ([('K area (px)', 'clean', False, _sh(0), lambda v: v['shape'][0]), ('K box h (px)', 'clean', False, _sh(1), lambda v: v['shape'][1]), ('K box w (px)', 'clean', False, _sh(2), lambda v: v['shape'][2]),
         ('stroke width (px)', 'clean', False, _sh(5), lambda v: v['shape'][5]), ('orientation (axial circular SD, deg)', 'axial', False, _sh(4), lambda v: v['shape'][4]),
         ('grey at s+1 in CORE', 'clean', True, lambda o: (o['grey_core_mean'], None), _pf('grey')),
         ('core dose', 'noisy', True, _nz('dose'), _pf('dose'))]
        + [(f'depth o={o:+d}', 'noisy', True, _nz('depth', OFFS.index(o)), _pf('depth', OFFS.index(o))) for o in DEPTH_O]
        + [(f'EDGE {b}', 'noisy', True, _nz('edge', j), _pf('edge', j)) for j, b in enumerate(BN)]
        + [(f'dCV {nm} s+{i + 1}', 'noisy', True, (lambda i, b: lambda o: (lambda x, p: (x, p))(*(np.nan if o.get(k) is None else float(np.asarray(o[k], float)[i, b]) for k in ('dcv', 'pl_dcv'))))(i, b),
            (lambda i, b: lambda v: (np.nan if v.get('E3') is None or v['frames'].get('E3', -1) < 0 else float(np.asarray(v['E3']['dcv'], float)[i, b])))(i, b)) for i in range(2) for b, nm in enumerate(('FINE', 'MIDDLE'))]
        + [('context share (other ink in K + 24 px)', 'share', False, lambda o: (float(np.isfinite(o['d_K_other_ink'])), None), lambda v: v['ctx'])])
# ---------------------------------------------------------------- statistics
def w90(x): x = x[np.isfinite(x)]; return float(np.percentile(x, 95) - np.percentile(x, 5)) if len(x) >= 20 else np.nan
def iqr(x): x = x[np.isfinite(x)]; return float(np.percentile(x, 75) - np.percentile(x, 25)) if len(x) >= 20 else np.nan
def sd(x): x = x[np.isfinite(x)]; return float(np.std(x, ddof=1)) if len(x) >= 20 else np.nan
def axsd(a):
    a = np.radians(np.asarray(a, float)[np.isfinite(a)]) * 2
    if len(a) < 20: return np.nan
    R = np.hypot(np.cos(a).mean(), np.sin(a).mean()); return float(np.degrees(np.sqrt(-2 * np.log(max(R, 1e-12)))) / 2)
def ncsd(x, p):
    """noise-corrected SD and the (var x - var pl) on letters with both finite"""
    ok = np.isfinite(x) & np.isfinite(p)
    if ok.sum() < 20: return np.nan, np.nan
    d = float(np.var(x[ok], ddof=1) - np.var(p[ok], ddof=1)); return float(np.sqrt(max(d, 0.))), d
def gstat(kind, x, p=None):
    """the graded statistic of a row"""
    if kind == 'clean': return w90(x)
    if kind == 'axial': return axsd(x)
    if kind == 'share': x = x[np.isfinite(x)]; return float(x.mean()) if len(x) >= 20 else np.nan
    if kind == 'noisy': return ncsd(x, p)[0] if p is not None else sd(x)
def boot(kind, x, p, place, nb=NB, seed=BSEED):
    """real's 99 % band of the graded statistic: places resampled (percentile, 4 000 draws, seed 59); for noisy rows also the 99 % interval of var x - var pl"""
    pl, g = np.unique(np.asarray(place), return_inverse=True); idx = [np.flatnonzero(g == i) for i in range(len(pl))]; rng = np.random.default_rng(seed); S, Dv = [], []
    for _ in range(nb):
        q = np.concatenate([idx[i] for i in rng.integers(0, len(pl), len(pl))]); S.append(gstat(kind, x[q], None if p is None else p[q]))
        if kind == 'noisy' and p is not None: Dv.append(ncsd(x[q], p[q])[1])
    S = np.asarray(S, float); o = dict(v=gstat(kind, x, p), lo=float(np.nanpercentile(S, .5)), hi=float(np.nanpercentile(S, 99.5)), n=int(np.isfinite(x).sum()), places=len(pl))
    if kind == 'noisy' and p is not None: Dv = np.asarray(Dv, float); o.update(dvar=ncsd(x, p)[1], dvar_lo=float(np.nanpercentile(Dv, .5)), measurable=bool(np.nanpercentile(Dv, .5) > 0))
    o['M'] = .5 * (o['hi'] - o['lo']); return o
def word(v, b):
    if not np.isfinite(v) or not np.isfinite(b['lo']): return 'n/a'
    if b['lo'] <= v <= b['hi']: return 'GREEN'
    return 'MATERIAL' if (v < b['lo'] - b['M'] or v > b['hi'] + b['M']) else 'RED'
def beside(kind, x):
    x = np.asarray(x, float); return dict(sd=sd(x), iqr=iqr(x), w90=w90(x), p5=float(np.nanpercentile(x, 5)) if np.isfinite(x).sum() else np.nan, p50=float(np.nanmedian(x)) if np.isfinite(x).sum() else np.nan,
                                         p95=float(np.nanpercentile(x, 95)) if np.isfinite(x).sum() else np.nan, n=int(np.isfinite(x).sum()))
def plant(kind, x, p):
    x = np.array(x, float)
    if kind in ('clean',): m = np.nanmedian(x); return m + .5 * (x - m)
    if kind == 'axial':          # halve the angular spread around the axial mean
        a = np.radians(x) * 2; mu = np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a))); d = np.angle(np.exp(1j * (a - mu))); return (np.degrees(mu + .5 * d) / 2) % 180
    if kind == 'share': return np.where(np.isfinite(x), (np.random.default_rng(CSEED).random(len(x)) < .5 * np.nanmean(x)).astype(float), np.nan)          # the share halved
    if kind == 'noisy':
        ok = np.isfinite(x) & np.isfinite(p); vx, vp = np.var(x[ok], ddof=1), np.var(p[ok], ddof=1); c = np.sqrt(max(.25 * vx + .75 * vp, 0) / vx); m = np.nanmean(x[ok]); return m + c * (x - m)
# ---------------------------------------------------------------- outlines and diversity
CAN, DS = 192, 4
def canon(K):
    """outline -> 48 x 48 block means of K centred on its centroid on a 192 px canvas (clipped beyond)"""
    K = np.asarray(K, bool); ys, xs = np.nonzero(K); cy, cx = int(round(ys.mean())), int(round(xs.mean())); C = np.zeros((CAN, CAN), np.float32)
    y0, x0 = cy - CAN // 2, cx - CAN // 2; sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(y0 + CAN, K.shape[0]), min(x0 + CAN, K.shape[1])
    C[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = K[sy0:sy1, sx0:sx1]; return C.reshape(CAN // DS, DS, CAN // DS, DS).mean((1, 3)).ravel()
def dmat(A, B=None, ch=64):
    """1 - soft IoU (sum min / sum max) between rows"""
    B = A if B is None else B; D = np.empty((len(A), len(B)), np.float32)
    for i in range(0, len(A), ch):
        a = A[i:i + ch, None, :]; D[i:i + ch] = 1 - np.minimum(a, B[None]).sum(2) / np.maximum(np.maximum(a, B[None]).sum(2), 1e-9)
    return D
def diversity(U, ids, rng_seed=CSEED, n0=N0, nsub=NSUB):
    """U = unique outline vectors, ids = each letter's index into U (repeats = identical outlines). -> per-statistic subsample values"""
    D = dmat(U); ids = np.asarray(ids); rng = np.random.default_rng(rng_seed); out = dict(near_copy=[], nn_median=[], distinct=[])
    for _ in range(nsub):
        q = ids[rng.choice(len(ids), min(n0, len(ids)), replace=False)]; M = D[np.ix_(q, q)].copy(); np.fill_diagonal(M, np.inf); nn = M.min(1)
        out['near_copy'].append(float((nn < NEAR_COPY).mean())); out['nn_median'].append(float(np.median(nn))); out['distinct'].append(int(len(set(q.tolist()))))
    a, b = rng.integers(0, len(ids), NPAIRS), rng.integers(0, len(ids), NPAIRS); k = a != b; pd = D[ids[a[k]], ids[b[k]]]
    out['pair_median'], out['pair_p5'], out['pair_p95'] = float(np.median(pd)), float(np.percentile(pd, 5)), float(np.percentile(pd, 95)); return out
def dband(vals):
    v = np.asarray(vals, float); lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)); return dict(v=float(np.median(v)), lo=lo, hi=hi, M=.5 * (hi - lo))
def real_outlines(half, L):
    """the filed letters' outlines from the P4 pack's VC teacher: cg5 L75 components of t >= 128 (>= 100 px), & papyrus; unique (window, area, box h, box w) match -> {letter index: K}"""
    from scipy import ndimage as ndi
    J = json.load(open(IDX)); st = json.load(open(f'{P4PACK}/STORES.json'))['stores']; W = [w for w in J['windows'] if w['half'] == half and str(w['dropped']) == 'False']; T0 = np.load(f'{P4PACK}/t_0.npy', mmap_mode='r')
    names = [w['win'] for w in W]; out = {}; miss = 0
    byw = {}
    for q, o in enumerate(L): byw.setdefault(int(o['w']), []).append(q)
    for wi, qs in byw.items():
        w = W[wi]; t = np.asarray(T0[int(st[w['win']][1])]); pap = np.unpackbits(np.load(w['pap']), axis=-1).astype(bool)[:, :t.shape[1]]; ink = t >= 128
        lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); sl = ndi.find_objects(lab); cand = {}
        for c in range(1, n + 1):
            if sl[c - 1] is None: continue
            k = (lab[sl[c - 1]] == c) & pap[sl[c - 1]]
            if k.sum() < 100: continue
            ys, xs = np.nonzero(k); kk = k[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; cand.setdefault((int(kk.sum()), kk.shape[0], kk.shape[1]), []).append(kk)
        for q in qs:
            s = L[q]['shape']; key = (int(s[0]), int(s[1]), int(s[2])); c = cand.get(key, [])
            if len(c) == 1: out[q] = c[0]
            else: miss += 1
    return out, miss, names
# ---------------------------------------------------------------- real side
def load_real():
    R = {}
    for h, (f, m) in TF.items():
        md5f(f) == m or stop(f'{f} is not {m}'); J = json.load(open(f)); J['half'] == h or stop(f'{f} half'); R[h] = J['basics']
    return R
def rowdata(L, ext):
    xp = [ext(o) for o in L]; x = np.array([a for a, _ in xp], float); p = np.array([np.nan if b is None else b for _, b in xp], float); return x, (p if np.isfinite(p).any() else None)
def bands():
    BW = f'{OUT}/BANDS_VARIETY.json'; os.path.exists(BW) and stop('BANDS_VARIETY.json exists: the bands are frozen')          # BW = BANDS, or the scratch copy under VARIETY_SMOKE_OUT (the checker's unchanged-bands proof)
    md5f(IDX) == PIN[IDX] or stop('P4_INDEX'); R = load_real(); B = dict(rows={}, diversity={}, controls={}, cross={}); t0 = time.time()
    for h, L in R.items():
        pl = np.array([o['place'] for o in L]); B['rows'][h] = {}; B['controls'][h] = {}
        prng = np.random.default_rng([CSEED, ord(h[-1])]); up = np.unique(pl); s1 = set(prng.choice(up, len(up) // 2, replace=False).tolist()); h1 = np.array([q in s1 for q in pl])
        for name, kind, pap, ext, _ in ROWS:
            x, p = rowdata(L, ext); b = boot(kind, x, p, pl); b['beside'] = beside(kind, x); B['rows'][h][name] = b
            if kind == 'noisy': b['beside_pl'] = beside(kind, p)
            # NULL: half 1's point vs half 2's band
            b2 = boot(kind, x[~h1], None if p is None else p[~h1], pl[~h1]); v1 = gstat(kind, x[h1], None if p is None else p[h1]); nw = word(v1, b2)
            # PLANTED: one row's spread halved
            xp_ = plant(kind, x, p); vp = gstat(kind, xp_, p); pw = word(vp, b)
            ok_null, ok_pl = nw != 'MATERIAL', pw == 'MATERIAL'
            if kind == 'noisy' and not b['measurable']: ok_null = ok_pl = None
            B['controls'][h][name] = dict(null_point=v1, null_band=[b2['lo'], b2['hi'], b2['M']], null_word=nw, planted_point=vp, planted_word=pw, null_pass=ok_null, planted_pass=ok_pl, gradable=bool(ok_null and ok_pl))
            print(f'{h} {name:42s} {b["v"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] M {b["M"]:.4f}  null {nw:8s} planted {pw:8s}' + (f'  measurable {b["measurable"]}' if kind == 'noisy' else ''), flush=True)
        # diversity
        KO, miss, _ = real_outlines(h, L); qs = sorted(KO); U = np.stack([canon(KO[q]) for q in qs]); ids = np.arange(len(qs)); dv = diversity(U, ids)
        B['diversity'][h] = dict(n_outlines=len(qs), unmatched=miss, **{k: dband(v) for k, v in dv.items() if isinstance(v, list)}, pair_median=dv['pair_median'], pair_p5=dv['pair_p5'], pair_p95=dv['pair_p95'])
        np.save(f'{OUT}/REAL_OUTLINES_{h}.npy', U)
        plq = np.array([L[q]['place'] for q in qs]); hd = np.array([q in s1 for q in plq])          # NULL: the same place split; half 1's subsample values vs half 2's band
        n1 = diversity(U[hd], np.arange(hd.sum())); n2 = diversity(U[~hd], np.arange((~hd).sum()))
        prng2 = np.random.default_rng(CSEED + 1); idsp = ids.copy(); rep = prng2.choice(len(ids), len(ids) // 2, replace=False); idsp[rep] = prng2.choice(np.setdiff1d(ids, rep), len(rep))          # PLANTED: half the letters are copies
        npl = diversity(U, idsp)
        for st in ('near_copy', 'nn_median', 'distinct'):
            b2 = dband(n2[st]); v1 = float(np.median(n1[st])); bb = B['diversity'][h][st]; vp = float(np.median(npl[st])); nw, pw = word(v1, b2), word(vp, bb)
            B['controls'][h][f'diversity {st}'] = dict(null_point=v1, null_band=[b2['lo'], b2['hi'], b2['M']], null_word=nw, planted_point=vp, planted_word=pw, null_pass=nw != 'MATERIAL', planted_pass=pw == 'MATERIAL', gradable=bool(nw != 'MATERIAL' and pw == 'MATERIAL'))
            print(f'{h} diversity {st:12s} {bb["v"]:.4f} [{bb["lo"]:.4f}, {bb["hi"]:.4f}] M {bb["M"]:.4f}  null {nw} planted {pw}', flush=True)
        print(f'{h}: outlines {len(qs)} matched, {miss} unmatched; {time.time() - t0:.0f} s; RSS {rss():.1f} GB', flush=True)
    for name, *_ in ROWS:
        a, b = B['rows']['P4A'][name], B['rows']['P4B'][name]; B['cross'][name] = dict(A_in_B=word(a['v'], b), B_in_A=word(b['v'], a), too_tight=bool(word(a['v'], b) == 'MATERIAL' or word(b['v'], a) == 'MATERIAL'))
    for st in ('near_copy', 'nn_median', 'distinct'):
        a, b = B['diversity']['P4A'][st], B['diversity']['P4B'][st]; B['cross'][f'diversity {st}'] = dict(A_in_B=word(a['v'], b), B_in_A=word(b['v'], a), too_tight=bool(word(a['v'], b) == 'MATERIAL' or word(b['v'], a) == 'MATERIAL'))
    B['_meta'] = dict(code=md5f(os.path.abspath(__file__)), real={h: TF[h][1] for h in TF}, idx=PIN[IDX], nb=NB, seed=BSEED, cseed=CSEED, n0=N0, nsub=NSUB, near_copy=NEAR_COPY, when=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(B, open(BW + '.tmp', 'w'), indent=1, default=float); os.replace(BW + '.tmp', BW); print(f'{BW} {md5f(BW)}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB', flush=True)
# ---------------------------------------------------------------- painted side
class Painter:
    def __init__(s):
        for f, m in PIN.items():
            if m: md5f(f) == m or stop(f'{f} is not {m}')
        sys.path[:0] = [NX, f'{LB}/difftable']
        _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3c6 as T6; sys.argv = _argv
        import difftable as DT; import train3arms11 as Q1
        for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '4'
        cv2.setNumThreads(4); s.T6, s.DT, s.Q1, s.R2, s.X15 = T6, DT, Q1, T6.R2, T6.X15
        a = argparse.Namespace(**ARGS); cg5, px, a2, run = s.R2.A.frozen(); s.R2.stem3.add(px, a2); cv2.setNumThreads(4); sp = json.load(open(a.split)); t = time.time()
        s.z, s.F, s.info, s.D = T6.build(a, px, a2, CELL, SEED, sp, 0.0, 'strict', keep=True); print(f'build {time.time() - t:.0f} s; F_T {s.F:.6f}; RSS {rss():.1f} GB', flush=True)
        s.pp = s.z.z.paint; s.ink = s.pp.ink_; s.sm = s.z.z.seed; s.KREF = float(s.X15.KREF_H); s.uses = []; _use = s.ink.use; D = s.D
        def use(r, mix, cm):
            o = _use(r, mix, cm); s.uses.append((int(o[0]), None if o[2] is None else int(o[2]), float(o[3]), len(D.rows))); return o
        s.ink.use = use          # pass-through: records (item, depth shift, f, dial rows so far); no draw added
        J = json.load(open(IDX)); s.place = {w['win']: w['place'] for w in J['windows']}; s.comp = np.asarray(s.ink.I)[:, 2]
    def pair(s, k, i, P, F):
        X15, D = s.X15, s.D; X15.P_FE3 = float(P); D.Fl = D.Fn = float(F); D.begin(k); D.pair = i - 1; n0 = len(D.rows); s.uses = []; X15.LOG = []
        try: s.pp.duo(np.random.default_rng([s.sm, 8686, k, i])); E = X15.LOG
        finally: X15.LOG = None
        len(E) == 1 or stop(f'pair ({k}, {i}) logged {len(E)} entries'); return E[0], D.rows[n0:], [(u[0], u[1], u[2], u[3] - n0) for u in s.uses]
    def selfcheck(s):
        h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k in range(3):
            s.X15.P_FE3 = 0.0; s.D.Fl = s.D.Fn = s.F; s.X15.LOG = []
            try: s.z.at(k); G = s.X15.LOG
            finally: s.X15.LOG = None
            for i in range(2):
                e, _, _ = s.pair(k, i, 0.0, s.F); g = G[i]
                (h(e['ua']) == h(g['ua']) and h(e['ub']) == h(g['ub']) and str(e['w']) == str(g['w']) and int(e['i']) == int(g['i']) and tuple(e['key']) == tuple(g['key'])) or stop(f'self-check differs at ({k}, {i})')
        return True
    def ctx_only(s, K, box, NB):
        """view_stats' context lines (difftable 1b560b63, its own other_ink / canvas): C6 is graded on the context row only"""
        DT = s.DT; K = np.asarray(K, bool); nc, cc, st_, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); Kown = cc == (1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))) if nc > 1 else K
        dil = cv2.dilate(Kown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); oth = DT.other_ink(box, Kown) | (K & ~Kown & ~dil)
        for m_ in NB: oth |= np.asarray(m_, bool) & ~dil
        do_ = cv2.distanceTransform((~Kown).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); cv_ = DT.canvas(Kown) & oth; return dict(ctx=float(cv_.any()), ctx_d=float(do_[cv_].min()) if cv_.any() else np.nan, shape=DT.BA.shape_stats(Kown), frames={})
    def views(s, e, rows, uses, arm):
        """the pair's two painted letters -> view rows (difftable.view_stats, unchanged) + strength + law draws + Kown outline vector"""
        DT = s.DT; ea, eb = np.asarray(e['ea'], bool), np.asarray(e['eb'], bool); la = np.full(ea.shape, 255, np.uint8); la[ea] = 1; la[eb] = 0; lb = np.full(ea.shape, 255, np.uint8); lb[eb] = 1; lb[ea] = 0
        NB = [k_ for k_, _ in e['NB']]; ra = [r for r in rows if r['role'] in ('a', 'b')]; len(ra) == 2 or stop('dial rows for the letters')
        pre = [u for u in uses if u[3] == 0]; j = int(e['key'][0]); i = int(e['i']); ui = [u for u in pre[:-1] if u[0] == i]; (pre and pre[-1][0] == j and ui) or stop('law draws not found'); out = []
        for side, K, Do, u, l, s_, lw, rr in (('a', e['Ka'], e['Ea'], e['ua'], la, e['s'], ui[-1], ra[0]), ('b', e['Kb'], e['Eb'], e['ub'], lb, e['sb'], pre[-1], ra[1])):
            K = np.asarray(K, bool); o = s.ctx_only(K, np.asarray(e['box']), NB) if arm == 'C6' else DT.view_stats(e['B'], u, Do, K, l, np.asarray(e['box']), NB, int(s_) if s_ is not None else -1, s.Q1, DT.SurfE); o.pop('_prof', None)
            nc, cc, st_, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); Kown = cc == (1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))) if nc > 1 else K
            it = i if side == 'a' else j
            o.update(arm=arm, view=side, host=str(e['w']), place=s.place.get(str(e['w']), str(e['w'])), item=it, comp=int(s.comp[it]), sc=str(s.ink.sc[it]), s4=int(s_), F=float(rr['F']), sE=rr['sE'],
                     kfe3=(float(rr['F']) * rr['sE'] / s.KREF) if rr['sE'] is not None else np.nan, f=lw[2], kshift=lw[1], n_neigh=len(NB), _canon=canon(Kown), _hash=hashlib.md5(np.packbits(Kown[np.ix_(Kown.any(1), Kown.any(0))]).tobytes() + str(Kown[np.ix_(Kown.any(1), Kown.any(0))].shape).encode()).hexdigest())
            out.append(o)
        return out
def smoke():
    t = time.time(); P = Painter(); P.selfcheck(); print('self-check: z.at(0..2) LOG == direct draws (6 pairs) PASS', flush=True)
    for arm, Pp, F in (('T', 0.0, P.F), ('U', 0.0, F_M0), ('C6', P_C6, P.F)):
        e, rows, uses = P.pair(90000, 0, Pp, F); V = P.views(e, rows, uses, arm)
        print(f'SMOKE {arm}: views {len(V)}, keys {sorted(k for k in V[0] if not k.startswith("_"))}, frames {sorted(V[0]["frames"])}, neigh {V[0]["n_neigh"]}, canon {V[0]["_canon"].shape}; {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True)
def paint(nk, k0=0, k1=None):
    k1 = nk if k1 is None else k1; PS = f'{PAINT}_k{k0:04d}_{k1:04d}'; os.path.exists(PS + '.json') and stop(f'{PS} exists: one reading'); me = md5f(os.path.abspath(__file__)); ck = open(CHECKED).read() if os.path.exists(CHECKED) else ''
    if SMOKE: ck = me + ' ' + md5f(BANDS)
    ck or stop('no CHECKED file')
    (me in ck and os.path.exists(BANDS) and md5f(BANDS) in ck) or stop('CHECKED does not name this code and the bands')
    (k0 >= 90000) == bool(SMOKE) or stop('smoke draws only at k >= 90 000, deciding draws only outside smoke')
    t = time.time(); P = Painter(); P.selfcheck(); V = []; C = []; geo = 0
    for k in range(k0, k1):
        for i in range(2):
            G = None
            for arm, Pp, F in (('T', 0.0, P.F), ('U', 0.0, F_M0), ('C6', P_C6, P.F)):
                e, rows, uses = P.pair(k, i, Pp, F); g = (str(e['w']), int(e['i']), tuple(int(q) for q in e['key']), hashlib.md5(np.asarray(e['Ka']).tobytes() + np.asarray(e['Kb']).tobytes()).hexdigest())
                G = G or g; g == G or stop(f'arms differ in geometry at ({k}, {i})'); geo += 1
                for o in P.views(e, rows, uses, arm): o.update(k=k, pair=i); C.append(o.pop('_canon')); V.append(o)
        if k % 25 == 24: print(f'k {k + 1} of {k0}..{k1 - 1}: {len(V)} views; {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True)
    np.save(PS + '_canon.npy', np.stack(C).astype(np.float32))
    J = dict(views=V, code=me, bands=md5f(BANDS), F_T=P.F, F_U=F_M0, P_C6=P_C6, seed=SEED, sm=int(P.sm), nk=nk, k0=k0, k1=k1, geometry_checks=geo, info=P.info, canon=md5f(PS + '_canon.npy'), sec=time.time() - t)
    json.dump(J, open(PS + '.json.tmp', 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else float(v) if isinstance(v, (np.floating, np.integer)) else str(v))); os.replace(PS + '.json.tmp', PS + '.json')
    print(f'{os.path.basename(PS)}.json {md5f(PS + ".json")}; {len(V)} views; {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True)
# ---------------------------------------------------------------- the table
def table():
    import glob; SH = sorted(glob.glob(PAINT + '_k*_*.json')); (SH and os.path.exists(BANDS)) or stop('PAINT shards / BANDS missing'); B = json.load(open(BANDS)); R = load_real(); V, Cl, cov = [], [], []
    for f in SH:
        J = json.load(open(f)); md5f(BANDS) == J['bands'] or stop(f'{f} was drawn against other bands'); J['code'] == md5f(os.path.abspath(__file__)) or stop(f'{f}: other code'); V += J['views']; Cl.append(np.load(f[:-5] + '_canon.npy')); cov += list(range(J['k0'], J['k1'])); nk = J['nk']
    SMOKE or sorted(cov) == list(range(nk)) or stop(f'shards cover {len(cov)} of k 0..{nk - 1}'); Cn = np.concatenate(Cl); len(Cn) == len(V) or stop('canon rows'); print(f'{len(SH)} shards, {len(V)} views, k 0..{nk - 1}', flush=True)
    arm = np.array([v['arm'] for v in V]); T = dict(rows=[], diversity=[], strength={}, meta={}); lines = []
    for name, kind, pap, ext, pex in ROWS:
        for a in ('T', 'U', 'C6'):
            if a == 'C6' and kind != 'share': continue
            sel = [v for v, m in zip(V, arm == a) if m]; x = np.array([pex(v) for v in sel], float); pv = gstat(kind, x, None)
            pl = np.array([v['place'] for v in sel]); ub = boot(kind, x, None, pl, nb=1000)
            for h in ('P4A', 'P4B'):
                b = B['rows'][h][name]; ctl = B['controls'][h][name]; graded = (h == 'P4B' or not pap); w = word(pv, b)
                if kind == 'noisy' and not b['measurable']: w = 'not measurable per letter'
                elif not ctl['gradable']: w = f'checker cannot grade ({w})'
                if not graded: w = f'beside: {w}'
                r = dict(row=name, kind=kind, arm=a, half=h, papyrus=pap, graded=graded, paint=pv, paint_lo=ub['lo'], paint_hi=ub['hi'], real=b['v'], lo=b['lo'], hi=b['hi'], M=b['M'], ratio=pv / b['v'] if b['v'] else np.nan,
                         word=w, paint_beside=beside(kind, x), real_beside=b['beside'], too_tight=B['cross'][name]['too_tight']); T['rows'].append(r)
                lines.append(f'{name:42s} {a:3s} {h} paint {pv:9.4f} [{ub["lo"]:.4f}, {ub["hi"]:.4f}]  real {b["v"]:9.4f} [{b["lo"]:.4f}, {b["hi"]:.4f}] M {b["M"]:.4f}  ratio {r["ratio"]:.2f}  {w}' + ('  (band too tight: halves differ)' if r['too_tight'] else ''))
    # diversity on arm T's letters (U, C6: the same letters, asserted by geometry)
    q = np.flatnonzero(arm == 'T'); hs = [V[j]['_hash'] if '_hash' in V[j] else None for j in q]; uh = {}; ids = np.array([uh.setdefault(x, len(uh)) for x in hs]); U = np.stack([Cn[q[np.flatnonzero(ids == u)[0]]] for u in range(len(uh))])
    dv = diversity(U, ids)
    for st in ('near_copy', 'nn_median', 'distinct'):
        pv = float(np.median(dv[st]))
        for h in ('P4A', 'P4B'):
            b = B['diversity'][h][st]; ctl = B['controls'][h][f'diversity {st}']; w = word(pv, b) if ctl['gradable'] else f'checker cannot grade ({word(pv, b)})'
            T['diversity'].append(dict(stat=st, half=h, paint=pv, paint_lo=float(np.percentile(dv[st], 2.5)), paint_hi=float(np.percentile(dv[st], 97.5)), real=b['v'], lo=b['lo'], hi=b['hi'], M=b['M'], word=w, too_tight=B['cross'][f'diversity {st}']['too_tight']))
            lines.append(f'diversity {st:12s} T {h} paint {pv:.4f} [{np.percentile(dv[st], 2.5):.4f}, {np.percentile(dv[st], 97.5):.4f}]  real {b["v"]:.4f} [{b["lo"]:.4f}, {b["hi"]:.4f}] M {b["M"]:.4f}  {w}')
    T['diversity_pairs'] = dict(paint=dict(median=dv['pair_median'], p5=dv['pair_p5'], p95=dv['pair_p95']), real={h: dict(median=B['diversity'][h]['pair_median'], p5=B['diversity'][h]['pair_p5'], p95=B['diversity'][h]['pair_p95']) for h in ('P4A', 'P4B')})
    sT = [v for v, m in zip(V, arm == 'T') if m]; f = np.array([v['f'] for v in sT], float); kf = np.array([v['kfe3'] for v in sT], float); comps = [v['comp'] for v in sT]
    T['strength'] = dict(f=beside('clean', f), f_at_ceiling=float(np.mean(f >= 1.0 - 1e-9)), f_at_floor=float(np.mean(f <= 0.2 + 1e-9)), kfe3=beside('clean', kf), log_kfe3=beside('clean', np.log(kf[kf > 0])), kshift=beside('clean', np.array([v['kshift'] for v in sT], float)))
    T['meta'] = dict(letters_T=len(sT), distinct_outlines=len(uh), distinct_comps=len(set(comps)), distinct_items=len(set(v['item'] for v in sT)), distinct_hosts=len(set(v['host'] for v in sT)), sc=dict(zip(*np.unique([v['sc'] for v in sT], return_counts=True))),
                     unpainted_s4=int(sum(v['s4'] < 0 for v in sT)), c6_neigh_share=float(np.mean([v['n_neigh'] > 0 for v, m in zip(V, arm == 'C6') if m])), paint={os.path.basename(f): md5f(f) for f in SH}, bands=md5f(BANDS), code=md5f(os.path.abspath(__file__)))
    lines += [f'strength (T): f {T["strength"]["f"]}; share f at 1.0 ceiling {T["strength"]["f_at_ceiling"]:.3f}; at .2 floor {T["strength"]["f_at_floor"]:.3f}', f'k_FE3 {T["strength"]["kfe3"]}', f'meta {T["meta"]}', f'pairs {T["diversity_pairs"]}']
    # REAL_SPREAD.json (the lead 11:4x, for lab diverse): per row, real by half and pooled (SD / IQR / 5-95 % / W90; noisy rows also the placebo and the corrected SD) and the painted arms' same numbers. Descriptive only.
    RS = dict(rows={}, diversity=T['diversity'], diversity_pairs=T['diversity_pairs'], strength=T['strength'], meta=dict(T['meta'], note='descriptive; the graded words are in TABLE_VARIETY.json; noisy real rows: raw x includes site noise, pl = placebo'))
    for name, kind, pap, ext, pex in ROWS:
        d = dict(kind=kind, papyrus=pap, real={}, paint={}); allx, allp = [], []
        for h in ('P4A', 'P4B'):
            x, p = rowdata(R[h], ext); allx.append(x); allp.append(p); d['real'][h] = dict(beside(kind, x), graded=gstat(kind, x, p), **({'placebo': beside(kind, p), 'corrected_sd': ncsd(x, p)[0], 'measurable': B['rows'][h][name].get('measurable')} if p is not None else {}))
        x = np.concatenate(allx); p = None if allp[0] is None else np.concatenate(allp); d['real']['pooled'] = dict(beside(kind, x), graded=gstat(kind, x, p), **({'placebo': beside(kind, p), 'corrected_sd': ncsd(x, p)[0]} if p is not None else {}))
        for a in ('T', 'U', 'C6'):
            xa = np.array([pex(v) for v, m in zip(V, arm == a) if m], float); d['paint'][a] = dict(beside(kind, xa), graded=gstat(kind, xa, None))
        RS['rows'][name] = d
    json.dump(RS, open(f'{OUT}/REAL_SPREAD.json', 'w'), indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)); lines.append(f'REAL_SPREAD.json {md5f(OUT + "/REAL_SPREAD.json")}')
    json.dump(T, open(f'{OUT}/TABLE_VARIETY.json', 'w'), indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)); open(f'{OUT}/TABLE_VARIETY.txt', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines)); print('TABLE_VARIETY.json', md5f(f'{OUT}/TABLE_VARIETY.json'))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15'); os.makedirs(OUT, exist_ok=True)
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bands', 'smoke', 'paint', 'table']); p.add_argument('--nk', type=int, default=600); p.add_argument('--k0', type=int, default=0); p.add_argument('--k1', type=int, default=None); a = p.parse_args()
    dict(bands=bands, smoke=smoke, paint=lambda: paint(a.nk, a.k0, a.k1), table=table)[a.cmd]()
