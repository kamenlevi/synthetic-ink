"""the painter lab G1 (F-shell) pre-checks, fit and fold-B closed-loop check. REPORT-ONLY diagnostics, never a gate verdict.
Data: the 62 public D1 TRAIN windows only (reserve md5 + TRAIN / non-DEV segment asserted per window). 0211: fold-X crops via factory.Sampler.
Folds: segments split by a fixed seed (20261214), stratified by sample (0139 / 0814 / 0500P2), A = fit, B = held-out check -> data/shell/FOLDS.json.
Subcommands (python -I shell_run.py <cmd>; nice -n 10; <= 6 threads):
  feat    per-window features -> data/shell/feat/<win>.npz (h, M1 profiles, M2 histograms per group x strength x shell; groups: ink, blank
          matched to ink (b = mean sigma-12 background over layers 6-21, 2-unit bins, per window), moved-mask null (each component's mask moved
          to a >= 98 % teacher-blank spot of the same window, fixed seed), blank matched to the null).
  m1 / m2 pre-check tables with segment-block bootstrap CIs (2000 resamples) -> logs/shell_m1.json / shell_m2.json.
  fit     Q maps on fold-A windows -> data/shell/qmaps_g1.npz (+ md5 in logs/shell_fit.json).
  plantB  G1 on fold-B windows at background-matched blank spots with the components' own masks / teacher fields (r2diag Da placement rule),
          dose 1; writes r2diag-format views data/shell/foldB/G1/{X,ref_real}/<win>_S and per-component paired stats (planted / dose 0 / real).
  evalB   bootstrap of the paired per-component stats -> logs/shell_foldB.json.
  
  h0211   h statistics on fold-X 0211 crops (factory.Sampler) -> logs/shell_h0211.json.
  mech    mechanics: determinism, zero-dose identity, ink inside allow."""
import sys, os, glob, json, zlib, hashlib, time, argparse
sys.dont_write_bytecode = True
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shell_op as SO
A8 = 'LABS/READERWORK/ds'
_rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(_rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
RES = {s for v in json.loads(_rb)['reserved'].values() for s in v}
DEVSEGS = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE',
           'PLACE', 'PLACE', 'PLACE'}
SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{A8}/P5_RESULT.json'))['stratum_cuts_teacher']; assert CUTS == [208.0, 226.0]
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
D1ROOT = 'DISK/prizes_renders/READERWORK8/pod_out/a8-d1_salvage/out/d1data/D1'
S = 'LABS/first_painters/'; DATA = f'{S}/data/shell'; LOG = f'{S}/logs'; FEAT = f'{DATA}/feat'
RG = np.arange(-12, 11).astype(np.float32); NR = len(RG); FB = np.linspace(-128, 128, 1025); GB = np.linspace(0, 64, 257)
GROUPS = ('ink', 'blankI', 'null', 'blankN'); FEATS = ('F', 'Ft', 'grad', 'lsd'); MARG = 16; NB_BLANK = 200000; NBOOT = 2000
def check_seg(seg, name):
    assert seg not in RES and seg not in DEVSEGS and SPL.get(seg) == 'TRAIN', f'REFUSED segment {seg} {name}'
    assert not any(x in name for x in ('0841', '0211', 'TEST', 'LIST_9f7', 'devdata')), name
def windows():
    W = sorted(d for d in glob.glob(f'{D1ROOT}/a8_*') if os.path.exists(f'{d}/win.json')); assert len(W) == 62
    out = []
    for wd in W:
        j = json.load(open(f'{wd}/win.json')); assert j['role'] == 'D1'; check_seg(j['seg'], wd); out.append((wd, j['seg'], j['sample']))
    return out
def folds():
    f = f'{DATA}/FOLDS.json'
    if os.path.exists(f): return json.load(open(f))
    W = windows(); by = {}
    for _, seg, smp in W: by.setdefault(smp, set()).add(seg)
    rs = np.random.default_rng(20261214); A, B = [], []
    for smp in sorted(by):
        segs = sorted(by[smp]); rs.shuffle(segs)
        for i, s in enumerate(segs): (A if i % 2 == 0 else B).append(s)
    J = dict(seed=20261214, rule='per sample: shuffled segments, alternate A / B', A=sorted(A), B=sorted(B)); os.makedirs(DATA, exist_ok=True)
    json.dump(J, open(f, 'w'), indent=1); return J

# ------------------------------------------------------------------ per-window measurement
def components(t, pap):
    ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    med = ndi.median(t.astype(np.float32), lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
    sz = ndi.sum(np.ones_like(t, np.float32), lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
    return lab, [dict(ci=i + 1, tmed=float(med[i]), st=strat(float(med[i])), n=int(sz[i])) for i in range(n)]
def h_fill(h, okh):
    f3, d3 = SO.nc_fill(h, okh, 3.0); f10, _ = SO.nc_fill(h, okh, 10.0); al = np.clip(d3 / .05, 0, 1)
    return np.where(okh, h, al * f3 + (1 - al) * f10).astype(np.float32)
def measure(sv, t, pap, excl=None, ink_t=None, bexcl=None):
    """Context for a (real or planted) public window. t = the truth whose ink defines 'blank'; excl = extra px never blank (planted footprints);
    ink_t: truth used for the ink-free h fill (default t); bexcl: px additionally left out of the background B only."""
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & pap
    if excl is not None: blank &= ~excl
    ctx = SO.prepare(sv, blank, 13.5, 'auto')
    it = t if ink_t is None else ink_t; okh = (ndi.distance_transform_edt(~(it >= 64)) >= 4) & pap
    if excl is not None: okh &= ~excl
    ctx['hf'] = h_fill(ctx['h'], okh); ctx['blank'] = blank; ctx['b'] = ctx['B'][6:22].mean(0)
    return band(ctx, blank if bexcl is None else blank & ~bexcl, recompute=bexcl is not None)
def band(ctx, okB, recompute=True):
    """B / R / F~ and the per-shell images (OWN-h registration for every group, as on a target)."""
    c = dict(ctx)
    if recompute: c['B'] = SO.bg_nc(c['svf'], okB); c['Ft'] = c['p'] - c['B']
    c['R'] = c['svf'] - c['B']
    c['Fsh'] = SO.shells(c['R'], c['h'], c['sgn'], RG); c['Ftsh'] = SO.shells(c['Ft'], c['h'], c['sgn'], RG)
    G = np.empty_like(c['Fsh']); Sd = np.empty_like(c['Fsh']); Dg = np.empty_like(c['Fsh'])
    for i in range(NR):
        x = c['Fsh'][i]; v = np.isfinite(x); x0 = np.where(v, x, 0).astype(np.float32)
        gy, gx = np.gradient(x0); G[i] = np.sqrt(gx * gx + gy * gy)
        m1 = cv2.blur(x0, (3, 3)); m2 = cv2.blur(x0 * x0, (3, 3)); Sd[i] = np.sqrt(np.maximum(m2 - m1 * m1, 0))
        Dg[i] = cv2.GaussianBlur(x0, (0, 0), .5) - cv2.GaussianBlur(x0, (0, 0), 1.0)
        bad = ndi.binary_dilation(~v, iterations=2); G[i][bad] = np.nan; Sd[i][bad] = np.nan; Dg[i][bad] = np.nan
    c['G'] = G; c['Sd'] = Sd; c['Dg'] = Dg
    return c
def match_w(bq, bref, nref_w=None):
    """weights for px with background levels bq so that their b histogram (2-unit bins) matches bref's; total weight = len(bref)."""
    e = np.arange(0, 258, 2.0); hr = np.histogram(bref, e)[0].astype(np.float64); hq = np.histogram(bq, e)[0].astype(np.float64)
    k = np.clip(np.digitize(bq, e) - 1, 0, len(hr) - 1); w = np.where(hq[k] > 0, hr[k] / np.maximum(hq[k], 1), 0)
    return w, float(hr[hq == 0].sum() / max(hr.sum(), 1))
def moved(lab, ci, okmask, rs, tries=400):
    m = lab == ci; ys, xs = np.nonzero(m); H, W = m.shape; y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    for _ in range(tries):
        Y = int(rs.integers(MARG, H - MARG - (y1 - y0))) if H - 2 * MARG > y1 - y0 else None; X = int(rs.integers(MARG, W - MARG - (x1 - x0))) if W - 2 * MARG > x1 - x0 else None
        if Y is None or X is None: return None
        yy, xx = ys - y0 + Y, xs - x0 + X
        if okmask[yy, xx].mean() >= .98: return yy, xx
    return None
def accumulate(groups):
    """groups: {(g, st): (ctx, yy, xx, w)} -> hist dict + profile sums + DoG power."""
    out = {}
    for (g, st), (ctx, yy, xx, w) in groups.items():
        rec = {}
        Ra = ctx['R'][:, yy, xx]; rec['abs_sum'] = (Ra * w).sum(1)[::ctx['sgn']]; rec['wsum'] = float(w.sum())   # abs oriented: air side at high index
        for nm, hh in (('rel_hf', ctx['hf']), ('rel_h', ctx['h'])):
            Rr = SO.shells(ctx['R'][:, yy, xx][:, None, :], hh[yy, xx][None, :], ctx['sgn'], RG)[:, 0, :]; v = np.isfinite(Rr)
            rec[nm + '_sum'] = np.where(v, Rr, 0) @ w; rec[nm + '_w'] = v.astype(np.float64) @ w
        for f, arr, bins in (('F', ctx['Fsh'], FB), ('Ft', ctx['Ftsh'], FB), ('grad', ctx['G'], GB), ('lsd', ctx['Sd'], GB)):
            H_ = np.zeros((NR, len(bins) - 1), np.float32)
            for i in range(NR):
                x = arr[i, yy, xx]; v = np.isfinite(x); H_[i] = np.histogram(np.clip(x[v], bins[0], bins[-1] - 1e-3), bins, weights=w[v])[0]
            rec['h_' + f] = H_
        d = ctx['Dg'][:, yy, xx]; v = np.isfinite(d); rec['dog_sum'] = np.where(v, d * d, 0) @ w; rec['dog_w'] = v.astype(np.float64) @ w
        out[(g, st)] = rec
    return out
def feat_one(args):
    wd, seg, smp = args; wn = os.path.basename(wd); of = f'{FEAT}/{wn}.npz'
    if os.path.exists(of): return wn, 'exists'
    cv2.setNumThreads(2); t0 = time.time()
    sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape
    ctx = measure(sv, t, pap); lab, comps = components(t, pap)
    inner = np.zeros((H, W), bool); inner[MARG:H - MARG, MARG:W - MARG] = True; M = pap & inner
    rs = np.random.default_rng(zlib.crc32(f'shell-null|{wn}'.encode())); b = ctx['b']; blank = ctx['blank'] & inner
    by, bx = np.nonzero(blank); sel = rs.choice(len(by), min(NB_BLANK, len(by)), replace=False); by, bx = by[sel], bx[sel]
    groups = {}; info = dict(win=wn, seg=seg, sample=smp, sgn=ctx['sgn'], slope=ctx['slope'], h_valid=ctx['h_valid'], unmatched={})
    hb = ctx['h'][blank]; info['h_blank'] = [float(np.percentile(hb, q)) for q in (5, 25, 50, 75, 95)]
    info['h_blank_sd_local'] = float(np.nanmedian(np.abs(ctx['h'] - cv2.GaussianBlur(ctx['h'], (0, 0), 24))[blank]))
    # moved-mask null: every component (>= 50 px) moved to a >= 98 % teacher-blank spot; B for the null is re-estimated WITHOUT the moved
    # footprints (12-px dilation), so null px get the same interpolated-background regime as ink px (B never sees them).
    mvs = {}
    for st in SO.ST:
        ny, nx = [], []
        for c in [c for c in comps if c['st'] == st and c['n'] >= 50]:
            r = moved(lab, c['ci'], blank, rs)
            if r is not None: ny.append(r[0]); nx.append(r[1])
        if ny:
            ny = np.concatenate(ny); nx = np.concatenate(nx); keep = blank[ny, nx]; mvs[st] = (ny[keep], nx[keep])
    mv = np.zeros((H, W), bool)
    for ny, nx in mvs.values(): mv[ny, nx] = True
    ctxN = band(ctx, ctx['blank'] & ~(ndi.distance_transform_edt(~mv) <= 12)) if mv.any() else None
    for st in SO.ST:
        cs = [c for c in comps if c['st'] == st and c['n'] >= 50]
        mk = np.isin(lab, [c['ci'] for c in cs]) & M; iy, ix = np.nonzero(mk)
        info[f'dh_ink_{st}'] = float(np.mean((ctx['h'] - ctx['hf'])[mk])) if mk.any() else None
        if len(iy) >= 50:
            groups[('ink', st)] = (ctx, iy, ix, np.ones(len(iy)))
            w, um = match_w(b[by, bx], b[iy, ix]); groups[('blankI', st)] = (ctx, by, bx, w); info['unmatched'][f'ink_{st}'] = um
        if st in mvs and len(mvs[st][0]) >= 50:
            ny, nx = mvs[st]
            wn_ = match_w(b[ny, nx], b[iy, ix])[0] if len(iy) >= 50 else np.ones(len(ny))   # null weighted to the ink's b histogram
            groups[('null', st)] = (ctxN, ny, nx, wn_); w, um = match_w(b[by, bx], b[ny, nx]); groups[('blankN', st)] = (ctx, by, bx, w)
    acc = accumulate(groups); out = {}
    for (g, st), rec in acc.items():
        for k, v in rec.items(): out[f'{g}|{st}|{k}'] = np.asarray(v)
    np.savez_compressed(of + '.tmp.npz', info=json.dumps(info), **out); os.replace(of + '.tmp.npz', of)
    return wn, f'{time.time() - t0:.0f}s sgn {ctx["sgn"]} slope {ctx["slope"]:+.1f} h50 {info["h_blank"][2]:.2f}'
def feat(a):
    os.makedirs(FEAT, exist_ok=True); W = windows(); folds()
    from multiprocessing import Pool
    with Pool(a.procs) as P:
        for wn, msg in P.imap_unordered(feat_one, W): print(wn, msg, flush=True)

# ------------------------------------------------------------------ pre-check statistics
def load_feats(segs=None):
    F = []
    for f in sorted(glob.glob(f'{FEAT}/*.npz')):
        z = np.load(f); info = json.loads(str(z['info']))
        if segs is not None and info['seg'] not in segs: continue
        F.append((info, {k: z[k] for k in z.files if k != 'info'}))
    return F
def pooled(F, idx, key):
    tot = None
    for i in idx:
        v = F[i][1].get(key)
        if v is None: continue
        tot = v.astype(np.float64) if tot is None else tot + v
    return tot
def boot_idx(F, nb=NBOOT, seed=0):
    segs = sorted({f[0]['seg'] for f in F}); by = {s: [i for i, f in enumerate(F) if f[0]['seg'] == s] for s in segs}; rs = np.random.default_rng(seed)
    yield list(range(len(F)))
    for _ in range(nb): yield [i for s in rs.choice(segs, len(segs)) for i in by[s]]
def fwhm(p, x):
    """FWHM of the dominant (|max|) peak: contiguous region around the peak with same-sign value >= half the peak, linear interpolation."""
    i = int(np.nanargmax(np.abs(p))); s = np.sign(p[i]); q = s * p; half = q[i] / 2
    lo = i
    while lo > 0 and q[lo - 1] >= half: lo -= 1
    hi = i
    while hi < len(q) - 1 and q[hi + 1] >= half: hi += 1
    xl = x[lo] - (x[lo] - x[lo - 1]) * (q[lo] - half) / max(q[lo] - q[lo - 1], 1e-9) if lo > 0 else x[0]
    xh = x[hi] + (x[hi + 1] - x[hi]) * (q[hi] - half) / max(q[hi] - q[hi + 1], 1e-9) if hi < len(q) - 1 else x[-1]
    return float(xh - xl), float(p[i]), float(x[i])
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
def m1(a):
    F = load_feats(); zabs = np.arange(28) - 13.5; res = dict(n_windows=len(F), n_segs=len({f[0]['seg'] for f in F}))
    res['orientation'] = dict(air_high=sum(f[0]['sgn'] > 0 for f in F), air_low=[f[0]['win'] for f in F if f[0]['sgn'] < 0],
                              ambiguous_abs_slope_lt5=[f[0]['win'] for f in F if abs(f[0]['slope']) < 5])
    hb = np.array([f[0]['h_blank'] for f in F]); res['h_blank_median_over_windows'] = dict(p5=float(np.median(hb[:, 0])), p25=float(np.median(hb[:, 1])),
        median=float(np.median(hb[:, 2])), p75=float(np.median(hb[:, 3])), p95=float(np.median(hb[:, 4])), window_medians_range=[float(hb[:, 2].min()), float(hb[:, 2].max())],
        window_medians_p10_p90=[float(np.percentile(hb[:, 2], 10)), float(np.percentile(hb[:, 2], 90))])
    res['h_local_absdev_from_sigma24_median'] = float(np.median([f[0]['h_blank_sd_local'] for f in F])); res['h_valid_frac_median'] = float(np.median([f[0]['h_valid'] for f in F]))
    for st in SO.ST:
        v = [f[0][f'dh_ink_{st}'] for f in F if f[0].get(f'dh_ink_{st}') is not None]; res[f'mean_h_minus_hfill_on_ink_{st}'] = float(np.mean(v)) if v else None
    def prof(idx, g, sts, k, kw):
        s_ = sum(pooled(F, idx, f'{g}|{x}|{k}') for x in sts if pooled(F, idx, f'{g}|{x}|{k}') is not None)
        w_ = sum(pooled(F, idx, f'{g}|{x}|{kw}') for x in sts if pooled(F, idx, f'{g}|{x}|{kw}') is not None); return s_ / np.maximum(w_, 1e-9)
    res['note'] = ('D = mean ink residual - mean moved-mask-null residual (same windows, same shapes). abs = oriented absolute layer (z - 13.5); '
                   'relh = r = z - own h of each column (ink and null alike: the registration a target gets); relhf (ink registered on h filled from '
                   'non-ink surroundings, null on its own h): CONFOUNDED (different registration per group), reported for completeness only.')
    for st in SO.ST + ('all',):
        sts = SO.ST if st == 'all' else (st,); B_ = []
        for idx in boot_idx(F):
            da = prof(idx, 'ink', sts, 'abs_sum', 'wsum') - prof(idx, 'null', sts, 'abs_sum', 'wsum')
            dr = prof(idx, 'ink', sts, 'rel_h_sum', 'rel_h_w') - prof(idx, 'null', sts, 'rel_h_sum', 'rel_h_w')
            df = prof(idx, 'ink', sts, 'rel_hf_sum', 'rel_hf_w') - prof(idx, 'null', sts, 'rel_hf_sum', 'rel_hf_w')
            B_.append((fwhm(da, zabs), fwhm(dr, RG), fwhm(df, RG), da, dr, df,
                       float(np.sqrt((da ** 2).sum())), float(np.sqrt((dr ** 2).sum()))))
        b0, bb = B_[0], B_[1:]
        res[f'D_{st}'] = dict(fwhm_abs=b0[0][0], peak_abs=b0[0][1], peakpos_abs=b0[0][2], fwhm_relh=b0[1][0], peak_relh=b0[1][1], peakpos_relh=b0[1][2],
                              ratio_fwhm_relh_over_abs=b0[1][0] / b0[0][0], ci=ci([x[1][0] / x[0][0] for x in bb]),
                              ratio_absPeak_relh_over_abs=abs(b0[1][1]) / abs(b0[0][1]), ci_peak=ci([abs(x[1][1]) / abs(x[0][1]) for x in bb]),
                              l2_abs=b0[6], l2_relh=b0[7], ratio_l2=b0[7] / b0[6], ci_l2=ci([x[7] / x[6] for x in bb]),
                              fwhm_relhf_CONFOUNDED=b0[2][0], ratio_relhf_CONFOUNDED=b0[2][0] / b0[0][0], ci_relhf_CONFOUNDED=ci([x[2][0] / x[0][0] for x in bb]),
                              prof_abs=np.round(b0[3], 2).tolist(), prof_relh=np.round(b0[4], 2).tolist(), prof_relhf=np.round(b0[5], 2).tolist())
    json.dump(res, open(f'{LOG}/shell_m1.json', 'w'), indent=1); print(json.dumps(res, indent=0, default=float)[:8000])
def wq(hist, bins, qs):
    c = np.cumsum(hist); tot = c[-1]
    if tot <= 0: return np.full(len(qs), np.nan)
    return np.interp(np.asarray(qs) * tot, c, bins[1:])
def hmean(hist, bins): c = (bins[1:] + bins[:-1]) / 2; return float((hist * c).sum() / max(hist.sum(), 1e-9))
def m2(a):
    F = load_feats(); res = {}; SH = [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6]; ii = [int(np.where(RG == s)[0][0]) for s in SH]
    for st in SO.ST:
        Bs = []
        for idx in boot_idx(F, nb=1000):
            row = {}
            for g, gb in (('ink', 'null'), ('ink', 'blankI'), ('null', 'blankN')):
                hF, hFb = pooled(F, idx, f'{g}|{st}|h_F'), pooled(F, idx, f'{gb}|{st}|h_F')
                if hF is None or hFb is None: continue
                qa = np.array([wq(hF[i], FB, (.1, .5, .9)) for i in range(NR)]); qb = np.array([wq(hFb[i], FB, (.1, .5, .9)) for i in range(NR)])
                gA = np.array([hmean(x, GB) for x in pooled(F, idx, f'{g}|{st}|h_grad')]); gB = np.array([hmean(x, GB) for x in pooled(F, idx, f'{gb}|{st}|h_grad')])
                sA = np.array([hmean(x, GB) for x in pooled(F, idx, f'{g}|{st}|h_lsd')]); sB = np.array([hmean(x, GB) for x in pooled(F, idx, f'{gb}|{st}|h_lsd')])
                dA = pooled(F, idx, f'{g}|{st}|dog_sum') / np.maximum(pooled(F, idx, f'{g}|{st}|dog_w'), 1e-9)
                dB = pooled(F, idx, f'{gb}|{st}|dog_sum') / np.maximum(pooled(F, idx, f'{gb}|{st}|dog_w'), 1e-9)
                row[f'{g}-{gb}'] = dict(dq=qa - qb, spread=(qa[:, 2] - qa[:, 0]) - (qb[:, 2] - qb[:, 0]), grad=gA / gB, lsd=sA / sB, dog=dA / dB, qb=qb)
            Bs.append(row)
        b0 = Bs[0]; out = {}
        for g in b0:
            bb = [x[g] for x in Bs[1:] if g in x]; o = {}
            for j, s in zip(ii, SH):
                o[f'r{s:+d}'] = dict(dq10=float(b0[g]['dq'][j, 0]), dq10_ci=ci([x['dq'][j, 0] for x in bb]), dq50=float(b0[g]['dq'][j, 1]), dq50_ci=ci([x['dq'][j, 1] for x in bb]),
                                     dq90=float(b0[g]['dq'][j, 2]), dq90_ci=ci([x['dq'][j, 2] for x in bb]),
                                     d90m10=float(b0[g]['spread'][j]), d90m10_ci=ci([x['spread'][j] for x in bb]),
                                     grad_ratio=float(b0[g]['grad'][j]), grad_ci=ci([x['grad'][j] for x in bb]), lsd_ratio=float(b0[g]['lsd'][j]), lsd_ci=ci([x['lsd'][j] for x in bb]),
                                     dog_ratio=float(b0[g]['dog'][j]), dog_ci=ci([x['dog'][j] for x in bb]), blank_q10_q50_q90=np.round(b0[g]['qb'][j], 2).tolist())
            out[g] = o
        res[st] = out
    json.dump(res, open(f'{LOG}/shell_m2.json', 'w'), indent=1)
    for st in res:
        for g in res[st]:
            print(f'== {st} {g}')
            for s, v in res[st][g].items():
                f = lambda k: f"{v[k]:+6.2f}[{v[k + '_ci'][0]:+.2f},{v[k + '_ci'][1]:+.2f}]" if v.get(k + '_ci') else f'{v[k]:+6.2f}'
                print(f"{s:>4} dq10 {f('dq10')} dq50 {f('dq50')} dq90 {f('dq90')} | 90-10 {v['d90m10']:+5.2f}[{v['d90m10_ci'][0]:+.2f},{v['d90m10_ci'][1]:+.2f}] | grad x{v['grad_ratio']:.3f}[{v['grad_ci'][0]:.3f},{v['grad_ci'][1]:.3f}] lsd x{v['lsd_ratio']:.3f}[{v['lsd_ci'][0]:.3f},{v['lsd_ci'][1]:.3f}] dog x{v['dog_ratio']:.3f}[{v['dog_ci'][0]:.3f},{v['dog_ci'][1]:.3f}]")

# ------------------------------------------------------------------ fit
PG = np.concatenate([[.2, .5], np.arange(1, 100), [99.5, 99.8]]) / 100
def fit(a):
    J = folds(); F = load_feats(set(J['A'])); idx = list(range(len(F)))
    qb = np.zeros((3, NR, len(PG))); qi = np.zeros((3, NR, len(PG))); n = np.zeros((3, NR, 2))
    for k, st in enumerate(SO.ST):
        hI = pooled(F, idx, f'ink|{st}|h_Ft'); hB = pooled(F, idx, f'null|{st}|h_Ft')
        for i in range(NR):
            qb[k, i] = wq(hB[i], FB, PG); qi[k, i] = wq(hI[i], FB, PG); n[k, i] = hB[i].sum(), hI[i].sum()
            qb[k, i] = np.maximum.accumulate(qb[k, i] + np.arange(len(PG)) * 1e-6)   # strictly increasing for interp
    dh = np.array([np.mean([f[0][f'dh_ink_{st}'] for f in F if f[0].get(f'dh_ink_{st}') is not None]) for st in SO.ST])
    meta = dict(shell_version=SO.SHELL_VERSION, fold='A', segs=J['A'], n_windows=len(F), rgrid=RG.tolist(), p_grid=PG.tolist(), feature='F~ = G_sigma1(SV) - B',
                h='half-max air-side rising edge of sigma-1 SV, sigma-2 in-plane; OWN h of every column (ink and blank); dh = mean (own h - h filled from px >= 4 px from teacher >= 64) on ink, per strength (window means, fold A)',
                match='reference = moved-mask null px (component shapes moved to teacher-blank spots, B re-estimated without the moved footprints dilated 12 px), weighted to the ink b histogram (b = mean B layers 6-21, 2-unit bins) per window', groups='ink = t >= 128 components (>= 50 px) by median-t bin',
                shell_run_md5=SO.file_md5(os.path.abspath(__file__)), shell_op_md5=SO.file_md5(f'{HERE}/shell_op.py'))
    of = f'{DATA}/qmaps_g1.npz'; np.savez(of, qb=qb.astype(np.float32), qi=qi.astype(np.float32), rgrid=RG, n=n, dh=dh.astype(np.float32), meta=json.dumps(meta))
    m = SO.file_md5(of); R = dict(path=of, md5=m, n_px=n.tolist(), dh=dh.tolist(), meta=meta)
    for k, st in enumerate(SO.ST):
        R[f'delta_at_p10_p50_p90_{st}'] = {f'r{int(RG[i]):+d}': np.round((qi[k, i] - qb[k, i])[[10, 50, 90]], 2).tolist() for i in range(NR)}
    json.dump(R, open(f'{LOG}/shell_fit.json', 'w'), indent=1); print(json.dumps(R, indent=0)[:4000])

# ------------------------------------------------------------------ fold-B closed loop
GB_ROOT = f'{DATA}/foldB/G1'
def comp_stats(ctx, yy, xx, ring_yy, ring_xx):
    """per shell: q10 / q50 / q90 of F, mean |grad F|, mean local sigma, DoG power inside / DoG power on the blank ring."""
    o = {}
    F = ctx['Fsh'][:, yy, xx]; o['q'] = np.nanpercentile(F, (10, 50, 90), axis=1).T
    o['grad'] = np.nanmean(ctx['G'][:, yy, xx], 1); o['lsd'] = np.nanmean(ctx['Sd'][:, yy, xx], 1)
    di = np.nanmean(ctx['Dg'][:, yy, xx] ** 2, 1); dr = np.nanmean(ctx['Dg'][:, ring_yy, ring_xx] ** 2, 1); o['dog'] = di / np.maximum(dr, 1e-9)
    o['Rabs'] = ctx['R'][:, yy, xx].mean(1)[::ctx['sgn']]; o['dh'] = [float(ctx['h'][yy, xx].mean() - ctx['h'][ring_yy, ring_xx].mean()) * ctx['sgn']]
    return {k: np.asarray(v).tolist() for k, v in o.items()}
def plantB(a):
    import r2diag as RD, r2
    J = folds(); Q = SO.load_qmaps(f'{DATA}/qmaps_g1.npz'); WB_ = [wd for wd, seg, _ in windows() if seg in J['B']]
    if a.limit: WB_ = WB_[:a.limit]
    WB_ = WB_[a.part::a.nparts]; allrec = []
    for wd in WB_:
        w = RD.Win(wd); H, Wd = w.t.shape; rs = np.random.default_rng(zlib.crc32(f'G1B|{w.wn}'.encode())); used = np.zeros((H, Wd), bool)
        near = ndi.distance_transform_edt(~(w.t >= 64)) < 8; blank0 = (w.t <= 64) & ~near & w.pap
        todo = []
        tcopy = np.zeros((H, Wd), np.uint8); fpall = np.zeros((H, Wd), bool); keep = np.zeros((H, Wd), bool); recs = []
        for k in rs.permutation(len(w.comps)):
            c = w.comps[k]; z = c['z']; dl = z['dil'] & (z['weight'] > 0); h, ww = dl.shape; y0, x0 = c['y0'], c['x0']
            bsrc = float(w.S[y0:y0 + h, x0:x0 + ww][dl & (w.t[y0:y0 + h, x0:x0 + ww] < 64)].mean())
            p = RD.place(w, dl, y0, x0, rs, used, bsrc)
            if p is None: recs.append(dict(name=c['name'], ci=c['ci'], placed=False)); continue
            Y, X = p; tv = np.where(ndi.binary_dilation(z['other'], iterations=3), 0, z['tv']).astype(np.uint8)
            wv = SO.soft_w(tv, z['weight'].astype(np.float32)) * dl; todo.append((wv, Y, X, c['strength']))
            tr = tcopy[Y:Y + h, X:X + ww]; np.maximum(tr, np.where(dl, tv, 0).astype(np.uint8), out=tr)
            fpall[Y:Y + h, X:X + ww] |= dl; used[Y:Y + h, X:X + ww] |= ndi.binary_dilation(dl, iterations=8); keep |= w.own(c['ci'])
            recs.append(dict(name=c['name'], ci=c['ci'], placed=True, dy=int(Y - y0), dx=int(X - x0), strength=c['strength'], tmed=c['tmed'], width=c['width'],
                             b_src=bsrc, b_dst=float(w.S[Y:Y + h, X:X + ww][dl].mean())))
        ctx0 = SO.prepare(w.sv, blank0, 13.5, 'auto', okB=blank0 & ~fpall); out = ctx0['svf'].copy()   # B without the planted footprints
        for wv, Y, X, st_ in todo: SO.apply_unit(out, ctx0, wv, Y, X, st_, a.dose, Q)
        o = SO.quantise(out, w.sv, np.random.default_rng(zlib.crc32(f'G1B-round|{w.wn}'.encode())))
        tX = np.where(w.t >= 64, RD.NEUTRAL, 0).astype(np.uint8); P = (tcopy > 0) & (w.t < 64); tX[P] = tcopy[P]
        r2.check_truth(w.t, tX, w.pap, [fpall], [True])
        tref = RD.neutral_except(w.t, keep); tref[fpall & (tcopy >= 64)] = RD.NEUTRAL; ex = dict(components=recs, shell_version=SO.SHELL_VERSION, qmaps_md5=Q['md5'], dose=1.0)
        if a.write:
            RD.write_view(f'{GB_ROOT}/X', w.wn, w.j, tX, 'G1', sv=o, extra=ex)
            RD.write_view(f'{GB_ROOT}/ref_real', w.wn, w.j, tref, 'G1', sv_link=f'{wd}/sv.npy', map_link=f'{RD.REAL}/{w.wn}/{RD.MAP}', extra=ex)
        # per-component paired stats: planted (G1 out, moved mask), dose 0 (real window, moved mask = the blank spot), real in place
        planted_t = np.maximum(np.where(w.t >= 64, w.t, 0), tcopy).astype(np.uint8)
        cP = measure(o, w.t, w.pap, excl=fpall, ink_t=planted_t); cR = measure(w.sv, w.t, w.pap); c0 = measure(w.sv, w.t, w.pap, excl=fpall, ink_t=planted_t)   # dose 0: same B regime as planted
        for r in recs:
            if not r['placed']: continue
            mf = w.lab == r['ci']; yy, xx = np.nonzero(mf); my, mx = yy + r['dy'], xx + r['dx']
            ring = (ndi.distance_transform_edt(~mf) > 12) & (ndi.distance_transform_edt(~mf) <= 24); ry, rx = np.nonzero(ring)
            rb = blank0[ry, rx]; ry, rx = ry[rb], rx[rb]
            ry2, rx2 = np.nonzero(ring); ry2, rx2 = ry2 + r['dy'], rx2 + r['dx']; ok2 = (ry2 >= 0) & (ry2 < H) & (rx2 >= 0) & (rx2 < Wd)
            ry2, rx2 = ry2[ok2], rx2[ok2]; ok2 = blank0[ry2, rx2] & ~fpall[ry2, rx2]; ry2, rx2 = ry2[ok2], rx2[ok2]
            if len(ry) < 50 or len(ry2) < 50: continue
            allrec.append(dict(win=w.wn, seg=w.j['seg'], name=r['name'], strength=r['strength'], n=int(len(yy)),
                               real=comp_stats(cR, yy, xx, ry, rx), planted=comp_stats(cP, my, mx, ry2, rx2), dose0=comp_stats(c0, my, mx, ry2, rx2)))
        print(w.wn, 'placed', sum(r['placed'] for r in recs), '/', len(recs), flush=True)
    json.dump(dict(qmaps_md5=Q['md5'], dose=a.dose, rgrid=RG.tolist(), comps=allrec), open(f'{DATA}/foldB_compstats_d{a.dose:g}_p{a.part}.json', 'w'))
def evalB(a):
    JJ = [json.load(open(f)) for f in sorted(glob.glob(f'{DATA}/foldB_compstats_d{a.dose:g}_p*.json'))]; J = JJ[0]; C = [c for j in JJ for c in j['comps']]
    assert len({j['qmaps_md5'] for j in JJ}) == 1; res = dict(n_comps=len(C), qmaps_md5=J['qmaps_md5'], dose=a.dose, n_parts=len(JJ),
        note='per component paired (planted G1 at a matched blank spot vs the same component real in place; dose0 = the untouched blank spot). '
             'q = F quantiles (grey); grad / lsd / dog = log ratios; Rabs = mean residual at oriented abs layer; dh = surface rise mask - ring (layers). '
             'CI = segment-block bootstrap 2000. gap_closed = 1 - |P-R| / |0-R|.')
    SH = [-6, -4, -2, -1, 0, 1, 2, 4]; ii = [int(np.where(RG == s)[0][0]) for s in SH]; ZZ = [10, 12, 13, 14, 15, 16, 18, 20]
    feats = [(f'q{q}_r{s:+d}', 'q', (j, k), False) for j, s in zip(ii, SH) for k, q in enumerate((10, 50, 90))]
    feats += [(f'{f}_r{s:+d}', f, (j,), True) for f in ('grad', 'lsd', 'dog') for j, s in zip(ii, SH)]
    feats += [(f'Rabs_z{z}', 'Rabs', (z,), False) for z in ZZ] + [('dh', 'dh', (0,), False)]
    for st in SO.ST:
        q = [c for c in C if c['strength'] == st]; segs = sorted({c['seg'] for c in q}); res[st] = dict(n=len(q), n_segs=len(segs))
        if len(q) < 3: continue
        segidx = {s_: [k for k, c in enumerate(q) if c['seg'] == s_] for s_ in segs}; rs = np.random.default_rng(0)
        boots = [list(range(len(q)))] + [[k for s_ in rs.choice(segs, len(segs)) for k in segidx[s_]] for _ in range(NBOOT)]
        for nm, f, ix, lg in feats:
            arr = {arm: np.array([np.asarray(c[arm][f], float)[ix] for c in q]) for arm in ('real', 'planted', 'dose0')}
            tr = (lambda x: np.log(np.maximum(x, 1e-9))) if lg else (lambda x: x)
            dP = tr(arr['planted']) - tr(arr['real']); d0 = tr(arr['dose0']) - tr(arr['real'])
            bs = np.array([(np.nanmean(dP[b]), np.nanmean(d0[b])) for b in boots]); mP, m0 = bs[0]
            res[st][nm] = dict(real=float(np.nanmean(arr['real'])), planted=float(np.nanmean(arr['planted'])), dose0=float(np.nanmean(arr['dose0'])),
                               P_minus_R=float(mP), ci=ci(bs[1:, 0]), dose0_minus_R=float(m0), ci0=ci(bs[1:, 1]), log=lg,
                               gap_closed=float(1 - abs(mP) / max(abs(m0), 1e-9)))
    json.dump(res, open(f'{LOG}/shell_foldB_d{a.dose:g}.json', 'w'), indent=1)
    for st in SO.ST:
        if res[st].get('n', 0) < 3: print(st, res[st]); continue
        print(f'== {st} n={res[st]["n"]} segs={res[st]["n_segs"]}   real / planted / dose0 | P-R [CI] | 0-R [CI] | gap closed')
        for k, v in res[st].items():
            if isinstance(v, dict): print(f"{k:>10} {v['real']:+7.2f} {v['planted']:+7.2f} {v['dose0']:+7.2f} | {v['P_minus_R']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}] | {v['dose0_minus_R']:+.3f} [{v['ci0'][0]:+.3f},{v['ci0'][1]:+.3f}] | {v['gap_closed']:+.2f}")
def argus(a):
    import r2diag as RD
    D = GB_ROOT; R = dict(diag='G1', DIAGNOSTIC_NOT_A_VERDICT=True, views={v: RD.view_eval(f'{D}/{v}', v) for v in ('X', 'ref_real')})
    R.update(RD.comp_pairs(D, 'G1', ['X', 'ref_real'])); json.dump(R, open(f'{LOG}/shell_foldB_argus.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in R.items() if k != 'components'}, indent=1, default=float))

# ------------------------------------------------------------------ 0211 h statistics + mechanics
def h0211(a):
    import factory
    smp = factory.Sampler(a.crop, 20261215); R = []
    for i in range(a.n):
        T, y0, x0, bg, pitch = smp.draw(); allow = np.ones(bg.shape[1:], bool); ctx = SO.prepare(bg, allow, 11.0, 'auto')
        hh = ctx['h']; p = bg.astype(np.float32).reshape(bg.shape[0], -1).mean(1)
        R.append(dict(turn=T, y0=y0, x0=x0, sgn=ctx['sgn'], slope=ctx['slope'], valid=ctx['h_valid'], h=[float(np.percentile(hh, q)) for q in (5, 25, 50, 75, 95)],
                      h_absdev_local=float(np.median(np.abs(hh - cv2.GaussianBlur(hh, (0, 0), 24)))), zero_frac=float((bg == 0).mean()), prof=np.round(p, 1).tolist()))
        print(T, y0, x0, R[-1]['sgn'], f"{R[-1]['slope']:+.1f}", f"valid {R[-1]['valid']:.2f}", np.round(R[-1]['h'], 2), flush=True)
    hm = np.array([r['h'][2] for r in R]); ok = [r for r in R if r['zero_frac'] < .05]
    S_ = dict(n=len(R), air_high=int(sum(r['sgn'] > 0 for r in R)), median_of_crop_medians=float(np.median(hm)), crop_median_p10_p90=[float(np.percentile(hm, 10)), float(np.percentile(hm, 90))],
              median_within_crop_IQR=float(np.median([r['h'][3] - r['h'][1] for r in R])), median_local_absdev=float(np.median([r['h_absdev_local'] for r in R])),
              median_valid=float(np.median([r['valid'] for r in R])), mean_profile=np.round(np.mean([r['prof'] for r in ok], 0), 1).tolist() if ok else None, crops=R)
    json.dump(S_, open(f'{LOG}/shell_h0211.json', 'w'), indent=1); print(json.dumps({k: v for k, v in S_.items() if k != 'crops'}, indent=1))
def mech(a):
    import gen
    J = folds(); Q = SO.load_qmaps(f'{DATA}/qmaps_g1.npz'); bank = gen.Bank('DISK/prizes_renders/the painter lab/cbank/c1', segments=set(J['A']))
    wd = [w for w, seg, _ in windows() if seg in J['B']][0]; sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool)
    allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap
    cfg = dict(units_per_window=8, qmaps_md5=Q['md5']); res = {}
    o1 = SO.plant_shell(sv, allow, bank, cfg, np.random.default_rng(7), Q); o2 = SO.plant_shell(sv, allow, bank, cfg, np.random.default_rng(7), Q)
    res['determinism'] = bool(np.array_equal(o1[0], o2[0]) and np.array_equal(o1[1], o2[1]) and all(np.array_equal(x, y) for x, y in zip(o1[3], o2[3])))
    oz = SO.plant_shell(sv, allow, bank, dict(cfg, dose=0.0), np.random.default_rng(7), Q); res['zero_dose_identity'] = bool(np.array_equal(oz[0], sv))
    oz2 = SO.plant_shell(sv, allow, bank, cfg, np.random.default_rng(7), Q, zero_dose=True); res['zero_dose_flag_identity'] = bool(np.array_equal(oz2[0], sv))
    res['zero_dose_same_truth'] = bool(np.array_equal(oz[1], o1[1]))
    ink = np.any(o1[3], 0) if o1[3] else np.zeros_like(allow); res['n_units'] = len(o1[2]); res['ink_px'] = int(ink.sum()); res['ink_in_allow_frac'] = float(allow[ink].mean()) if ink.any() else None
    ch = (o1[0] != sv).any(0); res['changed_px_outside_truth_halo'] = int((ch & (o1[1] == 0)).sum()); res['changed_px'] = int(ch.sum())
    res['changed_vox_frac_in_footprints'] = float((o1[0] != sv)[:, o1[1] > 0].mean()) if (o1[1] > 0).any() else None
    d = o1[0].astype(np.float32) - sv; res['mean_abs_change_in_ink'] = float(np.abs(d[:, ink]).mean()) if ink.any() else None
    res['units'] = [{k: u[k] for k in ('strength', 'src', 'h_med', 'air_sgn', 'dose')} for u in o1[2]]
    import factory
    smp = factory.Sampler(256, 99); T, y0, x0, bg, pitch = smp.draw(); al = np.ones(bg.shape[1:], bool)
    p1 = SO.plant_shell(bg, al, bank, dict(cfg, x_scale=1 / pitch, units_per_window=3), np.random.default_rng(3), Q)
    p2 = SO.plant_shell(bg, al, bank, dict(cfg, x_scale=1 / pitch, units_per_window=3), np.random.default_rng(3), Q)
    pz = SO.plant_shell(bg, al, bank, dict(cfg, x_scale=1 / pitch, units_per_window=3, dose=0.0), np.random.default_rng(3), Q)
    res['0211'] = dict(turn=T, n_units=len(p1[2]), determinism=bool(np.array_equal(p1[0], p2[0])), zero_dose_identity=bool(np.array_equal(pz[0], bg)),
                       mean_abs_change_in_ink=float(np.abs(p1[0].astype(np.float32) - bg)[:, np.any(p1[3], 0)].mean()) if p1[3] else None,
                       h_med=[u['h_med'] for u in p1[2]], air_sgn=[u['air_sgn'] for u in p1[2]])
    res['shell_op_md5'] = SO.file_md5(f'{HERE}/shell_op.py'); res['qmaps_md5'] = Q['md5']
    json.dump(res, open(f'{LOG}/shell_mech.json', 'w'), indent=1, default=float); print(json.dumps(res, indent=1, default=float))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--procs', type=int, default=3); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--write', type=int, default=1); ap.add_argument('--dose', type=float, default=1.0); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--n', type=int, default=40); ap.add_argument('--crop', type=int, default=512)
    a = ap.parse_args(); {'feat': feat, 'm1': m1, 'm2': m2, 'fit': fit, 'plantB': plantB, 'evalB': evalB, 'argus': argus, 'h0211': h0211, 'mech': mech}[a.cmd](a)
