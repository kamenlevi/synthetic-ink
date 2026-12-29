"""lab difftable: TABLE v2.1 (the test rulesff264: shape rows and context on the painted letter's own component) of TABLE v2 = TABLE v1 of the test rules(A) 0c63f5dd as amended by the test rulesbcbb (every interval in the small-cluster t form; deterministic dose / depth plants; paired-validity plant test). A reader-free difference table: one paint version's training views against real faint letters (TR2 (i)), each row against real's 99 % interval (places resampled)
or an exact structural target. GREEN = no difference shown at real's 99 % resolution (NOT "identical"). Report-only code; the gate use is the judge's (from FE3 on).
Statistic functions: basics.py 9ab417d2 (imported, md5-pinned, read-only). Real per-letter values: basics/out/BASICS.json 340d2d71 (pinned); the context row's real side recomputed here with (196) / the judge's (2) fix:
window-label "other ink" = (lab > 0) & (lab != 255) & (lab != the letter's own component id), never "== 1".
FRAME (the test rulesdade3): E4 = round(height() over the ring 11-20 px around K, window label 0), lab depth's depth.h_site (depth.py 3a8b3d00, imported, pinned, read-only), on real letters (DEPTH.json 9d1731fe's E4)
and on the paint's bare host tile (ring & window label 0 under the tile). REAL REFERENCE: own - NEAR 1 (as (197) and lab depth), recomputed by basics.real (unchanged) with TR2's surf replaced by E4 per letter.
Depth rows: offsets -1..+2 on E4, bands = lab depth TABLES.txt 30a1e4b9's E4 intervals (asserted equal to the recomputation). Every frame-dependent row (dose, EDGE, dCV, grey, centroid) is on E4 too.
The paint is measured against its host B (exact bare reference). mr_s (E1), bare-host E3 and height() over K (E2) printed beside, not graded.

       difftable.py smoke MODULE.py MODE                    (plumbing: 2 pairs, 1 batch; prints counts, never a statistic)
       difftable.py score MODULE.py MODE TAG [--n 300 --nb 40]   (one reading per TAG: out/TABLE_<TAG>.json / .txt; refuses unless CHECKED names this code and the bands)
CPU only, nice >= 15, <= 3 threads."""
import os, sys, json, time, argparse, hashlib, resource
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '3'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
LB = 'LABS/'; FA = 'LABS/first_painters/'; NX = f'{FA}/code/proxy4/next'; HERE = f'{LB}/difftable'; OUT = f'{HERE}/out'
CHECKED = f'{HERE}/CHECKED_EXT2_DIFFTABLE.txt'; BANDS = f'{OUT}/BANDS_v2.json'; BJ = f'{LB}/basics/out/BASICS.json'
PIN = {f'{LB}/basics/basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', BJ: '340d2d715d2ad6365c7a966cea972f45', f'{NX}/train3arms11.py': 'd4d7d2b9e2077f847cca05e7dde03d25',
       f'{LB}/depth/depth.py': '3a8b3d00f95fc7d171421f41ea118582', f'{LB}/labelcheck/labelcheck.py': '22469415f86b980457ccb6a7e1a5ad2c', f'{LB}/depth/out/DEPTH.json': '9d1731fe98777b3928249e9ae90ab115', f'{LB}/depth/out/TABLES.txt': '30a1e4b9101b37afeca41443e4b0757d'}
CELL, SEED, CTX_M = '0B', 512, 24
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30          # macOS: bytes
for f_, m_ in PIN.items(): md5f(f_) == m_ or stop(f'{f_} is not {m_}')
sys.path[:0] = [NX, f'{LB}/basics', f'{LB}/labelcheck', f'{LB}/depth', f'{LB}/tratio2', f'{LB}/tratio']
import numpy as np, cv2
cv2.setNumThreads(3)
import basics as BA          # geo, lm, edge, dose, depth, dcv, width, shape_stats, centroid, BINS / OFFS: 9ab417d2's, unchanged
import depth as DP          # h_site (E2 / E4): 3a8b3d00's, unchanged; its main does not run
cv2.setNumThreads(3)          # basics' / depth's import sets 4
DOFFS = (-1, 0, 1, 2)          # (197): the depth row's offsets
OFFS = list(BA.OFFS); BN = BA.BN; BC = BA.BC
# ---------------------------------------------------------------- rows: (key, kind, real source / target, the training-side measurement a red row's fix pins from)
SRC_DEPTH = 'TR2 (i) depth profile own - NEAR 1 on E4 (lab depth TABLES.txt 30a1e4b9, the test rules)'
ROWS = ([('cut share (K not wholly label 1 in its own view)', 'struct', 'exact 0', 'label logic (structural; code fix)'),
         ('label-0 paint (sum |rendered - host| on label-0 px, all views)', 'struct', 'exact 0', 'label logic (structural; code fix)'),
         ('reach: max sd of own paint support from K (px)', 'struct', '<= 11', 'paint support (structural; code fix)'),
         ('K area (px)', 'real', 'TR2 (i) shape[0]', 'TR2 (i) K area (BASICS.json)'), ('K box h (px)', 'real', 'TR2 (i) shape[1]', 'TR2 (i) K box'), ('K box w (px)', 'real', 'TR2 (i) shape[2]', 'TR2 (i) K box'),
         ('K parts (8-conn components)', 'real', 'TR2 (i) shape[3]', 'TR2 (i) K = one component (donor outline convention)'), ('stroke width of K (px)', 'real', 'TR2 (i) shape[5]', 'TR2 (i) stroke width')]
        + [(f'depth o={o:+d} (E4)', 'real', SRC_DEPTH, SRC_DEPTH) for o in DOFFS]
        + [('core dose (s+1, s+2 over CORE)', 'real', 'TR2 (i) dose own - NEAR 1, E4', 'TR2 (i) core dose (BASICS.json)')]
        + [(f'EDGE {b}', 'real', 'TR2 (i) edge own - NEAR 1, E4', 'TR2 (i) EDGE profile (BASICS.json)') for b in BN]
        + [('fall-off to 1/2 of deep (sd px)', 'real', 'TR2 (i) EDGE profile, place bootstrap', 'TR2 (i) EDGE profile'), ('fall-off to 1/4 of deep (sd px)', 'real', 'TR2 (i) EDGE profile, place bootstrap', 'TR2 (i) EDGE profile')]
        + [(f'dCV {nm} s+{i + 1}', 'real', 'TR2 (i) dcv own - NEAR 1, E4', 'TR2 (i) dCV (BASICS.json; GAPFILL)') for i in range(2) for nm in ('FINE', 'MIDDLE')]
        + [('rise centroid off y (px)', 'real', 'TR2 (i) cen_off own - NEAR 1, E4', 'TR2 (i) rise centroid'), ('rise centroid off x (px)', 'real', 'TR2 (i) cen_off own - NEAR 1, E4', 'TR2 (i) rise centroid'),
           ('grey at s+1 in CORE (as rendered)', 'real', 'TR2 (i) own-site grey at r+1 in CORE, E4', 'TR2 (i) own-site grey (host choice / dose)'),
           ('context share (other ink in K canvas, box > 0, != 255)', 'real', 'TR2 (i) recomputed here (BANDS_v2)', 'TR2 (i) context share (BANDS_v2); CTX_D distances'),
           ('fed crop mean (normalised)', 'fed', 'fed real-ink slots, cell 0B seed 512, 40 batches (BASICS.json MX fed), batches resampled', 'fed real-ink crops (RP pool)'),
           ('fed crop std (normalised)', 'fed', 'as above', 'fed real-ink crops (RP pool)'),
           ('fed label contrast ratio syn / real-ink', 'struct', '[.5, 2] (BASICS PF0 946be5e9 bound, not a 99 % band)', 'fed real-ink crops (RP pool)')])
# ---------------------------------------------------------------- statistics
def est_draws(v, place, nb=4000, seed=59):
    """tratio.est's estimator (sqrt(n)-weighted place means) and its place-resampling draws (vectorised)"""
    v = np.asarray(v, float); place = np.asarray(place); ok = np.isfinite(v); v, place = v[ok], place[ok]; pl, g = np.unique(place, return_inverse=True); P = len(pl); n = np.bincount(g, minlength=P); pv = np.bincount(g, v, P) / np.maximum(n, 1)
    rng = np.random.default_rng(seed); idx = rng.integers(0, P, (nb, P)); W = np.zeros((nb, P)); np.add.at(W, (np.arange(nb)[:, None], idx), 1); sw = np.sqrt(n)
    return float((sw * pv).sum() / sw.sum()), (W * sw * pv).sum(1) / np.maximum((W * sw).sum(1), 1e-12), P
def tform(point, draws, G):
    """(199): point +- t(.995, G - 1) x SE_boot x sqrt(G / (G - 1))"""
    from scipy.stats import t as tdist
    se = float(np.nanstd(np.asarray(draws, float), ddof=1)); h = float(tdist.ppf(.995, G - 1)) * se * np.sqrt(G / (G - 1)); return float(point), float(point - h), float(point + h), se
def est(v, place):
    v = np.asarray(v, float); place = np.asarray(place); ok = np.isfinite(v)
    if ok.sum() < 20 or len(set(place[ok])) < 5: return (np.nan, np.nan, np.nan, 0)
    p, d, G = est_draws(v, place); e = tform(p, d, G); return (e[0], e[1], e[2], G)
def est_pct(v, place):
    """tratio.est itself (percentile), kept only to assert the E4 depth recomputation against lab depth TABLES.txt"""
    import tratio as TR
    v = np.asarray(v, float); place = np.asarray(place); ok = np.isfinite(v); return TR.est(v[ok][None], place[ok])
def boot_prof(M, place, fn, nb=2000, seed=59):
    pl, g = np.unique(place, return_inverse=True); P = np.stack([np.nanmean(M[g == i], 0) for i in range(len(pl))]); v = fn(np.nanmean(P, 0)); rng = np.random.default_rng(seed)
    B = np.array([fn(np.nanmean(P[rng.integers(0, len(pl), len(pl))], 0)) for _ in range(nb)], float); e = tform(v, B, len(pl)); return e[0], e[1], e[2], float(np.isnan(B).mean())
def fall(p, frac):
    """sd at which the EDGE profile first falls to frac x its deep level (bin <= -6), linear between bin centres; 99 (= never within 11 px) if never"""
    d = p[0]
    if not np.isfinite(d) or d <= 0: return np.nan
    t = frac * d
    for j in range(1, len(p)):
        if np.isfinite(p[j]) and p[j] <= t: return float(BC[j - 1] + (BC[j] - BC[j - 1]) * (p[j - 1] - t) / (p[j - 1] - p[j])) if p[j - 1] != p[j] else float(BC[j])
    return 99.
def boot_batches(v, nb=4000, seed=59):
    """v (batches, crops): mean over all crops; t-form 99 % interval with batches as the clusters (G = batches)"""
    v = np.asarray(v, float); m = np.nanmean(v, 1); rng = np.random.default_rng(seed); B = [np.nanmean(m[rng.integers(0, len(m), len(m))]) for _ in range(nb)]; e = tform(np.nanmean(m), B, len(m)); return e[0], e[1], e[2], len(m)
def mean_near(o, key):
    """own - mean(N1, N2) = (own - N1) - .5 (N2 - N1); own - N1 when only one NEAR"""
    x = np.asarray(o[key], float); p = o.get('pl_' + key)
    return x - .5 * np.asarray(p, float) if p is not None and o.get('n_near', 1) > 1 else x
def canvas(K):
    ys, xs = np.nonzero(K); c = np.zeros(K.shape, bool); c[max(ys.min() - CTX_M, 0):ys.max() + CTX_M + 1, max(xs.min() - CTX_M, 0):xs.max() + CTX_M + 1] = True; return c
def other_ink(lab, K, own_id=None):
    """window-label other ink: (lab > 0) & (lab != 255) [& lab != own id], off K dilated 5 x 5 (BASICS' real rule with the judge's (2) fix)"""
    o = (lab > 0) & (lab != 255) & ~cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return o & (lab != own_id) if own_id is not None else o
class SurfE:
    @staticmethod
    def surface(prof):
        """efree.surface, re-typed: the layer of the steepest rise of a depth profile (smoothed over layers, sub-layer by a parabola)"""
        from scipy import ndimage as ndi
        v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
        return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
# ---------------------------------------------------------------- BANDS (real), once
def bands():
    os.path.exists(BANDS) and stop('BANDS_v2.json exists: the bands are frozen')
    J = json.load(open(BJ)); R0 = J['real']          # TR2_i.npz below is LAB's own file (allow_pickle: local, trusted)
    import tr2 as T2
    E, cg5 = T2.E, T2.cg5; z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])
    QL = [int(q) for w in sorted(set(z['w'][sel].tolist())) for q in np.flatnonzero(sel & (z['w'] == w))]; DJ = json.load(open(f'{LB}/depth/out/DEPTH.json'))['real']
    len(QL) == len(DJ) == len(R0) or stop(f'letters: {len(QL)} / DEPTH {len(DJ)} / BASICS {len(R0)}')
    surf4 = np.array(z['surf'], float).copy()
    for q, d in zip(QL, DJ):
        (d['w'] == int(z['w'][q]) and d['place'] == str(z['place'][q]) and d['E4'] is not None) or stop(f'DEPTH.json order / E4 at letter {q}')
        surf4[q] = float(d['E4'])
    orig = T2.load_letters
    def load4(which, md5):
        z_, K_ = orig(which, md5); z_ = {k_: np.asarray(z_[k_]) for k_ in (z_.files if hasattr(z_, 'files') else z_.keys())}; z_['surf'] = surf4; return z_, K_
    T2.load_letters = load4; R, drop = BA.real(); T2.load_letters = orig          # basics.real 9ab417d2, unchanged, aligned on E4
    (len(R) == len(R0) and not drop and all(a['w'] == b['w'] and a['place'] == b['place'] and abs(a['s'] - float(d['E4'])) < 1e-9 for a, b, d in zip(R, R0, DJ))) or stop('E4 recomputation does not line up with BASICS / DEPTH letters')
    rp = np.array([o['place'] for o in R]); B = {}
    def put(name, v): e = est(v, rp); B[name] = dict(v=e[0], lo=e[1], hi=e[2], n_places=e[3])
    for j, nm in ((0, 'K area (px)'), (1, 'K box h (px)'), (2, 'K box w (px)'), (3, 'K parts (8-conn components)'), (5, 'stroke width of K (px)')): put(nm, [o['shape'][j] for o in R])
    import re
    t = open(f'{LB}/depth/out/TABLES.txt').read(); m = re.search(r'E4 height\(\) ring 11-20.*?\n\s+o:(.*?)\n\s+v:(.*?)\n\s+lo:(.*?)\n\s+hi:(.*?)\n', t); m or stop('TABLES.txt E4 lines not found')
    oo, vv, ll, hh = ([float(x) for x in g.split()] for g in m.groups())
    for o_ in DOFFS:
        i = oo.index(o_); vals = [o['depth'][OFFS.index(o_)] for o in R]; b = est_pct(vals, rp)
        max(abs(b[0] - vv[i]), abs(b[1] - ll[i]), abs(b[2] - hh[i])) <= .0015 or stop(f'depth {o_}: recomputed percentile {b} differs from TABLES.txt {vv[i]} [{ll[i]}, {hh[i]}]')
        put(f'depth o={o_:+d} (E4)', vals); B[f'depth o={o_:+d} (E4)'].update(tables_txt_percentile=[vv[i], ll[i], hh[i]], source='TR2 (i) on E4 (lab depth TABLES.txt 30a1e4b9 reproduced, percentile); band in the (199) t form')
    put('core dose (s+1, s+2 over CORE)', [o['dose'] for o in R])
    for j, b in enumerate(BN): put(f'EDGE {b}', [o['edge'][j] for o in R])
    ER = np.stack([np.asarray(o['edge'], float) for o in R])
    for frac, nm in ((.5, 'fall-off to 1/2 of deep (sd px)'), (.25, 'fall-off to 1/4 of deep (sd px)')): v, lo, hi, nn = boot_prof(ER, rp, lambda p: fall(p, frac)); B[nm] = dict(v=v, lo=lo, hi=hi, nan_draws=nn)
    for i in range(2):
        for b, nm in enumerate(('FINE', 'MIDDLE')): put(f'dCV {nm} s+{i + 1}', [np.asarray(o['dcv'], float)[i, b] for o in R])
    put('rise centroid off y (px)', [o['cen_off'][0] for o in R]); put('rise centroid off x (px)', [o['cen_off'][1] for o in R]); put('grey at s+1 in CORE (as rendered)', [o['grey_core_mean'] for o in R])
    B['_real_E4_profile_-3..+8'] = [est([o['depth'][j] for o in R], rp)[:3] for j in range(len(OFFS))]
    # context, recomputed on TR2 (i) with the fixed window-label rule (same letters and order as basics.real; asserted)
    P = cg5.Pack(E.PACK, 0, 'train')
    T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())]); hit, dist, pl = [], [], []; n = 0
    for w in sorted(set(z['w'][sel].tolist())):
        lab = np.asarray(P.lab[w])
        for q in np.flatnonzero(sel & (z['w'] == w)):
            k = K[q]; oy, ox = (int(v) for v in z['own'][q]); Kf = np.zeros(lab.shape, bool); Kf[oy:oy + k.shape[0], ox:ox + k.shape[1]] = k; own_id = int(P.comps[int(z['j'][q]), 1])
            (lab[Kf] == own_id).all() or stop(f'letter {q}: K is not its own component {own_id}')
            o = R[n]; (o['w'] == int(w) and o['place'] == str(z['place'][q])) or stop(f'letter order differs from BASICS.json at {n}'); n += 1
            cv_ = canvas(Kf) & other_ink(lab, Kf, own_id); dout = cv2.distanceTransform((~Kf).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            hit.append(float(cv_.any())); dist.append(float(dout[cv_].min()) if cv_.any() else np.nan); pl.append(str(z['place'][q]))
    n == len(R) or stop(f'{n} letters, BASICS.json has {len(R)}')
    e = est(hit, np.array(pl)); B['context share (other ink in K canvas, box > 0, != 255)'] = dict(v=e[0], lo=e[1], hi=e[2], n_places=e[3], n_hits=int(np.sum(hit)), n=len(hit), dist_median_hits=float(np.nanmedian(dist)), old_lab_gt0_share=float(np.mean(np.isfinite([o['d_K_other_ink'] for o in R]))))
    F = [f for f in J['syn']['MX']['fed'] if f['kind'] == 'real_ink']; nb = len(J['syn']['MX']['fed']) // 16; per = len(F) // nb
    for key, nm in (('mean', 'fed crop mean (normalised)'), ('std', 'fed crop std (normalised)')): v, lo, hi, nn = boot_batches(np.array([f[key] for f in F]).reshape(nb, per)); B[nm] = dict(v=v, lo=lo, hi=hi, n_batches=nn)
    B['_fed_real_ink_con'] = float(np.mean([f['con'] for f in F if f['con'] is not None])); B['_fed_real_ink_means'] = [f['mean'] for f in F]
    B['_meta'] = dict(form='(199) t: point +- t(.995, G-1) SE_boot sqrt(G/(G-1)), G = places (real 34; fed: batches)', code=md5f(os.path.abspath(__file__)), basics_json=PIN[BJ], real_letters=len(R), real_places=len(set(rp)), ref='own - NEAR 1, E4 (the test rules)', pc='99 % (tratio.est, 4000 place draws, seed 59)')
    json.dump(B, open(BANDS + '.tmp', 'w'), indent=1); os.replace(BANDS + '.tmp', BANDS); print(f'BANDS_v2.json {md5f(BANDS)}; peak RSS {rss():.1f} GB')
    for k_, d in B.items():
        if not k_.startswith('_') and 'v' in d: print(f'  {k_:60s} {d["v"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]')
# ---------------------------------------------------------------- one version's views
def view_stats(B, u, Do, K, l, box, NB, s_mr, Q1, E):
    """B host (17,160,160), u rendered view, Do own change, K own outline, l the trained label of this view (duo's), box window label under the tile, NB neighbour K masks, s_mr the view's mr_s"""
    Bf = np.asarray(B, np.float64); Rf = np.asarray(u, np.float64); P = Rf - Bf; Ab = np.abs(P); tot = Ab.sum(); din, dout, sd, C = BA.geo(K); o = {}
    o['cut'] = float(not bool((l[K] == 1).all())); o['lab0'] = float(Ab[:, l == 0].sum()) + float(np.abs(np.asarray(Do, np.float64))[:, l == 0].sum())
    S = (np.abs(np.asarray(Do, np.float64)) > 0).any(0); o['reach'] = float(sd[S].max()) if S.any() else np.nan; o['reach95'] = float(np.percentile(sd[S], 95)) if S.any() else np.nan
    nc, cc, st_, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); Kown = cc == (1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))) if nc > 1 else K          # (201): the painted letter's own component = the largest 8-connected component of K (the logs carry no ink.K)
    o['shape'] = BA.shape_stats(Kown); o['shape_Kall'] = BA.shape_stats(K); o['frag_px'] = int((K & ~Kown).sum())          # shape rows on Kown; the whole label K's shape kept beside (INFO)
    Sup = (Ab > 0).any(0); kA = max(K.sum(), 1); o['area_sup_K'] = float(Sup.sum() / kA); o['sup_out_K'] = float((Sup & ~K).sum() / max(Sup.sum(), 1)); o['K_no_paint'] = float((K & ~Sup).sum() / kA)
    o['mass'] = [float(Ab[:, l == v].sum() / tot) if tot > 0 else np.nan for v in (1, 0, 255)] + [float(Ab[:, ~K].sum() / tot) if tot > 0 else np.nan]
    o['clip255'] = float(((np.asarray(u) == 255) & (Ab > 0)).sum() / max((Ab > 0).sum(), 1))
    dil = cv2.dilate(Kown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); oth = other_ink(box, Kown) | (K & ~Kown & ~dil)          # (201): context around the OWN component; the label's other fragments are other ink (real's definition)
    for m_ in NB: oth |= np.asarray(m_, bool) & ~dil
    do_ = cv2.distanceTransform((~Kown).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); cv_ = canvas(Kown) & oth; o['ctx'] = float(cv_.any()); o['ctx_d'] = float(do_[cv_].min()) if cv_.any() else np.nan
    ys, xs = np.nonzero(K); y0, x0 = ys.min(), xs.min(); e2, e4 = DP.h_site(Q1, np.asarray(B), box == 0, (int(y0), int(x0)), K[y0:ys.max() + 1, x0:xs.max() + 1])          # depth.h_site: the tile is the 160 px host itself
    o['_prof'] = Bf[:, K].mean(1).tolist(); fr = {'E4': int(round(e4)) if e4 is not None else -1, 'E1': int(s_mr), 'E3': int(round(float(E.surface(Bf[:, K].mean(1))))), 'E2': int(round(e2)) if e2 is not None else -1}; o['frames'] = fr
    for f, r in fr.items():
        if r < 0: continue
        d = dict(depth=BA.depth(Rf, Bf, K, r).tolist(), dose=BA.dose(Rf, Bf, C, r), edge=BA.edge(Rf, Bf, sd, r).tolist(), dcv=BA.dcv(Rf, Bf, C, r).tolist(), grey=float(Rf[r + 1][C].mean()) if C.any() and r + 1 < 17 else np.nan)
        Rm = np.mean([Rf[z] - Bf[z] for z in (r + 1, r + 2) if 0 <= z < 17], 0); d['cen'] = (BA.centroid(np.where(dout <= 8, Rm, 0)) - BA.centroid(K)).tolist(); o[f] = d
    return o
def version(modpath, mode, n, nb, smoke=False):
    modpath = os.path.abspath(modpath); os.path.dirname(modpath) == NX or stop('the version module must sit in the painter lab next/'); mod_md5 = md5f(modpath)
    import importlib; Q = importlib.import_module(os.path.basename(modpath)[:-3]); import train3arms11 as Q1; md5f(Q.__file__) == mod_md5 or stop('module changed while loading')
    a = argparse.Namespace(pack=f'{FA}/data/cgen5/pack', split=f'{FA}/data/a3speed/kit_real_v3/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main')
    cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); Sp = json.load(open(a.split)); t = time.time(); D, TU, W, src, ink = Q.T3.world(a, px, a2, CELL, SEED, Sp, True); seed = Q.M.ts(CELL, SEED)
    print(f'world {time.time() - t:.0f} s; ts {seed}; RSS {rss():.1f} GB', flush=True)
    E = SurfE          # efree.surface re-typed (importing tratio before the Mix rebinds train3d.pool: BASICS crash 21:51); checked equal to efree.surface on every view after the Mix
    Q.MODE = mode; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, CELL, SEED, src, ink), ink, px, seed); V = []; need = ('B', 'Ea', 'Eb', 'Ka', 'Kb', 'ea', 'eb', 'box', 's', 'sb', 'NB', 'ua', 'ub', 'w')
    for k in range(n):
        Q.LOG = []; va, vb, la, lb, bare, _ = pl.duo(np.random.default_rng([seed, 8686, k, 0])); len(Q.LOG) == 1 or stop(f'{mode}: LOG has {len(Q.LOG)} entries for one draw'); e = Q.LOG[-1]          # one entry kept at a time (memory)
        miss = [x for x in need if x not in e]; miss and stop(f'{mode}: LOG lacks {miss} (TABLE v1 reads the FE2-format LOG)')
        ea, eb = np.asarray(e['ea'], bool), np.asarray(e['eb'], bool); la = np.full(ea.shape, 255, np.uint8); la[ea] = 1; la[eb] = 0; lb = np.full(ea.shape, 255, np.uint8); lb[eb] = 1; lb[ea] = 0          # the trained label on the 160 px tile (duo's la / lb are the fed crop): view a 1 on ea, 0 on eb; view b swapped
        NB = [k_ for k_, _ in e['NB']]
        for side, K, Do, u, l, s_ in (('a', e['Ka'], e['Ea'], e['ua'], la, e['s']), ('b', e['Kb'], e['Eb'], e['ub'], lb, e['sb'])):
            o = view_stats(e['B'], u, Do, np.asarray(K, bool), l, np.asarray(e['box']), NB, int(s_) if s_ is not None else -1, Q1, E); o.update(view=side, place=e['w']); V.append(o)
    print(f'{mode}: {n} pairs, {len(V)} views; {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True)
    Q.LOG = None; real = Q.T3.pool('RP', a2, px, D, TU, W, CELL, SEED, src, None); mix = Q.X.Mix(real, pl, seed); syn = set(range(8 - Q.X.PAIRS, 8)) | set(range(16 - Q.X.PAIRS, 16)); FED = []
    for k in range(nb):
        X, Y = mix.at(k)
        for q in range(16):
            x = np.asarray(X[q], np.float64); y = Y[q]; FED.append(dict(b=k, kind='syn' if q in syn else 'real_ink' if q < 8 else 'blank', mean=float(x.mean()), std=float(x.std()), finite=bool(np.isfinite(x).all()),
                                                con=float(x[:, y == 1].mean() - x[:, y == 0].mean()) if (y == 1).any() and (y == 0).any() else None))
    import tratio as TR; P_ = [np.asarray(o['_prof'], float) for o in V]; all(abs(float(TR.E.surface(p_)) - float(SurfE.surface(p_))) < 1e-9 for p_ in P_) or stop('re-typed surface differs from efree.surface')
    for o in V: o.pop('_prof')
    return dict(views=V, fed=FED, module=os.path.basename(modpath), module_md5=mod_md5, mode=mode, n=n, nb=nb)
# ---------------------------------------------------------------- the table
def table(Dv, Bd, tag):
    V = Dv['views']; sp = np.array([o['place'] for o in V]); rows = []; T = []
    def pv(f): return est(np.array([f(o) for o in V], float), sp)
    def add(name, kind, val, band, green, src, fix, extra=''):
        rows.append(dict(row=name, kind=kind, paint=val, band=band, word='GREEN' if green else 'RED', source=src, fix_pins_from=fix, extra=extra, status=status_of(name), material=bool((not green) and not isinstance(band, str) and np.isfinite(val) and (val < band[1] - (band[2] - band[1]) / 2 or val > band[2] + (band[2] - band[1]) / 2))))
    meta = {r[0]: r for r in ROWS}
    cut = float(np.mean([o['cut'] for o in V])); add(ROWS[0][0], 'struct', cut, 'exact 0', cut == 0, ROWS[0][2], ROWS[0][3])
    l0 = float(np.sum([o['lab0'] for o in V])); add(ROWS[1][0], 'struct', l0, 'exact 0', l0 == 0, ROWS[1][2], ROWS[1][3])
    rc = float(np.nanmax([o['reach'] for o in V])); add(ROWS[2][0], 'struct', rc, '<= 11', rc <= 11, ROWS[2][2], ROWS[2][3], f'p95 of per-view p95 {np.nanpercentile([o["reach95"] for o in V], 95):.2f}')
    def realrow(name, f, frame_lines=None):
        b = Bd[name]; e = pv(f); g = bool(np.isfinite(e[0]) and b['lo'] <= e[0] <= b['hi']); add(name, 'real', e[0], [b['v'], b['lo'], b['hi']], g, meta[name][2], meta[name][3], frame_lines or f'paint 99 % (t) [{e[1]:+.4f}, {e[2]:+.4f}]')
    for j, nm in ((0, 'K area (px)'), (1, 'K box h (px)'), (2, 'K box w (px)'), (3, 'K parts (8-conn components)'), (5, 'stroke width of K (px)')): realrow(nm, lambda o, j=j: o['shape'][j])
    def fx(o, f, key, idx=None):
        d = o.get(f)
        if d is None: return np.nan
        x = d[key]; return float(np.asarray(x, float)[idx]) if idx is not None else float(x)
    def side(key, idx=None): return '; '.join(f'{nm_} {pv(lambda o: fx(o, f, key, idx))[0]:+.4f}' for f, nm_ in (('E1', 'LOGGED s (the placement frame the module logs; FE2: mr_s)'), ('E3', 'bare-host E3')))
    for o_ in DOFFS: j = OFFS.index(o_); realrow(f'depth o={o_:+d} (E4)', lambda o, j=j: fx(o, 'E4', 'depth', j), 'beside (not graded): ' + side('depth', j))
    realrow('core dose (s+1, s+2 over CORE)', lambda o: fx(o, 'E4', 'dose'), 'beside: ' + side('dose'))
    for j, b in enumerate(BN): realrow(f'EDGE {b}', lambda o, j=j: fx(o, 'E4', 'edge', j), 'beside: ' + side('edge', j))
    EM = np.stack([np.asarray(o['E4']['edge'], float) if 'E4' in o else np.full(len(BN), np.nan) for o in V])
    for frac, nm in ((.5, 'fall-off to 1/2 of deep (sd px)'), (.25, 'fall-off to 1/4 of deep (sd px)')):
        b = Bd[nm]; v, lo, hi, nn = boot_prof(EM, sp, lambda p: fall(p, frac)); g = bool(np.isfinite(v) and b['lo'] <= v <= b['hi']); add(nm, 'real', v, [b['v'], b['lo'], b['hi']], g, meta[nm][2], meta[nm][3], f'paint 99 % [{lo:+.2f}, {hi:+.2f}] (99 = never within 11 px)')
    for i in range(2):
        for bb, nm in enumerate(('FINE', 'MIDDLE')): realrow(f'dCV {nm} s+{i + 1}', lambda o, i=i, bb=bb: (lambda d: np.nan if d is None else float(np.asarray(d['dcv'], float)[i, bb]))(o.get('E4')))
    realrow('rise centroid off y (px)', lambda o: fx(o, 'E4', 'cen', 0)); realrow('rise centroid off x (px)', lambda o: fx(o, 'E4', 'cen', 1)); realrow('grey at s+1 in CORE (as rendered)', lambda o: fx(o, 'E4', 'grey'))
    cx = 'context share (other ink in K canvas, box > 0, != 255)'; realrow(cx, lambda o: o['ctx'], f'hit distance median {np.nanmedian([o["ctx_d"] for o in V]):.2f} px (real {Bd[cx]["dist_median_hits"]:.2f})')
    F = Dv['fed']; nb = max(f['b'] for f in F) + 1; ri = [f for f in F if f['kind'] == 'real_ink']; sy = [f for f in F if f['kind'] == 'syn']
    same = np.allclose([f['mean'] for f in ri], Bd['_fed_real_ink_means'], atol=1e-9, rtol=0) if len(ri) == len(Bd['_fed_real_ink_means']) else False
    for key, nm in (('mean', 'fed crop mean (normalised)'), ('std', 'fed crop std (normalised)')):
        b = Bd[nm]; v = float(np.mean([f[key] for f in sy])); add(nm, 'fed', v, [b['v'], b['lo'], b['hi']], b['lo'] <= v <= b['hi'], meta[nm][2], meta[nm][3], f'real-ink slots identical to the band\'s: {same}')
    cr = float(np.mean([f['con'] for f in sy if f['con'] is not None]) / Bd['_fed_real_ink_con']); nm = 'fed label contrast ratio syn / real-ink'; add(nm, 'struct', cr, '[.5, 2]', .5 <= cr <= 2, meta[nm][2], meta[nm][3])
    info = dict(support_area_over_K=pv(lambda o: o['area_sup_K'])[0], support_outside_K=pv(lambda o: o['sup_out_K'])[0], K_no_paint=pv(lambda o: o['K_no_paint'])[0],
                mass_lab1_lab0_lab255_outK=[pv(lambda o, j=j: o['mass'][j])[0] for j in range(4)], clip255=pv(lambda o: o['clip255'])[0], all_fed_finite=all(f['finite'] for f in F),
                frames_E4_minus_logged_s=dict(mean=float(np.mean([o['frames']['E4'] - o['frames']['E1'] for o in V if min(o['frames']['E1'], o['frames']['E4']) >= 0])), sd=float(np.std([o['frames']['E4'] - o['frames']['E1'] for o in V if min(o['frames']['E1'], o['frames']['E4']) >= 0]))), views_without_E4=int(sum(o['frames']['E4'] < 0 for o in V)), share_E4_equals_logged_s=float(np.mean([o['frames']['E4'] == o['frames']['E1'] for o in V if min(o['frames']['E1'], o['frames']['E4']) >= 0])),
                paint_E4_profile_m3_p8=[pv(lambda o, j=j: fx(o, 'E4', 'depth', j))[0] for j in range(len(OFFS))],
                views=len(V), windows=len(set(sp)))
    ng = sum(r['word'] == 'GREEN' for r in rows); L = [f'TABLE v2.1 (fileds (196)(A), (197), (198), (199), (201)) for {tag}: {Dv["module"]} {Dv["module_md5"]} mode {Dv["mode"]}, cell {CELL} seed {SEED}, {Dv["n"]} pairs = {len(V)} views on {len(set(sp))} windows, {nb} fed batches',
         f'difftable.py {md5f(os.path.abspath(__file__))}; BANDS_v2.json {md5f(BANDS)}; CONTROLS_v2.json {md5f(CONTROLS) if os.path.exists(CONTROLS) else None}. Intervals in the (199) t form. GREEN = no difference shown at real\'s 99 % resolution (not "identical"). Paint = place (window) mean, frame-dependent rows on E4 (filed (197)).',
         f'{ng} / {len(rows)} GREEN; RED: ' + (', '.join(r['row'] for r in rows if r['word'] == 'RED') or 'none'), '']
    for r in rows:
        bd = r['band'] if isinstance(r['band'], str) else f'{r["band"][0]:+.4f} [{r["band"][1]:+.4f}, {r["band"][2]:+.4f}]'
        L.append(f'{r["word"]:5s}{" MATERIAL" if r["material"] else ""} | {r["row"]:58s} | paint {r["paint"]:+.4f} | real {bd} | control: {r["status"]} | {r["extra"]}' + (f' | fix pins from: {r["fix_pins_from"]}' if r['word'] == 'RED' else ''))
    L += ['', 'INFO (not graded): ' + json.dumps(info, default=float)]
    return rows, info, L
# ---------------------------------------------------------------- CONTROLS (the test rules and (199)): run ONCE in the (199) form, before any gated version is scored
CONTROLS = f'{OUT}/CONTROLS_v2.json'
CROWS = ['K area (px)', 'K box h (px)', 'K box w (px)', 'K parts (8-conn components)', 'stroke width of K (px)'] + [f'depth o={o:+d} (E4)' for o in DOFFS] + ['core dose (s+1, s+2 over CORE)'] + [f'EDGE {b}' for b in BN] \
        + ['fall-off to 1/2 of deep (sd px)', 'fall-off to 1/4 of deep (sd px)'] + [f'dCV {nm} s+{i + 1}' for i in range(2) for nm in ('FINE', 'MIDDLE')] + ['rise centroid off y (px)', 'rise centroid off x (px)', 'grey at s+1 in CORE (as rendered)', 'context share (other ink in K canvas, box > 0, != 255)']
SHAPE5 = ['K area (px)', 'K box h (px)', 'K box w (px)', 'K parts (8-conn components)', 'stroke width of K (px)']; EOUT = [f'EDGE {b}' for b in BN[4:]]; CTX = 'context share (other ink in K canvas, box > 0, != 255)'
DCV = [f'dCV {nm} s+{i + 1}' for i in range(2) for nm in ('FINE', 'MIDDLE')]
def mu_e4():
    """real's E4-aligned profile, offsets -6..+6 (lab depth TABLES.txt 30a1e4b9, the v row; pinned)"""
    import re
    t = open(f'{LB}/depth/out/TABLES.txt').read(); m = re.search(r'E4 height\(\) ring 11-20.*?\n\s+o:(.*?)\n\s+v:(.*?)\n', t); m or stop('TABLES.txt E4 lines not found')
    oo, vv = ([float(x) for x in g.split()] for g in m.groups()); return {int(o): v for o, v in zip(oo, vv)}
# FILED BEFORE THE RE-RUN (PF0_DIFFTABLE, (199) 2): per plant, the rows it must MOVE {row: (sign, rough size)} and the rows that must STAY; every other row is free
PRED = {
    'dose': dict(move={'depth o=-1 (E4)': (+1, .021), 'depth o=+0 (E4)': (+1, .034), 'depth o=+1 (E4)': (+1, .040), 'depth o=+2 (E4)': (+1, .034), 'core dose (s+1, s+2 over CORE)': (+1, .037),
                       'EDGE <=-6': (+1, .025), 'EDGE -6..-4': (+1, .025), 'EDGE -4..-2': (+1, .025), 'EDGE -2..0': (+1, .025),
                       'dCV FINE s+1': (-1, .040), 'dCV MIDDLE s+1': (-1, .03), 'dCV FINE s+2': (-1, .034), 'dCV MIDDLE s+2': (-1, .03), 'grey at s+1 in CORE (as rendered)': (+1, 3.6)},
                 stay=SHAPE5 + EOUT + [CTX]),
    'depth': dict(move={'depth o=-1 (E4)': (-1, .014), 'depth o=+0 (E4)': (-1, .042), 'depth o=+1 (E4)': (-1, .038), 'core dose (s+1, s+2 over CORE)': (-1, .019),
                        'dCV FINE s+1': (+1, .038), 'dCV MIDDLE s+1': (+1, .03), 'grey at s+1 in CORE (as rendered)': (-1, 3.4)},
                  stay=SHAPE5 + EOUT + [CTX, 'depth o=+2 (E4)', 'dCV FINE s+2', 'dCV MIDDLE s+2']),
    'erode': dict(move={'K area (px)': (-1, 250), 'K box h (px)': (-1, 2), 'K box w (px)': (-1, 2), 'stroke width of K (px)': (-1, 8), 'EDGE 0..2': (+1, .014), 'EDGE 2..4': (+1, .013)},
                  stay=['rise centroid off y (px)', 'rise centroid off x (px)'] + DCV)}
def prof_draws(M, place, fn, nb=2000, seed=59):
    pl, g = np.unique(place, return_inverse=True); P = np.stack([np.nanmean(M[g == i], 0) for i in range(len(pl))]); rng = np.random.default_rng(seed)
    return fn(np.nanmean(P, 0)), np.array([fn(np.nanmean(P[rng.integers(0, len(pl), len(pl))], 0)) for _ in range(nb)], float), len(pl)
def diff_iv(vA, pA, vB, pB, prof=None, nb=4000):
    """(199): half A - half B: point; percentile 99 % (independent place resampling within each half); t form: +- t(.995, G - 1) sqrt(SE_A^2 G_A/(G_A-1) + SE_B^2 G_B/(G_B-1)), G - 1 = min(G_A, G_B) - 1"""
    from scipy.stats import t as tdist
    if prof is None: (a, da, GA), (b, db, GB) = est_draws(vA, pA, nb, 59), est_draws(vB, pB, nb, 61)
    else: (a, da, GA), (b, db, GB) = prof_draws(vA, pA, prof, nb // 2, 59), prof_draws(vB, pB, prof, nb // 2, 61)
    d = da - db; se = np.sqrt(np.nanvar(da, ddof=1) * GA / (GA - 1) + np.nanvar(db, ddof=1) * GB / (GB - 1)); h = float(tdist.ppf(.995, min(GA, GB) - 1)) * se
    return dict(point=float(a - b), pct=[float(np.nanpercentile(d, .5)), float(np.nanpercentile(d, 99.5))], t=[float(a - b - h), float(a - b + h)])
def paired_iv(d, place):
    """(199) 3: the paired response (planted A - unplanted A, same letters), t form over half A's places"""
    p, dr, G = est_draws(d, place); e = tform(p, dr, G); return [e[0], e[1], e[2]]
def real_run(plant, halfA):
    """basics.real (unchanged) on TR2 (i), E4 frame; plant on the half-A letters' OWN sites: 'dose' ((199): + (exp(.5 mu_o) - 1) x mean_K V[z] over K at o = -1..+2),
    'depth' ((199): + (exp(mu_(o-2) - mu_o) - 1) x mean_K V[z] over K at o = -6..+6; mu = real's E4 profile, TABLES.txt), 'erode' (K eroded 2 px: ellipse 5 x 5; the CT untouched); None = unplanted. -> (letters, context hits)"""
    import tr2 as T2
    E, cg5 = T2.E, T2.cg5; z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])          # LAB's own file
    QL = [int(q) for w in sorted(set(z['w'][sel].tolist())) for q in np.flatnonzero(sel & (z['w'] == w))]; DJ = json.load(open(f'{LB}/depth/out/DEPTH.json'))['real']; surf4 = np.array(z['surf'], float).copy()
    for q, d in zip(QL, DJ): (d['w'] == int(z['w'][q]) and d['place'] == str(z['place'][q])) or stop('DEPTH.json order'); surf4[q] = float(d['E4'])
    inA = {q for q in QL if str(z['place'][q]) in halfA}; K2 = list(K)
    if plant == 'erode':
        for q in inA: K2[q] = cv2.erode(np.asarray(K[q], np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool); K2[q].sum() >= 20 or stop(f'letter {q}: eroded K < 20 px')
    origL, origP = T2.load_letters, cg5.Pack
    def load4(which, md5):
        z_, K_ = origL(which, md5); z_ = {k_: np.asarray(z_[k_]) for k_ in (z_.files if hasattr(z_, 'files') else z_.keys())}; z_['surf'] = surf4; return z_, K2
    mods = {}; MU = mu_e4()
    for q in inA: mods.setdefault(int(z['w'][q]), []).append(q)
    class SV:
        def __init__(s_, sv): s_.sv = sv
        def __getitem__(s_, w):
            V = s_.sv[w]
            if plant not in ('dose', 'depth') or w not in mods: return V
            V = np.array(V, np.float32); H, Wd = V.shape[1], V.shape[2]
            for q in mods[w]:
                k = np.asarray(K[q], bool); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; MRG = BA.MRG; r = int(round(surf4[q]))
                def box(p):          # basics.real's box(), copied: the NEAR 1 it uses
                    oy, ox = p[0] - MRG, p[1] - MRG; b = (max(0, -oy), min(k.shape[0] + 2 * MRG, H - oy), max(0, -ox), min(k.shape[1] + 2 * MRG, Wd - ox))
                    return b if b[0] <= MRG and b[1] >= MRG + k.shape[0] and b[2] <= MRG and b[3] >= MRG + k.shape[1] else None
                nps = [p for p in near if box(p) is not None][:1]
                if not nps: continue
                site = lambda p: (slice(None), slice(p[0], p[0] + k.shape[0]), slice(p[1], p[1] + k.shape[1]))
                mk = V[site(own)][:, k].mean(1).astype(np.float64); add = np.zeros(17)          # (199) 2: deterministic edits from real's E4 profile MU (o = -6..+6), over K, at z = r4 + o
                for o_ in ((-1, 0, 1, 2) if plant == 'dose' else range(-6, 7)):
                    zz = r + o_
                    if 0 <= zz < 17: add[zz] = (np.exp(.5 * MU[o_]) - 1) * mk[zz] if plant == 'dose' else (np.exp(MU.get(o_ - 2, MU[-6]) - MU[o_]) - 1) * mk[zz]          # depth: mu below -6 held at mu(-6) (disclosed)
                blk = V[site(own)]; blk[:, k] += add[:, None].astype(np.float32); V[site(own)] = blk
            return V
    class PW:
        def __init__(s_, *a_): s_.P = origP(*a_); s_.sv = SV(s_.P.sv)
        def __getattr__(s_, a_): return getattr(s_.P, a_)
    T2.load_letters = load4; cg5.Pack = PW
    try: R, drop = BA.real()
    finally: T2.load_letters, cg5.Pack = origL, origP
    (len(R) == len(QL) and not drop) or stop(f'{plant}: {len(R)} letters, drops {drop}')
    P = origP(E.PACK, 0, 'train'); hit = []
    for q in QL:
        lab = np.asarray(P.lab[int(z['w'][q])]); k = K2[q]; oy, ox = (int(v) for v in z['own'][q]); Kf = np.zeros(lab.shape, bool); Kf[oy:oy + k.shape[0], ox:ox + k.shape[1]] = k; own_id = int(P.comps[int(z['j'][q]), 1])
        hit.append(float((canvas(Kf) & other_ink(lab, Kf, own_id)).any()))
    return R, np.array(hit), np.array([str(z['place'][q]) for q in QL]), np.array([q in inA for q in QL])
def rowvals(R, hit):
    D = {}
    for j, nm in ((0, 'K area (px)'), (1, 'K box h (px)'), (2, 'K box w (px)'), (3, 'K parts (8-conn components)'), (5, 'stroke width of K (px)')): D[nm] = np.array([o['shape'][j] for o in R], float)
    for o_ in DOFFS: D[f'depth o={o_:+d} (E4)'] = np.array([o['depth'][OFFS.index(o_)] for o in R], float)
    D['core dose (s+1, s+2 over CORE)'] = np.array([o['dose'] for o in R], float)
    for j, b in enumerate(BN): D[f'EDGE {b}'] = np.array([o['edge'][j] for o in R], float)
    for i in range(2):
        for b, nm in enumerate(('FINE', 'MIDDLE')): D[f'dCV {nm} s+{i + 1}'] = np.array([np.asarray(o['dcv'], float)[i, b] for o in R])
    D['rise centroid off y (px)'] = np.array([o['cen_off'][0] for o in R], float); D['rise centroid off x (px)'] = np.array([o['cen_off'][1] for o in R], float); D['grey at s+1 in CORE (as rendered)'] = np.array([o['grey_core_mean'] for o in R], float)
    D['context share (other ink in K canvas, box > 0, != 255)'] = hit; D['_edge'] = np.stack([np.asarray(o['edge'], float) for o in R]); return D
def controls():
    os.path.exists(CONTROLS) and stop('CONTROLS_v2.json exists: the controls run once'); checked(); t0 = time.time(); Bd = json.load(open(BANDS))
    J = json.load(open(BJ)); pls = sorted({o['place'] for o in J['real']}); halfA = set(pls[::2])          # (198) 1: places sorted by id, alternating
    R0, h0, place, inA = real_run(None, halfA); D0 = rowvals(R0, h0); C = dict(halfA=sorted(halfA), halfB=sorted(set(pls) - halfA), rows={}, code=md5f(os.path.abspath(__file__)), bands=md5f(BANDS), mu=mu_e4())
    print(f'controls v2: {len(R0)} letters, half A {inA.sum()} / {len(halfA)} places, half B {(~inA).sum()} / {len(pls) - len(halfA)}; {time.time() - t0:.0f} s; RSS {rss():.1f} GB', flush=True)
    fr = lambda nm: (lambda p: fall(p, .5 if '1/2' in nm else .25))
    def ab(D, nm, mA, mB, DB=None):
        DB = D if DB is None else DB
        if nm.startswith('fall-off'): return diff_iv(D['_edge'][mA], place[mA], DB['_edge'][mB], place[mB], prof=fr(nm))
        return diff_iv(D[nm][mA], place[mA], DB[nm][mB], place[mB])
    for nm in CROWS: d = ab(D0, nm, inA, ~inA); C['rows'][nm] = dict(null=d, null_pass=bool(d['t'][0] <= 0 <= d['t'][1]))
    # beside, deciding nothing: 200 random place splits, share excluding 0 (percentile / t); 1000 draws a half (fall-off 500)
    rng = np.random.default_rng(199); spl = [set(rng.permutation(pls)[:len(pls) // 2]) for _ in range(200)]
    for nm in CROWS:
        ex = np.zeros(2)
        for S in spl:
            m = np.array([p in S for p in place]); d = (diff_iv(D0['_edge'][m], place[m], D0['_edge'][~m], place[~m], prof=fr(nm), nb=1000) if nm.startswith('fall') else diff_iv(D0[nm][m], place[m], D0[nm][~m], place[~m], nb=1000))
            ex += [not (d['pct'][0] <= 0 <= d['pct'][1]), not (d['t'][0] <= 0 <= d['t'][1])]
        C['rows'][nm]['split200_excl0'] = dict(pct=float(ex[0] / 200), t=float(ex[1] / 200))
    print(f'null + 200 splits done; {time.time() - t0:.0f} s', flush=True)
    for plant in ('dose', 'depth', 'erode'):
        Rp, hp, _, _ = real_run(plant, halfA); Dp = rowvals(Rp, hp)
        for nm in CROWS:
            key = '_edge' if nm.startswith('fall') else nm; np.allclose(np.nan_to_num(Dp[key][~inA], nan=-9), np.nan_to_num(D0[key][~inA], nan=-9)) or stop(f'{plant}: half B changed on {nm}')
            pr = (PRED[plant]['move'].get(nm), nm in PRED[plant]['stay']); lit = ab(Dp, nm, inA, ~inA, D0)
            pa = paired_iv(Dp[nm][inA] - D0[nm][inA], place[inA]) if not nm.startswith('fall') else [np.nan] * 3
            b = Bd[nm]; vis = bool(np.isfinite(pa[0]) and not (b['lo'] <= b['v'] + pa[0] <= b['hi'])); hw = (b['hi'] - b['lo']) / 2; ex0 = bool(np.isfinite(pa[0]) and not (pa[1] <= 0 <= pa[2]))
            if pr[0] is not None: word = 'WORKS' if ex0 and np.sign(pa[0]) == pr[0][0] else 'BLIND'
            elif pr[1]: word = 'ENTANGLED' if ex0 and abs(pa[0]) > hw / 4 else 'still'
            else: word = 'free'
            C['rows'][nm][plant] = dict(paired=pa, word=word, visible=vis, literal=lit, pred=('move', pr[0]) if pr[0] else ('stay', None) if pr[1] else ('free', None))
        print(f'plant {plant} done; {time.time() - t0:.0f} s; RSS {rss():.1f} GB', flush=True)
    for nm, r in C['rows'].items():
        st = [] if r['null_pass'] else ['CHECKER ERROR']; mv = [p for p in PRED if r[p]['pred'][0] == 'move']
        bl = [p for p in mv if r[p]['word'] == 'BLIND']; en = [p for p in PRED if r[p]['word'] == 'ENTANGLED']; wk = [p for p in mv if r[p]['word'] == 'WORKS']
        st += [f'BLIND({",".join(bl)})'] if bl else []; st += [f'ENTANGLED({",".join(en)})'] if en else []
        if not st: st = [f'WORKS({",".join(wk)})'] if wk else ['NO PLANT']
        r['status'] = ' '.join(st); r['gates'] = bool(r['null_pass'] and wk and not bl)
    json.dump(C, open(CONTROLS + '.tmp', 'w'), indent=1, default=float); os.replace(CONTROLS + '.tmp', CONTROLS)
    f_ = lambda x: f'{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]'
    L = [f'CONTROLS v2 (fileds (198) 1, (199)): TR2 (i) half A ({len(halfA)} places) vs half B; difftable.py {C["code"]}; BANDS_v2 {C["bands"]}. t form throughout; percentile beside.',
         'row | NULL A-B t [99 %] (pct) {200-split share excl. 0: pct / t} | per plant: PAIRED t [99 %] word (pred) VISIBLE? literal A*-B t | STATUS | gates']
    for nm, r in C['rows'].items():
        n_ = r['null']; L.append(f'{nm:58s} | {n_["point"]:+.4f} [{n_["t"][0]:+.4f}, {n_["t"][1]:+.4f}] (pct [{n_["pct"][0]:+.4f}, {n_["pct"][1]:+.4f}]){"" if r["null_pass"] else " FAIL"} {{{r["split200_excl0"]["pct"]:.3f} / {r["split200_excl0"]["t"]:.3f}}} | '
                 + ' | '.join(f'{p}: {f_(r[p]["paired"]) if np.isfinite(r[p]["paired"][0]) else "n/a"} {r[p]["word"]} ({r[p]["pred"][0]}{"" if r[p]["pred"][1] is None else " %+d~%g" % tuple(r[p]["pred"][1])}){" VISIBLE" if r[p]["visible"] else ""} lit [{r[p]["literal"]["t"][0]:+.3f}, {r[p]["literal"]["t"][1]:+.3f}]' for p in PRED)
                 + f' | {r["status"]} | {"GATES" if r["gates"] else "-"}')
    open(f'{OUT}/CONTROLS_v2.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'CONTROLS_v2.json {md5f(CONTROLS)}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB', flush=True)
def status_of(nm):
    """a row's control status (CONTROLS_v2.json); STRUCTURAL rows are exact targets (no control); fed rows have no real-vs-real control"""
    if nm in CROWS:
        if not os.path.exists(CONTROLS): return 'controls not run'
        r = json.load(open(CONTROLS))['rows'][nm]; return r['status'] + (' [gates]' if r['gates'] else ' [does not gate]')
    return 'STRUCTURAL (exact)' if any(nm == r[0] and r[1] == 'struct' for r in ROWS) else 'NO CONTROL (fed band)'
def checked():
    me = md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) or stop('no CHECKED_EXT2_DIFFTABLE.txt'); c = open(CHECKED).read(); me in c or stop(f'CHECKED does not name difftable.py {me}')
    os.path.exists(BANDS) and md5f(BANDS) in c or stop('CHECKED does not name BANDS_v2.json'); return me
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bands', 'controls', 'smoke', 'score']); p.add_argument('module', nargs='?'); p.add_argument('mode', nargs='?'); p.add_argument('tag', nargs='?')
    p.add_argument('--n', type=int, default=300); p.add_argument('--nb', type=int, default=40); p.add_argument('--seed', type=int, default=512); a = p.parse_args(); os.makedirs(OUT, exist_ok=True); SEED = a.seed
    if a.cmd == 'controls': controls(); sys.exit(0)
    if a.cmd == 'bands': bands(); sys.exit(0)
    if a.cmd == 'smoke':
        Dv = version(a.module, a.mode, 2, 1, True); print(f'SMOKE: views {len(Dv["views"])}, keys {sorted(Dv["views"][0])}, frames {[o["frames"] for o in Dv["views"]]}, fed {len(Dv["fed"])}; peak RSS {rss():.1f} GB'); rows, info, L = table(Dv, json.load(open(BANDS)), 'SMOKE'); print(f'SMOKE table: {len(rows)} rows built, {len(L)} lines (no statistic printed)'); sys.exit(0)
    me = checked(); os.path.exists(CONTROLS) or stop('(198) / (199): the v2 controls run before any version is scored'); a.tag or stop('no TAG'); f = f'{OUT}/TABLE_{a.tag}.json'; os.path.exists(f) and stop(f'{f} exists: one reading per version')
    Bd = json.load(open(BANDS)); t0 = time.time(); Dv = version(a.module, a.mode, a.n, a.nb); rows, info, L = table(Dv, Bd, a.tag)
    json.dump(dict(code=me, bands=md5f(BANDS), tag=a.tag, module=Dv['module'], module_md5=Dv['module_md5'], mode=a.mode, rows=rows, info=info, views=Dv['views']), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    os.replace(f + '.tmp', f); open(f'{OUT}/TABLE_{a.tag}.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'TABLE_{a.tag}.json {md5f(f)}, .txt {md5f(f"{OUT}/TABLE_{a.tag}.txt")}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB', flush=True)
