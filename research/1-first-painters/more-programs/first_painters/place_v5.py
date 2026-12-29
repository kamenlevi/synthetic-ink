"""the painter lab place.py: MAP-PLACEMENT check (the lead 15 Dec ~10:3x). Does argus3's ink map sit on the letter the way it does for REAL ink?
Input = an R2 synthetic dir (r2.py build + maps) and the real maps of the windows the planted components came from. No new inference.
PAIR = one scored planted unit and its own source component at its real place: the SAME outline K (bank mask) on both sides. Units whose source window has
no real map, or that were rotated / flipped / scaled, are left out (counted).
A = map, blur sigma 1.5, frame (-8,-8) (= READERWORK8 unitscore). d = signed distance to K (inside < 0). Px used on BOTH sides only if, on both sides, they are
papyrus, inside the 72-px margin and > 24 px from any OTHER ink (t >= 128). A pair needs >= 60 % of K and >= 40 % of the ring 12 < d <= 24.
SCALARS per unit (fixed before any cgen output): contrast = mean A(K) - mean A(12 < d <= 24); spill = share of the ring 6 < d <= 24 above TAU;
  iou = IoU of {A > TAU} and K within d <= 24; edge = mean A(-6 < d <= 0) - mean A(6 < d <= 12); pxauc = AUC of A, px of K vs px of the ring 6 < d <= 24.
TAU = one number: the 5 %-false-positive threshold of the REAL windows used (pooled blank px), applied to both sides.
READ per bin (bin = bank strength of the component): JOINT = out-of-fold logistic on the 5 scalars, real vs synthetic, folds by SOURCE segment; each scalar's raw AUC.
  Both with 95 % CIs, block = source segment. n reported as pairs AND distinct components.
CONTROLS: POS = real map read with K moved 24 px in a seeded direction (a misplaced map) vs real: the check is READABLE in a bin only if the joint AUC >= .85.
v2 (the judge 8492979d, sec 2.2): --loo FOLDS.json = the joint logistic for a pair of cgen fold k is fitted ONLY on fold k, leaving one overlap group out; with --folds both
reads are printed, strong's verdict = the LOO-group read. Counts of left-out units per bin, as units AND components (the checker 10:33).
v3 (the DECIDING read, with --loo): PAIRED by component. D = scalar(real letter) - scalar(its twin under the same outline), averaged over a component's repeats; joint =
no-intercept logistic on D, fitted inside the component's cgen fold, one overlap group left out; value = win rate P(real beats its twin), .5 = indistinguishable.
Control = the same read for the real map displaced 24 px. CIs: block = overlap group. READABLE: control joint >= .85. PASS: readable AND real-vs-syn joint <= .60 AND
no scalar's folded win rate > .60 with its 95 % CI excluding .50. The unpaired reads of v1 / v2 stay report-only.
v4 (the checker 11:04): second REQUIRED control SPREAD = the real map A after grey dilation with a disk of radius 8 px (no re-scale), same outline and px. READABLE only if BOTH
controls' paired joint >= .85. 'WIDE CI' is printed whenever the real-vs-syn joint's upper bound is > .60.
v5 (the checker 11:05): READABLE iff the gate's own FAIL rule fires, with a margin, on BOTH controls: the joint's 95 % CI lower bound > .60, or at least one scalar whose FOLDED win
rate has its 95 % CI lower bound > .60. The carriers of each control are printed; one carrier only = readable for that defect type only. The PASS rule is unchanged.
"""
import sys, os, glob, json, zlib, hashlib, collections, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.stats import rankdata
sys.path.insert(0, 'LABS/READERWORK/ds'); import unitscore as U
RD, RMS, OUT = sys.argv[1], sys.argv[2].split(','), sys.argv[3]; FO = json.load(open(sys.argv[sys.argv.index('--folds') + 1]))['fold_of_segment'] if '--folds' in sys.argv else None
LJ = json.load(open(sys.argv[sys.argv.index('--loo') + 1])) if '--loo' in sys.argv else None; GRP = {s: g for g, ss in LJ['groups'].items() for s in ss} if LJ else {}; LFO = LJ['fold_of_segment'] if LJ else {}
left = collections.defaultdict(set); leftn = collections.Counter()
MAN = json.load(open(f'{RD}/MANIFEST.json')); BK = MAN.get('bank_dir') or MAN['config']['bank']; BJ = json.load(open(f'{BK}/INDEX.json')); NPZ = BJ.get('npz_dir', BK)
F = ('contrast', 'spill', 'iou', 'edge', 'pxauc'); PAD, OTH = 40, 24; BINS = ('faint', 'mid', 'strong'); NB = 1000
RW = {os.path.basename(d): d for r in RMS for d in glob.glob(f'{r}/a8_*') if os.path.exists(f'{d}/p1_k+0.npy')}; _c = collections.OrderedDict()
def side(d):
    if d in _c: return _c[d]
    t = np.load(f'{d}/truth.npy'); pap = np.load(f'{d}/pap.npy').astype(bool); A = U.shift(cv2.GaussianBlur(np.load(f'{d}/p1_k+0.npy').astype(np.float32), (0, 0), 1.5), -8, -8)
    inner = np.zeros(t.shape, bool); inner[72:-72, 72:-72] = True
    ink = t >= 128
    if os.path.exists(f'{d}/planted.npy'): ink |= (t >= 64) & (np.load(f'{d}/planted.npy') == 0)   # synthetic window: its own REAL ink is neutralised to 100 by r2.py, still other ink
    _c[d] = (t, pap & inner & np.isfinite(A), A, ink)
    if len(_c) > 6: _c.popitem(last=False)
    return _c[d]
def block(d, K, y0, x0):
    """(A, valid) around mask K placed at y0, x0, padded by PAD"""
    t, ok, A, INK = side(d); h, w = K.shape; H, W = t.shape; a = np.full((h + 2 * PAD, w + 2 * PAD), np.nan, np.float32); v = np.zeros(a.shape, bool)
    Y0, X0 = y0 - PAD, x0 - PAD; ys, xs = slice(max(0, Y0), min(H, Y0 + a.shape[0])), slice(max(0, X0), min(W, X0 + a.shape[1])); yy, xx = slice(ys.start - Y0, ys.stop - Y0), slice(xs.start - X0, xs.stop - X0)
    if ys.stop <= ys.start or xs.stop <= xs.start: return a, v
    Kp = np.zeros(a.shape, bool); Kp[PAD:PAD + h, PAD:PAD + w] = K; ink = np.zeros(a.shape, bool); ink[yy, xx] = INK[ys, xs]
    oth = ink & ~ndi.binary_dilation(Kp, iterations=4); v[yy, xx] = ok[ys, xs]; a[yy, xx] = A[ys, xs]
    if oth.any(): v &= ndi.distance_transform_edt(~oth) > OTH
    return a, v
def auc(p, n):
    if not len(p) or not len(n): return np.nan
    r = rankdata(np.concatenate([p, n])); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
def stats(a, v, sd, tau):
    i, r1, r2 = v & (sd <= 0), v & (sd > 12) & (sd <= 24), v & (sd > 6) & (sd <= 24); e0, e1 = v & (sd > -6) & (sd <= 0), v & (sd > 6) & (sd <= 12); n = v & (sd <= 24)
    if i.sum() < .6 * (sd <= 0).sum() or r1.sum() < .4 * ((sd > 12) & (sd <= 24)).sum() or not e1.any(): return None
    h = a > tau; return [a[i].mean() - a[r1].mean(), h[r2].mean(), (h & i).sum() / max((((h & n) | i)).sum(), 1), a[e0].mean() - a[e1].mean(), auc(a[i], a[r2])]
W = sorted(d for d in glob.glob(f'{RD}/a8_*') if os.path.exists(f'{d}/p1_k+0.npy')); cnt = collections.Counter(); units = []
for d in W:
    for k, u in enumerate(json.load(open(f'{d}/win.json'))['units'], 1):
        cnt['units'] += 1
        if u['rot_deg'] or u['rot90'] or u['flip'] or u['sx'] != 1 or u['sy'] != 1: cnt['transformed'] += 1; leftn[(u['strength'], 'transformed')] += 1; left[(u['strength'], 'transformed')].add(u['src']); continue
        sw = u['src'].rsplit('_c', 1)[0]
        if sw not in RW: cnt['no_real_map'] += 1; leftn[(u['strength'], 'no_real_map')] += 1; left[(u['strength'], 'no_real_map')].add(u['src']); continue
        units.append((d, k, u, sw))
bl = []
for sw in sorted({x[3] for x in units}):
    t, ok, A, _ = side(RW[sw]); b = ok & (t <= 64) & (ndi.distance_transform_edt(~(t >= 64)) >= 8); bl.append(A[b][::7])
TAU = float(np.percentile(np.concatenate(bl), 95)); rows = []
for d, k, u, sw in units:
    with np.load(f'{NPZ}/{u["src"]}.npz', allow_pickle=False) as z: K = z['mask'].astype(bool); oy, ox = int(z['y0']), int(z['x0'])
    if K.sum() < 150: cnt['small'] += 1; leftn[(u['strength'], 'small')] += 1; left[(u['strength'], 'small')].add(u['src']); continue
    y0, x0 = u['y0'] + 1, u['x0'] + 1; my, mx = np.nonzero(K); T_ = side(d)[0]; ym, xm = my + y0, mx + x0                    # gen.warp pads 1 px
    g = (ym >= 0) & (ym < T_.shape[0]) & (xm >= 0) & (xm < T_.shape[1]); hit = float((T_[ym[g], xm[g]] >= 128).mean()) if g.any() else 0
    if hit < .98: cnt['not_scored_or_mismatch'] += 1; leftn[(u['strength'], 'not_scored_or_mismatch')] += 1; left[(u['strength'], 'not_scored_or_mismatch')].add(u['src']); continue                                  # unscored units are neutralised by r2.py
    Kp = np.pad(K, PAD); sd = np.where(Kp, -ndi.distance_transform_edt(Kp) + 1, ndi.distance_transform_edt(~Kp)); aS, vS = block(d, K, y0, x0); aR, vR = block(RW[sw], K, oy, ox); v = vS & vR
    s, r = stats(aS, v, sd, TAU), stats(aR, v, sd, TAU)
    if s is None or r is None: cnt['too_little_valid'] += 1; leftn[(u['strength'], 'too_little_valid')] += 1; left[(u['strength'], 'too_little_valid')].add(u['src']); continue
    th = np.random.default_rng(zlib.crc32(f'PLACE|{u["src"]}|{os.path.basename(d)}|{k}'.encode())).uniform(0, 2 * np.pi); aM, vM = block(RW[sw], K, oy + int(round(24 * np.sin(th))), ox + int(round(24 * np.cos(th)))); m = stats(aM, v & np.isfinite(aM), sd, TAU)   # same px mask as the pair; only the map is displaced
    aW = cv2.dilate(np.nan_to_num(aR, nan=0.).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))); sp = stats(aW, v, sd, TAU)
    rows.append(dict(spread=sp, win=os.path.basename(d), src=u['src'], seg=u['seg'], st=u['strength'], syn=s, real=r, moved=m)); cnt['pairs'] += 1
segs = sorted({r['seg'] for r in rows}); rg = np.random.default_rng(zlib.crc32(b'PLACE|folds')); o = list(rg.permutation(segs)); FD = {s: (FO[s] if FO else o.index(s) % 2) for s in segs}
def joint(a, b, sg, loo=False):
    X = np.r_[a, b]; y = np.r_[np.ones(len(a)), np.zeros(len(b))]; f = np.array([FD[s] for s in sg] * 2); sc = np.full(len(y), np.nan)
    if loo: g_ = np.array([GRP[s] for s in sg] * 2); lf = np.array([LFO[s] for s in sg] * 2); parts = [((lf == k) & (g_ != g), g_ == g) for g in sorted(set(g_)) for k in [int(lf[g_ == g][0])]]
    else: parts = [(f != h, f == h) for h in (0, 1)]
    for tr, te in parts:
        if loo: assert len(set(lf[te])) == 1 and set(lf[tr]) <= set(lf[te]) and not set(g_[tr]) & set(g_[te])   # never fitted on the other cgen fold
        if len(set(y[tr])) < 2 or tr.sum() < 12 or not te.any(): continue
        mu, sdv = X[tr].mean(0), X[tr].std(0) + 1e-6; Z = np.c_[(X - mu) / sdv, np.ones(len(X))]; w = np.zeros(Z.shape[1]); R = np.eye(len(w)) * 1.0; R[-1, -1] = 0
        for _ in range(30): p = 1 / (1 + np.exp(-Z[tr] @ w)); w -= np.linalg.solve((Z[tr] * (p * (1 - p))[:, None]).T @ Z[tr] + R + 1e-9 * np.eye(len(w)), Z[tr].T @ (p - y[tr]) + R @ w)
        sc[te] = Z[te] @ w
    return sc[:len(a)], sc[len(a):]
def read(a, b, sg, loo=False):
    a, b, sg = np.array(a), np.array(b), np.array(sg); ja, jb = joint(a, b, sg, loo); us = sorted(set(sg)); ix = [np.nonzero(sg == s)[0] for s in us]; rr = np.random.default_rng(7); D = [np.concatenate([ix[i] for i in rr.integers(len(us), size=len(us))]) for _ in range(NB)]
    def one(p, q): m = ~(np.isnan(p) | np.isnan(q)); z = [auc(p[i][m[i]], q[i][m[i]]) for i in D]; z = [x for x in z if x == x]; return dict(auc=auc(p[m], q[m]), ci95=[float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5))] if z else None)
    return dict(joint=one(ja, jb), **{f: one(a[:, j], b[:, j]) for j, f in enumerate(F)})
def wr(x): return float((x > 0).mean() + .5 * (x == 0).mean())
def paired(R, key):
    C_ = collections.defaultdict(list)
    for q in R: C_[q['src']].append(np.array(q['real'], float) - np.array(q[key], float))
    cs = sorted(C_); D = np.array([np.mean(C_[c], 0) for c in cs]); sg = {q['src']: q['seg'] for q in R}; g = np.array([GRP[sg[c]] for c in cs]); f = np.array([LFO[sg[c]] for c in cs]); sc = np.full(len(D), np.nan)
    for q in sorted(set(g)):
        te = g == q; assert len(set(f[te])) == 1; tr = (f == f[te][0]) & ~te
        if tr.sum() < 6: continue
        s = D[tr].std(0) + 1e-6; Z = D[tr] / s; w = np.zeros(len(F))
        for _ in range(40): p = 1 / (1 + np.exp(-Z @ w)); w -= np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + np.eye(len(F)), Z.T @ (p - 1) + w)
        sc[te] = D[te] / s @ w
    us = sorted(set(g)); rr = np.random.default_rng(7); ix = [np.nonzero(g == u)[0] for u in us]; B = [np.concatenate([ix[i] for i in rr.integers(len(us), size=len(us))]) for _ in range(NB)]
    def one(x): z = [wr(x[b][~np.isnan(x[b])]) for b in B if (~np.isnan(x[b])).any()]; return dict(auc=wr(x[~np.isnan(x)]), ci95=[float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5))])
    return dict(n_components=len(cs), n_groups=len(us), joint=one(sc), **{n: one(D[:, j]) for j, n in enumerate(F)})
def carriers(p):
    out = ['joint'] if p['joint']['ci95'][0] > .60 else []
    for n in F:
        lo, hi = p[n]['ci95']; lo_f = lo if p[n]['auc'] >= .5 else 1 - hi
        if lo_f > .60: out.append(n)
    return out
res = {}
for st in BINS:
    R = [r for r in rows if r['st'] == st]
    if len(R) < 12 or len({r['seg'] for r in R}) < 4: res[st] = dict(n_pairs=len(R), note='too few pairs'); continue
    M = [r for r in R if r['moved'] is not None]; sg = [r['seg'] for r in R]
    res[st] = dict(n_pairs=len(R), n_components=len({r['src'] for r in R}), n_segments=len(set(sg)), real_vs_syn=read([r['real'] for r in R], [r['syn'] for r in R], sg),
                   pos_control_real_vs_moved=read([r['real'] for r in M], [r['moved'] for r in M], [r['seg'] for r in M]), medians={k: np.median([r[k] for r in (M if k == 'moved' else R)], 0).round(3).tolist() for k in ('real', 'syn', 'moved')})
    x = res[st]; fm = lambda q: f"{q['auc']:.3f} [{q['ci95'][0]:.2f},{q['ci95'][1]:.2f}]" if q['ci95'] else f"{q['auc']} no CI"
    if LJ:
        x['real_vs_syn_loo'] = read([r['real'] for r in R], [r['syn'] for r in R], sg, True); x['pos_control_loo'] = read([r['real'] for r in M], [r['moved'] for r in M], [r['seg'] for r in M], True)
        print(st, 'LOO-group: POS joint', fm(x['pos_control_loo']['joint']), '| real-vs-syn joint', fm(x['real_vs_syn_loo']['joint']))
    if LJ:
        pc, rs = paired(M, 'moved'), paired(R, 'syn'); ps = paired(R, 'spread'); ub = rs['joint']['ci95'][1]; bad = [n for n in F if max(rs[n]['auc'], 1 - rs[n]['auc']) > .60 and not rs[n]['ci95'][0] <= .5 <= rs[n]['ci95'][1]]
        x['paired'] = dict(control=pc, control_spread=ps, wide_ci=ub > .60, carriers_moved=carriers(pc), carriers_spread=carriers(ps), real_vs_syn=rs, scalars_failing=bad, verdict='NOT READABLE' if not (carriers(pc) and carriers(ps)) else ('PASS' if rs['joint']['auc'] <= .60 and not bad else 'FAIL'))
        print(st, 'PAIRED', x['paired']['verdict'], '| comps', rs['n_components'], 'groups', rs['n_groups'], '| controls: moved', fm(pc['joint']), 'spread', fm(ps['joint']), 'carried by', carriers(pc), '/', carriers(ps), '(WIDE CI)' if ub > .60 else '', '| real-vs-syn', fm(rs['joint']), '| failing', bad, '|', ' '.join(f"{n} {fm(rs[n])}" for n in F))
    print(st, 'pairs', len(R), 'comps', x['n_components'], '| POS joint', fm(x['pos_control_real_vs_moved']['joint']), '| real-vs-syn joint', fm(x['real_vs_syn']['joint']), '|', ' '.join(f"{f} {fm(x['real_vs_syn'][f])}" for f in F)); print('   medians', F, x['medians'])
json.dump(dict(doc=__doc__, r2dir=RD, config_md5=MAN.get('config_md5'), tau=TAU, counts=dict(cnt), left_out={'|'.join(k): dict(units=leftn[k], components=len(v)) for k, v in left.items()}, folds_md5={k: hashlib.md5(open(sys.argv[sys.argv.index(k) + 1], 'rb').read()).hexdigest() for k in ('--folds', '--loo') if k in sys.argv}, place_md5=hashlib.md5(open(__file__, 'rb').read()).hexdigest(), bins=res, rows=rows), open(OUT, 'w'), indent=1, default=float); print('tau', round(TAU, 4), dict(cnt))
