"""lab inkphys outline_unit.py: task (a), is v2's outline gap (painted less convex, solidity 1.012 -> .993, z -8.3) a painter difference or the unit? Existing files only: no painter build, no k draw, CT never read.
Statistic (filed): solidity of the largest 8-connected piece = px count / area of the convex hull through px centres (diff2.feats, unchanged). gap = mean painted - mean real; SE = window-cluster bootstrap (diff2.boot_z's form).
COMMON UNIT B(sig): both masks -> Gaussian blur sig px -> >= .5 -> largest 8-connected piece ("teacher-like smooth blob"). sig* = the largest of SIGS at which REAL blobs barely change (median IoU >= .95): chosen on real masks alone, no solidity.
"""
import os, sys, json, hashlib
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '3'
import numpy as np, cv2
from scipy import ndimage as ndi
cv2.setNumThreads(3); IK = 'LABS/inkphys'; HERE = f'{IK}/unit0421'; LB = 'LABS/'; sys.path.insert(0, f'{LB}/diverse_v3')
import dv          # own_comp and transform only (numpy / cv2 module)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); stop = lambda x: sys.exit('STOP: ' + x)
F = dict(real=(f'{IK}/out/crops/REAL_P4A_c.npz', '519a26d27984a4845cfe3cb049f6cbc2'), strong=(f'{IK}/out/crops/REALSTRONG_P4A_c.npz', '1ed71ebd3efa71e25a01f90e80914756'), v2=(f'{IK}/out/crops/PAINT_v2c2off_B.npz', '3736f80233ae1a25e99b07dca39de199'), v3=(f'{IK}/out/crops/PAINT_v3cmb7sc_B.npz', '6e81021d5de7d97e7a2025dd8ed23e3c'))
FEAT = (f'{IK}/out/DIFF2_v2c2off_B_crop_fill_feat.npz', f'{IK}/out/DIFF2_v2c2off_B_crop_fill.json', 'fb22660ffcccadbe9b1bf7274ed06a89')
VIEWS = f'{LB}/diverse_v3/out/VIEWS_V3CAL_B_v2c2off.json'; ITEMS = 'DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz'; PACK = 'LABS/first_painters/data/cgen5/pack'
SIGS = (.5, 1., 1.5, 2., 2.5, 3.); IOU = .95; NB = 2000; PAD = 16
def load(k):
    f, m = F[k]; md5f(f) == m or stop(f + ' md5'); Z = np.load(f); return [dv.own_comp(x) for x in Z['K']], Z['win' if 'win' in Z.files else 'host'].astype(str)
def sol(K):
    ys, xs = np.nonzero(K); return float(len(ys) / max(cv2.contourArea(cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))), 1.0))
def sol_corner(K):          # beside: hull through px corners, so a digital convex shape reads <= 1 whatever its size
    ys, xs = np.nonzero(K); p = np.concatenate([np.stack([xs + a, ys + b], 1) for a in (0, 1) for b in (0, 1)]); return float(len(ys) / cv2.contourArea(cv2.convexHull(p.astype(np.int32))))
def blob(K, s):
    k = cv2.GaussianBlur(np.pad(K, PAD).astype(np.float32), (0, 0), s) >= .5; return dv.own_comp(k) if k.any() else None
def B(Ks, s): return [x if (x := blob(k, s)) is not None else k for k in Ks]
def gap(a, ga, b, gb, n=NB, seed=1):
    """mean(b) - mean(a), SE from resampling windows on each side (diff2.boot_z)"""
    a, b, ga, gb = np.asarray(a), np.asarray(b), np.asarray(ga), np.asarray(gb); rng = np.random.default_rng(seed); ua, ub = np.unique(ga), np.unique(gb); ia = [np.flatnonzero(ga == u) for u in ua]; ib = [np.flatnonzero(gb == u) for u in ub]; D = []
    for _ in range(n): D.append(b[np.concatenate([ib[j] for j in rng.integers(0, len(ub), len(ub))])].mean() - a[np.concatenate([ia[j] for j in rng.integers(0, len(ua), len(ua))])].mean())
    d = float(b.mean() - a.mean()); se = float(np.std(D)); return dict(gap=d, se=se, z=d / se, lo=d - 1.96 * se, hi=d + 1.96 * se, mde80=2.8 * se)
def strat(a, ga, b, gb, aa, ab):
    """the same gap with painted letters reweighted to real's area deciles (beside)"""
    e = np.quantile(aa, np.linspace(0, 1, 11)); e[0] -= 1; e[-1] += 1; ca, cb = np.digitize(aa, e) - 1, np.digitize(ab, e) - 1; a, b = np.asarray(a), np.asarray(b); ok = (cb >= 0) & (cb < 10); return float(sum((ca == c).mean() * (b[ok & (cb == c)].mean() - a[ca == c].mean()) for c in range(10)))
def bite(K, r, rng):
    ed = np.argwhere(K & ~ndi.binary_erosion(K)); y, x = ed[rng.integers(len(ed))]; Y, X = np.mgrid[:K.shape[0], :K.shape[1]]; return dv.own_comp(K & ((Y - y) ** 2 + (X - x) ** 2 > r * r))
def rough(K, amp, rng):
    g = cv2.GaussianBlur(rng.standard_normal(K.shape).astype(np.float32), (0, 0), .7); g /= g.std(); sd = ndi.distance_transform_edt(~K) - ndi.distance_transform_edt(K); return dv.own_comp(sd < .5 + amp * g)
def choose():
    R, _ = load('real'); o = {s: float(np.median([(np.pad(k, PAD) & b).sum() / (np.pad(k, PAD) | b).sum() for k, b in zip(R, B(R, s))])) for s in SIGS}; ok = [s for s in SIGS if o[s] >= IOU]; ok or stop('no sig keeps real blobs'); return max(ok), o
def donors():
    """rebuild the donor outline of every saved v2 painted view (arm D, k 100000-100299) from the 0139 / 0814 teacher map by the REAL letters' own rule (cg5 L75) and apply the painter's logged steps; the outline hash decides if it is the same letter"""
    J = json.load(open(VIEWS)); V = [v for v in J['views'] if v['arm'] == 'D']; D0 = json.load(open(f'{IK}/out/crops/DIALS_B_c2off_DT0.json'))['dials']; dict(dv.OFF, **J['dials']) == dict(dv.OFF, **D0) or stop('views are not the same v2 dials as the crops')
    I = np.load(ITEMS)['items']; W = [q for q in json.load(open(f'{PACK}/MANIFEST_V5.json'))['windows'] if q['fold'] == 0 and q['part'] == 'train']; ST = json.load(open(f'{PACK}/STORES.json'))['stores']; use = sorted({v['item'] for v in V}); T = {}; lab = {}; out = {}
    for i in use:
        w = int(I[i, 3]); q = W[w]; q['sample'] in ('PHerc0139', 'PHerc0814') or stop('donor from another scroll')
        if w not in lab:
            s, ix = ST[q['win']]; T.setdefault(s, np.load(f'{PACK}/t_{s}.npy', mmap_mode='r')); t = np.asarray(T[s][ix]); ink = t >= 128; l, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); cnt = np.bincount(l.ravel()); lab[w] = (l, [c for c in range(1, n + 1) if cnt[c] >= 100], t)
        l, big, t = lab[w]; b = l[I[i, 4]:I[i, 4] + 160, I[i, 5]:I[i, 5] + 160]; c = [c for c in big if (b == c).sum() == I[i, 9]]; out[i] = [(b == x, float(np.median(t[l == x])), bool((l == x).sum() > (b == x).sum())) for x in c]
    ok = []; Z0 = np.zeros((160, 160), bool)
    for v in V:
        for K, med, cut in out[v['item']]:
            s, th, d = v['tr']; o = dv.transform(K, Z0, s, th, d)
            if o is None: continue          # this candidate vanishes: not the donor
            k = dv.own_comp(o[0]); k = k[np.ix_(k.any(1), k.any(0))]
            if hashlib.md5(np.packbits(k).tobytes() + str(k.shape).encode()).hexdigest() == v['_hash']: ok.append(dict(K0=dv.own_comp(K), K=k, med=med, cut=cut, host=v['host'], tr=v['tr'], item=v['item'], shape=v['shape'])); break
    return ok, len(V)
def read():
    s0, iou = choose(); R, gr = load('real'); P, gp = load('v2'); out = dict(code=md5f(os.path.abspath(__file__)), dv=md5f(dv.__file__), sig=s0, iou={str(k): v for k, v in iou.items()}); say = lambda k, v: (out.__setitem__(k, v), print(f'{k}: ' + (' '.join(f'{a} {b:+.4f}' if isinstance(b, float) else f'{a} {b}' for a, b in v.items()) if isinstance(v, dict) else str(v)), flush=True))
    a, b = np.array([sol(k) for k in R]), np.array([sol(k) for k in P]); fz = np.load(FEAT[0]); md5f(FEAT[1]) == FEAT[2] or stop('filed json'); j = list(fz['names']).index('solidity'); row = next(r for r in json.load(open(FEAT[1]))['ranked'] if r['feat'] == 'solidity')
    m = lambda full, part: bool(np.isin(np.round(part, 12), np.round(full, 12)).all()); say('sig*', dict(sig=s0, **{f'IoU@{k}': v for k, v in iou.items()})); print('--- control 1: the filed comparison')
    say('filed', dict(gap=row['diff'], z=row['z'], real=row['real_mean'], painted=row['fake_mean'])); say('redone_on_filed_rows', gap(fz['FR'][:, j], fz['gr'], fz['FF'][:, j], fz['gf'])); say('per_letter_values_equal_filed', dict(real=m(a, fz['FR'][:, j]), painted=m(b, fz['FF'][:, j]), n_real=len(a), n_painted=len(b))); g0 = gap(a, gr, b, gp); say('raw_gap_all_crops', g0)
    print('--- the reading: common unit B(sig*)'); RB, PB = B(R, s0), B(P, s0); ab, bb = np.array([sol(k) for k in RB]), np.array([sol(k) for k in PB]); g1 = gap(ab, gr, bb, gp); say('UNIT_B_gap', g1)
    A = lambda x: np.array([k.sum() for k in x], float); say('beside_area_matched', dict(raw=strat(a, gr, b, gp, A(R), A(P)), unitB=strat(ab, gr, bb, gp, A(RB), A(PB)))); say('beside_corner_hull', dict(raw=gap([sol_corner(k) for k in R], gr, [sol_corner(k) for k in P], gp)['gap'], unitB=gap([sol_corner(k) for k in RB], gr, [sol_corner(k) for k in PB], gp)['gap']))
    for s in SIGS: say(f'beside_unitB_sig{s}', gap([sol(k) for k in B(R, s)], gr, [sol(k) for k in B(P, s)], gp, n=400))
    print('--- controls 2, 3 on unit B'); rng = np.random.default_rng(280); N = []
    for _ in range(200): h = rng.random(len(R)) < .5; N.append((ab[h].mean() - ab[~h].mean()))
    h = np.random.default_rng(11).random(len(R)) < .5; g = gap(ab[~h], gr[~h], ab[h], gr[h]); say('real_vs_real', dict(mean=float(np.mean(N)), sd=float(np.std(N)), one_split=g['gap'], one_split_z=g['z']))
    for nm, fn, par in (('bite r3', bite, 3.), ('bite r5', bite, 5.), ('rough .5', rough, .5), ('rough 1', rough, 1.)):
        r = np.random.default_rng(12); Q = [fn(k, par, r) if x else k for k, x in zip(R, h)]; raw = np.mean([sol(q) - v for q, v, x in zip(Q, a, h) if x]); q = np.array([sol(k) for k in B(Q, s0)]); g = gap(q[~h], gr[~h], q[h], gr[h]); pr = float((q - ab)[h].mean()); say(f'plant_{nm}', dict(raw_paired=float(raw), unitB_paired=pr, kept=pr / raw, unitB_unpaired_gap=g['gap'], unitB_z=g['z']))
    w = 'PAINTER' if g1['hi'] < 0 and abs(g1['gap']) >= .5 * abs(row['diff']) else 'UNIT' if g1['lo'] <= 0 <= g1['hi'] and abs(g1['gap']) < .5 * abs(row['diff']) else 'NOT SHOWN'; say('WORD', w)
    print('--- beside: where it comes from (no word)'); U, nV = donors(); fit = [u for u in U if max(u['K'].shape) - 1 <= 88]; say('provenance', dict(views=nV, rebuilt_exactly_by_the_real_rule=len(U), fit_crop=len(fit), donor_cut_by_tile=int(sum(u['cut'] for u in fit)), donor_faint_med_lt_208=int(sum(u['med'] < 208 for u in fit)), donor_outlines=len({u['item'] for u in fit})))
    if fit:
        gh = np.array([u['host'] for u in fit]); d0 = np.array([sol(u['K0']) for u in fit]); d1 = np.array([sol(u['K']) for u in fit]); say('views_painted_minus_real', gap(a, gr, d1, gh)); say('pool: donor before steps - real', gap(a, gr, d0, gh)); x = d1 - d0; say('steps: painted - own donor (paired)', gap(np.zeros(len(x)), gh, x, gh)); fa = np.array([u['med'] < 208 for u in fit]); nc = np.array([not u['cut'] for u in fit])
        for nm, mk in (('faint donors', fa), ('strong donors', ~fa), ('donors not cut by the tile', nc)): mk.sum() >= 30 and say(f'pool, {nm} - real', gap(a, gr, d0[mk], gh[mk]))
        sw = np.array([u['tr'][2] for u in fit]); [say(f'steps, stroke step d in [{lo}, {hi})', dict(n=int(mk.sum()), mean=float(x[mk].mean()))) for lo, hi in ((-3, -1), (-1, 1), (1, 3.01)) if (mk := (sw >= lo) & (sw < hi)).sum() >= 30]
        r = np.random.default_rng(13); tr = [fit[i]['tr'] for i in r.integers(0, len(fit), len(R))]; TR = [dv.transform(np.pad(k, 32), np.zeros((160, 160), bool), *t) for k, t in zip(R, tr)]; kp = [i for i, t in enumerate(TR) if t is not None and t[0].sum() >= 100]; ts = np.array([sol(dv.own_comp(TR[i][0])) for i in kp]); say('same steps on both: painted (crops) - real put through the painter steps', gap(ts, gr[kp], b, gp)); say('what the steps do to real letters (paired)', dict(mean=float((ts - a[kp]).mean())))
    S, gs = load('strong'); say('real strong - real faint', gap(a, gr, [sol(k) for k in S], gs)); Q, gq = load('v3'); say('v3 cmb7sc raw', gap(a, gr, [sol(k) for k in Q], gq)); say('v3 cmb7sc unit B', gap(ab, gr, [sol(k) for k in B(Q, s0)], gq))
    f = f'{HERE}/out/OUTLINE_UNIT.json'; os.path.exists(f) and stop('exists: one reading'); json.dump(out, open(f, 'w'), indent=1, default=float); print(f, md5f(f))
def source():
    """amendment 2 (second look): the unit both sets really share = a teacher component by cg5 L75, BEFORE any painter step; filed solidity; donors cut by the 160 px tile left out"""
    R, gr = load('real'); a = np.array([sol(k) for k in R]); aR = np.array([k.sum() for k in R], float); f0 = next(r for r in json.load(open(FEAT[1]))['ranked'] if r['feat'] == 'solidity')['diff']; out = dict(code=md5f(os.path.abspath(__file__)), dv=md5f(dv.__file__), views=md5f(VIEWS))
    def say(k, v): out[k] = v; print(f'{k}: ' + ' '.join(f'{x} {y:+.4f}' if isinstance(y, float) else f'{x} {y}' for x, y in v.items()) if isinstance(v, dict) else f'{k}: {v}', flush=True)
    U, nV = donors(); say('provenance', dict(views=nV, rebuilt_exactly=len(U), share=len(U) / nV)); fit = [u for u in U if max(u['K'].shape) - 1 <= 88 and not u['cut']]; gh = np.array([u['host'] for u in fit]); d0 = np.array([sol(u['K0']) for u in fit]); d1 = np.array([sol(u['K']) for u in fit]); a0 = np.array([u['K0'].sum() for u in fit], float); a1 = np.array([u['K'].sum() for u in fit], float)
    say('used', dict(n=len(fit), left_out_cut_by_tile=int(sum(u['cut'] for u in U)), donor_items=len({u['item'] for u in fit}), donor_outlines=len({u['K0'].tobytes() for u in fit}), faint=int(sum(u['med'] < 208 for u in fit)), area_real=float(aR.mean()), area_donor=float(a0.mean()), area_painted=float(a1.mean())))
    T, P, x = gap(a, gr, d1, gh), gap(a, gr, d0, gh), d1 - d0; S = gap(np.zeros(len(x)), gh, x, gh); am = lambda v, ar: strat(a, gr, v, gh, aR, ar); say('TOTAL painted - real', dict(T, area_matched=am(d1, a1))); say('POOL donor before steps - real', dict(P, area_matched=am(d0, a0))); say('STEPS painted - own donor', S)
    og = np.array([hashlib.md5(u['K0'].tobytes()).hexdigest() for u in fit]); say('beside POOL, resampling donor outlines instead of hosts', gap(a, gr, d0, og))
    h = np.random.default_rng(11).random(len(R)) < .5; rng = np.random.default_rng(280); N = [a[q].mean() - a[~q].mean() for q in (rng.random(len(R)) < .5 for _ in range(200))]; r = np.random.default_rng(12); q = np.array([sol(bite(k, 3., r)) if y else v for k, v, y in zip(R, a, h)]); g = gap(q[~h], gr[~h], q[h], gr[h]); g0 = gap(a[~h], gr[~h], a[h], gr[h]); say('control real vs real', dict(mean=float(np.mean(N)), sd=float(np.std(N)))); say('control planted cut r3', dict(true=float((q - a)[h].mean()), found=g['gap'], z=g['z'], split_without_plant=g0['gap'])); ok = abs(np.mean(N)) <= .001 and g['z'] < -3 and abs(g['gap'] - (q - a)[h].mean()) <= .007
    half = .5 * abs(f0); big = lambda G, m=None: G['hi'] < 0 and abs(G['gap']) >= half and (m is None or m <= -half); w = 'NO WORD (control)' if not ok else 'NOT SHOWN' if len(U) / nV < .95 or len(fit) < 300 or not big(T, out['TOTAL painted - real']['area_matched']) else 'PAINTER: ' + (' + '.join([n for n, b in (('DONOR POOL', big(P, out['POOL donor before steps - real']['area_matched'])), ('STEPS', big(S))) if b]) or 'SPLIT BETWEEN POOL AND STEPS'); say('WORD', w)
    fa = np.array([u['med'] < 208 for u in fit]); [say(f'beside POOL, {n} donors', dict(n=int(m.sum()), **gap(a, gr, d0[m], gh[m]), area_matched=am(d0[m], a0[m]) if m.sum() >= 200 else float('nan'))) for n, m in (('faint', fa), ('strong', ~fa)) if m.sum() >= 30]; sw = np.array([u['tr'][2] for u in fit])
    for lo, hi in ((-3, -1), (-1, 1), (1, 3.01)): m = (sw >= lo) & (sw < hi); say(f'beside STEPS, stroke d in [{lo}, {hi})', dict(n=int(m.sum()), mean=float(x[m].mean())))
    r = np.random.default_rng(13); Z0 = np.zeros((160, 160), bool); y = []
    for i, j in enumerate(r.integers(0, len(fit), len(R))): t = dv.transform(np.pad(R[i], 32), Z0, *fit[j]['tr']); y.append(sol(dv.own_comp(t[0])) - a[i] if t is not None and t[0].sum() >= 100 else np.nan)
    y = np.array(y); m = np.isfinite(y); say('beside, the same steps on real letters (paired)', dict(n=int(m.sum()), **gap(np.zeros(m.sum()), gr[m], y[m], gr[m]))); X, gs = load('strong'); say('beside, real strong - real faint', gap(a, gr, [sol(k) for k in X], gs)); X, gs = load('v3'); say('beside, v3 cmb7sc crops - real', gap(a, gr, [sol(k) for k in X], gs))
    f = f'{HERE}/out/OUTLINE_SOURCE.json'; os.path.exists(f) and stop('exists: one reading'); json.dump(out, open(f, 'w'), indent=1, default=float); print(f, md5f(f))
def stored():
    """amendment 4: every saved v2 view's donor three ways: C = the whole teacher component in its window (cg5 L75, the REAL letters' unit), A = the outline the painter stores (main4so.Ink: teacher >= 128 anywhere inside the component's halo, cut to the 160 px tile), P = A after the logged steps (hash must match)"""
    sys.path.insert(0, 'LABS/first_painters/code/cgen4'); import cg5; md5f(cg5.__file__) == 'a749a0a0a68289356a1e8add2cdbb106' or stop('cg5')
    V = [v for v in json.load(open(VIEWS))['views'] if v['arm'] == 'D']; I = np.load(ITEMS)['items']; W = [q for q in json.load(open(f'{PACK}/MANIFEST_V5.json'))['windows'] if q['fold'] == 0 and q['part'] == 'train']; ST = json.load(open(f'{PACK}/STORES.json'))['stores']; win = {}; don = {}; U = []; halo = 0; Z0 = np.zeros((160, 160), bool)
    for v in V:
        it = v['item']; r = I[it]; w = int(r[3])
        if it not in don:
            if w not in win:
                q = W[w]; q['sample'] in ('PHerc0139', 'PHerc0814') or stop('donor from another scroll'); sn, ix = ST[q['win']]; t = np.asarray(np.load(f'{PACK}/t_{sn}.npy', mmap_mode='r')[ix]); ink = t >= 128; l, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); dist, (iy, ix_) = ndi.distance_transform_edt(l == 0, return_indices=True); win[w] = (t, l, np.where((t >= 64) & (dist <= 12), l[iy, ix_], 0))
            t, l, hal = win[w]; sl = (slice(r[4], r[4] + 160), slice(r[5], r[5] + 160)); don[it] = []
            for c in np.unique(l[sl])[1:]:
                k = l[sl] == c
                if k.sum() != r[9]: continue
                M = cg5.dil((hal[sl] == c) | k, cg5.R_APPLY)
                if M.sum() != r[10]: continue
                full = l == c; ys, xs = np.nonzero(full); A = M & (t[sl] >= 128); don[it].append((dv.own_comp(full[ys.min():ys.max() + 1, xs.min():xs.max() + 1]), A, float(np.median(t[full])), bool(full.sum() > k.sum()), bool((A & ~k).any())))
        for C, A, med, cut, extra in don[it]:
            o = dv.transform(A, Z0, *v['tr'])
            if o is None: continue
            k = dv.own_comp(o[0]); k = k[np.ix_(k.any(1), k.any(0))]
            if hashlib.md5(np.packbits(k).tobytes() + str(k.shape).encode()).hexdigest() == v['_hash']: U.append(dict(C=C, A=dv.own_comp(A), P=k, med=med, cut=cut, extra=extra, host=v['host'], d=v['tr'][2], item=it)); break
    return U, len(V)
def parts():
    f = f'{HERE}/out/OUTLINE_PARTS.json'; os.path.exists(f) and stop('exists: one reading'); R, gr = load('real'); a = np.array([sol(k) for k in R]); ar = np.array([k.sum() for k in R], float); f0 = next(r for r in json.load(open(FEAT[1]))['ranked'] if r['feat'] == 'solidity')['diff']; half = .5 * abs(f0); out = dict(code=md5f(os.path.abspath(__file__)), dv=md5f(dv.__file__), views=md5f(VIEWS))
    def say(k, v): out[k] = v; print(f'{k}: ' + ' '.join(f'{x} {y:+.4f}' if isinstance(y, float) else f'{x} {y}' for x, y in v.items()) if isinstance(v, dict) else f'{k}: {v}', flush=True)
    U, nV = stored(); say('identity', dict(views=nV, rebuilt_exactly=len(U), share=len(U) / nV)); u = [x for x in U if max(x['P'].shape) - 1 <= 88]; g = np.array([x['host'] for x in u]); c, s, p = (np.array([sol(x[k]) for x in u]) for k in 'CAP'); ac, as_, ap = (np.array([x[k].sum() for x in u], float) for k in 'CAP'); z = np.zeros(len(u)); am = lambda v, w: strat(a, gr, v, g, ar, w)
    say('used', dict(n=len(u), donor_items=len({x['item'] for x in u}), cut_by_tile=int(sum(x['cut'] for x in u)), has_neighbour_ink=int(sum(x['extra'] for x in u)), largest_piece_changed=int(sum(x['C'].sum() != x['A'].sum() for x in u)), faint_donor=int(sum(x['med'] < 208 for x in u)), area_real=float(ar.mean()), area_C=float(ac.mean()), area_A=float(as_.mean()), area_P=float(ap.mean())))
    T, Q = gap(a, gr, p, g), gap(a, gr, c, g); E, S = gap(z, g, s - c, g), gap(z, g, p - s, g); tm, qm = am(p, ap), am(c, ac); say('TOTAL painted - real', dict(T, area_matched=tm)); say('POOL whole donor component - real', dict(Q, area_matched=qm)); say('UNIT stored outline - whole component (paired)', E); say('STEPS painted - stored outline (paired)', S)
    h = np.random.default_rng(11).random(len(R)) < .5; r = np.random.default_rng(12); b = np.array([sol(bite(k, 3., r)) if y else v for k, v, y in zip(R, a, h)]); q = gap(b[~h], gr[~h], b[h], gr[h]); rn = np.random.default_rng(280); N = [a[m].mean() - a[~m].mean() for m in (rn.random(len(R)) < .5 for _ in range(200))]; say('control real vs real', dict(mean=float(np.mean(N)), sd=float(np.std(N)))); say('control planted cut r3', dict(true=float((b - a)[h].mean()), found=q['gap'], z=q['z'])); ok = abs(np.mean(N)) <= .001 and q['z'] < -3 and abs(q['gap'] - (b - a)[h].mean()) <= .007
    big = lambda G, m=None: G['hi'] < 0 and abs(G['gap']) >= half and (m is None or m <= -half); tot = big(T, tm) and abs(T['gap'] - f0) <= 1.96 * float(np.hypot(T['se'], .0023)); nm = [n for n, y in (('POOL', big(Q, qm)), ('UNIT', big(E)), ('STEPS', big(S))) if y]; say('WORD', 'NO WORD (control)' if not ok else 'NOT SHOWN (identity)' if len(U) / nV < .95 else 'NOT SHOWN (total not reproduced)' if not tot else ' + '.join(nm) or 'SPLIT, no part alone reaches half')
    fa = np.array([x['med'] < 208 for x in u]); ct = np.array([x['cut'] for x in u]); d = np.array([x['d'] for x in u])
    for n, m in (('faint donors', fa), ('strong donors', ~fa), ('donors not cut', ~ct)): m.sum() >= 30 and say(f'beside POOL, {n}', dict(n=int(m.sum()), **gap(a, gr, c[m], g[m])))
    for lo, hi in ((-3, -1), (-1, 1), (1, 3.01)): m = (d >= lo) & (d < hi); say(f'beside STEPS, stroke [{lo}, {hi})', dict(n=int(m.sum()), mean=float((p - s)[m].mean())))
    say('beside, whole component median solidity', dict(real=float(np.median(a)), C=float(np.median(c)), A=float(np.median(s)), P=float(np.median(p)))); json.dump(out, open(f, 'w'), indent=1, default=float); print(f, md5f(f))
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); print(choose()) if sys.argv[1:] == ['choose'] else read() if sys.argv[1:] == ['read'] else source() if sys.argv[1:] == ['source'] else print('identity', (lambda u, n: (len(u), n))(*stored())) if sys.argv[1:] == ['identity'] else parts() if sys.argv[1:] == ['parts'] else sys.exit(__doc__)
