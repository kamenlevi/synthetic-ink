"""the painter lab mix_an.py: report-only analysis of code/mix_test.py's OUT.rows.json. Probe = obs fit_lr / weights (via refute_reloc_an) trained on the real +
blank-v2 crops of the 146 dev3 windows, cross-fit by segment fold; every kind scored out of fold. CIs: segment-block bootstrap (B draws)."""
import json, sys, zlib, collections, numpy as np
sys.path.insert(0, 'LABS/first_painters/code'); import refute_reloc_an as M
P = sys.argv[1]; D = json.load(open(P)); R = D['rows']; B = 1000; print('final', D['final'], D['stat'], 'match', D['match']['real_no_blank'])
def fit_all(key):
    for r in R: r['_a'] = r['a3']; r['a3'] = r[key] if key != 'a3' else r['a3']
    sc = M.score([r for r in R if not r['pm'] and r['kind'] in ('real', 'blank')], R)
    for r in R: r['a3'] = r.pop('_a')
    return sc
sa, sc = fit_all('a3'), fit_all('cho')
for r in R: r['s'], r['c'] = float(sa[id(r)]), float(sc[id(r)])
SEG = sorted({r['seg'] for r in R}); SI = {s: i for i, s in enumerate(SEG)}; rng = np.random.default_rng(zlib.crc32(b'mix')); CN = np.stack([np.bincount(rng.integers(len(SEG), size=len(SEG)), minlength=len(SEG)) for _ in range(B)])
sg = lambda L: np.array([SI[r['seg']] for r in L], int)
def ci(v): v = v[np.isfinite(v)]; return '[%+.3f, %+.3f]' % tuple(np.percentile(v, [2.5, 97.5])) if len(v) else '[n/a]'
def auc(a, b, f='s'):
    """AUC(a > b) and its bootstrap draws."""
    x, y = np.array([r[f] for r in a]), np.array([r[f] for r in b]); G = (x[:, None] > y[None]) + .5 * (x[:, None] == y[None]); T = np.zeros((len(SEG), len(SEG)))
    np.add.at(T, (sg(a)[:, None], sg(b)[None]), G); na, nb = np.bincount(sg(a), minlength=len(SEG)), np.bincount(sg(b), minlength=len(SEG))
    with np.errstate(all='ignore'): return G.mean(), np.einsum('bi,ij,bj->b', CN, T, CN) / ((CN @ na) * (CN @ nb))
def wmean(v, s): v, s = np.asarray(v, float), np.asarray(s, int); a, n = np.bincount(s, weights=v, minlength=len(SEG)), np.bincount(s, minlength=len(SEG)); return v.mean(), (CN @ a) / np.maximum(CN @ n, 1e-9)
K = lambda k, st, dev=False: [r for r in R if r['kind'] == k and r['st'] == st and not (dev and r['pm'])]
show = lambda nm, t: print(f'   {nm:46s} {t[0]:+.3f} {ci(t[1])}')
BL = {st: K('blank', st, True) for st in M.BINS}   # reference blanks: dev3 (146 windows)
# ---------------- 1. pi_blank ----------------
def pimin(x, y, wx, wy, m=.1):
    o = np.unique(np.percentile(y, np.arange(2, 99, 2))); Fx, Fy = np.array([(wx * (x <= t)).sum() for t in o]) / wx.sum(), np.array([(wy * (y <= t)).sum() for t in o]) / wy.sum()
    lo = np.where(Fy >= m, Fx / np.maximum(Fy, 1e-9), 9); hi = np.where(1 - Fy >= m, (1 - Fx) / np.maximum(1 - Fy, 1e-9), 9); return min(1., lo.min(), hi.min())
def pimix(x, y, wx, wy, it=60):
    wy = wy / wy.sum(); bw = 1.06 * max(y.std(), 1e-3) * len(y) ** -.2; f0 = (wy[None] * np.exp(-.5 * ((x[:, None] - y[None]) / bw) ** 2)).sum(1) / bw / 2.5066 + 1e-9; best = None; my = (wy * y).sum()
    for m0 in (60, 85):
        pi, mu, sd = .4, np.percentile(x, m0), max(x.std(), .3)
        for _ in range(it):
            f1 = np.exp(-.5 * ((x - mu) / sd) ** 2) / sd / 2.5066 + 1e-12; g = pi * f0 / (pi * f0 + (1 - pi) * f1); pi = (wx * g).sum() / wx.sum(); w = wx * (1 - g); mu = max((w * x).sum() / max(w.sum(), 1e-9), my); sd = max(np.sqrt((w * (x - mu) ** 2).sum() / max(w.sum(), 1e-9)), .3)
        ll = (wx * np.log(pi * f0 + (1 - pi) * f1)).sum()
        if best is None or ll > best[0]: best = (ll, pi)
    return best[1]
print('\n== 1. largest blank share (dev3, reference = b-matched blanks)')
for st in ('faint', 'mid'):
    bl = BL[st]; y = np.array([r['s'] for r in bl]); sy = sg(bl); half = np.array([zlib.crc32(f"{r['win']}{r['_cy']}{r['_cx']}".encode()) % 4 == 0 for r in bl])
    for nm, L in (('real', K('real', st, True)), ('ink planted', K('ink', st, True)), ('spot (untouched)', K('spot', st, True)), ('CALIBRATION 1/4 of blanks', [r for r, h in zip(bl, half) if h])):
        x = np.array([r['s'] for r in L]); sx = sg(L); k = ~half if nm.startswith('CAL') else np.ones(len(bl), bool); o = np.ones
        a = pimin(x, y[k], o(len(x)), o(k.sum())), np.array([pimin(x, y[k], c[sx] + 1e-12, c[sy[k]] + 1e-12) for c in CN[:500]]); m = pimix(x, y[k], o(len(x)), o(k.sum())), np.array([pimix(x, y[k], c[sx] + 1e-12, c[sy[k]] + 1e-12) for c in CN[:200]])
        print(f'   {st:5s} {nm:26s} n {len(x):4d} min-ratio {a[0]:.2f} {ci(a[1])} (boot median {np.median(a[1]):.2f}) | KDE + Gaussian mixture {m[0]:.2f} {ci(m[1])}')
# ---------------- overall ----------------
print('\n== AUC vs dev3 blanks'); 
for st in M.BINS:
    for dev in (True, False):
        print(f'  {st} {"dev3 146 windows" if dev else "all 240 windows"}')
        res = {k: auc(K(k, st, dev), BL[st]) for k in ('real', 'ink', 'twin', 'spot')}
        ur = {r['unit'] for r in K('ink', st, dev)}; res['real, placed units only'] = auc([r for r in K('real', st, dev) if r['unit'] in ur], BL[st])
        for k, v in res.items(): print(f'   {k:26s} {v[0]:.3f} {ci(v[1])}')
        for a, b in (('ink', 'real, placed units only'), ('twin', 'spot'), ('ink', 'spot')): print(f'     {a} - {b}: {res[a][0] - res[b][0]:+.3f} {ci(res[a][1] - res[b][1])}')
# ---------------- unit table ----------------
UN = collections.defaultdict(lambda: dict(real={}, ink=collections.defaultdict(dict), twin=collections.defaultdict(dict), spot=collections.defaultdict(dict)))
for r in R:
    if r['kind'] == 'blank': continue
    u = UN[r['unit']]; u['st'], u['seg'], u['comp'], u['cst'], u['cel'], u['pm'] = r['st'], SI[r['seg']], r['comp'], r['cst'], r['cel'], r['pm']
    if r['kind'] == 'real': u['real'][r['ci']] = r
    else: u[r['kind']][r['k']][r['ci']] = r
m_ = lambda u, kd, cis, ks=None: np.mean([r['s'] for k, q in u[kd].items() if ks is None or k in ks for c, r in q.items() if c in cis])
print('\n== 2. same unit, in place vs planted (score units = probe logit)')
for st in ('faint', 'mid'):
    us = [u for u in UN.values() if u['st'] == st and u['ink']]; bl = BL[st]; bm, bs = np.mean([r['s'] for r in bl]), np.std([r['s'] for r in bl]); q = np.percentile([r['s'] for r in bl], 50)
    print(f' {st}: placed units {len(us)} (pm {sum(u["pm"] for u in us)}), blank mean {bm:+.2f} sd {bs:.2f}')
    allc = lambda u: list(u['real']); ip = np.array([np.mean([r['s'] for r in u['real'].values()]) for u in us]); pl = np.array([m_(u, 'ink', allc(u)) for u in us]); S_ = np.array([u['seg'] for u in us])
    cr = lambda a, b, s=None: np.corrcoef(a, b)[0, 1]; rb = []
    for c in CN[:500]: w = c[S_].astype(float); C = np.cov(np.stack([ip, pl]), aweights=w + 1e-12); rb.append(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]))
    two = [i for i, u in enumerate(us) if len(u['ink']) == 4]; h1, h2 = (np.array([m_(us[i], 'ink', allc(us[i]), ks) for i in two]) for ks in ((0, 1), (2, 3)))
    print(f'   corr in place vs planted mean {cr(ip, pl):.2f} {ci(np.array(rb))}; planted spots 0-1 vs 2-3 {cr(h1, h2):.2f}; overall shift planted - in place'); show('all units', wmean(pl - ip, S_))
    E = {}   # rows: (selector, unit, test in-place value, test planted value, test spot value, test twin value or nan)
    tw = lambda u, c: m_(u, 'twin', c) if u['twin'] else np.nan
    E['naive: same crops (REGRESSION-TO-MEAN BIASED)'] = [(a, u, a, b, m_(u, 'spot', allc(u)), tw(u, allc(u))) for a, b, u in zip(ip, pl, us)]
    E['selector = another crop of the unit'] = [(u['real'][c]['s'], u, np.mean([u['real'][d]['s'] for d in u['real'] if d != c]), m_(u, 'ink', [d for d in u['real'] if d != c]), m_(u, 'spot', [d for d in u['real'] if d != c]), tw(u, [d for d in u['real'] if d != c])) for u in us if len(u['real']) > 1 for c in u['real']]
    E['selector = CHO in place'] = [(np.mean([r['c'] for r in u['real'].values()]), u, a, b, m_(u, 'spot', allc(u)), tw(u, allc(u))) for a, b, u in zip(ip, pl, us)]
    E['selector = planted spots 0-1, test spots 2-3'] = [(m_(u, 'ink', allc(u), (0, 1)), u, np.mean([r['s'] for r in u['real'].values()]), m_(u, 'ink', allc(u), (2, 3)), m_(u, 'spot', allc(u), (2, 3)), m_(u, 'twin', allc(u), (2, 3)) if u['twin'] else np.nan) for u in (us[i] for i in two)]
    for nm, e in E.items():
        z = np.array([x[0] for x in e]); ed = np.percentile(z, [100 / 3, 200 / 3]); g = np.searchsorted(ed, z, 'right'); s_ = np.array([x[1]['seg'] for x in e]); print(f'   {nm}: rows {len(e)}, units {len({id(x[1]) for x in e})}')
        for j, t in enumerate(('low', 'mid', 'high')):
            ix = np.nonzero(g == j)[0]; V = np.array([e[i][2:6] for i in ix]); a, b, d, f = wmean(V[:, 0] - bm, s_[ix]), wmean(V[:, 1] - bm, s_[ix]), wmean(V[:, 1] - V[:, 0], s_[ix]), wmean(V[:, 1] - V[:, 2], s_[ix])
            ok = np.isfinite(V[:, 3]); h = wmean(V[ok, 1] - V[ok, 3], s_[ix][ok]); print(f'      {t:4s} in place - blank {a[0]:+.2f} {ci(a[1])} | planted - blank {b[0]:+.2f} {ci(b[1])} | shift {d[0]:+.2f} {ci(d[1])} | planted - same spot untouched {f[0]:+.2f} {ci(f[1])} | planted ink - planted twin {h[0]:+.2f} {ci(h[1])}')
        if len(ix):
            lo, hi = g == 0, g == 2; d = np.array([x[3] - x[2] for x in e]); a, b = wmean(d[lo], s_[lo]), wmean(d[hi], s_[hi]); print(f'      shift low - high: {a[0] - b[0]:+.2f} {ci(a[1] - b[1])}')
print('\n== 3. twins: paired score shift twin - same spot untouched; AUC(twin vs spot)')
for st in M.BINS:
    T = K('twin', st); ix = {(r['unit'], r['k'], r['ci']): r for r in K('spot', st)}; d = [r['s'] - ix[(r['unit'], r['k'], r['ci'])]['s'] for r in T]; show(f'{st} n {len(T)} units {len({r["unit"] for r in T})} paired shift', wmean(d, sg(T)))
    a = auc(T, [ix[(r['unit'], r['k'], r['ci'])] for r in T]); print(f'     AUC twin vs same spot {a[0]:.3f} {ci(a[1])}'); far = [r for r in T if r['dtw'] >= 64]; a = auc(far, BL[st]); print(f'     twin (source >= 64 px away, n {len(far)}) vs blanks {a[0]:.3f} {ci(a[1])}')
print('\n== composition: faint-unit crops by source component, AUC vs dev3 faint blanks, in place and planted')
G = {'comp faint & eligible (= what synth draws)': lambda r: r['cst'] == 'faint' and r['cel'], 'comp faint, not eligible': lambda r: r['cst'] == 'faint' and not r['cel'], 'comp mid / strong': lambda r: r['cst'] != 'faint'}
for w, f in (('dev3 windows', lambda r: not r['pm']), ('pm windows', lambda r: r['pm'])):
    for g, h in G.items():
        for k in ('real', 'ink'):
            L = [r for r in K(k, 'faint') if f(r) and h(r)]
            if len(L) > 4: a = auc(L, BL['faint']); print(f'   {w:13s} {g:42s} {k:5s} n {len(L):4d} units {len({r["unit"] for r in L}):3d} {a[0]:.3f} {ci(a[1])}')
