"""CHECKER analysis of chk_twin_r5.rows.json (report-only). Criteria fixed before the read: a bin CONFIRMS iff twin-vs-blank AUC CI lo > .5 AND paired twin - same spot
score shift CI > 0 AND twin0 / twinsrc AUC CI lo <= .5. Probe: own weighted L2 logistic (C = 1, 12 argus3 features, 2 segment folds), checked against refute_reloc_an.score."""
import sys, json, zlib, collections, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, 'LABS/first_painters/code'); sys.dont_write_bytecode = True; import refute_reloc_an as M
D = json.load(open(sys.argv[1])); R = D['rows']; BINS = ('faint', 'mid', 'strong'); print('final', D['final'], D['stat'], D['match']['real_no_blank'])
X = np.array([r['a3'] for r in R]); kd = np.array([r['kind'] for r in R]); st = np.array([r['st'] for r in R]); fo = np.array([r['fold'] for r in R]); sg_ = np.array([r['seg'] for r in R]); s = np.full(len(R), np.nan)
for h in (0, 1):
    tr = (fo != h) & np.isin(kd, ['real', 'blank']); te = fo == h; assert not set(sg_[tr]) & set(sg_[te]), 'segment leak'; y = (kd[tr] == 'real') * 1.; w = np.zeros(tr.sum())
    for b in BINS:
        for c in (0, 1): m = (st[tr] == b) & (y == c); w[m] = (st[tr] == b).sum() / 2 / max(m.sum(), 1)
    w /= w.mean(); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; A = np.c_[(X[tr] - mu) / sd, np.ones(tr.sum())]; yy = 2 * y - 1
    def f(p): z = yy * (A @ p); g = -(yy * w / (1 + np.exp(z))) @ A / len(y); r = p.copy(); r[-1] = 0; return (w * np.logaddexp(0, -z)).mean() + .5 * (r @ r) / len(y), g + r / len(y)
    p = minimize(f, np.zeros(13), jac=True, method='L-BFGS-B', options=dict(maxiter=5000, ftol=1e-14, gtol=1e-9)).x; s[te] = (np.c_[(X[te] - mu) / sd, np.ones(te.sum())]) @ p
ms = M.score(R, R); print('probe: own vs frozen fit corr %.5f; out of fold for all %d rows; train segs/fold' % (np.corrcoef(s, [ms[id(r)] for r in R])[0, 1], np.isfinite(s).sum()), [len(set(sg_[fo == h])) for h in (0, 1)])
for r, v in zip(R, s): r['s'] = float(v)
SEG = sorted(set(sg_)); SI = {q: i for i, q in enumerate(SEG)}; rg = np.random.default_rng(zlib.crc32(b'chk')); NS = len(SEG); CN = np.stack([np.bincount(rg.integers(NS, size=NS), minlength=NS) for _ in range(2000)])
def ci(v): v = v[np.isfinite(v)]; return '[%.3f,%.3f]' % tuple(np.percentile(v, [2.5, 97.5])) if len(v) else '[na]'
def auc(a, b, strat=False):
    if not a or not b: return np.nan, np.full(len(CN), np.nan)
    T = np.zeros((NS, NS)); N = np.zeros((NS, NS)); x, y = np.array([r['s'] for r in a]), np.array([r['s'] for r in b]); ia, ib = np.array([SI[r['seg']] for r in a]), np.array([SI[r['seg']] for r in b])
    G = (x[:, None] > y) + .5 * (x[:, None] == y); O = np.ones_like(G, float)
    if strat: O = (np.array([r['fold'] for r in a])[:, None] == np.array([r['fold'] for r in b])) * 1.
    np.add.at(T, (ia[:, None], ib[None]), G * O); np.add.at(N, (ia[:, None], ib[None]), O)
    with np.errstate(all='ignore'): return T.sum() / N.sum(), np.einsum('bi,ij,bj->b', CN, T, CN) / np.einsum('bi,ij,bj->b', CN, N, CN)
def wm(v, L): v = np.asarray(v, float); i = np.array([SI[r['seg']] for r in L]); a, n = np.bincount(i, v, NS), np.bincount(i, minlength=NS); return v.mean(), (CN @ a) / np.maximum(CN @ n, 1e-9)
K = lambda k, b, f=lambda r: True: [r for r in R if r['kind'] == k and r['st'] == b and f(r)]
ky = lambda r: (r['unit'], r.get('k'), r['ci']); ix = {k: {ky(r): r for r in R if r['kind'] == k} for k in ('spot', 'ink', 'twin', 'near', 'twin0', 'twinsrc')}
fm = lambda t: '%.3f %s' % (t[0], ci(t[1]))
sh = lambda L, base: wm([r['s'] - ix[base][ky(r)]['s'] for r in L], L)
for b in BINS:
    B = K('blank', b); print(f'\n===== {b}: blanks {len(B)}, segments {len({r["seg"] for r in B})}; blank score sd {np.std([r["s"] for r in B]):.2f}'); a = {}
    com = lambda r: ky(r) in ix['twin']
    for k in ('real', 'ink', 'twin', 'near', 'twin0', 'twinsrc', 'spot'):
        L = K(k, b) if k == 'real' else K(k, b, com); a[k] = auc(L, B); print(f' {k:8s} n {len(L):4d} units {len({r["unit"] for r in L}):3d} AUC vs blank {fm(a[k])} | within-fold {fm(auc(L, B, True))}')
    for p, q in (('ink', 'twin'), ('twin', 'twin0'), ('twin', 'twinsrc'), ('twin', 'spot'), ('twin0', 'twinsrc'), ('near', 'spot'), ('twin', 'near')): print(f'   AUC {p} - {q}: {a[p][0] - a[q][0]:+.3f} {ci(a[p][1] - a[q][1])}')
    Tw = K('twin', b); print(' (a) paired shift twin - SAME spot untouched', fm(sh(Tw, 'spot')), 'frac > 0 %.2f' % np.mean([r['s'] > ix['spot'][ky(r)]['s'] for r in Tw]), '| AUC(twin vs spot)', fm(auc(Tw, [ix['spot'][ky(r)] for r in Tw])), '| ink - twin', fm(sh([r for r in K('ink', b) if ky(r) in ix['twin']], 'twin')))
    Ne = K('near', b); print('     near twin (16-24 px) - same spot', fm(sh(Ne, 'spot')), f'n {len(Ne)} rB med {np.median([r["rB"] for r in Ne]):.1f}; far twin on the same spots', fm(sh([ix['twin'][ky(r)] for r in Ne if ky(r) in ix['twin']], 'spot')))
    q = lambda L, k: '/'.join('%.2f' % v for v in np.percentile([r[k] for r in L], [10, 50, 90]))
    for k in ('b', 'bb', 'edt', 'f64', 'f128', 'nopap'): print(f'     {k:6s} p10/50/90 blank {q(B, k)} | spot {q(K("spot", b, com), k)} | twinsrc {q(K("twinsrc", b), k)} | real {q(K("real", b), k)}')
    sl_ = [r for r in K('spot', b) if r['edt'] > 24 and r['nopap'] <= .1]; print('     spots meeting the blank rule (edt > 24):', len(sl_), 'spot', fm(auc(sl_, B)), 'twin there', fm(auc([ix['twin'][ky(r)] for r in sl_ if ky(r) in ix['twin']], B)))
    u1 = [r for r in Tw]; print(f' (b) source halo min distance to t>64: {q(u1, "edt_src")}; target halo {q(u1, "edt_tgt")}; amp {q(u1, "amp")}')
    e = np.median([r['edt_src'] for r in Tw]); 
    for nm, g in (('source near ink (<= med)', lambda r: r['edt_src'] <= e), ('source far (> med)', lambda r: r['edt_src'] > e), ('source brightness within the p10-90 of blanks', lambda r: np.percentile([x['bb'] for x in B], 10) <= r['srcb'] <= np.percentile([x['bb'] for x in B], 90))): L = [r for r in Tw if g(r)]; print(f'     {nm} n {len(L)}: AUC {fm(auc(L, B))} shift {fm(sh(L, "spot"))}')
    for nm, g in (('no px t>=128', lambda r: r['f128'] == 0), ('no px t>64', lambda r: r['f64'] == 0)): L = [r for r in Tw if g(r)]; print(f' (d) twin crops with {nm}: n {len(L)} / {len(Tw)} AUC {fm(auc(L, [x for x in B if g(x)]))} shift {fm(sh(L, "spot"))}')
    for k, fn in (('rB', lambda r: r['rB']), ('|dB|', lambda r: abs(r['dB'])), ('dB signed', lambda r: r['dB'])):
        v = np.array([fn(r) for r in Tw]); ed = np.percentile(v, [100 / 3, 200 / 3]); g = np.searchsorted(ed, v, 'right'); o = [sh([r for r, j in zip(Tw, g) if j == t], 'spot') for t in range(3)]; au = [auc([r for r, j in zip(Tw, g) if j == t], B) for t in range(3)]
        print(f' (e) {k} terciles (med {np.round([np.median(v[g == t]) for t in range(3)], 1)}): shift', ' | '.join(map(fm, o)), '| AUC', ' / '.join('%.3f' % x[0] for x in au), '| shift T3 - T1 %+.3f %s' % (o[2][0] - o[0][0], ci(o[2][1] - o[0][1])))
T0 = [r for r in R if r['kind'] == 'twin0']; print('\nzero-distance halo rms p50 / max', np.percentile([r['rms0'] for r in T0], [50, 100]).round(2))
Tw = [r for r in R if r['kind'] == 'twin']; v = np.array([r['rB'] for r in Tw]); d = np.array([r['s'] - ix['spot'][ky(r)]['s'] for r in Tw]); i = np.array([SI[r['seg']] for r in Tw]); P = np.stack([np.ones_like(v), v, d, v * v, v * d]); Q = np.stack([np.bincount(i, p, NS) for p in P]) @ CN.T
sl2 = (Q[0] * Q[4] - Q[1] * Q[2]) / (Q[0] * Q[3] - Q[1] ** 2); n_, a_, b_, c_, e_ = P.sum(1); so = (n_ * e_ - a_ * b_) / (n_ * c_ - a_ * a_); print('ALL BINS shift vs rB: slope per grey %.4f %s, intercept (rB = 0) %.3f %s, corr %.2f' % (so, ci(sl2), (b_ - so * a_) / n_, ci((Q[2] - sl2 * Q[1]) / Q[0]), np.corrcoef(v, d)[0, 1]))
