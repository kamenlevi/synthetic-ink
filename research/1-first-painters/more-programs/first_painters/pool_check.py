"""REPORT-ONLY: is it valid to pool out-of-fold scores that come from many different fits (LOO-group: one fit per overlap group)? Real vs untouched blank crops only (data/obs_dev/mix_dev3.rows.json,
kinds 'real' / 'blank'; every other row is dropped on load). The fitting code is the text of obs_v5f.py itself. For each pass, observer, bin:
 pooled = AUC over all crops; within = mean of the per-group AUCs (weighted by real x blank pairs, and plain); std = pooled AUC after each fit's scores are centred / scaled by that fit's own TRAINING
 """
import json, sys, hashlib
import numpy as np; from scipy.stats import rankdata
S = 'LABS/first_painters/'; src = open(f'{S}/code/obs_v5f.py').read(); i = src.index('def weights(ds):'); j = src.index('BOOT_SEGS = sorted('); FJ = json.load(open(f'{S}/data/cgen4/pack_v1/FOLDS.json'))
data = [r for r in json.load(open(f'{S}/data/obs_dev/mix_dev3.rows.json'))['rows'] if r['kind'] in ('real', 'blank')]
G = dict(np=np, rankdata=rankdata, LAM=1e-2, SHRINK=.1, BINS=('faint', 'mid', 'strong'), FJ_FOLD=FJ['fold_of_segment'], GROUP={s: g for g, v in FJ['groups'].items() for s in v}, SEGS=sorted({r['seg'] for r in data}), data=data, A=type('A', (), dict(purge_source=False)))
for r in data: r['fold'] = G['FJ_FOLD'][r['seg']]
exec(compile(src[i:j], 'obs_v5f', 'exec'), G); auc, GR, KIND, ST, FOLDA = G['auc'], G['GRPA'], G['KIND'], G['ST'], G['FOLDA']; gs = sorted(set(GR.tolist()))
lr = lambda *a: G['fit_lr'](*a, lam=1. / len(a[2]))
def std(fit):
    def f(X, w, y, Xt): s, b = fit(X, w, y, Xt), fit(X, w, y, X[y == 0]); return (s - np.average(b, weights=w[y == 0])) / b.std()
    return f
def parts(sc, st, groups):
    P = [sc[(GR == g) & (ST == st) & (KIND == 'real')] for g in groups]; N = [sc[(GR == g) & (ST == st) & (KIND == 'blank')] for g in groups]; a = [(auc(p, n), len(p) * len(n)) for p, n in zip(P, N) if len(p) and len(n)]
    po = auc(np.concatenate(P), np.concatenate(N)); w = sum(n for _, n in a); wi = sum(x * n for x, n in a) / w; tot = sum(map(len, P)) * sum(map(len, N)); return po, wi, float(np.mean([x for x, _ in a])), (po * tot - wi * w) / (tot - w) if tot > w else None, len(a)
out = {}; print('real / blank crops', {st: (int(((KIND == 'real') & (ST == st)).sum()), int(((KIND == 'blank') & (ST == st)).sum())) for st in G['BINS']}, 'groups', len(gs))
for o, key, fit in (('argus3_probe', 'a3', lr), ('cho', 'cho', G['fit_cho'])):
    F = np.array([r[key] for r in data], float)
    for pn, run in (('aligned', G['run_obs']), ('loo_group', G['run_loo'])):
        sc, ss = run(F, fit, 'pc'), run(F, std(fit), 'pc'); assert not np.isnan(sc).any()
        for st in G['BINS']:
            po, wi, pl, cr, n = parts(sc, st, gs); z = parts(ss, st, gs)[0]; rng = np.random.default_rng(1215); have = [g for g in gs if ((GR == g) & (ST == st)).any()]; B = []
            for _ in range(1000):
                q = parts(sc, st, [have[k] for k in rng.integers(len(have), size=len(have))]) if True else None; B.append(q[0] - q[1])
            c = np.percentile(B, [2.5, 97.5]).tolist(); out[f'{o}|{pn}|{st}'] = dict(pooled=po, within_weighted=wi, within_plain=pl, cross_group_pairs=cr, pooled_standardised=z, pooled_minus_within=po - wi, gap_ci95=c, n_groups=n)
            print(f'{o:12s} {pn:9s} {st:6s} pooled {po:.3f} | within-group {wi:.3f} (plain {pl:.3f}, {n} groups) | gap {po - wi:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] | fits put on one scale {z:.3f} ({z - po:+.3f})')
json.dump(dict(doc=__doc__, obs_v5f_md5=hashlib.md5(src.encode()).hexdigest(), res=out), open(sys.argv[1], 'w'), indent=1)
