"""Analysis of logs/r3pub_pub[_noshift].json: KS + segment-block bootstrap CIs (REPORT-ONLY)."""
import sys, json, numpy as np
from scipy import stats
f = sys.argv[1]; R = json.load(open(f)); W = R['windows']
def segboot(rows_a, rows_b, key, nb=2000, seed=0):
    segs = sorted(set(r['seg'] for r in rows_a) | set(r['seg'] for r in rows_b)); rng = np.random.default_rng(seed)
    A = {s: np.array([r[key] for r in rows_a if r['seg'] == s and np.isfinite(r[key])]) for s in segs}; B = {s: np.array([r[key] for r in rows_b if r['seg'] == s and np.isfinite(r[key])]) for s in segs}
    ma, mb, md = [], [], []
    for _ in range(nb):
        ss = rng.choice(segs, len(segs)); a = np.concatenate([A[s] for s in ss]); b = np.concatenate([B[s] for s in ss])
        if len(a) and len(b): ma.append(np.median(a)); mb.append(np.median(b)); md.append(np.median(b) - np.median(a))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
    return ci(ma), ci(mb), ci(md), len(segs)
def report(tag, real, syn):
    print(f'== {tag}: n real {len(real)} syn {len(syn)}')
    for k in ('width', 'ink_w', 'cut', 'depth', 'ls', 'amp'):
        a = np.array([r[k] for r in real]); b = np.array([r[k] for r in syn]); a = a[np.isfinite(a)]; b = b[np.isfinite(b)]; t = stats.ks_2samp(a, b); cia, cib, cid, ns = segboot(real, syn, k)
        q = lambda v: np.round(np.percentile(v, [25, 50, 75]), 2).tolist()
        print(f'  {k:6s} real {q(a)} CI{cia} | syn {q(b)} CI{cib} | syn-real median {np.median(b) - np.median(a):+.2f} CI{cid} | KS D {t.statistic:.3f} p {t.pvalue:.2g} (segs {ns})')
    for nm, rows in (('real', real), ('syn', syn)):
        P = np.array([r['prof'] for r in rows]); print(f'  median prof {nm} (layers 0..27):', np.round(np.median(P, 0), 1).tolist())
real, syn = R['real'], R['syn']; report('all windows', real, syn)
flip = {w for w, v in W.items() if v['h']['sgn'] < 0}; print('air-low windows (sgn -1):', sorted(flip))
report('air-high windows only', [r for r in real if r['win'] not in flip], [r for r in syn if r['win'] not in flip])
H = np.array([[v['h']['h_anch'][1], v['h']['h_meanprof'], v['h']['h_free'][1]] for w, v in W.items() if w not in flip]); rng = np.random.default_rng(1)
bs = lambda v: np.round(np.percentile([np.median(rng.choice(v, len(v))) for _ in range(2000)], [2.5, 97.5]), 2).tolist()
print('public h (air-high windows, n=%d): h_anch median-of-window-medians %.2f CI %s IQR-of-window-medians %s | meanprof half-max %.2f CI %s IQR %s | h_free %.2f'
      % (len(H), np.median(H[:, 0]), bs(H[:, 0]), np.round(np.percentile(H[:, 0], [25, 75]), 2).tolist(), np.median(H[:, 1]), bs(H[:, 1]), np.round(np.percentile(H[:, 1], [25, 75]), 2).tolist(), np.median(H[:, 2])))
print('public within-window h_anch IQR median', np.round(np.median([v['h']['h_anch'][2] - v['h']['h_anch'][0] for w, v in W.items() if w not in flip]), 2),
      '| peak layer of mean prof counts', np.bincount([v['h']['peak_meanprof'] for w, v in W.items() if w not in flip], minlength=28).tolist())
print('public mean prof (air-high):', np.round(np.mean([v['h']['prof'] for w, v in W.items() if w not in flip], 0), 1).tolist())
