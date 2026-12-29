"""Report-only analysis of logs/r2_units_*.json: per-bin distributions, missed share vs size, synthetic reweighted to the real size / tmed mix."""
import sys, json, zlib, numpy as np
R = json.load(open(sys.argv[1])); cut = lambda t: 'faint' if t < 208 else ('mid' if t < 226 else 'strong')
for r in R: r['st'] = cut(r['tmed']); r['wid'] = r['nink'] / max(r['nr'], 1); r['miss'] = float(r['r'] < .1); r['frag'] = r['nink'] / r['comp_nink']
SEGS = sorted({r['seg'] for r in R}); rng = np.random.default_rng(zlib.crc32(b'r2u')); DR = [rng.integers(len(SEGS), size=len(SEGS)) for _ in range(1000)]
def rep(rs, d):
    c = {}
    for i in d: c[SEGS[i]] = c.get(SEGS[i], 0) + 1
    return [r for r in rs for _ in range(c.get(r['seg'], 0))]
def ci(fn, rs):
    v = np.array([fn(rep(rs, d)) for d in DR]); v = v[~np.isnan(v)]; return f'[{np.percentile(v, 2.5):.2f}, {np.percentile(v, 97.5):.2f}]'
def miss(rs): return np.mean([r['miss'] for r in rs]) if rs else np.nan
def rw_miss(syn, real, key, edges):
    if not syn or not real: return np.nan
    s = np.searchsorted(edges, [r[key] for r in syn], 'right'); q = np.searchsorted(edges, [r[key] for r in real], 'right'); K = len(edges) + 1
    pr = np.bincount(q, minlength=K) / len(q); m = np.array([np.mean([r['miss'] for r, k in zip(syn, s) if k == j]) if (s == j).any() else np.nan for j in range(K)])
    ok = ~np.isnan(m); return float((pr[ok] * m[ok]).sum() / pr[ok].sum())
for st in ('faint', 'mid', 'strong'):
    re = [r for r in R if r['kind'] == 'real' and r['st'] == st]; sy = [r for r in R if r['kind'] == 'synth' and r['st'] == st]
    print(f'\n=== {st}: real n {len(re)} missed {miss(re):.2f} {ci(miss, re)} | synth n {len(sy)} (segs {len({r["seg"] for r in sy})}) missed {miss(sy):.2f} {ci(miss, sy)}')
    for k in ('nink', 'nr', 'tmed', 'wid', 'comp_nink', 'frag'):
        a, b = np.array([r[k] for r in re]), np.array([r[k] for r in sy])
        print(f'  {k:9s} real p10/50/90 {np.percentile(a, 10):8.1f} {np.median(a):8.1f} {np.percentile(a, 90):8.1f} | synth {np.percentile(b, 10):8.1f} {np.median(b):8.1f} {np.percentile(b, 90):8.1f}')
    ed = np.percentile([r['nink'] for r in re + sy], [33.3, 66.7])
    for nm, f in (('small', lambda r: r['nink'] <= ed[0]), ('medium', lambda r: ed[0] < r['nink'] <= ed[1]), ('large', lambda r: r['nink'] > ed[1])):
        a, b = [r for r in re if f(r)], [r for r in sy if f(r)]; print(f'  nink {nm:6s} (edges {ed.round(0)}): real n {len(a)} missed {miss(a):.2f} | synth n {len(b)} missed {miss(b):.2f}')
    for key in ('nink', 'nr', 'tmed', 'wid'):
        e = np.percentile([r[key] for r in re + sy], [33.3, 66.7])
        print(f'  synth missed reweighted to real {key} tertiles: {rw_miss(sy, re, key, e):.2f}')
    # Spearman r vs size within each side
    from scipy.stats import spearmanr
    print('  spearman(r, nink) real %+.2f synth %+.2f ; (r, tmed) real %+.2f synth %+.2f' % (spearmanr([x['r'] for x in re], [x['nink'] for x in re])[0], spearmanr([x['r'] for x in sy], [x['nink'] for x in sy])[0],
          spearmanr([x['r'] for x in re], [x['tmed'] for x in re])[0], spearmanr([x['r'] for x in sy], [x['tmed'] for x in sy])[0]))
