"""Power of the v3d rule at N draws, by resampling SPENT v2 views only (k 0..999 and 100000..100299, D and U arms; no new draw, no candidate). One trial: U and v2 from one set of N resampled k, the 'candidate' from an independent set
(in a real reading the arms share k but hosts match in ~1 % of views). Rows: every banded row and zero-width row of nd_table except near-copy / NN median / structure / context share. Filed = (295) 2's flags; noise-aware = flag AND P(worse) >= .95 (nd_noise's test, 300 place resamples here).
"""
import sys, json, numpy as np; H = 'LABS/diverse_v3/v3d'; sys.path.insert(0, H); import nd_noise as N; s, n, T, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
J = json.load(open(f'{H}/../v3b/out/ND_V3C_{s}_shF_vs_V3C_{s}_v2c2off.json')); ROW = [r for r in J['rows'] if 'note' not in r and (r['lo'] is not None or r.get('zw3') is not None) and r['src'] != 'diversity' and not r['row'].startswith('context') and N.stat(r['src'], r['row'])[0] is not None and not (r['src'] == 'table' and r['row'].startswith(('depth o=', 'core dose', 'EDGE ')))]
W = [r for r in ROW if r.get('zw3') is None]; Z = [r for r in ROW if r.get('zw3') is not None]; AV = json.load(open(f'{H}/../../diverse/out/VIEWS_{s}2off.json'))['views'] + json.load(open(f'{H}/../v3b/out/VIEWS_V3C_{s}_v2c2off.json'))['views']; D = [v for v in AV if v['arm'] == 'D']; U = [v for v in AV if v['arm'] == 'U']
kd = np.array([v['k'] for v in D]); assert (np.array([v['k'] for v in U]) == kd).all(); ks = np.unique(kd); IX = {x: np.flatnonzero(kd == x) for x in ks}; pl = np.unique([str(v['place']) for v in D], return_inverse=True)[1]; plU = np.unique([str(v['place']) for v in U], return_inverse=True)[1]
X = {(r['src'], r['row']): np.array([N.stat(r['src'], r['row'])[0](v) for v in D], float) for r in ROW}; XU = {(r['src'], r['row']): np.array([N.stat(r['src'], r['row'])[0](v) for v in U], float) for r in Z}; med = {k: np.nanmedian(v) for k, v in X.items()}
def green(v, r): return r['lo'] <= v <= r['hi']
def mat(v, r): m = .5 * (r['hi'] - r['lo']) if r['src'] == 'table' else (r['real'] - r['lo'] if False else .5 * (r['hi'] - r['lo'])); return v < r['lo'] - m or v > r['hi'] + m
PL = {'none (v2 itself)': {}, 'box width x .9': dict(w=.9), 'box width x .85': dict(w=.85), 'paint spread x 1.2': dict(z=1.2), 'paint spread x 1.4': dict(z=1.4)}; C = {p: np.zeros(2) for p in PL}; why = {}
rng = np.random.default_rng([seed, n])
for t in range(T):
    qa, qb = (np.concatenate([IX[x] for x in rng.choice(ks, n)]) for _ in 'ab'); ga, gb = ([np.flatnonzero(pl[q] == u) for u in np.unique(pl[q])] for q in (qa, qb)); BS = [[np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]) for _ in range(300)] for g in (ga, gb)]
    for p, d in PL.items():
        f = nf = False
        for r in ROW:
            key = (r['src'], r['row']); st = N.stat(*key)[1]; zw = r.get('zw3') is not None; m = d.get('w', 1.) if key == ('variety', 'K box w (px)') else d.get('z', 1.) if zw else 1.
            if p != 'none (v2 itself)' and m == 1.: continue          # a plant is judged on its own rows only (the null column gives the rest)
            a, b = X[key][qa], med[key] + (X[key][qb] - med[key]) * m; va, vb = st(a, pl[qa]), st(b, pl[qb])
            if zw: u = st(XU[key][qa], plU[qa]); da, db = max(va / u - 1.05, 0) / .05, max(vb / u - 1.05, 0) / .05; fl = (va / u <= 1.05 < vb / u) or (va / u > 1.05 and db > da + .1)
            else: M = r['hi'] - r['lo']; da, db = abs(va - r['real']) / (M / 2), abs(vb - r['real']) / (M / 2); fl = (green(va, r) and not green(vb, r)) or (not green(va, r) and not mat(va, r) and mat(vb, r)) or (mat(va, r) and db > da + .1)
            r2 = zw and vb / u > 1.05
            if not (fl or r2): continue
            f = True; sa = np.array([st(a[q], pl[qa][q]) for q in BS[0]]); sb = np.array([st(b[q], pl[qb][q]) for q in BS[1]]); w = (sb > sa) if zw else abs(sb - r['real']) > abs(sa - r['real'])
            if w.mean() >= .95:
                nf = True
                if not d: why[r['row']] = why.get(r['row'], 0) + 1
        C[p] += (f, nf)
for p, c in C.items(): print(f'{s} N {n:4d} plant {p:22s} rejected: filed {c[0] / T:.2f}  noise-aware {c[1] / T:.2f}  ({T} trials)')
print('   noise-aware false rejections by row:', dict(sorted(why.items(), key=lambda x: -x[1])[:6]))
