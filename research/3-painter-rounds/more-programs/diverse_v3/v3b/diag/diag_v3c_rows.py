"""POST HOC (v3c already FAIL on B; nothing here can change the word). How firm are v3c's failing spread rows, and how often would a redraw of v2 itself break the same bars?
Cluster bootstrap over draws k (300 k, 4 views each, the same resample for U, v2 and shF; 2000 replicates, seed 59). Bars as graded: clean rows = real's band; zero-width rows = D <= 1.05 x U."""
import sys, json, numpy as np; sys.path.insert(0, 'LABS/variety'); import variety as VA
B = json.load(open(VA.BANDS)); NB = 2000
for s, h in (('A', 'P4B'), ('B', 'P4A')):
    V = {}
    for c in ('v2c2off', 'shF'):
        for v in json.load(open(f'out/VIEWS_V3C_{s}_{c}.json'))['views']: V.setdefault('U' if v['arm'] == 'U' else c, []).append(v) if not (v['arm'] == 'U' and c == 'shF') else None
    ks = np.array([v['k'] for v in V['U']]); u = np.unique(ks); assert all((np.array([v['k'] for v in V[a]]) == ks).all() for a in V); ix = np.array([np.flatnonzero(ks == x) for x in u]); R = np.random.default_rng(59).integers(0, len(u), (NB, len(u))); bad = {a: np.zeros(NB, bool) for a in ('v2c2off', 'shF')}
    print(f'== side {s} ({h}), {len(ks)} views per arm'); print(f"{'row':38s} {'bar':>16s} {'v2':>8s} {'shF':>8s}  P(redraw breaks bar): v2 / shF | shF - v2 95 %")
    for name, kind, pap, ext, pex in VA.ROWS:
        if name.startswith('context') or kind == 'axial': continue
        b = B['rows'][h][name]; X = {a: np.array([pex(v) for v in V[a]], float) for a in V}; st = lambda x: VA.gstat(kind, x, None); f = {a: st(X[a]) for a in X}; zw = kind == 'noisy' and b['hi'] == 0
        if kind == 'noisy' and not zw: continue
        S = {a: np.array([st(X[a][ix[r].ravel()]) for r in R[:NB]]) for a in X}
        if zw: Q = {a: S[a] / S['U'] for a in bad}; p = {a: f[a] / f['U'] for a in bad}; br = {a: Q[a] > 1.05 for a in bad}; bar = '<= 1.05 x U'
        else: Q = {a: S[a] for a in bad}; p = {a: f[a] for a in bad}; br = {a: (Q[a] < b['lo']) | (Q[a] > b['hi']) for a in bad}; bar = f"{b['lo']:.4g}..{b['hi']:.4g}"
        for a in bad: bad[a] |= br[a]
        d = Q['shF'] - Q['v2c2off']; print(f"{name:38s} {bar:>16s} {p['v2c2off']:8.4g} {p['shF']:8.4g}  {br['v2c2off'].mean():.2f} / {br['shF'].mean():.2f} | [{np.percentile(d, 2.5):+.3g}, {np.percentile(d, 97.5):+.3g}]")
        if zw and name.startswith('dCV'):
            for a in ('U', 'v2c2off', 'shF'):
                x = X[a]; o = np.isfinite(x); q = np.sort((x[o] - x[o].mean()) ** 2)[::-1]; w = np.argsort(-np.where(o, (x - x[o].mean()) ** 2, -1))[:4]; print(f"     {a:8s} SD {x[o].std():.4f}; top 1 / 5 views carry {q[0] / q.sum():.2f} / {q[:5].sum() / q.sum():.2f} of the variance; top views (k, item, value): {[(V[a][i]['k'], V[a][i]['item'], round(float(x[i]), 3)) for i in w]}")
    print(f"any of these rows breaks its bar: v2 redraw {bad['v2c2off'].mean():.2f}, shF redraw {bad['shF'].mean():.2f}")
