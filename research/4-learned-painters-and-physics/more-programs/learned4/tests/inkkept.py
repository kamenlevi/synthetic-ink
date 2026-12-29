"""how much of 0139's own brightness mark survives v11ink.put, layer by layer? All usable letters, letter inside minus its ring, minus the same for the twin's bare spot: raw, and after put() on 0211-like 0139 papyrus (divided by the texture factor beside it). Places redrawn for the interval."""
import sys, numpy as np; sys.path.insert(0, 'LABS/learned4/code'); import v11ink as V
M = V.Maker(); b = M.b; g = np.random.default_rng(1); raw, put, core, pl, kind = [], [], [], [], []
for rep in range(2):
    for i in b.ok:
        h = V.hosts139(b, g, b.win[i]); r = M.put(h, (h > 0).all(0), g, i=i, at=(0, 0), tries=4)
        if not r: continue
        k = b.sd[i] <= 0; f = lambda v: v[:, k].astype(float).mean(1) - v[:, b.ring(i, v)].astype(float).mean(1); raw.append(f(b.letter(i)) - f(b.spot(i, r['spot']))); d = r['ink'].astype(float) - r['bare']; put.append(d[:, r['K']].mean(1)); core.append((put[-1] / r['tex'])); pl.append(b.place[i]); kind.append(b.place[i][0])
raw, put, core, pl, kind = map(np.array, (raw, put, core, pl, kind)); u = np.unique(pl); I = [np.flatnonzero(pl == q) for q in u]; W = [np.concatenate([I[a] for a in g.integers(0, len(u), len(u))]) for _ in range(1000)]
def show(n, v): lo, hi = np.quantile([v[w].mean(0) for w in W], (.025, .975), axis=0); print(n, ' '.join(f'{m:+.1f}[{a:+.0f},{c:+.0f}]' for m, a, c in zip(v.mean(0), lo, hi)))
print(len(raw), 'pairs,', len(u), 'places; layers 0 to 16'); show('raw letter - bare', raw); show('after put        ', put); show('put / tex        ', core)
for q in 'LP': m = kind == q; print(q, m.sum(), 'raw layers 3-9', raw[m][:, 3:10].mean(0).round(1).tolist(), 'put', put[m][:, 3:10].mean(0).round(1).tolist())
