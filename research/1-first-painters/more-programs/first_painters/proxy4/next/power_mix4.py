""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix4 as R; G, A, T = R.G, R.A, R.T
pack, split, root = sys.argv[1:4]; cg5, px, a2, run = A.frozen(); sp = json.load(open(split)); r = np.random.default_rng(75); g = {}; HW = {'1B': (.004, .0055), '0B': (.0035, .0145)}
for c, d in (('1B', '1A'), ('0B', '0A')): D, TU, W, src, ink = T.world(pack, px, a2, d, split, root, sp, 1, scroll=T.SCROLL[c]); q = G.pool('L', a2, px, D, TU, W, 1, ink, src); g[c] = np.array([D.seg[q.one(np.random.default_rng([7575, A.CELLS.index(d), j]))[3][0]] for j in range(320)]); print(T.SCROLL[c], '320 held-out crops on', len(set(g[c])), 'places', flush=True)
def noise(c, k): pl, i = np.unique(g[c], return_inverse=True); n = len(i); return k * (r.normal(0, .05, len(pl))[i] + r.normal(0, .12, n) + r.normal(0, .03, (4, 1)) + r.normal(0, .05, (4, n)))
one = {c: np.mean([G.add([noise(c, 1)], [g[c]])[1] for _ in range(100)]) for c in g}
for nm, k in (('A cautious', {c: (1, 1) for c in g}), ('B as D2 showed', {c: tuple(h / one[c] for h in HW[c]) for c in g})):
    o = []
    for e in (0., .02, .03, .05):
        z = [G.add([e + noise(c, k[c][1]) - noise(c, k[c][0]) for c in g], [g[c] for c in g]) for _ in range(400)]; o.append(f'+{e:.2f}: {np.mean([v - h > 0 for v, h in z]):.0%}')
    print(f'{nm}: HELPS at a true two-scroll mean of ' + ', '.join(o) + f' | usual half-width {np.mean([h for _, h in z]):.3f}', flush=True)
