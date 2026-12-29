""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_pair4 as R; G, A, T = R.G, R.A, R.T
pack, split, root = sys.argv[1:4]; cg5, px, a2, run = A.frozen(); sp = json.load(open(split)); r = np.random.default_rng(74); seen = {}
for c, u, w in R.COND[:2]:
    d = R.OTHER[c]; D, TU, W, src, ink = T.world(pack, px, a2, d, split, root, sp, 1, scroll=T.SCROLL[c]); q = G.pool(u, a2, px, D, TU, W, 1, ink, src); g = np.array([D.seg[q.one(np.random.default_rng([7474, A.CELLS.index(d), j]))[3][0]] for j in range(320)]); pl, i = np.unique(g, return_inverse=True); n = len(g); print(f'{T.SCROLL[c]}: {n} held-out crops on {len(pl)} places, most on one {np.bincount(i).max()}', flush=True)
    for sh in (0., .5, .9):
        o = []
        for e in (0., .02, .05, .10):
            k = 0
            for _ in range(400): x = [np.sqrt(1 - sh) * (r.normal(0, .05, len(pl))[i] + r.normal(0, .12, n)) + r.normal(0, .03, (4, 1)) + r.normal(0, .05, (4, n)) for _ in 'ab']; v, h = G.add([e + x[0] - x[1]], [g]); k += v - h > 0
            o.append(f'+{e:.2f}: {k / 4:.0f} %')
        print(f'   {sh:.0%} of the crop and place spread shared | HELPS at a true difference of ' + ', '.join(o), flush=True)
