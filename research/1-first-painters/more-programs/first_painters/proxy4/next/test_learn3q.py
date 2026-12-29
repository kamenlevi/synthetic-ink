""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np; from types import SimpleNamespace as NS; import learn3d as L; T3, G, A = L.T3, L.G, L.A; cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); pack, split, root = sys.argv[1:4]; sp = json.load(open(split)); a = NS(pack=pack, split=split, ink=root, dry=True); R = {}
for c, s in (('1A', 121), ('1B', 131)):
    for k in (1., .25):
        G.STRONG = k; w = T3.world(a, px, a2, c, s, sp, True); p = L.pool('XS', a2, px, *w[:3], c, s, *w[3:]); R[k] = [p.duo(np.random.default_rng([T3.M.ts(c, s), 8686, 0, j])) for j in range(24)]
    r = [];
    for x, y in zip(R[1.], R[.25]):
        assert (x[2] == y[2]).all() and (x[3] == y[3]).all() and (x[4] == y[4]).all() and x[5] == y[5]; i = x[2] == 1; r.append(((x[0] - x[4])[:, i].mean(), (y[0] - y[4])[:, i].mean(), np.abs((x[0] - x[4])[:, i]).mean(), np.abs((y[0] - y[4])[:, i]).mean()))
    m = np.mean(r, 0); print(f'{c}: 24 pairs, same hosts, labels and bare crops; mean change on ink px full {m[0]:+.4f}, quarter {m[1]:+.4f} ({m[1] / m[0]:.2f}); mean size {m[2]:.4f}, {m[3]:.4f} ({m[3] / m[2]:.2f})')
import learn3q as Q; assert G.STRONG == .25 and T3.pool is Q.pool; print('learn3q sets .25 on import: ok')
