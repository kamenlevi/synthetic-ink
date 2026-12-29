""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, fam3d as F; T3, A = F.T3, F.A; cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); torch.set_num_threads(2)
F.watch(px)
class Pool:
    def batch(s, rng): x = rng.standard_normal((2, 17, 64, 64)).astype(np.float32); y = (rng.random((2, 64, 64)) < .3).astype(np.uint8); return x, y
W = {}
for nm, o, at in (('plain', F.Adam, ()), ('copying', F.Copying, {1, 3, 6})): torch.optim.AdamW = o; F.Copying.at, F.Copying.got = at, {}; m, l = a2.train(Pool(), T3.NET, 5, 6, 'cpu'); W[nm] = (m.state_dict(), l)
s = all((W['plain'][0][k] == W['copying'][0][k]).all() for k in W['plain'][0]); g = F.Copying.got; e = m.state_dict(); print('copies at', sorted(g), '| final state bit-equal', s, '| loss equal', W['plain'][1] == W['copying'][1], '| copy at the last step = final state, all', len(e), 'entries', all((g[6][k] == e[k]).all() for k in e), '| copies differ from each other', any((g[1][k] != g[3][k]).any() for k in e))
