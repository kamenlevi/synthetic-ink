"""MIXED STRENGTHS: does a reader that also sees STRONG paint read WEAK paint better? pair4.py 54775a9b, one change:
 arms M, PM = L, PL with every crop's strength drawn from one of two levels, half and half: .0678 +- .034 (arm L's) or .1700 +- .085 (arm H's). Same letters, spots, seeds and steps; M has usual blanks, PM paired ones. Arms L and PL are pair4's own runs of the same seeds.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, pair4 as P; G, A, T = P.G, P.A, P.T
T.DOSE |= {'M': T.DOSE['L'], 'PM': T.DOSE['L']}; G.ARMS = {k: (1, 0, 0) for k in T.DOSE}; pool0, code0 = G.pool, G.code
class Mixed(G.Ink):
    def use(s, r, mix, cm):
        g = np.random.default_rng([3717, int(r.bit_generator.state['state']['state'] % 2 ** 62)]); t = T.DOSE['LH'[int(g.random() < .5)]]; s.V = dict(s.V, S={k: dict(v, t=t, ts=t / 2) for k, v in s.V['S'].items()}); return super().use(r, mix, cm)
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    if arm[-1] == 'M': ink.__class__ = Mixed
    else: ink.__class__ = G.Ink
    return pool0(arm, a2, px, D, TU, W, seed, ink, src)
def code(): return {'mix4.py': A.md5f(os.path.abspath(__file__))} | code0()
G.pool, G.code = pool, code
if __name__ == '__main__':
    import argparse; q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['train']); [q.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; q.add_argument('x', nargs=1); q.add_argument('--steps', type=int); q.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); q.add_argument('--go'); q.add_argument('--helpers', type=int, default=0); q.add_argument('--dry', action='store_true'); G.train(q.parse_args())
