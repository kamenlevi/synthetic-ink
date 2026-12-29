"""Trainer for the next learnability gate (PLAN_GATE_V5_DRAFT.md). gate4.py f65f8a9f unchanged: both scrolls of a cell, each at its own strength (0139 .170, 0814 .068), arm S's paint. NOT FILED, no real run before its test rules.
 S0  = the old recipe (gate arm S, 8 usual blank crops)
 SP  = paired blanks (pair4.py's way: the 8 blank crops are the same 8 spots without paint, same jitter, turn, flip)
 SM / SPM = S0 / SP with each crop's strength drawn half from .068, half from .170 (mix4.py's way; over the cap on 0814: needs its own test rules)
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, gate4 as G; A = G.A
G.ARMS = {k: (1, 0, 0) for k in ('S0', 'SP', 'SM', 'SPM')}; G.SEEDS = {'0B': tuple(range(301, 308)), '1B': tuple(range(311, 318))}; DOSE = (.06781251120341317, .16995063540503455); pool0, code0 = G.pool, G.code
class Mixed(G.Ink):
    def use(s, r, mix, cm):
        g = np.random.default_rng([3717, int(r.bit_generator.state['state']['state'] % 2 ** 62)]); t = DOSE[int(g.random() < .5)]; s.V = dict(s.V, S={k: dict(v, t=t, ts=t / 2) for k, v in s.V['S'].items()}); return super().use(r, mix, cm)
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    assert arm in G.ARMS, arm; ink.__class__ = Mixed if arm[-1] == 'M' else G.Ink; p = pool0(arm, a2, px, D, TU, W, seed, ink, src)
    if 'P' not in arm: return p
    class Paired(type(p)):
        def at(s, k):
            X, Y = super().at(k); z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
            for j in range(8):
                r = np.random.default_rng([seed, 8484, k, j]); _, l, v, _ = s.one(r); g, o, tl = r.standard_normal(3) * .1; v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = np.where(l == 1, 0, l); q = int(r.integers(4)); v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[8 + j], Y[8 + j] = (v[..., ::-1], l[..., ::-1]) if r.random() < .5 else (v, l)
            return X, Y
    p.__class__ = Paired; return p
def code(): return {'gate5.py': A.md5f(os.path.abspath(__file__))} | code0()
G.pool, G.code = pool, code
if __name__ == '__main__':
    import argparse; q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['train']); [q.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; q.add_argument('x', nargs=1); q.add_argument('--steps', type=int); q.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); q.add_argument('--go'); q.add_argument('--helpers', type=int, default=0); q.add_argument('--dry', action='store_true'); G.train(q.parse_args())
