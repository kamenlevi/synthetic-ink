"""PAIRED BLANKS: does the 2D gate reader learn weak paint once remembering the spots is worth nothing? dose4.py 4fdac25e (one scroll a run, strength set by hand), one change:
 arms L, H   = dose4's, unchanged (8 painted crops + the pool's 8 usual blank crops)
 arms PL, PH = the same 8 painted crops; the 8 blank crops are the SAME 8 spots WITHOUT paint, letter labels turned to 'blank', with the SAME grey jitter, turn and flip: nothing but the paint differs inside a pair. Batch 16 = 8 painted + 8 twins, NO ordinary blank crop. So every spot is shown as often with paint as without.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, dose4 as T; G, A = T.G, T.A
T.DOSE |= {'PL': T.DOSE['L'], 'PH': T.DOSE['H']}; G.ARMS = {k: (1, 0, 0) for k in T.DOSE}; T.SEEDS.update({'0B': (221, 222, 223, 224), '1B': (231, 232, 233, 234)}); pool0, code0 = G.pool, G.code
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    p = pool0(arm, a2, px, D, TU, W, seed, ink, src)
    if arm[0] != 'P': return p
    class Paired(type(p)):
        def at(s, k):
            X, Y = super().at(k); z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
            for j in range(8):
                r = np.random.default_rng([seed, 8484, k, j]); _, l, v, _ = s.one(r); g, o, tl = r.standard_normal(3) * .1; v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; l = np.where(l == 1, 0, l); q = int(r.integers(4)); v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[8 + j], Y[8 + j] = (v[..., ::-1], l[..., ::-1]) if r.random() < .5 else (v, l)
            return X, Y
    p.__class__ = Paired; return p
def code(): return {'pair4.py': A.md5f(os.path.abspath(__file__))} | code0()
G.pool, G.code = pool, code
if __name__ == '__main__':
    import argparse; q = argparse.ArgumentParser(); q.add_argument('cmd', choices=['train']); [q.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; q.add_argument('x', nargs=1); q.add_argument('--steps', type=int); q.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); q.add_argument('--go'); q.add_argument('--helpers', type=int, default=0); q.add_argument('--dry', action='store_true'); G.train(q.parse_args())
