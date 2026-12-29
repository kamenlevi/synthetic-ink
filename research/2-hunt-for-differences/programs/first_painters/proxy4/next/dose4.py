"""PLAN_DIAG_0814 D2: is the strength of the paint alone the reason why 0814's paint isn't learned? gate4.py f65f8a9f's own training (2D reader, even cut, 19,200 steps), arm S's paint; changed only:
 (1) ONE SCROLL A RUN: windows, painted letters and the 8 blank crops all from PHerc0139 (cell 0B) or PHerc0814 (cell 1B), so that knowing the papyrus can't lower the loss;
 (2) THE STRENGTH IS SET BY HAND: arm L = .0678 (what the gate gave 0814), arm H = .1700 (what it gave 0139); spread = half the mean, as in the gate.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import gate4 as G; A = G.A
SCROLL, DOSE, SEEDS = {'0B': 'PHerc0139', '1B': 'PHerc0814'}, dict(L=.06781251120341317, H=.16995063540503455), {'0B': (201, 202, 203, 204), '1B': (211, 212, 213, 214)}
G.ARMS = {k: (1, 0, 0) for k in DOSE}; G.SEEDS = SEEDS; world0, pool0, code0 = G.world, G.pool, G.code
def scroll_of(pack): return {w['win']: w['sample'] for w in json.load(open(f'{pack}/MANIFEST_V5.json'))['windows']}
def world(a, px, a2, c, split, root, sp, seed, scroll=None):
    D, TU, W, src, ink = world0(a, px, a2, c, split, root, sp, seed); z = scroll_of(a); q = scroll or SCROLL[c]; ink.plain_by = [b[[ink.sc[i] == q for i in b]] for b in ink.plain_by]; W = [w for w in W if z[w] == q]; assert W and all(len(b) for b in ink.plain_by) and {ink.w[i] for b in ink.plain_by for i in b} <= set(W), 'REFUSED: a class is empty or a host is from another scroll'; return D, TU, W, src, ink
def pool(arm, a2, px, D, TU, W, seed, ink, src):
    ink.V = dict(ink.V, S={k: dict(v, t=DOSE[arm], ts=DOSE[arm] / 2) for k, v in ink.V['S'].items()}); return pool0(arm, a2, px, D, TU, W, seed, ink, src)
def code(): return {'dose4.py': A.md5f(os.path.abspath(__file__))} | code0()
G.world, G.pool, G.code = world, pool, code
if __name__ == '__main__':
    import argparse; p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['train']); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out')]; p.add_argument('x', nargs=1); p.add_argument('--steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); G.train(p.parse_args())
