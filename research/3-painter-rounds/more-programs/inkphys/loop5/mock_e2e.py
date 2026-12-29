"""end-to-end mock on REAL letters only, at the round's own size: REAL = every loop letter of the half; the 'painted' stand-ins are the same letters turned by 180 degrees (np.rot90 twice, lossless; it leaves all 110 features as they are, diag/turn.log), so each sits in its twin's place and fold; made-up donor numbers, two letters each, exercise the donor guard. near = half of them with a 3 px cut (seed 21); same = nothing else done.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
h, out = sys.argv[1:3]; D = dict(np.load(f'{HERE}/crops/REAL_{h}_LOOP.npz')); n = len(D['X']); os.makedirs(out, exist_ok=True); r = {k: np.ascontiguousarray(np.rot90(D[k], 2, (-2, -1))) for k in ('X', 'K', 'bare', 'other')}
np.savez(f'{out}/ROT_{h}.npz', **r, win=D['win'], place=D['place'], k=np.arange(n), pair=np.zeros(n, int), view=np.array(['r'] * n), comp=np.random.default_rng(8).permutation(n) // 2); print(h, n)
