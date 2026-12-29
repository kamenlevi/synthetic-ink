""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P, test_word91 as T
S = T.measured(sys.argv[2], sys.argv[3]); nr = int(sys.argv[4]) if len(sys.argv) > 4 else 600; Q = np.load(sys.argv[1]); pl = sorted(set(Q['comp'].tolist())); gi = np.array([pl.index(c) for c in Q['comp']]); st = Q['set'].tolist(); print('step 1:', {k: round(v, 3) for k, v in S.items()})
for size, cells, sets in (('6 places, 2 cells', ('0B', '1B'), ('SEL',)), ('23 places, 2 cells, no pod', ('0B', '1B'), ('SEL', 'H1A')), ('40 places, 3 cells, with RP 1A', ('0B', '1A', '1B'), ('SEL', 'H1A', 'H1B'))):
    n = {c: np.bincount(gi[[c in P.READS[s] and s in sets for s in st]], minlength=len(pl)).astype(float) for c in cells}; N = np.max(list(n.values()), 0); k = N > 0; N = N[k][:, None]; n = {c: v[k] for c, v in n.items()}; K = int(k.sum()); g = np.random.default_rng(92); o = []
    for gain in (.02, .04, .06):
        h = 0; w = []
        for _ in range(nr): a = g.normal(0, S['place'], K); l = g.normal(0, S['letter'], K) / np.sqrt(N[:, 0]); D = {c: np.where(m > 0, gain + a + l + g.normal(0, S['rest'], (4, K)) / np.sqrt(np.maximum(m, 1)) + g.normal(0, S['seed'], (4, 1)), np.nan)[:, :, None] for c, m in n.items()}; z = P.est(N, D, nb=400); h += z[0] - z[1] > 0; w.append(z[1])
        o.append(f'true gain {gain:+.2f}: {h / nr:.0%}')
    print(f'  {size}: above chance shown with ' + ', '.join(o) + f'; half-width about {np.mean(w):.3f}')
