""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as P
Q = np.load(sys.argv[1]); nr = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; pl = sorted(set(Q['comp'].tolist())); gi = np.array([pl.index(c) for c in Q['comp']]); g = np.random.default_rng(45)
for name, cells, sets in (('33 windows, 2 cells', ('0B', '1B'), ('SEL',)), ('+ 1A half, 2 cells', ('0B', '1B'), ('SEL', 'H1A')), ('all, 3 cells', ('0B', '1A', '1B'), ('SEL', 'H1A', 'H1B'))):
    n = {c: np.bincount(gi[[c in P.READS[s] and s in sets for s in Q['set'].tolist()]], minlength=len(pl)).astype(float) for c in cells}; N = np.max(list(n.values()), 0); k = N > 0; N = N[k][:, None]; n = {c: v[k] for c, v in n.items()}
    for kind in ('unrelated places', 'same places hard', 'heavy-tailed places'):
        hi = lo = 0; me = 0
        for _ in range(nr):
            pe = (lambda: g.normal(0, .3, k.sum())) if kind != 'heavy-tailed places' else (lambda: .3 * g.standard_t(3, k.sum()) / 3 ** .5); a = pe(); b = a if kind == 'same places hard' else pe(); D = {}
            lr, lq = (g.normal(0, .15, k.sum()) / np.sqrt(np.maximum(N[:, 0], 1)) * .7 for _ in range(2))      # letters' own noise shared by all runs of a kind
            for c, m in n.items(): e = lambda ink, q, l: np.where(m > 0, ink * (1 + q) + l + g.normal(0, .15 * .7, (4, k.sum())) / np.sqrt(np.maximum(m, 1)) + g.normal(0, .02, (4, 1)), np.nan); D[c] = (e(.096, b, lq) - .8 * e(.12, a, lr))[:, :, None]
            z = P.est(N, D, nb=300); hi += z[0] + z[1] < 0; lo += z[0] - z[1] > 0; me = z[2]
        print(f'{name:22s} {me:4.1f} effective places, {kind:20s}: wrongly CLEARLY BELOW {hi / nr:.1%}, wrongly MET {lo / nr:.1%} of {nr}', flush=True)
