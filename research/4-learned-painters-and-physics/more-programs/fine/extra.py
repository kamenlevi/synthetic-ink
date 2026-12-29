"""lab fine extra.py: IF ink adds a part of its own, independent of the papyrus, its power tensors are letter - bare. Prints that part's strength per layer and band, links between layers, direction, and correlation, beside bare papyrus'. Core, sides A and B; bare = mean of near, far 1, far 2. Places redrawn 2 000 x."""
import sys; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np
def f(z):
    B = R.Boot(z['place'], n=1000); w = np.vstack([np.ones(len(z['place'])), B.W]); av = lambda a: np.tensordot(w, a, 1) / w.sum(1).reshape(-1, *[1] * (a.ndim - 1)); ba = lambda k: z[k][:, 1:4].mean(1); D = {}
    for k in ('fine', 'mid', 'band', 'cov', 'covm', 'J', 'acf'): a, b = av(z[k][:, 0].astype(float)), av(ba(k).astype(float)); D[k] = (a - b, b)
    ci = lambda v, d=2: f'{v[0]:.{d}f} [{np.nanquantile(v[1:], .025):.{d}f}, {np.nanquantile(v[1:], .975):.{d}f}]'; sq = lambda v: np.sign(v) * np.sqrt(np.abs(v))
    print('  rms the ink adds, in grey, FINE per layer:', [round(float(x), 1) for x in sq(D['fine'][0][0, 0])], '\n  bare papyrus:                              ', [round(float(x), 1) for x in sq(D['fine'][1][0, 0])]); print('  layers 8-12: FINE added', ci(sq(D['fine'][0][:, 0, 8:13].mean(1))), 'bare', ci(sq(D['fine'][1][:, 0, 8:13].mean(1))), '| MID added', ci(sq(D['mid'][0][:, 0, 8:13].mean(1))), 'bare', ci(sq(D['mid'][1][:, 0, 8:13].mean(1))))
    for i, s in enumerate(('0-.7', '.7-1', '1-1.4', '1.4-2', '2-2.8', '2.8-4', '4-5.6', '5.6-8')): print(f'    band {s:7s} px: added {ci(sq(D["band"][0][:, i, 8:13].mean(1)))}  bare {ci(sq(D["band"][1][:, i, 8:13].mean(1)))}')
    for k, nm in (('cov', 'FINE'), ('covm', 'MID')):
        for L in (1, 2, 3, 4, 6): g = lambda c: np.mean([c[:, l, l - L] for l in range(8, 13)], 0) / np.mean([.5 * (c[:, l, l] + c[:, l - L, l - L]) for l in range(8, 13)], 0); print(f'    {nm} link {L} layers apart (layers 8-12 with the layer below): added {ci(g(D[k][0]))}  bare {ci(g(D[k][1]))}')
    J = lambda j: (lambda q: np.hypot(q[:, 0] - q[:, 1], 2 * q[:, 2]) / (q[:, 0] + q[:, 1]))(j[:, :, 8:13].mean(2)); print('    direction of the mean gradient tensor (0 = none): added', ci(J(D['J'][0])), 'bare', ci(J(D['J'][1])))
    for i, L in enumerate((1, 2, 3, 4)): g = lambda q, c: q['acf'][c][:, i, :, 8:13].mean((1, 2)) / q['fine'][c][:, 0, 8:13].mean(1); print(f'    FINE correlation at {L} px: added {ci(g(D, 0))}  bare {ci(g(D, 1))}')
for s in 'AB': print('side', s); f(R.load(s))
