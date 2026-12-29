"""lab learned3 tails.py: second look after why.py (its cut at the ROUGH end did not help; this one was written after seeing that). Where does the bare spots' wider spread of roughness sit, and does leaving out the SMOOTHEST hosts help?
"""
import sys, io, contextlib, numpy as np; av = sys.argv[1:]; sys.path.insert(0, 'LABS/learned3/code'); sys.argv = ['x', av[0]]
src = open('LABS/learned3/code/why.py').read().split('t0 = time.time()')[0]; sys.argv = ['x', av[0]]; exec(src)
QS = [.02, .05, .1, .25, .5, .75, .9, .95, .98]
for s in 'AB':
    Z = load(av[0], s); P = {k: v for k, v in R.props(Z).items() if np.isfinite(v).all()}; K = list(P); X = prep(np.stack([P[k] for k in K], -1)); pl = Z['place']; g = np.random.default_rng([912500, ord(s)])
    for nm, names in (('brightness patchiness + MID', ('g patchiness of brightness (log)', 'a MID strength')), ('FINE strength', ('a FINE strength',))):
        sc = [K.index(k) for k in K if k[0] in names and k[1] in ('8-12', '13-16')]; h = X[:, :, sc].mean(-1); print(f'side {s}, {nm}, layers 8-16, in sd of bare spots. quantiles', QS)
        for a, n in ((0, 'real'), (1, 'near bare'), (2, 'far 1'), (3, 'far 2'), (4, 'paint')): print(f'   {n:10s}', ' '.join('%+.2f' % v for v in np.quantile(h[:, a], QS)), '| sd %.2f' % h[:, a].std())
        for q in (.1, .2, .3):
            kp = h[:, 1] >= np.quantile(h[:, 1:4], q); rd = np.zeros(len(pl), bool); rd[g.permutation(len(pl))[:kp.sum()]] = True
            print(f'   smoothest hosts dropped {1 - kp.mean():.2f} | REAL AGAINST PAINT {judge_u(X[kp, 4], pl[kp], X[:, 0], pl)} | same number at random {judge_u(X[rd, 4], pl[rd], X[:, 0], pl)} | paint sd {h[kp, 4].std():.2f}', flush=True)
