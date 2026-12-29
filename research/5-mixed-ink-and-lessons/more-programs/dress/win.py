"""win.py: the floor's tables again, honest about WINDOWS: rule learned on one pair of window groups, judged on another pair. own a/b against own c/d says how far chance alone goes when nothing systematic is there (true value .5)"""
import sys; sys.path.insert(0, '.'); import dress, numpy as np, tracer as R, itertools; from found import auc
z = np.load('out/FLOOR_tables.npz'); o = ('own1', 'own2', 'own3')
for k in ('ink', 'twin', 'ground'):
    v = []
    for w in o:          # one group is dressed's rival in the lesson, another in the test; dressed pieces split by stroke
        for x in o:
            if x == w: continue
            g = z['fit1_g']; e = g % 2 == 0; F = z[f'fit1_{k}']; v.append(auc(*R.rule(F[e], z[f'{w}_{k}'], F[~e], z[f'{x}_{k}'])))
    print(k, 'fit1, rivals from other windows', np.round(v, 2), 'mean', round(float(np.mean(v)), 3))
