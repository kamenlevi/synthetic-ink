"""real_check.py: the real folders through lesson2.py: counts, 60 steps of 0211's, that both sides of the rule hold; no picture, no map value"""
import sys, json, time, resource, numpy as np; sys.path.insert(0, 'LABS/ink0211/v11/code'); import lesson2 as L
P = L.load(sys.argv[1]); print(json.dumps(L.worth(P, 20000))); print([(o.name, len(o.x), 'letters with twin', len(o.k), 'bare', len(o.g)) for o in P.K + P.G]); t = time.time(); ink = []; bad = 0; d = []
for k in range(0, 60 * P.every, P.every):
    X, Y, A = L.batch(P, k); s = P.cycle[k // P.every % 2]
    for j, c in enumerate(s): i = (Y[j] == 1).sum(); bad += (c in 'LMK') != (i > 0) if c not in 'BNT' else 0; c == 'K' and ink.append(int(i))
    j = s.index('K'); x, y = X[j].astype(float), Y[j]; vis = (X[j] != 0).any(0); m = y == 1; b = (y == 0) & vis
    if b.sum() > 500: d.append((x[:, m].mean(1) - x[:, b].mean(1)))
print('places with the wrong kind:', bad, '| ink px a letter crop, 10/50/90 %:', np.percentile(ink, [10, 50, 90]).astype(int).tolist(), f'| {(time.time() - t) / 60:.2f} s a step of one core'); d = np.array(d); print('ink minus the bare papyrus round it, grey by layer, mean over', len(d), ':', d.mean(0).round(1).tolist()); print(f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')
