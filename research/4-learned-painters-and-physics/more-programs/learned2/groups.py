""""""
import sys; sys.path.insert(0, 'LABS/learned2/code'); from check import *
Z = [np.load(f'{HERE}/out/CHECK_{s}.npz') for s in AR]; r = np.stack([z['r'] for z in Z]); have, place = Z[0]['have'], Z[0]['place']; d = np.load(f'{HERE}/out/GROUP.npz')['dist']; u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(886000); B = [(g.integers(0, len(u), len(u)), g.integers(0, 3, 3)) for _ in range(4000)]; O = {}; ci = lambda a, y: [float(a), float(np.nanquantile(y, .025)), float(np.nanquantile(y, .975))]; D = {}
np.seterr(all='ignore')
for nm, q in (('BESIDE', d <= 40), ('ALONE', d > 40)):
    print(nm, int(q.sum()), 'letters', len(set(place[q])), 'places'); O[nm] = {}
    for a, k in enumerate(ARMS2):
        if k in ('bare1', 'bare2'): continue
        h = have[:, a] & q; f = lambda c: np.stack([np.bincount(ix[h], r[s][h, c] - r[s][h, 2], len(u)) for s in range(3)]); num, own, n = f(a), f(3), np.bincount(ix[h], minlength=len(u)); b = np.array([[x[s][:, p].sum() / (3 * n[p].sum()) for x in (num, own)] for p, s in B]); v = [x.sum() / (3 * n.sum()) for x in (num, own)]; O[nm][k] = dict(S=ci(v[0], b[:, 0]), of_own=ci(v[0] / v[1], b[:, 0] / b[:, 1])); D[nm, k] = (v[0], b[:, 0]); print(f"  {k:10s} S {np.round(O[nm][k]['S'], 3)}  of own {np.round(O[nm][k]['of_own'], 2)}")
for k in ('real', 'own'): O['alone_over_beside_' + k] = ci(D['ALONE', k][0] / D['BESIDE', k][0], D['ALONE', k][1] / D['BESIDE', k][1]); print('ALONE / BESIDE', k, np.round(O['alone_over_beside_' + k], 2))
json.dump(O, open(f'{HERE}/out/GROUPS.json', 'w'), indent=1)
