"""noise57.py: how noisy is 'more letters minus fewer letters' on the 57 open windows of 0814? From REAL1S's finished table (read 07:39, second look), no new map, no new label. Then the chance to find a true gain with THAT noise."""
import sys, numpy as np; sys.path.insert(0, 'LABS/scale128/code'); from read_big1 import gap
Z = np.load('DISK/Prizes/scale128_maps/real1s_home/SCROLL_MOVED.npz'); R = Z['reader'].astype(str).tolist(); seg = Z['seg'].astype(str); V = {a: np.array([Z['auc'][R.index(f'{a}|{s}')] for s in (511, 512, 513)]) for a in ('RBARE', 'RALL', 'RALLP', 'RALLP_S')}
print(len(seg), 'places', len(set(seg)), 'pieces'); [print(f'  {a:8s} {v.mean():.4f} starts {v.mean(1).round(4)}') for a, v in V.items()]
def parts(A, B): D = A - B; d = D.mean(0); g = sorted(set(seg)); r = d - d.mean(); P = len(d); return D.mean(1).round(4), (d.var(ddof=1) / P) ** .5, (sum(r[seg == k].sum() ** 2 for k in g) / P ** 2 * len(g) / (len(g) - 1)) ** .5, D.mean(1).std(ddof=1)
pairs = [('RALL', 'RBARE'), ('RALLP', 'RALL'), ('RALLP', 'RBARE'), ('RALLP_S', 'RBARE'), ('RALLP_S', 'RALLP')]
for a, b in pairs: q = gap(V[a], V[b], seg, [V[a], V[b]], 1); s, p, g, st = parts(V[a], V[b]); print(f'{a:8s}-{b:6s} {q[0]:+.4f} +-{q[1]:.4f} (95 %) | by start {s} | error from places {p:.4f}, whole pieces {g:.4f}, spread of the three starts {st:.4f}')
# the real pattern of places and starts of a pair, its mean taken out, signs and starts reshuffled: whole pieces flip together
r = np.random.default_rng(57); n = 2000
for name, sd in (('starts as RALLP-RALL', None), ('starts as RALLP_S-RALLP', 'S')):
    a, b = (('RALLP_S', 'RALLP') if sd else ('RALLP', 'RALL')); D = V[a] - V[b]; d = D.mean(0) - D.mean(); ss = D.mean(1).std(ddof=1); e = D - D.mean(1, keepdims=True) - D.mean(0) + D.mean(); u = sorted(set(seg))
    for t in (0, .014, .026, .03, .04, .06):
        c = np.zeros(2)
        for _ in range(n):
            f = {k: r.choice((-1, 1)) for k in u}; m = np.array([f[k] for k in seg]); X = t + d * m + r.normal(0, ss, (3, 1)) + e[r.permutation(3)] * r.choice((-1, 1)); z = np.zeros_like(X); q = gap(X, z, seg, [X, z], 1); left = min(X.mean(0)[seg != k].mean() for k in u); c += (q[0] - q[1] > 0 and left > 0 and X.mean(1).min() > 0, q[0] + q[1] < .03)
        print(f'{name}: true {t:+.3f}: HELPS {c[0] / n:.0%}, closes at +.03 {c[1] / n:.0%}')
