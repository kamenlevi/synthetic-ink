"""lab ink0211 howmany.py: how many places and letters does it take to see the SIGN of ink like 0139's? Draws places (with return) and letters inside them from the 226 lined-up 0139 letters (out/TWIN.npz, 0211-type scan), brightness at layers 5-7 against the letter's own ring minus the same on bare spots; the test is a t interval over the place means. Also with a finder that is wrong for a share of its letters (bare spots instead)."""
import numpy as np; from scipy import stats
Z = np.load('LABS/ink0211/out/TWIN.npz'); ok = (Z['scroll'] == 'PHerc0139') & (Z['shift'][:, :2, 0].min(1) >= .6); print({k: Z[k].shape for k in ('mean', 'prof')}); m = Z['mean'][ok]; pl = Z['place'][ok]
q = m[:, :, 0, 0] - m[:, :, 0, 2]; L = q[:, 0, 5:8].mean(1); b = q[:, 1:, 5:8].mean(2); D = L - b.mean(1); N = b[:, 0] - b[:, 1:].mean(1); k = np.isfinite(D) & np.isfinite(N); D, N, pl = D[k], N[k], pl[k]; print('letters', len(D), 'mean', D.mean().round(2), 'bare against bare', N.mean().round(2), 'spread', D.std().round(1), N.std().round(1))
u = [np.flatnonzero(pl == p) for p in np.unique(pl)]; g = np.random.default_rng(930500)
def power(P, n, wrong=0., R=1500):
    c = [0, 0]
    for _ in range(R):
        v = []
        for i in g.integers(0, len(u), P): j = g.choice(u[i], n); v.append(np.where(g.random(n) < wrong, N[j], D[j]).mean())
        v = np.array(v); t = v.mean() / (v.std(ddof=1) / P ** .5 + 1e-9); q = stats.t.ppf(.975, P - 1); c[0] += t > q; c[1] += t < -q
    return c[0] / R, c[1] / R
near = [np.flatnonzero(pl == p) for p in np.unique(pl)]
R0 = {'against its own bare spots (as above)': (D, N)}
bb = b[k]; LL = L[k]; pool = bb.mean(); R0['against the average of ALL bare spots'] = (LL - pool, bb[:, 0] - bb[:, 1:].mean())
x = m[k][:, :, 0]; W = np.zeros(17); W[4:8] = 1
z = lambda a: (a[:, 0] - a[:, 2])          # inside minus ring, per layer
sh = z(x[:, 0]); bs = np.stack([z(x[:, a]) for a in (1, 2, 3)], 1)          # letters (n, 17), bare spots (n, 3, 17)
def filt(tr):                              # best weights over the layers, from the other places only: noise covariance of bare spots, signal = mean letter profile
    C = np.cov(bs[tr].reshape(-1, 17).T) + np.eye(17) * 5; w = np.linalg.solve(C, sh[tr].mean(0) - bs[tr].reshape(-1, 17).mean(0)); return w / (w @ (sh[tr].mean(0) - bs[tr].reshape(-1, 17).mean(0))) * 6
A, Bq = np.empty(len(sh)), np.empty(len(sh))
for p in np.unique(pl): te = pl == p; w = filt(~te); c = (bs[~te] @ w).mean(); A[te] = sh[te] @ w - c; Bq[te] = bs[te, 0] @ w - c
R0['weighted over the layers, weights from the other places'] = (A, Bq)
for nm, (d_, n_) in R0.items(): print(f'{nm}: mean {d_.mean():+.2f}, spread {d_.std():.1f}, mean / spread {d_.mean() / d_.std():.2f}, bare spots {n_.mean():+.2f}')
print('chance to see ink like 0139 s as BRIGHTER (95 % interval above 0) | wrongly DARKER'); 
for nm, (D, N) in R0.items():
  print('=====', nm)
  for w in (0., .3):
    print(f'-- {100 * w:.0f} % wrong'); [print(f'  {P:3d} places x {n:2d} letters = {P * n:4d}: {a:.2f} | {c:.3f}') for P in (5, 8, 12, 20, 30) for n in (3, 8) for a, c in (power(P, n, w),)]
