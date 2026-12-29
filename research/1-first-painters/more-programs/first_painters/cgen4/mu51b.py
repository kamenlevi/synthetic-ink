"""Power of the SIMPLE ink check on reference B: strength = (mean painted delta . q) / ((mean real - mean blank) . q), q = reference B's mean real profile, fixed in advance (no fitting inside the bootstrap). Real-side noise only = the best any painter can do.
Place weights: 'letters' = as now (each letter counts once); 'balanced' = n / (1 + (n - 1) icc), icc estimated on BLANK spots only, so not tuned on ink. Extra places: what V2's own 74 mid + strong places would add at the look (places redrawn from B)."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from mu51 import *
D, _ = SETS['B all spent letters']; n = len(D[0][1]); q0 = mean(D[0], np.ones((1, n)))[0]; y = Z['prof'][b] @ q0 / (q0 @ q0); g = np.searchsorted(np.unique(np.r_[Z['place'][r], Z['place'][b]]), Z['place'][b]); c = np.bincount(g, minlength=n); m = np.bincount(g, y, n) / np.maximum(c, 1)
k = c > 0; msw = ((y - m[g]) ** 2).sum() / (len(y) - k.sum()); msb = (c[k] * (m[k] - y.mean()) ** 2).sum() / (k.sum() - 1); n0 = (len(y) - (c[k] ** 2).sum() / len(y)) / (k.sum() - 1); icc = max(0, (msb - msw) / n0 / ((msb - msw) / n0 + msw)); print('mu51b.py', p.m5(os.path.abspath(__file__)), '| icc on blank spots', round(icc, 3), '| letters per place: median', int(np.median(D[0][1][D[0][1] > 0])), 'largest', int(D[0][1].max()))
wt = {'letters': [np.ones(n), np.ones(n)], 'balanced': [1 / (1 + np.maximum(d[1] - 1, 0) * icc) for d in D]}
for nm, (a, c_) in wt.items():
    E = [(D[0][0] * a[:, None], D[0][1] * a), (D[1][0] * c_[:, None], D[1][1] * c_)]; f = lambda w, e: ((mean(e[0], w) - mean(e[1], w)) @ q0) / (q0 @ q0); mu = f(np.ones((1, n)), E)[0]; v = f(draw(E, True, rng, 4000)[0], E); print(f'{nm:9s} mu {mu:.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}] relative SE {v.std() / mu:.3f}')
    for ex in (0, 74, 150, 300):
        N = n + ex; hit = {t: 0 for t in (.8, 1., 1.2, 1.5, 1.7)}; W = []
        for _ in range(400):
            i = rng.integers(0, n, N); e = [(d[0][i], d[1][i]) for d in E]; pt = mu / f(np.ones((1, N)), e)[0]; x = np.percentile(mu / f(rng.multinomial(N, np.full(N, 1 / N), 300).astype(float), e), [2.5, 97.5]); W.append(x[1] - x[0])
            for t in hit: hit[t] += t * x[0] >= .7 and t * x[1] <= 1.3
        print(f'   {n} + {ex} places: P(bar met | true strength) =', {t: round(h / 400, 2) for t, h in hit.items()}, '| median CI width', round(float(np.median(W)), 2))
