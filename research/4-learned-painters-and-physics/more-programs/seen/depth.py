"""lab seen depth.py: NO READER, the 120 USED side B letters. For every layer: how real ink differs from its near bare spot (and far 1 from near, for scale), inside the outline. Asks whether ink has a direction through the depth (round 2's clue: layers reversed = score gone)."""
import sys; sys.argv = ['x', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]); import resource
N = ['brightness, grey', 'fine strength, log', '2-4 px strength, log', 'fine / 2-4 px, log', 'lean (skewness)', 'peaks (log kurtosis)', 'fine link to next layer', 'fine link two layers on', '2-4 px link to next layer', 'fine one-way: does this layer\'s strong px sit under or over the next\'s', 'one-way of strength: energy now with energy next, minus the reverse order']
def st(x, k):
    f = x - g_(x, 2.); m = g_(x, 2.) - g_(x, 4.); F, M = f[k], m[k]; F, M = F - F.mean(0), M - M.mean(0); s, t = F.std(0) + 1e-3, M.std(0) + 1e-3; F, M = F / s, M / t; pad = lambda v: np.r_[v, np.full(17 - len(v), np.nan)]; e = np.log(np.sqrt(g_(f * f, 1.5)) + .5)[k]; e = (e - e.mean(0)) / e.std(0)
    one = (F[:, :-1] ** 2 * F[:, 1:] - F[:, :-1] * F[:, 1:] ** 2).mean(0); two = (e[:, :-1] ** 2 * e[:, 1:] - e[:, :-1] * e[:, 1:] ** 2).mean(0)
    return np.stack([x[k].mean(0), np.log(s), np.log(t), np.log(s / t), (F ** 3).mean(0), np.log((F ** 4).mean(0)), pad((F[:, 1:] * F[:, :-1]).mean(0)), pad((F[:, 2:] * F[:, :-2]).mean(0)), pad((M[:, 1:] * M[:, :-1]).mean(0)), pad(one), pad(two)])
S = side(); R = []
for i in S.J[:120]: X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); k = (S.sd[i] <= 0) & BOX; R.append([st(x, k) for x in X])
R = np.array(R); pl = S.place[S.J[:120]].astype(str); np.savez(f'{ROOT}/out/DEPTH.npz', r=R, place=pl); g = np.random.default_rng(0); U = sorted(set(pl)); ix = [np.where(pl == u)[0] for u in U]; dr = [np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))]) for _ in range(1000)]
print('real letter minus near bare spot, layers 0..16; * = 95 % over places off zero; second line: far 1 minus near'); np.set_printoptions(linewidth=220)
for q, n in enumerate(N):
    for a, t in ((0, 'ink '), (2, 'bare')):
        d = R[:, a, q] - R[:, 1, q]; m = d.mean(0); c_ = np.quantile(np.array([d[j].mean(0) for j in dr]), (.025, .975), axis=0); w = 1 if q == 0 else 100; print(f'{(n if a == 0 else ""):75s} {t} ' + ' '.join('   . ' if not np.isfinite(v) else f'{v * w:+4.0f}{"*" if lo * hi > 0 else " "}' for v, lo, hi in zip(m, *c_)))
print('(all but brightness x 100) peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
