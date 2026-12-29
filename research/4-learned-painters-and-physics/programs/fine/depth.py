"""lab fine depth.py: detail and brightness by DEPTH INSIDE THE STROKE (the checker 23:54:15), per side, letter against near bare on the same px. Log ratio per patch (at least 40 px in the bin), averaged; places redrawn 2 000 x. Also today's paint is not here: it needs painted crops (ruler.py).
'same letters' = only patches that have the 18+ bin, so thick letters don't pose as depth."""
import sys; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import numpy as np; from meas import G; from read_clear import Boot
F = 'LABS/fine/big'; E = [0, 2, 4, 6, 9, 13, 18, 99]; box = np.zeros((128, 128), bool); box[32:96, 32:96] = True; t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'; GR = {'4-7': (4, 8), '8-12': (8, 13), '13-16': (13, 17)}
for s in 'AB':
    M = dict(np.load(f'{F}/FM_clear{s}.npz')); A = np.load(f'{F}/F_clear{s}.npy', mmap_mode='r'); N = len(A); o = np.full((N, 7, 2, 3, 17), np.nan); fr = np.zeros(7)
    for i in range(N):
        sd = -M['sd'][i]; X = np.array(A[i, :2])
        for a in (0, 1):
            x = np.moveaxis(X[a], 0, -1).astype(np.float32); g2, g4 = G(x, 2.), G(x, 4.); f, m = (x - g2) ** 2, (g2 - g4) ** 2
            for b in range(7):
                k = (sd >= E[b]) & (sd < E[b + 1]) & box; fr[b] += k.sum() if a else 0
                if k.sum() >= 40: o[i, b, a] = f[k].mean(0), m[k].mean(0), x[k].mean(0)
    pl = M['place']; thick = np.isfinite(o[:, 6, 0, 0, 0]); print(f'\n=== side {s}: {N} patches, {thick.sum()} with px 18 or more inside; share of ink px per bin', (fr / fr.sum()).round(3).tolist()); print('px inside | patches/places | ' + ' | '.join(f'FINE {g}' for g in GR) + ' | MID 8-12 | brightness 8-12 | FINE 8-12, same letters')
    for b in range(7):
        k = np.isfinite(o[:, b, 0, 0, 0]); B = Boot(pl[k]); L = lambda c, g: .5 * np.log(o[k, b, 0, c, g[0]:g[1]].mean(-1) / o[k, b, 1, c, g[0]:g[1]].mean(-1)); k2 = k & thick; same = .5 * np.log(o[k2, b, 0, 0, 8:13].mean(-1) / o[k2, b, 1, 0, 8:13].mean(-1)); print(f'{E[b]:2d}-{E[b + 1]:2d} | {k.sum()}/{len(set(pl[k]))} | ' + ' | '.join(t(B(L(0, g))) for g in GR.values()) + f' | {t(B(L(1, (8, 13))))} | {t(B((o[k, b, 0, 2, 8:13] - o[k, b, 1, 2, 8:13]).mean(-1)))} | {t(Boot(pl[k2])(same))} ({k2.sum()})')
