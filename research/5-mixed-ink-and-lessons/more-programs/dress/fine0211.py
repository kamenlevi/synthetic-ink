"""fine0211.py: WHERE is 0211's extra strength below 4 px? Bare patches of the test rules's ground (the judge 17:29:48), numbers only: strength a patch at 2 to 3.2 px, along x and along y; is it a few patches or all, which layers, which offset in y (steps of a render?)"""
import sys; sys.path.insert(0, '.'); import st0211 as S, dress as D, numpy as np
x, y = np.load(f'{S.G}/x.npy', mmap_mode='r'), np.load(f'{S.G}/y.npy', mmap_mode='r'); z = np.load(S.GR); A = z['allow']; P = np.array([str(s).split('|')[0] for s in z['src']]); r = np.random.default_rng(9); R, a = D.bins(64); w = np.outer(np.hanning(66)[1:-1], np.hanning(66)[1:-1]); w /= np.sqrt((w ** 2).mean()); fx, fy = (R > 17.5) & (a < 22.5), (R > 17.5) & (a > 67.5); O_, ph, pc = [], np.zeros(64), []
for i in r.permutation(len(P)):
    m = np.unpackbits(A[i], axis=1).astype(bool) & (np.asarray(y[i]) == 0)
    for c in [(96, 96), (32, 160), (160, 32)]:
        if m[c[0]:c[0] + 64, c[1]:c[1] + 64].mean() < 1: continue
        v = np.array(x[i][:, c[0]:c[0] + 64, c[1]:c[1] + 64]).astype(float); F = np.abs(np.fft.rfft2((v - v.mean((1, 2), keepdims=True)) * w) / 64) ** 2; O_.append([F[:, fx].mean(1), F[:, fy].mean(1)]); q = np.abs(np.diff(v, axis=1)).mean((0, 2)); ph += np.r_[0, q / q.mean()]; pc.append(P[i])
    if len(O_) >= 300: break
O_ = np.array(O_); u = O_.mean(2); np.set_printoptions(precision=1, suppress=True, linewidth=170); print(len(u), 'patches on', len(set(pc)), 'pieces; strength at 2 to 3.7 px, quantiles 5 25 50 75 95 99: along x', np.percentile(u[:, 0], (5, 25, 50, 75, 95, 99)), 'along y', np.percentile(u[:, 1], (5, 25, 50, 75, 95, 99))); s = np.sort(u[:, 1])[::-1]; print('share of the whole that the top tenth of patches carries, along y', round(float(s[:len(s) // 10].sum() / s.sum()), 2)); print('median by layer, x', np.median(O_[:, 0], 0), 'y', np.median(O_[:, 1], 0)); print('step from row to row, by row in the patch (1 = mean)', np.round(ph / len(u), 2)[1:])
