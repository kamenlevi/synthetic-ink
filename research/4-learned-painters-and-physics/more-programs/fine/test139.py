""""""
import sys, hashlib; tab, pre = sys.argv[1:3]; sys.argv = ['x']; sys.path[:0] = ['LABS/fine/code', 'LABS/match', 'LABS/match/code']; import numpy as np, read_clear as R, clearink as I, cpaint as P; from meas import G; F = 'LABS/fine'; md = hashlib.md5(open(tab, 'rb').read()).hexdigest()
M = dict(np.load(f'{F}/big/FM_clearS.npz')); J = np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139'); A = np.load(f'{F}/big/F_clearS.npy', mmap_mode='r'); Y = []
for i in J: b = np.array(A[i, 1]); sd = M['sd'][i]; w = P.weight(sd) * (sd < 11); Y.append(np.clip(np.rint(b + I.paint(b, sd <= 0, w, 8, 1., 895000 + int(i), tab, md)), 0, 255).astype(np.uint8))
Y = np.stack(Y); np.savez(f'{pre}.npz', idx=J, X=Y); E = [-99, -18, -9, -4, 0]; o = np.full((len(J), 4, 3, 2, 17), np.nan); mg = np.zeros((128, 128), bool); mg[8:-8, 8:-8] = True; W = [P.weight(M['sd'][i]) for i in J[:40]]
for n, i in enumerate(J):
    d = M['sd'][i]
    for a, v in enumerate((A[i, 0], A[i, 1], Y[n])):
        x = np.moveaxis(np.array(v), 0, -1).astype(np.float32); f = (x - G(x, 2.)) ** 2
        for b in range(4):
            k = (d > E[b]) & (d <= E[b + 1]) & mg
            if k.sum() >= 60: o[n, b, a] = x[k].mean(0), f[k].mean(0)
t = lambda q: f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'; pl = M['place'][J]; print(tab, md, len(J), 'patches', len(set(pl)), 'places'); print('px from outline | grey 4-7 real | paint | real - paint || FINE 4-7 real | paint || FINE 8-12 real | paint')
for b in range(4):
    k = np.isfinite(o[:, b, 0, 0, 0]); B = R.Boot(pl[k]); g = lambda a: o[k, b, a, 0, 4:8].mean(-1); fi = lambda a, q: .5 * np.log(o[k, b, a, 1, q].mean(-1) / o[k, b, 1, 1, q].mean(-1)); print(f'{E[b]} to {E[b + 1]} | {t(B(g(0) - g(1)))} | {t(B(g(2) - g(1)))} | {t(B(g(0) - g(2)))} || ' + ' || '.join(f'{t(B(fi(0, q)))} | {t(B(fi(2, q)))}' for q in (slice(4, 8), slice(8, 13))))
