""""""
import sys, time; s = sys.argv[1]; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; F = 'LABS/fine'
E = [-99, -18, -9, -4, 0, 2, 5, 10, 20, 40]; nb = len(E) - 1; t = lambda q: f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'; mg = np.zeros((128, 128), bool); mg[8:-8, 8:-8] = True
M = dict(np.load(f'{F}/big/FM_clear{s}.npz')); I = np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139') if s == 'S' else np.arange(len(M['sd'])); A = np.load(f'{F}/big/F_clear{s}.npy', mmap_mode='r'); o = np.full((len(I), nb + 2, 2, 17), np.nan, np.float32)
for n, i in enumerate(I):
    X = np.array(A[i, :2]).reshape(2, 17, -1).astype(np.float32); d = M['sd'][i]; ok = mg & ~M['bad'][i]; K = np.stack([((d > E[b]) & (d <= E[b + 1]) & ok).ravel() for b in range(nb)] + [((d <= -2) & ok).ravel(), ((d > 5) & (d <= 20) & ok).ravel()]).astype(np.float32); c = K.sum(1); q = (X @ K.T) / np.maximum(c, 1); q[:, :, c < 60] = np.nan; o[n] = q.transpose(2, 0, 1)
pl = M['place'][I]; D = o[:, :, 0] - o[:, :, 1]; g = (slice(3, 9), slice(4, 8), slice(8, 13)); print(f'== {s}: {len(I)} patches\npx from outline (minus = inside) | patches | grey 3-8 | grey 4-7 | grey 8-12')
for b in range(nb): k = np.isfinite(D[:, b, 0]); BB = R.Boot(pl[k]); print(f'{E[b]} to {E[b + 1]} | {k.sum()} | ' + ' | '.join(t(BB(D[k, b][:, q].mean(-1))) for q in g))
k = np.isfinite(D[:, nb, 0]) & np.isfinite(D[:, nb + 1, 0]); BB = R.Boot(pl[k]); J = D[k, nb] - D[k, nb + 1]; print(f'JUMP ({k.sum()} patches, {len(set(pl[k]))} places) | ' + ' | '.join(t(BB(J[:, q].mean(-1))) for q in g))
for nm, v in (('inside', D[k, nb]), ('ring outside', D[k, nb + 1]), ('JUMP', J)): print(f'per layer, {nm}:', v.mean(0).round(1).tolist())
print('JUMP per layer 2-13:', [t(BB(J[:, y])) for y in range(2, 14)]); pr = o[k, nb + 1, 1].mean(0); print('bare sheet profile', pr.round(0).tolist(), '| correlation over layers with it: inside', round(np.corrcoef(D[k, nb].mean(0), pr)[0, 1], 2), 'ring', round(np.corrcoef(D[k, nb + 1].mean(0), pr)[0, 1], 2), 'jump', round(np.corrcoef(J.mean(0), pr)[0, 1], 2), '| cpu s', round(time.process_time(), 1))
