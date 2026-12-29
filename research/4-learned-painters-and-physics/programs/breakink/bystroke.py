"""bystroke.py NAME SIDE SEED (lab breakink): OWNINK's look, PHerc 0139 only. yard.py draws PAIRS again for its errors; 75 pairs come from fewer strokes. The same two numbers with whole strokes (and whole windows) drawn again. Nothing is read anew."""
import os, sys, json, time; t = time.time(); H = os.path.dirname(os.path.abspath(__file__)); os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True; sys.path.insert(0, H + '/src_ownink'); import numpy as np; import own as O; from scipy import ndimage as nd
name, side, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); D = 'DISK/Prizes/OWNINK/look'; W = 1024; A = np.load(f'{D}/{name}_a.npz')['p']; z = np.load(f'{D}/{name}_m.npz'); K, C, U, B = (z[k] for k in 'KCUB'); n = len(K); nb = int(z['bank']); J = json.load(open(H + '/src_ownink/sides.json'))[side]['bank']; k0 = 7 * seed % len(J); bank = (J[k0:] + J[:k0])[:nb]
home = np.full((nb, W, W), np.nan, np.float32)
for (w, y, x), a in zip(z['H'], A[3 * n:]): home[w, y + 16:y + 112, x + 16:x + 112] = a
A = A[:3 * n].reshape(n, 3, 96, 96); lab = {}; sid = []
for i in range(n):
    u = U[i][K[i]]; u = u[u >= 0]; w, c = np.unique(u // W ** 2, return_counts=True); w = int(w[c.argmax()])
    if w not in lab: p, j = bank[w]; b = np.array(np.load(f'{O.L}/{p}_b.npy', mmap_mode='r')[j]); lab[w] = nd.label(b == 1)[0]
    q = u[u // W ** 2 == w] % W ** 2; l = lab[w].ravel()[q]; sid.append((w, int(np.bincount(l).argmax())))
h = np.where(K, home.reshape(-1)[np.maximum(U, 0)], 0); K = K & ~np.isnan(h); h = np.where(K, h, 0); s = lambda k, m: (A[:, k] * m).sum((1, 2)); a, b, c, d, u = s(0, K), h.sum((1, 2)), s(1, C), s(2, C), C.sum((1, 2)); w = np.array([q[0] for q in sid]); g = np.array([q[0] * 10000 + q[1] for q in sid]); r = np.random.default_rng(0)
print(name, n, 'pairs from', len(np.unique(g)), 'strokes in', len(np.unique(w)), 'windows; most from one stroke', np.unique(g, return_counts=True)[1].max(), f'| SEEN {a.sum() / b.sum():.3f} TWIN {(c - d).sum() / u.sum():+.4f}')
for nm, key in (('pairs', np.arange(n)), ('strokes', g), ('windows', w)):
    I = [np.flatnonzero(key == k) for k in np.unique(key)]; ix = [np.concatenate([I[k] for k in r.integers(len(I), size=len(I))]) for _ in range(1500)]; f = lambda v: '[%.3f, %.3f]' % tuple(np.percentile(v, (2.5, 97.5))); print(f'   drawn by {nm:8s} SEEN {f([a[i].sum() / b[i].sum() for i in ix])} TWIN {f([(c - d)[i].sum() / u[i].sum() for i in ix])}')
m, e = a / K.sum((1, 2)), b / K.sum((1, 2)); q = (10, 25, 50, 75, 90); print('   answer a pair, 10 25 50 75 90 %: made', np.percentile(m, q).round(2), 'home', np.percentile(e, q).round(2), f'| floor on bare ground {d.sum() / u.sum():.3f}: above the floor made keeps {(a.sum() / K.sum() - d.sum() / u.sum()) / (b.sum() / K.sum() - d.sum() / u.sum()):.3f}; {time.time() - t:.0f} s')
