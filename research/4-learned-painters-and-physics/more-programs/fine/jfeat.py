"""lab fine jfeat.py: features of the FINE band only (x - G2) for the forced-choice judge. Each layer is divided by the fine rms of the bare ring of the SAME crop (11-24 px outside), so overall contrast of the place drops out.
"""
import sys; sys.path[:0] = ['LABS/fine/code', 'LABS/learned/code']
from meas import *; from prep import sdist
g0 = np.random.default_rng(892000); NF = 160
FL = []          # random filters: 5 x 5 px, 3 neighbouring layers, zero mean, unit norm; a fixed first layer
for _ in range(NF): k = g0.standard_normal((3, 5, 5)) * (g0.random((3, 1, 1)) < .7); k = k if k.any() else g0.standard_normal((3, 5, 5)); k -= k.mean(); FL.append((int(g0.integers(3, 13)), (k / np.linalg.norm(k)).astype(np.float32)))
def feats(v, K, sd, bad):
    x = np.moveaxis(v, 0, -1).astype(np.float32); f = x - G(x, 2.); ring = (sd > 11) & (sd <= 24) & ~bad; ring = ring if ring.sum() > 100 else (sd > 5) & ~bad; f = f / np.sqrt((f[ring] ** 2).mean(0) + 1e-3); m = sd <= 0; o = []
    g = [f] + [G(f, s) for s in (.7, 1., 1.4)]; bs = [g[0] - g[1], g[1] - g[2], g[2] - g[3], g[3]]
    for b in bs: o.append(.5 * np.log((b[m] ** 2).mean(0) + 1e-6))
    c = f[m]; q = c - c.mean(0); s = q.std(0) + 1e-6; z = q / s; r = z.T @ z / len(z); o += [np.clip((z ** 3).mean(0), -3, 3), np.log((z ** 4).mean(0))] + [np.array([r[l, l - L] for l in range(L, 17)]) for L in (1, 2, 4)]
    a, b = (cv2.filter2D(f, -1, np.array(k, np.float32)) for k in ([[-.5, 0, .5]], [[-.5], [0], [.5]])); A, B, Cc = (a[m] ** 2).mean(0), (b[m] ** 2).mean(0), (a[m] * b[m]).mean(0); o += [(A - B) / (A + B), 2 * Cc / (A + B), np.log(A + B) - 2 * np.log(s)]
    for lo, hi in ((-99, -4), (-4, -2), (-2, 0), (0, 2), (2, 5)):
        w = (sd > lo) & (sd <= hi) & ((sd <= 0) | ~bad); o.append(f[w].mean(0) if w.sum() > 15 else np.zeros(17))
    e = (sd > -2) & (sd <= 2) & ~bad; o.append(.5 * np.log((f[e] ** 2).mean(0) + 1e-6) - o[0] * 0 - .5 * np.log((c ** 2).mean(0) + 1e-6)); t = []
    for l, k in FL: y = sum(cv2.filter2D(f[..., l + j], -1, k[j]) for j in range(3))[m]; t += [.5 * np.log((y ** 2).mean() + 1e-6), float((y > .5).mean() - (y < -.5).mean())]
    return np.concatenate(o + [np.array(t)]).astype(np.float32)
def plant(v, sd, a):
    x = np.moveaxis(v, 0, -1).astype(np.float32); w = np.clip((3 - sd) / 3, 0, 1)[..., None]; return np.moveaxis(np.clip(np.round(x + a * w * (x - G(x, 2.))), 0, 255).astype(np.uint8), -1, 0)
def source(s):
    R = 'LABS/'
    if s[0] in 'fpc':
        nm = ('clear' if s[0] == 'c' else '') + s[1]; M = np.load(f'{R}/fine/big/FM_{nm}.npz'); fn = f'{R}/fine/big/F_{nm}.npy'; A = np.load(fn, mmap_mode='r'); off, sh = A.offset, A.shape[1:]; sz = int(np.prod(sh)); K, O = M['K'], M['other']; X = lambda i: np.fromfile(fn, np.uint8, sz, offset=off + i * sz).reshape(sh)
        bad = lambda i, j: O[i] if j == 0 else M_h[i, j]; M_h = M['hide']
        return (X if s[0] != 'p' else (lambda i: (lambda v, d: np.stack([plant(v, d, .05), plant(v, d, .10)]))(X(i)[0], sdist(K[i])))), K, (bad if s[0] != 'p' else lambda i, j: O[i]), M['place']
    if s.startswith('d4'): z = np.load(f'{R}/loop_r4/out/T0PRE_r4parent_{s[2]}.npz'); P, K, O = z['X'], z['K'], z['other']; H = np.load(f'{R}/fine/big/HOST_{s[2]}.npz')['H']; return (lambda i: np.stack([P[i], H[i]])), K, (lambda i, j: O[i]), z['place']
    if s == 'yB': Y = np.load(f'{R}/learned/big/Y_B.npy', mmap_mode='r'); M = np.load(f'{R}/learned/big/M_B.npz'); pk = np.sort(np.random.default_rng(850500).permutation(len(M['place']))[:400]); K = M['K'][pk]; h = M['hide'][pk]; return (lambda i: np.array(Y[i, :5])), K, (lambda i, j: h[i, 0] & ~K[i] if j == 0 else h[i, 1 if j in (1, 3, 4) else 2]), M['place'][pk]
if __name__ == '__main__':
    s, w, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); X, K, bad, place = source(s); I = np.arange(len(K))[w::nw]; F = []
    for i in I: d = sdist(K[i]); F.append([feats(v, K[i], d, bad(i, j)) for j, v in enumerate(X(i))])
    sh = np.array([[np.log(K[i].sum()), np.log(((sdist(K[i]) >= -1.01) & K[i]).sum()), -sdist(K[i]).min()] for i in I]); np.savez(f'LABS/fine/out/J_{s}_{w}.npz', F=np.array(F), idx=I, place=place[I], shape=sh); print(s, w, len(I), np.array(F).shape)
