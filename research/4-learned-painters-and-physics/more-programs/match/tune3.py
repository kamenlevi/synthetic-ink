""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint3 as P
s = sys.argv[1]; S = Side(s); D = json.load(open(f'{HERE}/out/D2d_{s}.json'))[s]['all']; I = np.random.default_rng([900040, ord(s)]).permutation(S.n)[:50]; r = slice(8, 13)
def st(x, m, W, sdm):
    f = x[..., r] - P.G(x[..., r].copy(), 2.); c = f[m]; q = c - c.mean(0); s2 = (q * q).mean(0); k = np.log((q ** 4).mean(0) / s2 ** 2); a = np.percentile(c, [1, 50, 99], axis=0); rm = np.sqrt((c * c).mean(0)); M = m[..., None].astype(np.float32); e = (P.G(f * f * M, 3.) / W[..., None])[m]; gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)[m], cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)[m]; A, B, C = (gx * gx).mean(0), (gy * gy).mean(0), (gx * gy).mean(0)
    return np.array([.5 * np.log((c * c).mean()), k.mean(), ((a[1] - a[0]) / rm).mean(), ((a[2] - a[1]) / rm).mean(), (e.std(0) / e.mean(0)).mean(), (np.hypot(A - B, 2 * C) / (A + B)).mean()])
SET = [dict(), dict(p=1.), dict(p=1., cd=2.), dict(p=1., cd=1.2), dict(p=1.5, cd=1.5), dict(p=1., cd=2., q=1.), dict(p=1., cd=1.5, cb=3.)]; O = np.zeros((len(I), len(SET) + 2, 6))
for n, i in enumerate(I):
    X = S.x(i); m = core(S.sd[i]); W = P.G(m.astype(np.float32), 3.) + 1e-6; x = np.moveaxis(X[1], 0, -1).astype(np.float32); O[n, 0], O[n, 1] = st(x, m, W, None), st(np.moveaxis(X[0], 0, -1).astype(np.float32), m, W, None)
    for j, N in enumerate(SET): O[n, j + 2] = st(np.clip(np.rint(x + P.change(x, S.sd[i], D, N)), 0, 255), m, W, None)
print(s, 'columns: FINE, log kurtosis, dark tail, bright tail, patchiness, coherence\nreal (these 50)', (O[:, 1] - O[:, 0]).mean(0).round(3)); [print(str(N), (O[:, j + 2] - O[:, 0]).mean(0).round(3)) for j, N in enumerate(SET)]
