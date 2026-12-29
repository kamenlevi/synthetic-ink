"""lab learned3 lines.py: polarity. Bare papyrus may show bright fibres on dark, ink dark cracks between bright plates (or the reverse); strength, links and averages can't see that, because they are the same for a picture and its negative. After lab seen's round 1: version 9 taken away 10 times turns the fine pattern into its negative, and readers see that as half a real letter.
"""
import sys, time; s = sys.argv[1]; sys.argv = ['x']; H3 = 'LABS/learned3'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code'); from base import *; import wide
S = Side(s); P = wide.paper(s); c = slice(16, 112); SG = (1., 1.6, 2.6, 4.); O = []; t = time.time(); DX = np.array([[1., -2, 1]], np.float32)
def f(y, m):
    """y (96, 96, 17)"""
    o = []
    for g in SG:
        b = cv2.GaussianBlur(y, (0, 0), g); b = b - cv2.GaussianBlur(b, (0, 0), 3 * g); xx = cv2.filter2D(b, -1, DX); yy = cv2.filter2D(b, -1, DX.T); xy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3) / 4; q = np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2); hi, lo = ((xx + yy) / 2 + q)[m], ((xx + yy) / 2 - q)[m]; r = np.sqrt((hi ** 2).mean(0) + (lo ** 2).mean(0)) + 1e-3; v = b[m]; v = v - v.mean(0); o += [np.maximum(-lo, 0).mean(0) / r, np.maximum(hi, 0).mean(0) / r, (v ** 3).mean(0) / ((v ** 2).mean(0) + 1e-3) ** 1.5]
    return np.stack(o)
for i in range(S.n): X = S.x(i); m = core(S.sd[i])[c, c]; O.append([f(np.ascontiguousarray(np.moveaxis(a[:, c, c], 0, -1)).astype(np.float32), m) for a in (X[0], X[1], X[2], X[3], P[i])])
O = np.array(O, np.float32); pl = S.place; np.savez(f'{H3}/big/LN_{s}.npz', f=O, place=pl); print(f'side {s}: {S.n} letters, {time.time() - t:.0f} s'); import grain as Q; boot = Q.mine('judge').boot; J2 = Q.mine('judge2'); X = J2.prep(O.reshape(S.n, 5, -1))
for a, b, n in ((1, 0, 'REAL against near bare'), (4, 0, 'REAL against version 9'), (1, 4, 'version 9 against near bare'), (2, 3, 'control: far against far')): print(f'   204 polarity numbers: {n:28s} %.3f [%.3f, %.3f]' % boot(J2.judge(X[:, a], X[:, b], pl)[0], pl))
u, ix = np.unique(pl, return_inverse=True); se = lambda d: np.stack([d[ix == k].mean(0) for k in range(len(u))]).std(0) / len(u) ** .5; g = lambda v: ' '.join('%+5.1f' % x for x in v)
for j, sg in enumerate(SG):
    for k, n in enumerate(('bright lines', 'dark lines', 'skew')): d = O[:, 0, 3 * j + k] - O[:, 1, 3 * j + k]; e = O[:, 4, 3 * j + k] - O[:, 1, 3 * j + k]; print(f'  px {sg} {n:12s} (real - bare) / error, layers 0-16 {g(d.mean(0) / se(d))} | paint {g(e.mean(0) / se(d))}')
