"""
Fine = picture minus its blur of 1 px; coarse = blur 1.5 minus blur 6 px. Seven numbers a layer inside the stroke:
 follow   does the fine detail's direction agree with the coarse pattern's (1 = always, 0 = by chance)
 order    is the fine detail lined up with itself over about 8 px
 stack    does its direction agree with the next layer's
 sit      does the fine detail sit on the coarse pattern's edges and ridges (correlation with its curvature)
 spiky    kurtosis; patchy  is the fine detail strong where the coarse one is; share  fine strength over coarse strength
CONTROLS, both without ink and both called ink by readers 511-513: 'shuffled' = the near bare spot in 8 px blocks laid anew; 'swapped' = far spot's fine detail on the near spot's coarse pattern. If the numbers can't tell these from bare papyrus, they say nothing about ink"""
import sys, time; s = sys.argv[1]; sys.argv = ['x']; H3 = 'LABS/learned3'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code'); from base import *; import wide
S = Side(s); P = wide.paper(s); c = slice(16, 112); NAMES = ('follow', 'order', 'stack', 'sit', 'spiky', 'patchy', 'share'); ARMS = ('real', 'near', 'far1', 'far2', 'paint v9', 'shuffled', 'swapped'); t0 = time.time()
B = lambda y, g: cv2.GaussianBlur(y, (0, 0), g); fine = lambda y: y - B(y, 1.); coarse = lambda y: B(y, 1.5) - B(y, 6.)
def grad(b): gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3); return gx * gx - gy * gy, 2 * gx * gy
def corr(a, b): a, b = a - a.mean(0), b - b.mean(0); return (a * b).mean(0) / np.sqrt((a * a).mean(0) * (b * b).mean(0) + 1e-6)
def f(y, m):
    """y (96, 96, 17) -> (7, 17)"""
    F, C = fine(y), coarse(y); a, b = grad(F); p, q = grad(C); ea, ep = np.sqrt(a * a + b * b), np.sqrt(p * p + q * q); follow = (a * p + b * q)[m].mean(0) / ((ea * ep)[m].mean(0) + 1e-3); A, D, W = B(a, 4.), B(b, 4.), B(ea, 4.); order = np.sqrt(A * A + D * D)[m].mean(0) / (W[m].mean(0) + 1e-3); st = (a[..., 1:] * a[..., :-1] + b[..., 1:] * b[..., :-1])[m].mean(0) / ((ea[..., 1:] * ea[..., :-1])[m].mean(0) + 1e-3); v = F[m] - F[m].mean(0); s2 = (v * v).mean(0) + 1e-3
    return np.stack([follow, order, np.append(st, st[-1]), corr(F[m], cv2.Laplacian(C, cv2.CV_32F, ksize=3)[m]), np.log((v ** 4).mean(0) / s2 ** 2), corr(np.log(B(F * F, 3.) + 1)[m], np.log(B(C * C, 3.) + 1)[m]), .5 * np.log(s2 / (C[m].var(0) + 1e-3))])
def shuffled(y, g): n = 12; b = y.reshape(n, 8, n, 8, 17).swapaxes(1, 2).reshape(n * n, 8, 8, 17); return np.ascontiguousarray(b[g.permutation(n * n)].reshape(n, n, 8, 8, 17).swapaxes(1, 2).reshape(96, 96, 17))
O = []
for i in range(S.n):
    X = S.x(i); m = core(S.sd[i])[c, c]; q = [np.ascontiguousarray(np.moveaxis(a[:, c, c], 0, -1)).astype(np.float32) for a in (X[0], X[1], X[2], X[3], P[i])]; q += [shuffled(q[1], np.random.default_rng([921000, i])), B(q[1], 1.) + fine(q[2])]; O.append([f(y, m) for y in q])
O = np.array(O, np.float32); pl = S.place; np.savez(f'{H3}/big/FB_{s}.npz', f=O, place=pl); import grain as Q; boot = Q.mine('judge').boot; J2 = Q.mine('judge2'); X = J2.prep(O.reshape(S.n, len(ARMS), -1)); print(f'side {s}: {S.n} letters, {time.time() - t0:.0f} s')
for a, b in ((5, 1), (6, 1), (0, 1), (4, 1), (4, 0), (2, 3)): print(f'   all 119 numbers: {ARMS[a]:9s} against {ARMS[b]:5s} %.3f [%.3f, %.3f]' % boot(J2.judge(X[:, b], X[:, a], pl)[0], pl), {5: '(control: must be told apart)', 6: '(control: must be told apart)', 2: '(control: must not)'}.get(a, ''))
u, ix = np.unique(pl, return_inverse=True); se = lambda d: np.stack([d[ix == k].mean(0) for k in range(len(u))]).std(0) / len(u) ** .5; g = lambda v: ' '.join('%+5.1f' % x for x in v)
for k, n in enumerate(NAMES):
    print(f' {n}: bare papyrus, layers 0-16 ', ' '.join('%5.2f' % x for x in O[:, 1, k].mean(0)))
    for a in (0, 4, 5, 6): d = O[:, a, k] - O[:, 1, k]; print(f'    {ARMS[a]:9s} minus near, in errors  {g(d.mean(0) / se(d))}')
