"""ntfast.py count: ntcount3.py as passed (untouched), only its arithmetic quicker: products in single precision and by their lower half, and the same rule without the division by the spreads:
(C / (s s') + LAM) y = d / s, w = y / s   is the same as   (C + LAM s^2) w = d.   Same draws, same arms, same words. test5.py shows how equal"""
import sys; sys.path.insert(0, 'LABS/ownink'); import ntcount3 as C, numpy as np; from scipy.linalg.blas import ssyrk, ssyr, saxpy; from scipy.linalg.lapack import spotrf, spotrs
def half(Z): return ssyrk(1., np.asfortranarray(Z.T, np.float32), trans=0, lower=1) if len(Z) else np.zeros((Z.shape[1],) * 2, np.float32, order='F')
L = lambda q: q if isinstance(q, list) else [(1., q)]
def times(t, w): return {c: (w * t[c][0], w * t[c][1], [(w * v, q) for v, q in L(t[c][2])]) for c in (1, 0)}
def one(q):
    if len(q) == 1 and q[0][0] == 1.: return q
    a = np.zeros(q[0][1].shape, np.float32, order='F'); [saxpy(x.ravel(order='K'), a.ravel(order='K'), a=v) for v, x in q]; return [(1., a)]
def add(*T): t = {c: (sum(x[c][0] for x in T), sum(x[c][1] for x in T), [p for x in T for p in L(x[c][2])]) for c in (1, 0)}; return {c: (n, s, one(q) if len(q) > 3 else q) for c, (n, s, q) in t.items()}
def solve(t):
    (na, sa, A), (nb, sb, B) = t[1], t[0]; A, B = L(A), L(B); n = na + nb; m = (sa + sb) / n; dg = sum(v * np.diagonal(q).astype(np.float64) for v, q in A + B); s = np.sqrt(np.maximum(dg / n - m * m, 0)) + 1e-6; ma, mb = sa / na, sb / nb; a, b = .5 / (na - 1), .5 / (nb - 1); G = np.zeros((len(s),) * 2, np.float32, order='F'); g = G.ravel(order='K'); [saxpy(q.ravel(order='K'), g, a=k * v) for k, P in ((a, A), (b, B)) for v, q in P]
    G = ssyr(-a * na, ma.astype(np.float32), lower=1, a=G, overwrite_a=1); G = ssyr(-b * nb, mb.astype(np.float32), lower=1, a=G, overwrite_a=1); G[np.diag_indices(len(s))] += (C.LAM * s * s).astype(np.float32); c, i = spotrf(G, lower=1, overwrite_a=1, clean=0); assert i == 0, 'not positive'; x, i = spotrs(c, (ma - mb).astype(np.float32), lower=1); return x.astype(np.float64)
OLD = C.half, C.times, C.add, C.solve
def on(): C.half, C.times, C.add, C.solve = half, times, add, solve
def off(): C.half, C.times, C.add, C.solve = OLD
if __name__ == '__main__': on(); C.count()
