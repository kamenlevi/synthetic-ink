"""is the cut really the cheapest? against scipy's maximum flow, on 40 made-up overlaps"""
import mill as M, numpy as np; from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import maximum_flow
D = M.D; g = np.random.default_rng(1); bad = 0
for t in range(40):
    c = np.abs(M.blur(g.standard_normal((D, D)).astype(np.float32), 1.5)) * 4; o = np.zeros((D, D), bool); a = o.copy(); k = int(g.integers(12, 30)); o[:, :k + 8] = 1; a[:, k:] = 1; o &= M.blur(g.standard_normal((D, D)).astype(np.float32), 3.) > -.2; a &= M.blur(g.standard_normal((D, D)).astype(np.float32), 3.) > -.2; s = np.zeros((D, D), np.uint8); c = c * (o & a); M.LIB.cut_test(M.ptr(np.ascontiguousarray(c, np.float32)), M.ptr(o.astype(np.uint8)), M.ptr(a.astype(np.uint8)), M.ptr(s)); b = o & a; f = c.astype(np.float32).astype(float).ravel(); I, J, V = [], [], []; S, T = D * D, D * D + 1; cost = 0; new = (s > 0) | (a & ~o); any_ = o | a
    for y in range(D):
        for x in range(D):
            for v, u in ((y + 1, x), (y, x + 1)):
                if v == D or u == D or not any_[y, x] or not any_[v, u] or not (b[y, x] or b[v, u]): continue
                p, q = y * D + x, v * D + u; w = round((f[p] ** 2 + f[q] ** 2 + 1 + (0 if b[y, x] and b[v, u] else 1000)) * 1024); I += [p, q]; J += [q, p]; V += [w, w]; cost += w * (new[y, x] != new[v, u])
    for p in np.flatnonzero((o & ~a).ravel()): I.append(S); J.append(p); V.append(2 ** 29)
    for p in np.flatnonzero((a & ~o).ravel()): I.append(p); J.append(T); V.append(2 ** 29)
    m = maximum_flow(csr_matrix((np.array(V, np.int32), (I, J)), shape=(S + 2, S + 2)), S, T).flow_value; bad += abs(m - cost) > 1e-4 * m + 2000
    if t < 4: print('cheapest by scipy', m, 'mine', cost)
print('FAIL' if bad else 'PASS', f'{40 - bad} of 40 cuts are the cheapest')
