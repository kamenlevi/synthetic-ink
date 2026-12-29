"""layers.py: were MARK's pieces really changed, and at which layers? And what does ink look like by layer against bare papyrus, on the raw stacks."""
import os, sys; os.environ['OMP_NUM_THREADS'] = '1'; sys.path.insert(0, 'LABS/mark'); sys.dont_write_bytecode = True
import numpy as np, twins as T; M = 'LABS/mark/'; Z = np.load(M + 'CUT_look.npz'); arms = [str(a) for a in Z['arms']]; X, K = Z['X'], Z['M'][:, 0] > 0; P = np.load(M + 'CARD_look.npz')['p']; n = len(X); J = arms.index
def prof(a, b):
    o = np.zeros((n, 16)); c = np.zeros((n, 16))
    for i in range(n): m = T.edt(K[i]) > 2; A, B = X[i, J(a)].astype(float)[:, m], X[i, J(b)].astype(float)[:, m]; o[i] = np.abs(A - B).mean(1); c[i] = [np.corrcoef(p, q)[0, 1] if p.std() > 0 and q.std() > 0 else np.nan for p, q in zip(A, B)]
    return o.mean(0).round(1), np.nanmean(c, 0).round(2)
for a, b in (('real', 'out'), ('bare', 'I'), ('bare', 'B')): d, c = prof(a, b); print(a, 'against', b, '| mean change by layer', d, '| likeness', c)
f = np.array([np.median(T.face(X[i, 0])[0][K[i]]) for i in range(n)]); fb = np.array([np.median(T.face(X[i, 1])[0][K[i]]) for i in range(n)]); print('face layer, ink: tenths', np.percentile(f, (10, 50, 90)).round(1), 'bare', np.percentile(fb, (10, 50, 90)).round(1))
g = [np.array([X[i, j][:, T.edt(K[i]) > 2].astype(float).mean(1) for i in range(n)]) for j in (0, 1)]; print('mean grey by layer, ink ', g[0].mean(0).round(0)); print('mean grey by layer, bare', g[1].mean(0).round(0)); d = g[0] - g[1]; print('ink less bare', d.mean(0).round(1), 'error', (d.std(0) / n ** .5).round(1))
m = lambda j: np.array([P[i, j][(T.edt(K[i]) > 2)[16:112, 16:112]].mean() for i in range(n)]); r, o = m(0) - m(1), m(J('out')) - m(1); print('answers over bare: real %.2f, skin taken out %.2f; likeness over places %.2f' % (r.mean(), o.mean(), np.corrcoef(r, o)[0, 1])); w = [T.edt(q).max() for q in K]; big = np.array(w) > np.median(w); print('wide strokes: real %.2f, out %.2f | narrow: real %.2f, out %.2f' % (r[big].mean(), o[big].mean(), r[~big].mean(), o[~big].mean()))
