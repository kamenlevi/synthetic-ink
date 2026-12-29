"""lab fine judge.py: the forced-choice judge for the fine band. Ridge-logistic on jfeat features, places held out (5 folds), shape regressed out on training folds, AUC = chance of picking the right one of two.
judge(FA, FB, placeA, placeB, shapeA, shapeB) -> AUC, 95 % interval (places redrawn), scores."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '2'
import sys, glob, hashlib, warnings, numpy as np; warnings.simplefilter('ignore'); O = 'LABS/fine/out'; HAND = 299
def load(srcs):
    F, P, S = [], [], []
    for s in srcs: z = [np.load(f) for f in sorted(glob.glob(f'{O}/J_{s}_*.npz'))]; ix = np.concatenate([q['idx'] for q in z]); o = np.argsort(ix); assert (ix[o] == np.arange(len(ix))).all(), s; F.append(np.concatenate([q['F'] for q in z])[o]); P.append(np.concatenate([q['place'] for q in z])[o]); S.append(np.concatenate([q['shape'] for q in z])[o])
    return np.concatenate(F), np.concatenate(P), np.concatenate(S)
fold = lambda p, r=0: np.array([int(hashlib.md5(f'{q}FINE{r}'.encode()).hexdigest(), 16) % 5 for q in p])
def auc(a, b): v = np.concatenate([a, b]); r = np.empty(len(v)); o = np.argsort(v, kind='stable'); r[o] = np.arange(1, len(v) + 1); return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
def fitpred(X, y, Xt, lam):
    """ridge on +-1 labels, classes weighted equally (dual form)"""
    w = np.where(y > 0, 1 / (y > 0).sum(), 1 / (y < 0).sum()) * len(y) / 2; m = (w[:, None] * X).sum(0) / w.sum(); s = X.std(0) + 1e-6; A = (X - m) / s; B = (Xt - m) / s; r = np.sqrt(w)[:, None]; Q = A * r; L = lam * X.shape[1]
    if len(Q) > Q.shape[1]: return B @ np.linalg.solve(Q.T @ Q + L * np.eye(Q.shape[1]), Q.T @ (y * r[:, 0]))          # the same ridge, primal form
    return B @ (Q.T @ np.linalg.solve(Q @ Q.T + L * np.eye(len(Q)), y * r[:, 0]))
def judge(FA, FB, pa, pb, sa=None, sb=None, lam=3., reps=1, seed=0, nb=1000):
    sc = np.zeros(len(FA) + len(FB)); X = np.concatenate([FA, FB]).astype(np.float64); X = np.where(np.isfinite(X), X, 0); y = np.r_[np.ones(len(FA)), -np.ones(len(FB))]; p = np.r_[pa, pb]
    if sa is not None: S = np.concatenate([sa, sb]); S = np.c_[np.ones(len(S)), S, S ** 2]
    for r in range(reps):
        f = fold(p, r)
        for k in range(5):
            tr, te = f != k, f == k
            if not te.any(): continue
            if sa is not None: c = np.linalg.lstsq(S[tr], X[tr], rcond=None)[0]; Z = X - S @ c
            else: Z = X
            q = fitpred(Z[tr], y[tr], Z[te], lam); sc[te] += q / q.std()
    a, b = sc[:len(FA)], sc[len(FA):]; u = np.unique(p); g = np.random.default_rng(893000 + seed); ia = [np.flatnonzero(pa == q) for q in u]; ib = [np.flatnonzero(pb == q) for q in u]; B = []
    for _ in range(nb): j = g.integers(0, len(u), len(u)); x, z = np.concatenate([ia[q] for q in j]), np.concatenate([ib[q] for q in j]); B.append(auc(a[x], b[z]))
    return auc(a, b), np.quantile(B, .025), np.quantile(B, .975), a, b
def halves(p, seed): g = np.random.default_rng(894000 + seed); return g.random(len(p)) < .5
if __name__ == '__main__':
    say = lambda t, r: print(f'{t:72s} {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]', flush=True); F, P, S = load(['fA', 'fB']); Fp = load(['pA', 'pB'])[0]
    print('CALIBRATION (faint letters: calibration material only)'); R = []
    for s in range(6): h = halves(P, s); r = judge(F[h, 0], F[~h, 0], P[h], P[~h], S[h], S[~h], nb=300); R.append(r[0]); s < 2 and say(f'real vs real, random halves, draw {s}', r)
    print('  real vs real over 6 draws:', np.round(R, 3), 'mean', round(float(np.mean(R)), 3)); h = halves(P, 0)
    for j, a in ((0, 5), (1, 10)): say(f'real vs OTHER real letters with fine detail +{a} % (unpaired)', judge(F[h, 0], Fp[~h, j], P[h], P[~h], S[h], S[~h])); say(f'real vs THE SAME letters +{a} % (paired places)', judge(F[:, 0], Fp[:, j], P, P, S, S))
    say('bare far1 vs bare far2', judge(F[:, 2], F[:, 3], P, P, S, S)); say('near bare vs far bare', judge(F[:, 1], F[:, 2], P, P, S, S)); say('FAINT letter vs near bare', judge(F[:, 0], F[:, 1], P, P, S, S))
