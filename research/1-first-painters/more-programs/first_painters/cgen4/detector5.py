"""cgen v5, check A: the detector and its real controls (the judge the test rulesa, 2b). FROZEN by md5 before v5 trains. No generator, no judge.
Statistics: the 17 of check5.measure, whose text is check.py 6d46c10a's (asserted by test_v5.py), log for sd, bands and ring gradient. Model: ridge logistic regression, penalty 3.0 on standardised statistics, Newton with step halving. Folds: leave one surface component (>= 1 %,
chained) of the blank spot out. CI: 1,000 bootstrap draws of components, seed 0, percentiles 2.5 / 97.5. No other random choice.
Versions of one spot, all against the untouched spot: 'paste' = the voxels of another blank spot of the same window inside M; 'ptaper' = the same, mixed in over the outer 4 px with constant variance; 'other' = that other spot untouched, in its own surroundings
(real vs real: what the detector says about papyrus that nobody changed); 'blank0' = painted blank.
Bars: paste CI low > .90 and ptaper CI low > .80, per model and pooled, else A is UNINFORMATIVE. Veto, POOLED only: blank0 CI low <= .50 and point <= .55."""
import numpy as np, cv2
SC = ['mean', 'sd', 'q1', 'q99', 'q999', 'band0.5-1', 'band1-2', 'band2-4', 'band4-8', 'ring_grad', 'ring_band.5-1', 'ring_band1-2', 'ring_in_band.5-1', 'ring_in_band1-2', 'empty_bins', 'zero', 'sat']; LOG = [i for i, s in enumerate(SC) if 'band' in s or s in ('sd', 'ring_grad')]; PEN = 3.0; BAR = dict(paste=.90, ptaper=.80)
def auc(a, b):
    from scipy.stats import rankdata
    q = rankdata(np.r_[a, b]); return float((q[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b))
def feats(a): a = np.array(a, float); a[:, LOG] = np.log(a[:, LOG] + 1e-6); return a
def logit(X, y, lam=PEN):
    A = np.c_[X, np.ones(len(X))]; R = np.r_[np.full(X.shape[1], lam), 1e-6]; w = np.zeros(A.shape[1]); L = lambda w: np.logaddexp(0, -(2 * y - 1) * (A @ w)).sum() + .5 * (R * w * w).sum()
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30))); d = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.diag(R), A.T @ (y - p) - R * w); s = 1.
        while s > 1e-4 and L(w + s * d) > L(w): s /= 2
        w = w + s * d
        if np.abs(s * d).max() < 1e-6: break
    return w
def detect(a, b, g, nb=1000):
    """a = changed, b = untouched (n, 17) statistics of the same spots, g = component of the spot -> [AUC, lo, hi]; a spot is never scored by a model that saw its component"""
    A, B = feats(a), feats(b); g = np.asarray(g); u = np.unique(g); sa, sb = np.zeros(len(g)), np.zeros(len(g))
    if len(u) < 3: return [None] * 3
    for q in u: t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
    by = [np.flatnonzero(g == q) for q in u]; rg = np.random.default_rng(0); bt = [auc(sa[k], sb[k]) for k in (np.concatenate([by[q] for q in rg.integers(0, len(u), len(u))]) for _ in range(nb))]; return [auc(sa, sb), *map(float, np.percentile(bt, [2.5, 97.5]))]
def controls(own, oth, M):
    """own, oth (17,H,W) uint8 = the spot and another blank spot of the same window -> paste, ptaper"""
    p = own.copy(); p[:, M] = oth[:, M]; m1, m2 = (q[:, M].mean(1)[:, None, None] for q in (own.astype(float), oth.astype(float))); a = np.clip(cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5) / 5, 0, 1)
    v = np.sqrt(1 - a) * (own - m1) + np.sqrt(a) * (oth - m2) + (1 - a) * m1 + a * m2; q = own.copy(); q[:, M] = np.clip(np.round(v), 0, 255).astype(np.uint8)[:, M]; return p, q
def table(sc, V, st, g, bins, painted=True, nb=1000):
    """sc (n, versions, 17), V = version -> column"""
    o = {}
    for b in (*bins, 'all'):
        k = np.arange(len(st)) if b == 'all' else np.flatnonzero(st == b); o[b] = dict(n=len(k), G=len(set(g[k])), **{v: detect(sc[k, V[v]], sc[k, V['blank']], g[k], nb) if len(k) else [None] * 3 for v in ('other', 'paste', 'ptaper') + (('blank0',) if painted else ())})
    return o
