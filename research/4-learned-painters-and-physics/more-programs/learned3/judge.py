"""lab learned3 judge.py: can a judge that never saw a place tell real clear letters from lab match's paint? No reader score. Arms of the ruler files: 0 real, 1 near bare (the paint's host), 2, 3 far bare, 4 paint.
Judge = ridge-penalised linear rule on per-patch measures, 10 folds by place, averaged over 5 fold draws (k 911000); penalty picked inside each training part. Score = AUC on left-out places; interval: places redrawn 1 000 x.
Two measure sets: 'rows' = lab fine's 140 rows; 'all' = rows + every layer's mean, FINE, MID, 8 bands, links (about 900), plus squares of the rows (so a difference in SPREAD can be seen too).
"""
import sys, glob, os, warnings, numpy as np; warnings.simplefilter('ignore'); PX = sys.argv[1]; CX = sys.argv[2] if len(sys.argv) > 2 else None; sys.argv = sys.argv[:1]; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R
def rank(v): u, ix, c = np.unique(v, return_inverse=True, return_counts=True); e = np.cumsum(c); return (e - (c - 1) / 2)[ix]
def auc(s, y, w=None):
    if w is None: r = rank(s); n1 = y.sum(); return (r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    o = np.argsort(s, kind='stable'); s, y, w = s[o], y[o], w[:, o]; neg = np.cumsum(w * (y == 0), 1); return (w * (y == 1) * (neg - .5 * w * (y == 0))).sum(1) / ((w * (y == 1)).sum(1) * (w * (y == 0)).sum(1))
LAM = [.03, .1, .3, 1, 3, 10]
def fit(X, y, lams):          # dual ridge, X (n, p) standardised
    K = X @ X.T / X.shape[1]; e, U = np.linalg.eigh(K); c = U.T @ (y - y.mean()); return [X.T @ (U @ (c / (np.maximum(e, 0) + l))) / X.shape[1] for l in lams]
def judge(F0, F1, place, reps=5):
    """F0, F1 (n, p): the two arms on the same n outlines. -> per-patch scores (n, 2)"""
    n = len(place); X = np.concatenate([F0, F1]); y = np.r_[np.zeros(n), np.ones(n)]; pl = np.r_[place, place]; u = np.unique(place); out = np.zeros(2 * n)
    for r in range(reps):
        g = np.random.default_rng([911000, r]); fold = dict(zip(u, g.permutation(len(u)) % 10)); f = np.array([fold[p] for p in pl])
        for k in range(10):
            tr = f != k; m, s = np.median(X[tr], 0), X[tr].std(0) + 1e-6; Z = np.clip((X - m) / s, -4, 4); inn = tr & (f == (k + 1) % 10); t2 = tr & ~inn; W = fit(Z[t2], y[t2], LAM); b = int(np.argmax([auc(Z[inn] @ w, y[inn]) for w in W])); w = fit(Z[tr], y[tr], [LAM[b]])[0]; q = Z[~tr] @ w; out[~tr] += q / (Z[tr] @ w).std() / reps
    return out.reshape(2, n).T
def boot(S, place, B=1000):
    u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(911500); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(B)]).astype(float); s = S.T.ravel(); y = np.r_[np.zeros(len(S)), np.ones(len(S))]; b = auc(s, y, np.concatenate([W, W], 1)); return auc(s, y), *np.quantile(b, [.025, .975])
def feats(Z):
    P = R.props(Z); A = Z['fine'].shape[1]; rows = [v for v in P.values() if np.isfinite(v).all()]; rows = np.stack(rows, -1); lg = lambda a: .5 * np.log(np.maximum(a, 1e-3)); n = rows.shape[0]
    d = np.sqrt(np.einsum('nakk->nak', Z['cov'])); r = Z['cov'] / (d[..., None] * d[..., None, :]); dm = np.sqrt(np.einsum('nakk->nak', Z['covm'])); rm = Z['covm'] / (dm[..., None] * dm[..., None, :]); iu = np.triu_indices(17, 1); iu = tuple(q[(iu[1] - iu[0]) <= 4] for q in iu)
    more = [Z['mean'][:, :, 0], lg(Z['fine'][:, :, 0]), lg(Z['mid'][:, :, 0]), lg(Z['band']).reshape(n, A, -1), r[:, :, iu[0], iu[1]], rm[:, :, iu[0], iu[1]], np.clip(Z['skew'], -4, 4), np.log(Z['kurt']), Z['patch'], np.log(Z['patchmean'] + 1e-3), lg(Z['var'])]
    z = (rows - np.median(rows[:, 1:4], (0, 1))) / (rows[:, 1:4].std((0, 1)) + 1e-6); return dict(rows=rows, all=np.concatenate([rows, *more, np.minimum(z * z, 9)], -1))
def main():
    for s in 'AB':
        p = [np.load(f) for f in sorted(glob.glob(f'{PX}_{s}_*.npz'))]; Z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; F = feats(Z); pl = Z['place']
        if CX: q = np.load(f'{CX}_{s}.npz'); assert (q['idx'] == Z['idx']).all(); F['conv'] = q['F']; F['conv+all'] = np.concatenate([F['all'], q['F']], -1)
        print(f'side {s}: {len(pl)} letters, {len(set(pl))} places. AUC .5 = cannot tell apart')
        for nm, f in F.items():
            for a, b, t in ((1, 0, 'real against its near bare spot'), (4, 0, 'REAL AGAINST PAINT'), (1, 4, 'paint against its own bare spot'), (2, 0, 'real against far bare'), (2, 4, 'paint against far bare'), (1, 2, 'control: near bare against far bare'), (2, 3, 'control: far bare against far bare')): print(f'  {nm:8s} {f.shape[-1]:5d} measures | {t:38s} | %.3f [%.3f, %.3f]' % boot(judge(f[:, a], f[:, b], pl), pl), flush=True)
if __name__ == '__main__': main()
