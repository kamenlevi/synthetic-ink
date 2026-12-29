"""lab learned3 why.py: WHAT gives lab match's paint away, and would choosing calmer bare spots mend it? Same judge as judge2.py (held-out places), no reader score.
1. the judge sees one family of rows, or one layer group, at a time: real against near bare | real against paint.
"""
import sys, time, numpy as np; av = sys.argv[1:]; sys.argv = ['x', av[0]]; sys.path.insert(0, 'LABS/learned3/code'); from judge2 import *; import read_clear as R
def judge_u(F0, p0, F1, p1, reps=5, B=1000):
    """two arms of different size"""
    X = np.concatenate([F0, F1]); y = np.r_[np.zeros(len(F0)), np.ones(len(F1))]; pl = np.r_[p0, p1]; u, ix = np.unique(pl, return_inverse=True); out = np.zeros(len(y))
    for r in range(reps):
        f = (np.random.default_rng([911000, r]).permutation(len(u)) % 10)[ix]
        for k in range(10): tr = f != k; inn = f == (k + 1) % 10; t2 = tr & ~inn; W = solve(X[t2], y[t2], LAM); b = int(np.argmax([auc(X[inn] @ w, y[inn]) for w in W])); w = solve(X[tr], y[tr], [LAM[b]])[0]; out[~tr] += X[~tr] @ w / (X[tr] @ w).std() / reps
    g = np.random.default_rng(911500); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(B)]).astype(float); q = np.quantile(auc(out, y, W), [.025, .975]); return '%.3f [%.3f, %.3f]' % (auc(out, y), *q)
t0 = time.time()
for s in (av[1] if len(av) > 1 else 'AB'):
    Z = load(av[0], s); P = {k: v for k, v in R.props(Z).items() if np.isfinite(v).all()}; K = list(P); X = prep(np.stack([P[k] for k in K], -1)); pl = Z['place']; print(f'side {s}: {len(pl)} letters. rows seen | how many | real against near bare | REAL AGAINST PAINT')
    fam = {'all rows': K}; nm = {'a': 'a strength', 'b': 'b bands', 'c': 'c direction', 'd': 'd links between layers', 'e': 'e edge against core', 'f': 'f tails and skew', 'g': 'g patchiness, correlation'}
    for c, n in nm.items(): fam[n] = [k for k in K if k[0].startswith(c + ' ')]
    fam['brightness'] = [k for k in K if k[0].startswith('brightness')]
    for g in ('0-3', '4-7', '8-12', '13-16'): fam['layers ' + g] = [k for k in K if k[1] == g]
    for n, ks in fam.items(): j = [K.index(k) for k in ks]; f = X[:, :, j]; print(f'  {n:28s} | {len(j):3d} | %.3f [%.3f, %.3f]' % boot(judge(f[:, 1], f[:, 0], pl)[0], pl), '| %.3f [%.3f, %.3f]' % boot(judge(f[:, 4], f[:, 0], pl)[0], pl), flush=True)
    sc = [K.index(k) for k in K if k[0] in ('g patchiness of brightness (log)', 'a MID strength') and k[1] in ('8-12', '13-16')]; h = X[:, :, sc].mean(-1); g = np.random.default_rng([912000, ord(s)])
    print('  host choice: share of rough hosts dropped | REAL AGAINST PAINT | the same number dropped at random | roughness sd: real, paint kept')
    for q in (0, .1, .2, .3): cut = np.quantile(h[:, 1:4], 1 - q); kp = h[:, 1] <= cut if q else np.ones(len(pl), bool); rd = np.zeros(len(pl), bool); rd[g.permutation(len(pl))[:kp.sum()]] = True; print(f'  {1 - kp.mean():.2f} | {judge_u(X[kp, 4], pl[kp], X[:, 0], pl)} | {judge_u(X[rd, 4], pl[rd], X[:, 0], pl)} | {h[:, 0].std():.2f}, {h[kp, 4].std():.2f}', flush=True)
    print(f'  {time.time() - t0:.0f} s', flush=True)
