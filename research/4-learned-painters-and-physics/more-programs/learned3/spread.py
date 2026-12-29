"""lab learned3 spread.py: how much do letters DIFFER from each other, real against lab match's paint? Reads lab fine's ruler files (no CT, no reader score).
For every ruler row: spread over letters (sd after removing each arm's own mean) of real, near bare, far bare, paint. excess = log sd(arm) - log sd(near bare), on the same letters; places redrawn 2 000 x (k 910000).
"""
import sys, glob, warnings, numpy as np; warnings.simplefilter('ignore'); PX = sys.argv[1]; sys.argv = sys.argv[:1]; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R
def rob(v, W):          # v (n,), W (B, n) counts -> weighted sd, 2 % clipped at both ends
    k = np.isfinite(v); v = np.clip(v[k], *np.quantile(v[k], [.02, .98])); w = W[:, k]; n = w.sum(1); m = w @ v / n; return np.sqrt(np.maximum(w @ (v * v) / n - m * m, 1e-12))
res = {}
for s in 'AB':
    p = [np.load(f) for f in sorted(glob.glob(f'{PX}_{s}_*.npz'))]; Z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; P = R.props(Z); u, ix = np.unique(Z['place'], return_inverse=True); g = np.random.default_rng([910000, ord(s)])
    W = np.concatenate([np.ones((1, len(ix))), np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(2000)])]); print(s, len(ix), 'letters', len(u), 'places'); res[s] = {}
    for k, v in P.items():
        if np.isfinite(v).sum(0).min() < 50: continue
        S = [np.log(rob(v[:, a], W)) for a in range(5)]; q = lambda a: (a[0], *np.quantile(a[1:], [.025, .975])); res[s][k] = (q(S[0] - S[1]), q(S[4] - S[1]), q(S[2] - S[1]), q(S[0] - S[4]), q(S[0] - (S[1] + S[2] + S[3]) / 3))
t = lambda q: f'{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'; print('rows sorted by the mean gap real - paint. * = the interval leaves out 0 on both sides, same sign\nrow | layers | gap A | gap B | real A | paint A | far bare A | real - mean bare A | B')
hit = {s: sum(v[3][1] > 0 for v in res[s].values()) for s in 'AB'}; low = {s: sum(v[3][2] < 0 for v in res[s].values()) for s in 'AB'}; far = {s: (sum(v[2][1] > 0 for v in res[s].values()), sum(v[2][2] < 0 for v in res[s].values())) for s in 'AB'}
for k in sorted(res['A'], key=lambda k: -(res['A'][k][3][0] + res['B'][k][3][0])):
    a, b = res['A'][k], res['B'][k]; st = (a[3][1] > 0 and b[3][1] > 0) or (a[3][2] < 0 and b[3][2] < 0); print(f"{'*' if st else ' '} {k[0]:52s} | {k[1]:5s} | {t(a[3])} | {t(b[3])} | {t(a[0])} | {t(a[1])} | {t(a[2])} | {t(a[4])} | {t(b[4])}")
print('rows', len(res['A']), '| real differs more than paint (interval above 0)', hit, '| less', low, '| control: far bare against near bare, more / less', far)
