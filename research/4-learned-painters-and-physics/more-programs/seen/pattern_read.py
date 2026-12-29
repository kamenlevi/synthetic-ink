""""""
import sys, os; import numpy as np; sys.path[:0] = ['LABS/seen/code']; rounds = sys.argv[1:]; O = 'LABS/seen/out'; src = open(O + '/../code/pattern.py').read(); NAMES = eval(src[src.index("NAMES = [") + 8:src.index("\ndef stats")].strip())
Z = np.load(O + '/P_letters_0.npz'); R = Z['r']; pl = Z['place'].astype(str); g = np.random.default_rng(7); U = sorted(set(pl)); ix = [np.where(pl == u)[0] for u in U]; dr = [np.concatenate([ix[j] for j in g.integers(0, len(U), len(U))]) for _ in range(1000)]
print('(1) REAL letter minus NEAR bare spot,', len(R), 'letters', len(U), 'places | in units of the bare spots\' own spread | letters above their bare spot | far 1 minus near for scale')
for s, n in enumerate(NAMES):
    d = R[:, 0, s] - R[:, 1, s]; e = R[:, 2, s] - R[:, 1, s]; u = R[:, 1:4, s].std(); q = np.quantile([d[i].mean() for i in dr], (.025, .975)) / u; print(f'  {n:52s} {d.mean() / u:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}] | {(d > 0).mean():.0%} | {e.mean() / u:+.2f}   (bare {R[:, 1, s].mean():.3f}, ink {R[:, 0, s].mean():.3f})')
def ranks(r):
    E = []
    for f in ('511', '512', '513'):
        p = [np.load(f'{O}/{r}_{f}_{c}.npz') for c in range(3)]; n = [str(x) for x in p[0]['names']]; q = np.concatenate([x['r'] for x in p]); pool = np.sort(q[:, [n.index(x) for x in ('near', 'far1', 'far2')]].ravel()); E.append((np.searchsorted(pool, q, 'left') + np.searchsorted(pool, q, 'right')).mean(-1) / 2 / len(pool))
    return n, np.mean(E, 0)
A = []; X = []; Y = []
for r in rounds:
    n, e = ranks(r); P = np.load(f'{O}/P_{r.lower()}_0.npz'); m = [str(x) for x in P['names']]; a = P['r']
    for x in m:
        if x in ('near',): continue
        A.append(f'{r}:{x}'); X.append((a[:, m.index(x)] - a[:, m.index('near')]).mean(0)); Y.append((e[:, n.index(x)] - e[:, n.index('near')]).mean())
X, Y = np.array(X), np.array(Y); u = R[:, 1:4].std((0, 1)); rk = lambda v: np.argsort(np.argsort(v)).astype(float); print(f'(2) over {len(Y)} arms (not independent, a lead only): how each statistic follows the readers\' score | rank correlation | plain correlation')
for s in np.argsort([-abs(np.corrcoef(rk(X[:, s]), rk(Y))[0, 1]) for s in range(len(NAMES))]): print(f'  {NAMES[s]:52s} {np.corrcoef(rk(X[:, s]), rk(Y))[0, 1]:+.2f} {np.corrcoef(X[:, s], Y)[0, 1]:+.2f}')
print('(3) arms by score, change of each statistic against near in units of the bare spread:'); print('   ' + ' ' * 22 + 'score ' + ' '.join(f'{i:>5d}' for i in range(len(NAMES)))); [print(f'   {A[j]:22s} {Y[j]:+.3f} ' + ' '.join(f'{v:+5.1f}' for v in X[j] / u)) for j in np.argsort(-Y)]
