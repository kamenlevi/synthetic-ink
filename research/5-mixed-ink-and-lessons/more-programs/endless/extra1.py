"""lab endless extra1.py: ADDED AFTER THE READ of SEE1; no words come from it. (1) shares by mean logit, which doesn't saturate as ranks do; (2) letters by the size of their biggest piece (labels made again from the same seeds); (3) px left empty."""
import sys; sys.argv = ['seejoin', 'none']; exec(open('LABS/endless/code/seejoin.py').read().split("\nif __name__ ==")[0]); from read_clear import Boot; import resource
z = [np.load(f'{HR}/out/S1_{p}.npz') for p in range(PARTS_)]; r, lg = (np.concatenate([q[k] for q in z], 1) for k in ('r', 'logit')); pl, J, I = (np.concatenate([q[k] for q in z]) for k in ('place', 'idx', 'info')); n = {a: k for k, a in enumerate(NAMES)}; B3 = [n[a] for a in ('near', 'far1', 'far2')]; E = []
for q in r: pool = np.sort(q[:, B3].ravel()); E.append((np.searchsorted(pool, q, 'left') + np.searchsorted(pool, q, 'right')).mean(-1) / 2 / len(pool))
S = side(); M = Jn.Maker(); X = []
for i, inf in zip(J, I):
    N, st, sd, p_ = S.x(i)[1], S.st[S.win[i]], S.sd[i], (S.place[i],); g = np.random.default_rng([SEED, int(i), 4])
    for _ in range(200):
        sn, src = M.shape(g)
        if ((sn <= 0) & BOX).sum() >= 400 and all(M.place[q] != S.place[i] for q in src): break
    v = []
    for d, k in ((sd, 2), (sn, 5)): o = M.make(N, st, d, [SEED, int(i), k], p_)[2]; K = (d <= 0) & BOX; c = np.bincount(o['label'][K & (o['label'] >= 0)]); v += [c.max() / c.sum(), o['empty'] / (d < 6).sum()]
    assert o['empty'] == inf[3]; X.append(v)
X = np.array(X); np.savez(f'{HR}/out/EXTRA1.npz', X=X, idx=J)
def tab(e, w, t):
    B = Boot(pl[w]); e = e[w]; b = e[:, B3].mean(1); ref = e[:, n['own']] - e[:, n['own_t']]; f = lambda v: '%4.0f %% [%.0f, %.0f]' % tuple(100 * q for q in (v.mean() / ref.mean(), *np.quantile((B.W @ v) / (B.W @ ref), (.025, .975)))); print(t, '| letters', w.sum())
    for a in ARMS: print(f'   {a:5s} over its twin', f(e[:, n[a]] - e[:, n[a + '_t']]), '| over bare', f(e[:, n[a]] - b), '| twin over bare', f(e[:, n[a + '_t']] - b))
al = np.ones(len(J), bool); tab(lg.mean(0), al, 'LOGIT'); rk = np.mean(E, 0)
for k, a in ((0, 'big'), (2, 'new')): tab(rk, X[:, k] < .6, f'RANK, biggest piece of {a} under 60 %'); tab(lg.mean(0), X[:, k] < .6, f'LOGIT, the same letters')
print('biggest piece: big %.0f %%, new %.0f %% | left empty, mean and most: big %.2f / %.1f %%, new %.2f / %.1f %%' % tuple(100 * v for v in (X[:, 0].mean(), X[:, 2].mean(), X[:, 1].mean(), X[:, 1].max(), X[:, 3].mean(), X[:, 3].max()))); print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
