""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *
s, TAG, W = sys.argv[1:4]; S = Side(s); p = np.load(f'{HERE}/out/P{TAG}_{s}_{W}.npz'); idx, X = p['idx'], p['X']; q = (slice(8, 13), slice(32, 96, 2), slice(32, 96, 2)); V = {k: [] for k in ('real - other bare', 'paint - other bare', 'bare - other bare', 'paint - its own bare', 'real - near bare')}; ins = []
for j, i in enumerate(idx):
    A = S.x(i).astype(np.float32); Y = X[j].astype(np.float32); ins.append(np.repeat((S.sd[i] <= 0)[None, 32:96:2, 32:96:2], 5, 0).ravel())
    for k, v in zip(V, (A[0] - A[2], Y - A[2], A[1] - A[2], Y - A[1], A[0] - A[1])): V[k].append(v[q].ravel())
m = np.stack(ins).astype(np.float32); N = m @ m.T; pl = S.place[idx] if hasattr(S, 'place') else np.load('LABS/fine/big/FM_clear%s.npz' % s)['place'][idx]
def rmat(v):
    v = np.stack(v) * m; a = v @ m.T; b = (v * v) @ m.T; r = (v @ v.T / N.clip(1) - a * a.T / N.clip(1) ** 2) / np.sqrt(np.maximum((b / N.clip(1) - (a / N.clip(1)) ** 2) * (b.T / N.clip(1) - (a.T / N.clip(1)) ** 2), 1e-9)); r[N < 300] = 0; np.fill_diagonal(r, 0); return r
R = {k: rmat(v) for k, v in V.items()}; up = np.unique(pl); rng = np.random.default_rng(900091); fs = {k: [] for k in R}
for _ in range(200):          # half the places at a time, so every arm has the same number of letters
    c = np.flatnonzero(np.isin(pl, rng.choice(up, len(up) // 2, False)))
    for k, r in R.items(): fs[k].append((r[np.ix_(c, c)].max(1) >= .5).mean())
for k, r in R.items(): t = r[np.triu_indices(len(r), 1)]; print(f'{s} v{TAG} {k:22s} near copies {(r.max(1) >= .5).mean():.3f} (half the places: {np.mean(fs[k]):.3f}, 2.5-97.5 % {np.percentile(fs[k], 2.5):.3f}-{np.percentile(fs[k], 97.5):.3f}) | median nearest {np.median(r.max(1)):.2f} | all pairs: mean r {t.mean():+.3f}, share >= .5 {(t >= .5).mean():.5f}')
