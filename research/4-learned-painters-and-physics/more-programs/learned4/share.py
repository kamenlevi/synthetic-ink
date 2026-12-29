"""lab learned4 share.py: HOW MANY LETTERS ARE ENOUGH, in the unit that counts. FILED BEFORE ITS NUMBERS, 22 Dec 09:1x. (The 'gain of the switch' of ceiling.py and s139lin.py can't compare teachers: few letters make more extreme tables, and wrong minus right grows with that.)
The linear painter's ink and bare tables are pulled towards their common middle: k = 1 as taught, k = 0 no switch at all. On letters and bare spots at places (0139: whole pieces) never seen, with the RIGHT switch: how much better than k = 0, in % of the loss?
  HELP(1)  = as taught.  If not above 0: the taught ink fits new ink no better than papyrus of no particular kind.
  SHARE    = the k that fits best (parabola through k = 0, .5, 1): the part of the taught ink that holds elsewhere; the rest belongs to the teaching pieces. 1 = all of it.
"""
import sys, os, time, json, hashlib, resource; name = sys.argv[1]; sys.argv = ['x', 'none']; H = 'LABS/'; L4 = f'{H}/learned4'; sys.path[:0] = [f'{L4}/code', f'{H}/match/code']
import numpy as np, lin as LI, trial as TR, gen4b as G; P = 17 * 25; C0 = np.arange(12 * 17, 13 * 17); LEV = TR.LEV; KS = (0., .5, 1.); t0 = time.time(); c = slice(16, 112)
def px(x, sd, mu, s, thin): k = np.argwhere(sd[2:-2, 2:-2] <= 0)[::thin] + 2; x = (np.asarray(x, np.float32) - mu) / s; return np.concatenate([x[:, k[:, 0] + y, k[:, 1] + u].T for y in range(-2, 3) for u in range(-2, 3)] + [np.ones((len(k), 1), np.float32)], 1).astype(np.float32)
def sol(S): m = S[-1, :-1]; C = S[:-1, :-1] - np.outer(m, m); return [(lambda a, s: (lambda w: ((w * a).astype(np.float32), m[C0] - a * m @ w, s, (w ** 2).sum() * s * s))(np.linalg.solve(a * a * C + s * s * np.eye(P), a * C[:, C0])))(*LI.al(l)) for l in LEV]
def loss(T, z): x, y = z[:, :-1], z[:, C0]; return np.mean([(((y - x @ w - b) ** 2).mean() + n / 17) / s ** 2 for w, b, s, n in T])
if name == 'P4':
    D = TR.p4(); get = lambda i, a: D[i][0][a]; sd = lambda i: D[i][1]; pl = np.array([d[2] for d in D]); unit = pl; folds = [np.array([d[3] for d in D])]; NS = [(15, 6), (30, 5), (60, 4), (120, 3), (240, 2), (9999, 1)]; mu, s = G.MU, G.SD
else:
    L = json.load(open(f'{L4}/out/LIST_S139.json')); assert hashlib.md5(open(f'{L4}/out/LIST_S139.json', 'rb').read()).hexdigest() in open(f'{L4}/LOCK_S139.txt').read(); M = np.load(L['source']); win = M['win'].astype(str); pl = M['place'].astype(str); unit = np.array([w.split('_')[2] for w in win]); grp = np.array([next(i for i, g in enumerate(L['groups']) if p in g) for p in unit]); SDS = M['sd'][:, c, c]; X, N = np.load(f'{H}/ink139/big/X_MOVED.npy', mmap_mode='r'), np.load(f'{H}/ink139/big/X_bare.npy', mmap_mode='r'); get = lambda i, a: (X[i] if a == 0 else N[i][a])[:, c, c]; sd = lambda i: SDS[i]; folds = [grp == h for h in range(4)]; NS = [(15, 5), (30, 4), (60, 3), (100, 2), (9999, 1)]; z = np.concatenate([np.asarray(N[i][1], np.float32)[:, ::4, ::4].ravel() for i in range(len(win))]); z = z[z > 0]; mu, s = float(z.mean()), float(z.std())
E = {n: [] for n, _ in NS}; cnt = {n: [] for n, _ in NS}; U = None
for h, te in enumerate(folds):
    tr = np.flatnonzero(~te); q = np.flatnonzero(te); q = np.sort(np.random.default_rng(972220).permutation(q)[:110]); Z = [(px(get(i, 0), sd(i), mu, s, 8), px(get(i, 1), sd(i), mu, s, 8)) for i in q]; assert not set(unit[tr]) & set(unit[q]); g = np.random.default_rng([972221, h]); plan = []
    for n, r in NS:
        for d in range(r): u = {p: k for k, p in enumerate(g.permutation(np.unique(pl[tr])))}; o = sorted(tr, key=lambda i: (u[pl[i]], i))[:n]; plan.append((n, set(int(i) for i in o)))
    acc = np.zeros((len(plan), 2, P + 1, P + 1), np.float32)
    for i in tr:
        w = [j for j, (_, T) in enumerate(plan) if int(i) in T]
        if w:
            for a in (0, 1): v = px(get(i, 0 if a == 0 else 1 + int(i) % 2), sd(i), mu, s, 4); v = v.T @ v / len(v); acc[w, a] += v
    for j, (n, T) in enumerate(plan):
        S = [acc[j, a].astype(np.float64) / len(T) for a in (0, 1)]; m = (S[0] + S[1]) / 2; e = np.zeros((len(q), 3))
        for b, k in enumerate(KS): A = [sol(m + k * (v - m)) for v in S]; e[:, b] = [(loss(A[0], z0) + loss(A[1], z1)) / 2 for z0, z1 in Z]
        E[n].append((h, e)); cnt[n].append((len(T), len({pl[i] for i in T})))
    U = {**(U or {}), h: unit[q]}; print(f'group {h}: {len(tr)} teaching, {len(q)} tested, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
uq = np.unique(np.concatenate([U[h] for h in U])); r = np.random.default_rng(1); B = [r.integers(0, len(uq), len(uq)) for _ in range(2000)]
for n, _ in NS:
    e = np.concatenate([np.mean([x for hh, x in E[n] if hh == h], 0) for h in sorted(U)]); u = np.concatenate([U[h] for h in sorted(U)]); su = np.array([e[u == p].sum(0) for p in uq])
    def both(v): a, b, d = v; g1 = (a - b) / a * 100; g2 = (a - d) / a * 100; q2 = 2 * g2 - 4 * g1; q1 = g2 - q2; return g2, (-q1 / (2 * q2) if q2 < 0 else np.nan)
    f = both(su.sum(0)); bs = np.array([both(su[b].sum(0)) for b in B]); lo, hi = np.nanquantile(bs, (.025, .975), axis=0); k = np.array(cnt[n]).mean(0); print(f'{name} {k[0]:4.0f} letters, {k[1]:3.0f} places | HELP as taught {f[0]:+.2f} % [{lo[0]:+.2f}, {hi[0]:+.2f}] | SHARE that holds elsewhere {f[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}]', flush=True)
print(f'{time.time() - t0:.0f} s')
