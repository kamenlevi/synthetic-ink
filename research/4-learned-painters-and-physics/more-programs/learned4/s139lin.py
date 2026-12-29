"""lab learned4 s139lin.py: can 0139's straight-labelled letters teach a painter? The exactly solved linear painter (as in ceiling.py), WHOLE PIECES held out (out/LIST_S139.json: four groups, each held out once; every letter is judged by tables that never saw its piece). FILED BEFORE ITS NUMBERS, 22 Dec 08:3x. Runs only with the checker's PASS on the list (LOCK_S139.txt).
Three teachers for the ink table, always 0139's own bare papyrus for the bare one: OWN = 0139's letters | P4 = 0139's bare papyrus plus the CHANGE that ink makes on Paris 4 (mean and covariance, each scroll in its own units) | HALF = the middle of the two. Two looks: as scanned | 0211's look (lab ink0211's hostx.py 3f094895, setting C: thinner sheet, weaker fibres, next sheet nearer), laid on letters and bare spots alike.
Unit: gain of the ink switch, % of the loss, mean of letters and bare spots; interval: pieces redrawn. WORDS: 'teaches' if the interval lies above 0; 'Paris 4 first is better' if HALF or P4 minus OWN lies above 0. Control: labels dealt at random by letter. CHANGED 08:35, AFTER THE FIRST RUN (scan, out/s139_scan_v1): one such draw gave +.10 % [+.03, +.17] instead of 0, so ten draws are shown, and 'teaches' now also asks that OWN lies above ALL TEN; the four groups are printed one by one (the checker).
"""
import sys, os, time, json, hashlib, resource; look = sys.argv[1]; sys.argv = ['x', 'none']; H = 'LABS/'; L4 = f'{H}/learned4'; sys.path[:0] = [f'{L4}/code', f'{H}/match/code', f'{H}/ink0211/code']
import numpy as np, torch, lin as LI, trial as TR, hostx as HX; B, THIN = 2, 3; P = 17 * 25; C0 = np.arange(12 * 17, 13 * 17); LEV = TR.LEV; t0 = time.time(); L = json.load(open(f'{L4}/out/LIST_S139.json')); assert hashlib.md5(open(f'{L4}/out/LIST_S139.json', 'rb').read()).hexdigest() in open(f'{L4}/LOCK_S139.txt').read() and 'PASS' in open(f'{L4}/LOCK_S139.txt').read(), 'no PASS for the list'
M = np.load(L['source']); win = M['win'].astype(str); pl = M['place'].astype(str); piece = np.array([w.split('_')[2] for w in win]); grp = np.array([next(i for i, g in enumerate(L['groups']) if p in g) for p in piece]); c = slice(16, 112); sd = M['sd'][:, c, c]; X, N = np.load(f'{H}/ink139/big/X_MOVED.npy', mmap_mode='r'), np.load(f'{H}/ink139/big/X_bare.npy', mmap_mode='r')
SET = dict(dz=1.55, tex=.4, nxt=.2)          # lab ink0211's setting C (r0211.py), tuned on bare papyrus only
top = lambda v: HX.rows(v, v.min(0) > 0)['top'] + .5          # the sheet's layer, read on the letter's own bare spot and used for letter and bare alike
def dress(v, t): return np.asarray(v)[:, c, c].copy() if look == 'scan' else HX.hostx(np.asarray(v), t, **SET)[0][:, c, c].copy()          # whole grey levels, one letter at a time from here on (memory)
D = [(lambda t: (dress(X[i], t), dress(N[i][1 + i % 2], t), dress(N[i][1], t)))(top(np.asarray(N[i][1]))) for i in range(len(win))]; print(f'{len(D)} letters, {len(set(piece))} pieces, look {look}, {time.time() - t0:.0f} s', flush=True)
def S1(x, s):
    k = np.argwhere(s[2:-2, 2:-2] <= 0)[::THIN] + 2; z = np.concatenate([x[:, k[:, 0] + y, k[:, 1] + u].T for y in range(-2, 3) for u in range(-2, 3)] + [np.ones((len(k), 1), np.float32)], 1); z = z.astype(np.float32); return z.T @ z / len(k), z
def units(xs):
    n = a = b = 0.
    for x in xs: q = np.asarray(x, np.float64); q = q[q > 0]; n += len(q); a += q.sum(); b += (q ** 2).sum()
    return float(a / n), float(np.sqrt(b / n - (a / n) ** 2))
def mom(S):
    t = np.zeros((P + 1, P + 1)); n = 0
    for q in S: t += q; n += 1
    S = t / n; return S[-1, :-1], S[:-1, :-1] - np.outer(S[-1, :-1], S[-1, :-1])
def sol(m, C): return [(lambda a, s: (lambda w: ((w * a).astype(np.float32), m[C0] - a * m @ w, a, s, (w ** 2).sum() * s * s))(np.linalg.solve(a * a * C + s * s * np.eye(P), a * C[:, C0])))(*LI.al(l)) for l in LEV]
def loss(T, z): x, y = z[:, :-1], z[:, C0]; return np.array([(((y - x @ w - b) ** 2).mean() + n / 17) / s ** 2 for w, b, a, s, n in T]).mean()
Q = [d for d in TR.p4() if not d[3]]; Q = [Q[i] for i in np.random.default_rng(972215).permutation(len(Q))[:240]]; f4 = (lambda x, t: x) if look == 'scan' else (lambda x, t: HX.hostx(np.asarray(x), t, **SET)[0]); q = [(lambda t: (np.asarray(f4(d[0][0], t)), np.asarray(f4(d[0][1], t)), d[1]))(top(np.asarray(d[0][1]))) for d in Q]; mu, s_ = units([v[1] for v in q]); I, C = (mom(S1((v[a].astype(np.float32) - mu) / s_, v[2])[0] for v in q) for a in (0, 1)); dM, dC = I[0] - C[0], I[1] - C[1]; print(f'Paris 4 change ready, {time.time() - t0:.0f} s', flush=True)
out = {}; rows = [('OWN', 1.), ('P4', 1.), ('HALF', 1.), ('OWN', .5), ('OWN', .25), *[(f'RAND{i}', 1.) for i in range(10)]]; R = np.full((len(D), len(rows), 2, 2), np.nan)
for h in range(4):
    tr = np.flatnonzero(grp != h); te = np.flatnonzero(grp == h); assert not set(piece[tr]) & set(piece[te]) and not set(pl[tr]) & set(pl[te]); MU, SD = units([D[i][1] for i in tr]); nrm = lambda x: (x.astype(np.float32) - MU) / SD; g = np.random.default_rng([972216, h]); plan = []
    for kind, share in rows: u = g.permutation(np.unique(pl[tr])); T = tr if share == 1 else np.array([i for i in tr if pl[i] in set(u[:max(int(round(len(u) * share)), 1)])]); plan.append((set(T.tolist()), dict(zip(T.tolist(), g.random(len(T)) < .5 if kind[:4] == 'RAND' else np.zeros(len(T), bool)))))
    acc = np.zeros((len(rows), 2, P + 1, P + 1), np.float64); n = np.zeros(len(rows))
    for i in tr:          # every letter goes straight into the tables it belongs to; nothing is kept
        a, b = S1(nrm(D[i][0]), sd[i])[0], S1(nrm(D[i][1]), sd[i])[0]
        for j, (T, fl) in enumerate(plan):
            if i in T: acc[j, 0] += b if fl[i] else a; acc[j, 1] += a if fl[i] else b; n[j] += 1
    AA = []
    for j, (kind, share) in enumerate(rows):
        ink, bare = ((lambda S: (S[-1, :-1], S[:-1, :-1] - np.outer(S[-1, :-1], S[-1, :-1])))(acc[j, w] / n[j]) for w in (0, 1))
        def ok(m, C): w, V = np.linalg.eigh(C); return m, (V * np.maximum(w, 1e-4)) @ V.T          # adding a change may leave a slightly negative strength somewhere
        if kind in ('P4', 'HALF'): k = 1. if kind == 'P4' else .5; ink = ok(k * (bare[0] + dM) + (1 - k) * ink[0], k * (bare[1] + dC) + (1 - k) * ink[1])
        AA.append([sol(*bare), sol(*ink)])
    for i in te:
        z = [S1(nrm(D[i][a]), sd[i])[1] for a in (0, 2)]; R[i] = [[[loss(A[w], q) for w in (0, 1)] for q in z] for A in AA]
    print(f'group {h} done, {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
gi = (R[:, :, 0, 0] - R[:, :, 0, 1]) / R[:, :, 0, 0].mean(0) * 100; gb = (R[:, :, 1, 1] - R[:, :, 1, 0]) / R[:, :, 1, 1].mean(0) * 100; both = (gi + gb) / 2; hit = (gi + gb > 0) * 1.; u = np.unique(piece); K = [np.flatnonzero(piece == p) for p in u]; g = np.random.default_rng(1); W = [np.concatenate([K[k] for k in g.integers(0, len(u), len(u))]) for _ in range(2000)]; ci = lambda v, f: f'{f} [{f}, {f}]' % (v.mean(), *np.quantile([v[w].mean() for w in W], (.025, .975)))
for j, (kind, share) in enumerate(rows): print(f'{look} | {kind:6s} {share:4.2f} of the letters | gain {ci(both[:, j], "%+.2f")} (letters {gi[:, j].mean():+.2f}, bare {gb[:, j].mean():+.2f}) | minus OWN {ci(both[:, j] - both[:, 0], "%+.2f")} | pairs right {ci(hit[:, j], "%.3f")}')
r10 = both[:, 5:].mean(0); print(f'{look} | ten random dealings: mean {r10.mean():+.2f}, lowest {r10.min():+.2f}, highest {r10.max():+.2f}; OWN {both[:, 0].mean():+.2f} lies above', int((both[:, 0].mean() > r10).sum()), 'of 10'); print(f'{look} | OWN by group of pieces:', '; '.join(f'group {h} ({(grp == h).sum()} letters, {len(set(piece[grp == h]))} pieces) {both[grp == h, 0].mean():+.2f}, HALF {both[grp == h, 2].mean():+.2f}, P4 {both[grp == h, 1].mean():+.2f}, random {both[grp == h][:, 5:].mean():+.2f}' for h in range(4)))
np.savez(f'{L4}/out/S139LIN_{look}.npz', R=R, piece=piece, place=pl, rows=np.array([f'{a} {b}' for a, b in rows])); print(f'{time.time() - t0:.0f} s')
