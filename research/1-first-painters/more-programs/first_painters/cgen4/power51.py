"""Power statement for v5.1 (the judge the test rulesdcdf9c, point 3): can an IDEAL painter pass each deciding bar on FRESH51 V2? Look 1's spent rows + V2's counts only; no fresh CT is opened.
One simulated look = V2's places, each with V2's number of letters of the bin, filled from a random look-1 place (with at least as many letters where one exists; with repeats otherwise). CI = percentile bootstrap over places, as in check5.boot.
Both models paint the SAME V2 letters, so 'pooled' has no more real-side information than one model: one simulation stands for model 0, model 1 and pooled.
Ideal painters at a new spot (profile = mean over K of x - F): I1 = this letter's own measured real profile + that spot's own papyrus noise (optimistic: the real side's noise is copied and cancels);
I2 = the bin's true mean ink + the spot's noise; FLOOR = the real profile of another letter of the bin from another place (real against independent real: what no painter can remove). RESOLVABLE iff P(bar met) >= .80.
Two ways to fill a V2 place, argument FILL: 'one' = from a single look-1 place, letters repeated when it has too few (cautious: large places carry repeats); 'many' = from as many look-1 places as needed, no repeats (optimistic: breaks the likeness of neighbours). A bar is settled only when both agree.
Mean shifts of stand-in painters are removed with the letters' own drawing weights, so an 'ideal' painter is centred in the simulated look, not in look 1's letter mix."""
import sys, json, hashlib, os; os.environ.setdefault('OMP_NUM_THREADS', '3'); sys.path.insert(0, 'LABS/first_painters/code/cgen4')
import numpy as np; import detector5 as det
S = 'LABS/first_painters/'; VERS = ('real', 'gen', 'gen0', 'blank', 'blank0', 'blank0t', 'paste', 'tp', 'other', 'ptaper'); V = {v: i for i, v in enumerate(VERS)}; SC = {s: i for i, s in enumerate(det.SC)}; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
RP = [f'{S}/data/pod_out/cgen5-f{f}/out/check/ROWS_{f}.npz' for f in (0, 1)]; assert [m5(p)[:8] for p in RP] == ['e19cd9f3', '59a343b7']; V2 = f'{S}/data/cgen51/FRESH51_V2.json'; assert m5(V2)[:8] == '668bbd9c'
Z = [np.load(p) for p in RP]; cat = lambda k: np.concatenate([z[k] for z in Z]); prof, sc, st, seg = (cat(k) for k in ('prof', 'sc', 'st', 'seg')); prof = prof.astype(float); cnn = cat('cnn_paste'); model = np.r_[np.zeros(len(Z[0]['st'])), np.ones(len(Z[1]['st']))]
W = json.load(open(V2))['windows']; BIN = dict(ms=('mid', 'strong'), faint=('faint',), all=('faint', 'mid', 'strong')); NS, NB, FILL = int(os.environ.get('NS', 300)), 400, os.environ.get('FILL', 'one')
def places(b):
    d = {}
    for w in W: d[w['comp']] = d.get(w['comp'], 0) + sum(w['units'][q] for q in BIN[b])
    return np.array([v for v in d.values() if v])
def pools(b): k = np.flatnonzero(np.isin(st, BIN[b])); return {u: k[seg[k] == u] for u in np.unique(seg[k])}
def draw(b, rng, mult=1):
    P, m = pools(b), np.tile(places(b), mult); us = list(P); sz = np.array([len(P[u]) for u in us]); I, G = [], []
    for g, n in enumerate(m):
        if FILL == 'many':
            got = []
            for u in rng.permutation(len(us)):
                got += list(rng.permutation(P[us[u]])[:n - len(got)])
                if len(got) == n: break
            I.append(np.array(got)); G.append(np.full(n, g)); continue
        ok = np.flatnonzero(sz >= min(n, np.sort(sz)[-5])); q = P[us[rng.choice(ok)]]; I.append(rng.choice(q, n, replace=n > len(q))); G.append(np.full(n, g))
    return np.concatenate(I), np.concatenate(G)
_WT = {}
def weights(b):
    if b not in _WT: r = np.random.default_rng(99); w = np.zeros(len(st)); [np.add.at(w, draw(b, r)[0], 1) for _ in range(400)]; _WT[b] = w / w.sum()
    return _WT[b]
def other_place(I, G, b, rng):
    """for each letter another letter of the same bin group from another look-1 place"""
    o = rng.permutation(draw(b, rng)[0])[:len(I)]; o = np.resize(o, len(I)); w = weights(b); bad = seg[o] == seg[I]
    while bad.any(): o[bad] = rng.choice(len(st), bad.sum(), p=w); bad = seg[o] == seg[I]
    return o
def sums(X, G): o = np.zeros((G.max() + 1, X.shape[1])); np.add.at(o, G, X); return o
def bs(G, rng): n = G.max() + 1; return np.r_[np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), NB)], np.bincount(G).astype(float)
def ci(v): return v[0], *np.nanpercentile(v[1:], [2.5, 97.5])
def amp_corr(T, R, B, G, rng, u=None):
    w, n = bs(G, rng); t, r, b = (w @ sums(X, G) / (w @ n)[:, None] for X in (T, R, B)); c = lambda a, b: ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1) / (a.std(1) * b.std(1) * a.shape[1] + 1e-12)
    return ci((t * r).sum(1) / (r * r).sum(1)), ci(c(t, r)), ci(c(t, r) - c(b, r))
def line(name, C, ok):
    C = np.array(C, float); p = float(np.mean([ok(c) for c in C])); w = np.median(C[:, 2] - C[:, 1]); t = f'{name:46s} point {np.median(C[:, 0]):6.3f}  typical CI [{np.median(C[:, 1]):.3f}, {np.median(C[:, 2]):.3f}]  width {w:.2f}  P(bar met) {p:.2f}  {"RESOLVABLE" if p >= .8 else "NOT"}'; print(t, flush=True); return p
if __name__ == '__main__':
    print('power51.py', m5(os.path.abspath(__file__)), '| rows e19cd9f3 59a343b7 | V2 668bbd9c | simulated looks', NS, '| CI draws', NB, '| FILL', FILL)
    for b in BIN: p = places(b); q = pools(b); print(f'{b}: V2 {p.sum()} letters in {len(p)} places (largest {p.max()}); look 1 {sum(map(len, q.values()))} letters in {len(q)} places')
    A = lambda c: c[1] >= .7 and c[2] <= 1.3; LOW = lambda c: c[1] > 0
    print('\n== C INK, bin ms (deciding)'); k = np.flatnonzero(np.isin(st, BIN['ms'])); wt = weights('ms')[k]; wt /= wt.sum(); mu = wt @ prof[k, V['real']]; nb = wt @ prof[k, V['blank']]; print('mean real profile', mu.round(2).tolist()); print('mean untouched blank profile', nb.round(2).tolist()); print('per-letter sd real', prof[k, V['real']].std(0).round(1).tolist(), 'blank', prof[k, V['blank']].std(0).round(1).tolist())
    for mult, tag in ((1, 'V2 size'), (2, '2 x V2 (if it existed)'), (4, '4 x V2 (if it existed)'), (8, '8 x V2 (if it existed)'), (16, '16 x V2 (if it existed)')):
        rng = np.random.default_rng(1); O = {n: [] for n in ('I1', 'I2', 'FLOOR', 'v5 recentred')}
        for _ in range(NS if mult == 1 else NS // 3):
            I, G = draw('ms', rng, mult); R, B = prof[I, V['real']], prof[I, V['blank']]; N = B - nb; o = other_place(I, G, 'ms', rng); T = prof[I, V['tp']]; a = ((wt @ prof[k, V['tp']]) @ mu) / (mu @ mu)
            for n, X in (('I1', R + N), ('I2', mu + N), ('FLOOR', prof[o, V['real']]), ('v5 recentred', T / a)): O[n].append(amp_corr(X, R, B, G, rng))
        for j, (nm, ok, t) in enumerate((('amplitude', A, 'CI in .7-1.3'), ('profile corr', LOW, 'CI low > 0'), ('corr above null', LOW, 'CI low > 0'))):
            if mult > 1 and j: continue
            for n in O: line(f'{tag}: {nm} {n}', [q[j] for q in O[n]], ok)
    rng = np.random.default_rng(6); O = {'corr delta vs rbar': [], 'excess over base': []}; P_ = pools('ms'); us = list(P_); ink = mu - nb
    for _ in range(NS // 3):
        a = [P_[us[i]] for i in rng.integers(0, len(us), len(us))]; ga = np.concatenate([np.full(len(q), i) for i, q in enumerate(a)]); I, G = draw('ms', rng); wa, na = bs(ga, rng); wb, n2 = bs(G, rng); rr = wa @ sums(prof[np.concatenate(a), V['real']], ga) / (wa @ na)[:, None]; bb = wb @ sums(prof[I, V['blank']], G) / (wb @ n2)[:, None]
        z_ = lambda a: (a - a.mean(-1, keepdims=True)) / (a.std(-1, keepdims=True) + 1e-12); c1 = (z_(rr) * z_(ink[None])).mean(1); c2 = (z_(rr) * z_(bb)).mean(1); O['corr delta vs rbar'].append(ci(c1)); O['excess over base'].append(ci(c1 - c2))
    for n, C in O.items(): line(f'(26) shape substitute, true-ink delta: {n}', C, LOW)
    print('\n== C TEXTURE and TAILS: ideal painter = untouched papyrus of the look-1 spots against the letter, mean shift removed (look 1 spots came from any window, so this is cautious)'); BR = [s for s in det.SC if 'band' in s or s == 'ring_grad']
    for b in BIN:
        rng = np.random.default_rng(2); O = {}; kk = np.flatnonzero(np.isin(st, BIN[b])); wt = weights(b)[kk]; wt /= wt.sum(); L = lambda i, v, s: np.log(sc[i, V[v], SC[s]] + 1e-6)
        for _ in range(NS):
            I, G = draw(b, rng); w, n = bs(G, rng)
            for s in BR: D = L(I, 'blank', s) - L(I, 'real', s) - wt @ (L(kk, 'blank', s) - L(kk, 'real', s)); O.setdefault(s, []).append(np.exp(ci((w @ sums(D[:, None], G))[:, 0] / (w @ n))))
            for s in ('q1', 'q99', 'q999', 'empty_bins', 'zero'): D = sc[I, V['blank'], SC[s]] - sc[I, V['real'], SC[s]] - wt @ (sc[kk, V['blank'], SC[s]] - sc[kk, V['real'], SC[s]]); O.setdefault(s, []).append(ci((w @ sums(D[:, None], G))[:, 0] / (w @ n)))
        for s, C in O.items(): line(f'{b}: {s}', C, (lambda c: c[1] >= .9 and c[2] <= 1.1) if s in BR else (lambda c, m=dict(q1=3, q99=3, q999=5).get(s): abs(c[0]) <= m) if s in ('q1', 'q99', 'q999') else (lambda c: c[1] <= 0 <= c[2]))
    print('\n== A* detector and CNN vetoes (ideal: real ink crop against a real ink crop of another place; CNN: look-1 scores of its powerless paste pair, as a no-signal stand-in)'); veto = lambda c: c[1] <= .5 and c[0] <= .55
    for b in BIN:
        rng = np.random.default_rng(3); D, C, Q, QT = [], [], [], []
        for j in range(max(NS // 10, 8)): I, G = draw(b, rng); D.append(det.detect(sc[I, V['real']], sc[other_place(I, G, b, rng), V['real']], G, 200))
        for j in range(NS // 2):
            I, G = draw(b, rng); X = cnn[I]; ok = np.isfinite(X).all(1); X, g = X[ok], G[ok]; by = [np.flatnonzero(g == u) for u in np.unique(g)]; v = [det.auc(X[:, 0], X[:, 1])] + [det.auc(*X[np.concatenate([by[u] for u in rng.integers(0, len(by), len(by))])].T) for _ in range(150)]; C.append(ci(np.array(v)))
        line(f'{b}: 17-statistic detector veto', D, veto); line(f'{b}: CNN veto', C, veto)
    print('\n== D memorisation (ideal: real against independent real of the same bin; ratio of medians, 40 letters per old bin)'); mi = np.concatenate([z['mem_idx'] + (0, len(Z[0]['st']))[i] for i, z in enumerate(Z)]); mr, mg = cat('mem_real'), cat('mem_gen')
    for b in BIN:
        rng = np.random.default_rng(4); k = np.flatnonzero(np.isin(st[mi], BIN[b])); O, O2 = [], []; n = 40 * len(BIN[b]); u = np.unique(seg[mi[k]])
        pl = places(b)
        for _ in range(NS):
            by = [k[seg[mi[k]] == q] for q in rng.choice(u, len(u))]; j = np.concatenate(by)[:n]; g = np.concatenate([np.full(len(q), i) for i, q in enumerate(by)])[:n]; o = rng.choice(k, len(j)); cl = [np.flatnonzero(g == q) for q in np.unique(g)]; rr = np.median(mg[k]) / np.median(mr[k])
            for X, L_ in ((mr[o], O), (mg[j] / rr, O2)): v = [np.median(X) / np.median(mr[j])] + [np.median(X[t]) / np.median(mr[j][t]) for t in (np.concatenate([cl[q] for q in rng.integers(0, len(cl), len(cl))]) for _ in range(200))]; L_.append(ci(np.array(v)))
        O3 = []
        for _ in range(NS):
            by = [rng.choice(k[seg[mi[k]] == q], m) for q, m in zip(rng.choice(u, len(pl)), pl)]; j = np.concatenate(by); g = np.concatenate([np.full(len(q), i) for i, q in enumerate(by)]); cl = [np.flatnonzero(g == q) for q in range(len(by))]; rr = np.median(mg[j]) / np.median(mr[j]) if 0 else np.median(mg[k]) / np.median(mr[k]); v = [np.median(mg[j] / rr) / np.median(mr[j])] + [np.median(mg[j[t]] / rr) / np.median(mr[j[t]]) for t in (np.concatenate([cl[q] for q in rng.integers(0, len(cl), len(cl))]) for _ in range(200))]; O3.append(ci(np.array(v)))
        line(f'{b}: D ratio, ALL V2 letters scored (paired)', O3, lambda c: c[1] >= .95)
        line(f'{b}: D ratio, real vs independent real', O, lambda c: c[1] >= .95); line(f'{b}: D ratio, v5 recentred to 1 (paired)', O2, lambda c: c[1] >= .95)
