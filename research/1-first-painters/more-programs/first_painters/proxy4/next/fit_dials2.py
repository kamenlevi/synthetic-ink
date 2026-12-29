"""Fits dials2.py on FIT places and checks on CHECK places; cache, halves, difference list and look counter are fit_dials.py 289b53c5's. Tuning, never a result. Training halves of A only; no reader, no score.
RULES, fixed before the fit: ranges redraw PLACES, 95 %. DEPTH: RAW's mean profile against real's, per painter and scroll; the shift is used only if its range leaves out 0. Its spread is 1 layer by choice (our 'random ink depth'), not fitted. NOT MEASURABLE: if a scroll's strength range takes in 0, its ink can't be seen this way; its strength is then set to the range's upper end (the most the measurement allows) and its depth is not moved. STRENGTH: per scroll, real minus bare papyrus; spread = real's excess over bare papyrus, at most half the mean; floor = a fifth of the mean. EDGE: one value for all groups, from 0139's free-standing letters (0814 has too few): share h and reach L that fit real's ink by distance from the outline best, least squares over the bins below, inside = 1.
"""
import argparse, json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, dials2 as L2, fit_dials as F; from multiprocessing import get_context; Q = F.Q; Q1 = F.Q1; BINS = (0, 2, 4, 6, 8, 11, 14, 18); SC = F.SC
def init(d): F.init(d); F.L = L2
def one(a):
    """a letter's depth profiles (real, paint, bare), strengths, and ink by distance (real, bare)"""
    x, = a; z = dict(np.load(f"{F._G['d']}/{x['f']}")); q = F._G['q'][0]; K, M, st = z['K'], z['M'], z['st']; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); near = (sd > 0) & (sd <= 14); free = float(z['free'][near].mean()) >= .7; o = dict(free=free)
    for k, X, s, N in (('real', z['V'], st[0], z['N']), ('raw', L2.crop(z['B'], M, z['D'] / 128.), st[1], z['Nh']), ('bare', z['B'], st[1], z['Nh'])):
        X = (X.astype(np.float32) - np.float32(s[0])) / np.float32(s[1]); p = X[:, K].mean(1) - X[:, N].mean(1); o[k] = p; o[k + '_s'] = float(q @ p)
        if free and k != 'raw': m = np.tensordot(q, X, 1); b = m[N].mean(); o[k + '_d'] = [float(m[K].mean() - b)] + [float(m[r].mean() - b) if (r := z['free'] & (sd > u) & (sd <= v)).sum() > 20 else np.nan for u, v in zip(BINS[:-1], BINS[1:])]
    return o
def shift(a, b):
    e = np.array([np.dot(L2.mv(b, k), a) / max(np.linalg.norm(L2.mv(b, k)), 1e-9) for k in range(-6, 7)]); i = int(e.argmax()); f = 0.
    if 0 < i < 12: c = e[i - 1] - 2 * e[i] + e[i + 1]; f = .5 * (e[i - 1] - e[i + 1]) / c if c < 0 else 0.
    return i - 6 + f
def edge(y):
    """(h, L) with the least squared gap to y = ink by distance / ink inside; the paint's own edge is taken as 0 outside (measured: under a tenth from 6 px on), which makes h a lower bound near the outline"""
    c = np.array([(a + b) / 2 for a, b in zip(BINS[:-1], BINS[1:])]); G = [(h, l) for h in np.arange(0, 1.01, .05) for l in np.arange(6, 25, 1)]; e = [((h * np.clip(1 - c / l, 0, 1) - y) ** 2).sum() for h, l in G]; return G[int(np.argmin(e))]
def fit(d, out, procs):
    J = json.load(open(f'{d}/LETTERS.json'))['letters']; h = F.halves(J); J = [x for x in J if h[x['place']] == 0]; grp = [f"{x['m']} {x['sc']}" for x in J]; say = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
    with get_context('spawn').Pool(procs, init, (d,)) as P: T = P.map(one, [(x,) for x in J], chunksize=16)
    cls = np.array([x['cls'] for x in J]); pl = np.array([x['place'] for x in J]); A = {k: np.array([t[k] for t in T]) for k in ('real', 'raw', 'bare', 'real_s', 'bare_s')}; rr = np.random.default_rng(1621); V = dict(on=list(L2.DIALS), G={}, S={}, module='dials2')
    def redraw(ix, f, n=400): u = np.unique(pl[ix]); g = [ix[pl[ix] == p] for p in u]; return np.percentile([f(np.concatenate([g[j] for j in rr.integers(len(g), size=len(g))])) for _ in range(n)], [2.5, 97.5], axis=0)
    for s in SC:
        ix = np.flatnonzero([x['sc'] == s for x in J]); m = lambda i: float((A['real_s'][i] - A['bare_s'][i]).mean()); t = m(ix); lo, hi = redraw(ix, m); v = A['real_s'][ix].var() - A['bare_s'][ix].var(); seen = bool(lo > 0); T_ = t if seen else max(float(hi), .03); V['S'][s] = dict(t=T_, ts=float(np.clip(np.sqrt(max(v, 0)), 0, T_ / 2)), measurable=seen, measured=[t, float(lo), float(hi)], letters=len(ix), by_class=[m(ix[cls[ix] == c]) for c in range(3)]); say(s, V['S'][s])
    V['floor'] = .2 * min(v['t'] for v in V['S'].values()); fr = np.flatnonzero([t['free'] and x['sc'] == 'PHerc0139' for t, x in zip(T, J)]); B = np.array([T[i]['real_d'] for i in fr]) - np.array([T[i]['bare_d'] for i in fr]); at = {i: k for k, i in enumerate(fr)}; y = lambda i: (lambda a: a[1:] / a[0])(np.nanmean(B[[at[j] for j in i]], 0)); hh, ll = edge(y(fr)); lo, hi = redraw(fr, y); V['edge'] = dict(by_distance=y(fr).tolist(), lo=lo.tolist(), hi=hi.tolist(), bins=BINS, letters=len(fr), places=len(np.unique(pl[fr]))); say('edge: h', hh, 'L', ll, '| real by distance / inside', y(fr).round(2).tolist(), 'fitted', (hh * np.clip(1 - np.array([(a + b) / 2 for a, b in zip(BINS[:-1], BINS[1:])]) / ll, 0, 1)).round(2).tolist())
    for g in sorted(set(grp)):
        ix = np.flatnonzero([q == g for q in grp]); sx = np.flatnonzero([x['sc'] == g.split(' ')[1] for x in J]); f = lambda i: shift((A['real'][i] - A['bare'][i]).mean(0), (A['raw'][i] - A['bare'][i]).mean(0)); c = f(ix); lo, hi = redraw(ix, f); use = not lo <= 0 <= hi and V['S'][g.split(' ')[1]]['measurable']; V['G'][g] = dict(c=float(c) if use else 0., a=1., h=float(hh), L=float(ll), Ls=float(ll) / 5, measured=[float(c), float(lo), float(hi)]); say(g, f'depth {c:+.2f} [{lo:+.2f}, {hi:+.2f}] ->', V['G'][g]['c'])
    V['made'] = dict(letters=len(J), ids=sorted(x['id'] for x in J), when=time.strftime('%F %T')); json.dump(V, open(out, 'w'), indent=1); say('written', out)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['fit', 'check']); p.add_argument('a', nargs='+'); p.add_argument('--procs', type=int, default=5); a = p.parse_args()
    if a.cmd == 'fit': fit(*a.a, a.procs)
    else: F.L = L2; F.Pool = lambda n, i, x: get_context('spawn').Pool(n, init, x); F.check(*a.a, 1., a.procs)
