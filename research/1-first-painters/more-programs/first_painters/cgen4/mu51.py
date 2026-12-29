"""The ONE filed comparison of (26) A1 (f) and the power of the resulting ink check. mu = (mean real mid + strong profile - mean blank profile) . rbar / |rbar|^2; per-layer profiles of check5, unchanged.
A = look 1's spent rows; B = REF51.npz (ref51.py e* : all mid + strong letters of the spent TRAIN windows, 4 blank spots per letter). Bootstrap over places. rbar fixed at each set's own mean, and held out by place halves.
Ink check E: strength = (mean painted DELTA profile . u) / (mean real - mean blank) . u, u = the direction of the mean real-minus-blank profile from the other half of the places (cross-fitted)."""
import sys, os, hashlib; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); import numpy as np, power51 as p
S = p.S; Z = np.load(f'{S}/data/cgen51/power/REF51.npz'); V = p.V; rng = np.random.default_rng(0); ms = np.isin(p.st, ('mid', 'strong')); bseg = np.concatenate([z['bseg'] for z in p.Z]); fo = p.model
print('mu51.py', p.m5(os.path.abspath(__file__)), '| REF51', p.m5(f'{S}/data/cgen51/power/REF51.npz')[:8], '| ref51.py', str(Z['code'])[:8]); r, b = Z['kind'] == 'real', Z['kind'] == 'blank'
print('B: real', r.sum(), {s: int((r & (Z['st'] == s)).sum()) for s in ('mid', 'strong')}, 'places', len(set(Z['place'][r])), '| blank', b.sum(), 'own window', int(Z['same'][b].sum()), 'places', len(set(Z['place'][b])))
def agg(X, g, u): k = np.searchsorted(u, g); s = np.zeros((len(u), X.shape[1])); np.add.at(s, k, X); return s, np.bincount(k, minlength=len(u)).astype(float)
def mk(R, gr, B, gb, joint):
    if joint: u = np.unique(np.r_[gr, gb]); return [agg(R, gr, u), agg(B, gb, u)], True
    return [agg(R, gr, np.unique(gr)), agg(B, gb, np.unique(gb))], False
def draw(D, joint, rng, n=1):
    w = [rng.multinomial(len(d[1]), np.full(len(d[1]), 1 / len(d[1])), n).astype(float) for d in (D[:1] if joint else D)]; return (w * 2 if joint else w)
mean = lambda d, w: (w @ d[0]) / (w @ d[1])[:, None]
SETS = {'A look-1 rows': mk(p.prof[ms][:, V['real']], np.char.add(fo[ms].astype(int).astype(str), p.seg[ms]), p.prof[:, V['blank']], np.char.add(fo.astype(int).astype(str), bseg), False), 'B all spent letters': mk(Z['prof'][r], Z['place'][r], Z['prof'][b], Z['place'][b], True)}
for n, (D, j) in SETS.items():
    one = [np.ones((1, len(d[1]))) for d in D]; m = [mean(d, w)[0] for d, w in zip(D, one)]; rb = m[0]; s = lambda R, B, q: ((R - B) @ q) / (q @ q); w = draw(D, j, rng, 4000); v = s(mean(D[0], w[0]), mean(D[1], w[1]), rb); lo, hi = np.percentile(v, [2.5, 97.5]); mu = s(m[0], m[1], rb)
    print(f'{n:22s} mean real {m[0].round(2).tolist()}'); print(f'{"":22s} mean blank {m[1].round(2).tolist()}'); print(f'{"":22s} mu {mu:.3f} [{lo:.3f}, {hi:.3f}]  relative CI width {(hi - lo) / mu:.3f}  relative SE {v.std() / mu:.3f}')
    h = []
    for _ in range(200):
        q = rng.permutation(len(D[0][1])); a = np.zeros(len(q)); a[q[:len(q) // 2]] = 1; c = 1 - a; ra = mean(D[0], a[None])[0]; bm = mean(D[1], c[None])[0] if j else m[1]; h.append(((mean(D[0], c[None])[0] - bm) @ ra) / (ra @ ra))
    print(f'{"":22s} mu with rbar from the other half of the places: median {np.median(h):.3f}')
def check(D, j, T, w=None):
    """cross-fitted strength of a painted mean delta profile T against the reference; w = place weights"""
    n = len(D[0][1]); w = np.ones(n) if w is None else w; h = np.arange(n) % 2; num = den = 0.
    for k in (0, 1): a, c = w * (h == k), w * (h != k); u = mean(D[0], a[None])[0] - mean(D[1], a[None])[0]; u = u / np.sqrt(u @ u); d = (mean(D[0], c[None])[0] - mean(D[1], c[None])[0]) @ u; num += T @ u; den += d
    return num / den
if __name__ == '__main__':
    D, j = SETS['B all spent letters']; n = len(D[0][1]); T = mean(D[0], np.ones((1, n)))[0] - mean(D[1], np.ones((1, n)))[0]; print('mean ink (real - blank)', T.round(2).tolist()); pt = check(D, j, T); bt = np.array([check(D, j, T, q) for q in draw(D, j, rng, 2000)[0]]); print('Ink check E, perfect noise-free delta: point', round(pt, 3), 'CI', np.percentile(bt, [2.5, 97.5]).round(3).tolist())
    ok = {a: 0 for a in (.5, .6, 1., 1.5, 1.7, 2.)}; W = []; NS = 300
    for _ in range(NS):
        q = rng.permutation(n)[:n]; i = rng.integers(0, n, n); E = [(d[0][i], d[1][i]) for d in D]; pt = check(E, j, T); c = np.percentile([check(E, j, T, q) for q in draw(E, j, rng, 200)[0]], [2.5, 97.5]); W.append(c[1] - c[0])
        for a in ok: ok[a] += a * c[0] >= .7 and a * c[1] <= 1.3
    print('Power, reference B, real-side noise only: P(bar .7-1.3 met) if the true painted strength is', {a: round(v / NS, 2) for a, v in ok.items()}, '| median CI width at 1.0:', round(float(np.median(W)), 2))
