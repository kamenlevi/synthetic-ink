"""selftest_two.py part: made-up maps only; no reader, no GPU, no letter's score. Parts: hook, share, width, error N SEED."""
import sys, os, types, json, tempfile, numpy as np
def toy(px, r, HW=320, nl=4):
    """one window: bars 21 px wide as letters, their teacher map, bare spots"""
    t = np.zeros((HW, HW), np.uint8); L = []
    for i in range(nl): y, x = 30 + 140 * (i // 2), 40 + 140 * (i % 2); k = np.zeros((70, 21), bool); k[:] = True; t[y:y + 70, x:x + 21] = 255; L.append(((y, x), k, [(y, x + 40), (y, x + 70)]))
    return t, L
def world(X, px, arms, nw=6, seed=0):
    """arms = list of functions (teacher map, rng) -> map in 0..1; runs clear3's and score_ft's own score() with everything outside them made up"""
    C, S, Q = X.C, X.S, X.Q; r = np.random.default_rng(seed); W = [toy(px, r) for _ in range(nw)]; sv = [r.normal(0, 1, (17, 320, 320)).astype(np.float32) for _ in W]; ev = [p for p in (f'P4_seg{i % 6}_{i}_0' for i in range(400)) if Q.even(p)][:nw]
    P = types.SimpleNamespace(names=[f'w{i}' for i in range(nw)], sv=sv, pap=[np.ones((320, 320), bool)] * nw, t=[w[0] for w in W]); J = [dict(n=f'w{i}', w=i, place=ev[i], own=o, k=k, near=nr) for i, w in enumerate(W) for o, k, nr in w[1]]
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR')); lst, go, f = d + '/l.json', d + '/go', d + '/F.npz'; json.dump(dict(half='P4A'), open(lst, 'w')); open(go, 'w').write(f"[the judge] SHORT FINE-TUNE MAY SCORE {Q.md5f(S.ME)} {S.T.R114}")
    net = types.SimpleNamespace(eval=lambda: net, to=lambda d: net); ft = types.SimpleNamespace(mps=types.SimpleNamespace(set_per_process_memory_fraction=lambda x: None)); keep = Q.frozen, Q.reader, Q.letters, S.maps, S.foot; at = [0]
    def maps(x, nets, torch, HW): w = at[0]; at[0] += 1; return np.stack([a(W[w][0], np.random.default_rng([seed, w, 7])) for a in arms]).astype(np.float32)
    def scorer(lst, start, wd, f, go, *tags): Q.letters = lambda h: (P, J, {}); S.score('P4A', start, wd, f, go, *tags)
    Q.frozen, Q.reader, S.maps, S.foot = lambda: (None, px, None, ft), lambda *a: net, maps, lambda: '?'
    old = px.smooth, px.allow_of
    try: X.run(lst, 511, d, f, go, ['START'] * len(arms), scorer)
    finally: Q.frozen, Q.reader, Q.letters, S.maps, S.foot = keep
    return np.load(f, allow_pickle=False), np.load(f + '.two.npz', allow_pickle=False), J, W, (px.smooth, px.allow_of) == old, f
def sg(x): return 1 / (1 + np.exp(-x))
def drawn(gain, wide, bias=0., noise=1.):
    import cv2
    def a(t, r): m = (t > 128).astype(np.uint8); m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=wide) if wide > 0 else cv2.erode(m, np.ones((3, 3), np.uint8), iterations=-wide) if wide else m; n = cv2.GaussianBlur(r.normal(0, 1, t.shape), (0, 0), 3.); return sg(gain * cv2.GaussianBlur(m.astype(float), (0, 0), 1.) + noise * n / n.std() + bias)
    return a
def main(X, what='all', N=60, seed=0):
    ok = []; px = X.Q.frozen()[1]
    if what in ('all', 'hook'):
        z, y, J, W, back, f = world(X, px, [drawn(1.5, 0), drawn(1.5, 0, 3.), drawn(0, 0)]); ok += [np.array_equal(z['letter'], y['letter'][2]), np.array_equal(z['bare'], y['near'][2]), back, X.same(f, f)]
        # direct count of (a) by hand from the maps, no histogram
        for i, a in enumerate([drawn(1.5, 0), drawn(1.5, 0, 3.), drawn(0, 0)]):
            I, B = [], []
            for w, (t, L) in enumerate(W):
                sm = px.smooth(a(t, np.random.default_rng([0, w, 7])).astype(np.float32)); al = px.allow_of(t, np.ones(t.shape, bool)); B.append(sm[al]); I += [sm[o[0]:o[0] + 70, o[1]:o[1] + 21][k] for o, k, _ in L]
            I, B = np.concatenate(I), np.concatenate(B); hand = float((B > np.median(I)).mean()); got = float(X.share(y['ink'][i].sum(0), y['bare'][i].sum(0))); print(f'share by hand {hand:.4f}, by two.py {got:.4f}'); ok.append(abs(hand - got) < .004)
    if what in ('all', 'share'):
        r = np.random.default_rng(1); I, B = r.normal(1, 1, 200000), r.normal(0, 1, 800000); s = lambda x: X.share(X.hist(sg(x[0])), X.hist(sg(x[1]))); a = [float(s((I, B))), float(s((I + 4, B + 4))), float(s((I * 0 + 30, B * 0 + 30))), float(s((I, B + 1)))]; print('normal .159, shifted map the same, a saturated map .5, no separation .5:', [round(x, 3) for x in a]); ok += [abs(a[0] - .1587) < .003, abs(a[1] - a[0]) < .003, abs(a[2] - .5) < 1e-6, abs(a[3] - .5) < .003]
    if what in ('all', 'width'):
        A = dict(parent=drawn(1.5, 0), wider=drawn(1.5, 2), better=drawn(2.2, 0), same=drawn(1.5, 0), ink=drawn(1.5, 0, 5.)); Z = []
        for s in range(3): y = world(X, px, list(A.values()), nw=12, seed=s)[1]; Z.append(dict({n: (y['ink'][i], y['bare'][i], y['letter'][:, i] - y['near'][:, i], y['rim'][i]) for i, n in enumerate(A)}, wplace=y['wplace'], place=y['place']))
        T, D = X.analyse(Z, 'parent', ['wider', 'better', 'same', 'ink']); print('\n'.join(T)); ok += [D['wider']['rimword'].startswith('DRAWS'), D['better']['wword'] == 'not flagged as width', not D['better']['rimword'].startswith('DRAWS'), D['same']['wword'].startswith('no gain'), D['better']['gap'] < 0, abs(D['ink']['gap']) < .01]
    if what == 'error':
        L = json.load(open('LABS/first_painters/loop/ft/clear/CLEAR2_P4A.json'))['letters']; wp = {q['n']: q['place'] for q in L}; wp = np.array([wp[n] for n in sorted(wp)]); u, g = np.unique(wp, return_inverse=True); sg0 = np.unique([X.segerr.segment(p) for p in u], return_inverse=True)[1]; w = X.Wt(wp); c = X.LIM; ed = (np.arange(X.NB + 1) - .5) * X.STEP - c; hi = lo = 0; from scipy.stats import norm
        for k in range(N):
            r = np.random.default_rng([seed, k]); E, d = [], []; place = [r.normal(0, .25, (len(u),)) for _ in range(2)]
            for s in range(3):
                v = []
                for a in range(2): sh = place[a][g] + r.normal(0, .1); mk = lambda m, n: (np.diff(norm.cdf(ed[None] - m[:, None]), axis=1) * n); v.append((mk(1.2 + 0 * sh, 9000.), mk(sh, 200000.)))
                sv = [float(X.share(i.sum(0), b.sum(0))) for i, b in v]; E.append(sv[1] - sv[0]); q = [w.draws(*x) for x in v]; d.append([q[1][j] - q[0][j] for j in (0, 1)])
            m, h, df, un = X.interval(E, np.mean([x[0] for x in d], 0), np.mean([x[1] for x in d], 0), w.k, w.G, len(u)); hi += m - h > 0; lo += m + h < 0
        print(f'ERROR two equal readers, {N} worlds, seed {seed}: called more {hi}, called less {lo}'); ok = [hi + lo <= max(1, round(.13 * N))]
    print('TWO SELFTEST', what, 'PASS' if all(ok) else 'FAIL', [bool(x) for x in ok]); return all(ok)
if __name__ == '__main__': import two; sys.exit(0 if main(two, sys.argv[1], *map(int, sys.argv[2:])) else 1)
