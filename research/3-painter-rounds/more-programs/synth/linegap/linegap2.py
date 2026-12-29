"""lab synth linegap2.py: do trained readers gain as much on faint marks in the gaps between lines as on the lines? the test page

       python -I -B linegap2.py test             made-up scores with a known answer
       python -I -B linegap2.py read GOFILE      the one read; refused without the judge's line and the pins
P4A, EVEN V4FIT places only. Scores = the filed per-letter score parts of READ_R2_1 and READ_DVA."""
import sys, os, json, hashlib, numpy as np
from scipy import ndimage as ndi
B = 'LABS/'; HERE = os.path.dirname(os.path.abspath(__file__)); T3 = B + 'first_painters/data/teach/paris4'
LT, KIT = B + 'labs/p4build/PLACES_P4_letters.npz', T3 + '/kits/kit_P4B'
PARTS = {'PUB': 'r2/parts/part_T3__MB__0B__s%d.npz', 'AR': 'r2/parts/part_T3__R2AR__0B__s%d.npz', 'DVA4': 'r3/dv/parts/part_T3__DVA4__0B__s%d.npz'}; SEEDS = (511, 512, 513)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
def stop(m): print('STOP', m); sys.exit(1)
def runs(b): e = np.diff(np.r_[0, b.astype(int), 0]); return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))
LINE, GAP, FAR = .15, .01, 128          # share of px in CLEAR marks, 33-row mean, over columns at least FAR px from the letter
def side(cl, y, x0, x1):
    """(0 line, 1 strict gap: every row at most 1 % clear, 3 wider gap: 1 % on average and no row above 8 %, 2 neither; highest row share inside the gap): decided by CLEAR marks only, in columns at least FAR px away from this letter"""
    H, W = cl.shape; c = np.ones(W, bool); c[max(0, x0 - FAR):x1 + FAR] = False
    if c.sum() < 384: return 2, 1.
    d = ndi.uniform_filter1d(cl[:, c].mean(1), 33, mode='nearest'); L = [q for q in runs(d >= LINE) if q[1] - q[0] >= 24]
    if any(a <= y < b for a, b in L): return 0, 1.
    for (_, a), (b, _) in zip(L[:-1], L[1:]):          # a gap has a line above AND below, 64-480 px apart, keeps 32 px off both, and is empty of clear marks over its WHOLE height
        if a + 32 <= y < b - 32 and 64 <= b - a <= 480 and d[int(y)] <= GAP:
            i = d[a + 32:b - 32]; return (1 if i.max() <= GAP else 3 if i.mean() <= GAP and i.max() <= .08 else 2), float(i.max())
    return 2, 1.
def table():
    E = json.loads(str(np.load(LT, allow_pickle=False)['letters']))['P4A']; st = json.load(open(f'{KIT}/STORES.json'))['stores']; TT = np.load(f'{KIT}/t_0.npy', mmap_mode='r'); cache = {}; O = []
    for i, e in enumerate(E):
        if not even(e['place']): O.append((i, e['place'], -1, 0, 0, 1.)); continue          # odd places: never opened, never read
        w = e['n']; w in st or stop(f'{w} not in the kit')
        if w not in cache:
            t = np.array(TT[st[w][1]]); lab, n = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); cache = {w: np.isin(lab, ids[med >= 208])}
        cl = cache[w]; h, ww = e['kshape']; k = np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * ww].reshape(h, ww); yy, xx = np.nonzero(k); y0, x0 = int(e['own'][0]), int(e['own'][1])
        sd, hi = side(cl, y0 + yy.mean(), x0 + xx.min(), x0 + xx.max() + 1); O.append((i, e['place'], sd, int(k.sum()), int(cl[max(0, y0):y0 + h, max(0, x0):x0 + ww][k[:cl.shape[0] - y0, :cl.shape[1] - x0] > 0].sum()), hi))
    return O
def count():
    O = table(); g = np.array([o[2] for o in O]); pl = np.array([o[1] for o in O]); print('letters', len(O), 'even', int((g >= 0).sum()), 'on clear marks (should be 0 px)', sum(o[4] for o in O))
    for k, n in ((0, 'LINE'), (1, 'strict GAP'), (3, 'wider GAP'), (2, 'neither')): print(f'{n:8s} letters {int((g == k).sum()):4d} places {len(set(pl[g == k])):3d}  median area {np.median([o[3] for o in O if o[2] == k]) if (g == k).any() else 0:.0f}')
    print('strict and wider gaps together: letters', int(np.isin(g, (1, 3)).sum()), 'places', len(set(pl[np.isin(g, (1, 3))]))); json.dump([list(o[:4]) + [o[5]] for o in O], open(f'{HERE}/LETTERS_LG2.json', 'w')); print('LETTERS_LG2.json', md5(f'{HERE}/LETTERS_LG2.json'))
def lines(D, g, pl, seed=886000, nb=4000):
    """D: arm -> (3 seeds, letters) scores, letter minus NEAR. Places and training starts redrawn together, paired over arms."""
    u, ix = np.unique(pl, return_inverse=True); rng = np.random.default_rng(seed); W = [(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)), {a: rng.integers(0, 3, 3) for a in D}) for _ in range(nb)]; O = {}
    S = {(a, k): np.stack([np.bincount(ix[g == k], D[a][s][g == k], len(u)) for s in range(3)]) for a in D for k in (0, 1)}; N = {k: np.bincount(ix[g == k], minlength=len(u)) for k in (0, 1)}; one = np.ones(len(u)); al = {a: np.arange(3) for a in D}
    m = lambda a, k, w, s: (S[a, k][s[a]] * w).sum() / max(3 * (N[k] * w).sum(), 1e-9)
    def put(n, f): v = f(one, al); b = np.array([f(w, s) for w, s in W]); O[n] = [float(v), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
    for a, b in (('AR', 'PUB'), ('DVA4', 'PUB'), ('AR', 'DVA4')):
        for k, n in ((0, 'LINE'), (1, 'GAP')): put(f'{a}-{b} {n}', lambda w, s, a=a, b=b, k=k: m(a, k, w, s) - m(b, k, w, s))
        put(f'{a}-{b} LINE-GAP', lambda w, s, a=a, b=b: m(a, 0, w, s) - m(b, 0, w, s) - m(a, 1, w, s) + m(b, 1, w, s))
    put('half test: GAP - LINE/2, AR-PUB', lambda w, s: m('AR', 1, w, s) - m('PUB', 1, w, s) - .5 * (m('AR', 0, w, s) - m('PUB', 0, w, s)))
    h = O['half test: GAP - LINE/2, AR-PUB']; O['word'] = 'NO WORD (no gain shown on lines)' if O['AR-PUB LINE'][1] <= 0 else 'GAPS GAIN TOO: more than half of what lines gain' if h[1] > 0 else 'LINES GAIN MORE: gaps gain less than half' if h[2] < 0 else 'UNSETTLED'
    return O
def beside(L, N, g, pl):
    """no word: each reader's letter score and bare-spot score on each side, and the gains with places weighted by the root of their letters, as in the filed reads"""
    o = {}
    for a in L:
        for k, n in ((0, 'LINE'), (1, 'GAP')): o[f'{a} {n} letter / bare / difference'] = [float(L[a][:, g == k].mean()), float(N[a][:, g == k].mean()), float((L[a] - N[a])[:, g == k].mean())]
    for a, b in (('AR', 'PUB'), ('DVA4', 'PUB')):
        for k, n in ((0, 'LINE'), (1, 'GAP')):
            v = ((L[a] - N[a]) - (L[b] - N[b])).mean(0); u = sorted(set(pl[g == k])); m = np.array([v[(g == k) & (pl == p)].mean() for p in u]); w = np.sqrt([((g == k) & (pl == p)).sum() for p in u]); o[f'{a}-{b} {n} root-weighted places'] = [float((m * w).sum() / w.sum())]
    return o
def show(O):
    for k, v in O.items(): print(f'{k:34s}', v if k == 'word' else np.round(v, 4))
def test():
    """known answers on the real line / gap / place layout. Noise is per reader and letter and does NOT cancel in AR - PUB: spread SD of that difference per letter (.28 = what the filed intervals imply; .20 and .36 around it), place part a quarter of its variance"""
    Z0 = json.load(open(f'{HERE}/LETTERS_LG2.json'))
    for name, keep in (('STRICT gaps (decide)', (0, 1)), ('strict and wider gaps (beside)', (0, 1, 3))):
        Z = [z for z in Z0 if z[2] in keep]; g = np.array([int(z[2] > 0) for z in Z]); pl = np.array([z[1] for z in Z]); u, ix = np.unique(pl, return_inverse=True); print(name, 'line / gap letters', int((g == 0).sum()), int((g == 1).sum()), flush=True)
        for sd in (.2, .28, .36):
            for frac in (0., .25, .5, .75, 1.):
                W = []
                for r in range(100):
                    q = np.random.default_rng([886200, r]); e = sd / np.sqrt(2); own = {a: q.normal(0, e * .75 ** .5, len(g)) + q.normal(0, e * .25 ** .5, len(u))[ix] for a in ('PUB', 'DVA4', 'AR')}; D = {a: np.stack([own[a] + G * np.where(g == 0, 1, frac) + q.normal(0, .014) for _ in range(3)]) for a, G in (('PUB', 0.), ('DVA4', .043), ('AR', .143))}; W.append(lines(D, g, pl, nb=300)['word'].split(':')[0])
                print(f'spread {sd}, gap gain = {frac} of line gain:', {w: W.count(w) for w in sorted(set(W))}, flush=True)
def read(go):
    P = json.load(open(f'{HERE}/PINS2.json')); t = open(go).read(); 'LINEGAP2 MAY BE READ' in t and md5(os.path.abspath(__file__)) in t and md5(f'{HERE}/FILED_LINEGAP2.md') in t or stop('no line of the judge with these md5s'); os.path.exists(f'{HERE}/READ_LINEGAP2.json') and stop('read once already')
    for f, h in P.items(): md5(f) == h or stop(f'{f} differs from its pin')
    Z = json.load(open(f'{HERE}/LETTERS_LG2.json')); k = np.array([z[0] for z in Z if z[2] in (0, 1, 3)]); g = np.array([Z[i][2] for i in k]); pl = np.array([Z[i][1] for i in k]); LS, NS = {}, {}
    for a, f in PARTS.items():
        LS[a], NS[a] = [], []
        for s in SEEDS:
            q = np.load(f'{T3}/{f % s}'); S = list(json.loads(str(q['S'])).values())[0]; len(S) == len(Z) == 1642 or stop('letter count'); LS[a].append([S[i][0] for i in k]); NS[a].append([S[i][1] for i in k])          # only LINE and GAP letters of even places leave this line
        LS[a], NS[a] = np.array(LS[a], float), np.array(NS[a], float)
    D = {a: LS[a] - NS[a] for a in LS}; ok = np.isfinite(np.stack(list(D.values()))).all((0, 1)); print('letters without a score', int((~ok).sum())); ALL = {}
    for name, keep in (('STRICT gaps: the word', (0, 1)), ('strict and wider gaps: beside, NO word', (0, 1, 3))):
        o = ok & np.isin(g, keep); gg = (g[o] > 0).astype(int); O = lines({a: v[:, o] for a, v in D.items()}, gg, pl[o]); O.update(beside({a: v[:, o] for a, v in LS.items()}, {a: v[:, o] for a, v in NS.items()}, gg, pl[o]))
        if keep != (0, 1): O['word'] = 'none (beside)'
        print('==', name, '| line / gap letters', int((gg == 0).sum()), int((gg == 1).sum()), 'gap places', len(set(pl[o][gg == 1]))); show(O); ALL[name] = O
    json.dump(ALL, open(f'{HERE}/READ_LINEGAP2.json', 'w'), indent=1)
if __name__ == '__main__': dict(count=count, test=test).get(sys.argv[1], lambda: read(sys.argv[2]))()
