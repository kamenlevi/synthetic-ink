"""lab synth linegap3.py: do trained readers gain as much on faint marks between the lines as on the lines? the test page

       python -I -B linegap3.py read GOFILE  the one read; refused without the judge's line and the pins
Sides come from LETTERS_LG3.json (phase.py: lab labels' line rhythm); LETTERS_LG2.json (linegap2.py: emptiness of the gap) is printed beside.
P4A, EVEN V4FIT places only. Scores = the filed per-letter score parts of READ_R2_1 and READ_DVA."""
import sys, os, json, hashlib, numpy as np
B = 'LABS/'; HERE = os.path.dirname(os.path.abspath(__file__)); T3 = B + 'first_painters/data/teach/paris4'
PARTS = {'PUB': 'r2/parts/part_T3__MB__0B__s%d.npz', 'AR': 'r2/parts/part_T3__R2AR__0B__s%d.npz', 'DVA4': 'r3/dv/parts/part_T3__DVA4__0B__s%d.npz'}; SEEDS = (511, 512, 513)
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
def stop(m): print('STOP', m); sys.exit(1)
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
def test(sd):
    """known answers on the real line / gap / place layout. Noise is per reader and letter and does NOT cancel in AR - PUB: sd = its spread per letter (.28 = what the filed intervals imply), a quarter of its variance shared by a place"""
    Z = [z for z in json.load(open(f'{HERE}/LETTERS_LG3.json')) if z[2] in (0, 1)]; g = np.array([z[2] for z in Z]); pl = np.array([z[1] for z in Z]); u, ix = np.unique(pl, return_inverse=True); e = sd / np.sqrt(2); print('line / gap letters', int((g == 0).sum()), int((g == 1).sum()))
    for frac in (0., .25, .5, .75, 1.):
        W = []
        for r in range(100):
            q = np.random.default_rng([886300, r]); own = {a: q.normal(0, e * .75 ** .5, len(g)) + q.normal(0, e * .25 ** .5, len(u))[ix] for a in ('PUB', 'DVA4', 'AR')}; D = {a: np.stack([own[a] + G * np.where(g == 0, 1, frac) + q.normal(0, .014) for _ in range(3)]) for a, G in (('PUB', 0.), ('DVA4', .043), ('AR', .143))}; W.append(lines(D, g, pl, nb=300)['word'].split(':')[0])
        print(f'spread {sd}, gap gain = {frac} of line gain:', {w: W.count(w) for w in sorted(set(W))}, flush=True)
def read(go):
    P = json.load(open(f'{HERE}/PINS3.json')); t = open(go).read(); 'LINEGAP3 MAY BE READ' in t and md5(os.path.abspath(__file__)) in t and md5(f'{HERE}/FILED_LINEGAP3.md') in t or stop('no line of the judge with these md5s'); os.path.exists(f'{HERE}/READ_LINEGAP3.json') and stop('read once already')
    for f, h in P.items(): md5(f) == h or stop(f'{f} differs from its pin')
    Z, Y = (json.load(open(f'{HERE}/LETTERS_LG{v}.json')) for v in (3, 2)); all(a[:2] == b[:2] for a, b in zip(Z, Y)) or stop('letter lists differ'); k = np.array([z[0] for z, y in zip(Z, Y) if z[2] in (0, 1) or y[2] in (0, 1, 3)]); g = np.array([Z[i][2] for i in k]); g2 = np.array([{0: 0, 1: 1, 3: 1}.get(Y[i][2], 2) for i in k]); pl = np.array([Z[i][1] for i in k]); LS, NS = {}, {}
    for a, f in PARTS.items():
        LS[a], NS[a] = [], []
        for s in SEEDS:
            q = np.load(f'{T3}/{f % s}'); S = list(json.loads(str(q['S'])).values())[0]; len(S) == len(Z) == 1642 or stop('letter count'); LS[a].append([S[i][0] for i in k]); NS[a].append([S[i][1] for i in k])          # only LINE and GAP letters of even places leave this line
        LS[a], NS[a] = np.array(LS[a], float), np.array(NS[a], float)
    D = {a: LS[a] - NS[a] for a in LS}; ok = np.isfinite(np.stack(list(D.values()))).all((0, 1)); print('letters without a score', int((~ok).sum())); ALL = {}
    for name, G in (('LINE RHYTHM: the word', g), ('EMPTY GAPS of version 2, strict and wider: beside, NO word', g2)):
        o = ok & np.isin(G, (0, 1)); gg = G[o]; O = lines({a: v[:, o] for a, v in D.items()}, gg, pl[o]); O.update(beside({a: v[:, o] for a, v in LS.items()}, {a: v[:, o] for a, v in NS.items()}, gg, pl[o]))
        if G is g2: O['word'] = 'none (beside)'
        print('==', name, '| line / gap letters', int((gg == 0).sum()), int((gg == 1).sum()), 'gap places', len(set(pl[o][gg == 1]))); show(O); ALL[name] = O
    json.dump(ALL, open(f'{HERE}/READ_LINEGAP3.json', 'w'), indent=1)
if __name__ == '__main__': test(float(sys.argv[2])) if sys.argv[1] == 'test' else read(sys.argv[2]) if sys.argv[1] == 'read' else stop('usage')
