"""two.py: the two prints the judge allowed at 23:53:49 (FIXES_BATCH.md 2e3b356b). Beside a score, no vote, no training.
(a) BARE: the share of bare papyrus px a reader calls ink, at the cut that keeps half of the clear letters' ink px. Bare = px.allow_of, the scorer's own bare px (on papyrus, teacher's map low, at least 8 px from any labelled ink).
(b1) RIM, added by the lab: how much of the 3 px just outside a clear letter lies above the same cut; it shows directly who draws wider.
(b2) WIDTH: every finished map widened (grey dilation) and narrowed (erosion) by 1 and 2 px with a disc, scored again. Word 'partly width' if the candidate's gap, both maps changed to the width that suits the parent best, is less than half the gap as drawn. Beside it: each at its own best width.
How: clear3.score runs UNCHANGED on the clear letters; two hooks read the map and the bare px it already makes. Its own score file is written as always and must equal the filed one, letter by letter, within 1e-4 ('same').
  score LIST.json START WEIGHTS_DIR F.npz GO TAG [TAG ...]    as clear3.score (GPU, about 5.5 GB). Writes F.npz and F.two.npz. GO = clear3's lines plus one of the judge's with 'TWO PRINTS MAY RUN' and this file's md5
  same F.npz FILED.npz                                         the known answer
  read LIST.json OUT GO PARENT CAND[,CAND...] F [F ...]        F = the F.npz of each start; tags <arm>_p<start>_b<start>, or START
  selftest"""
import sys, os, json, types; CL = 'LABS/first_painters/loop/ft/clear'; sys.path[:0] = [CL, 'LABS/redteam/segments']; import clear3 as C, segerr, numpy as np, cv2; from scipy import stats
S, Q = C.S, C.Q; ME = os.path.abspath(__file__); PIN = {C.__file__: 'a41f50aab5450ff405b2acbe929eefec', segerr.__file__: '42fa1cb72bc5f5f47ae0434583795672'}
for f, m in PIN.items(): Q.md5f(f) == m or Q.stop(f'{f} is not {m[:8]}')
RS = (-2, -1, 0, 1, 2); RIM = 3; STEP, LIM = .005, 20.; NB = int(round(2 * LIM / STEP)) + 1
def disc(r): a = np.arange(-r, r + 1); return (a[:, None] ** 2 + a[None] ** 2 <= r * r).astype(np.uint8)
def width(M, r): return M if r == 0 else (cv2.dilate if r > 0 else cv2.erode)(M, disc(abs(r)))
def hist(p): p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12); return np.bincount(np.clip(np.rint((np.log(p) - np.log1p(-p) + LIM) / STEP), 0, NB - 1).astype(int), minlength=NB)
def share(I, B):
    """I, B = px counts by map value (..., NB): share of bare px above the value that halves the ink px; px in the cut's own bin count half"""
    c = np.cumsum(I, -1); k = (c >= c[..., -1:] / 2).argmax(-1); b = np.cumsum(B, -1); up = np.take_along_axis(b, k[..., None], -1)[..., 0]; at = np.take_along_axis(B, k[..., None], -1)[..., 0]; return 1 - (up - at / 2) / b[..., -1]
class Hook:
    """stands in for px.smooth, px.allow_of and score_ft.maps; hands back exactly what they return"""
    def __init__(s, px, maps, K, ntag):
        s.px, s.m0, s.s0, s.a0 = px, maps, px.smooth, px.allow_of; s.K = K; s.ws = sorted({e['w'] for e in K}); s.c = -1; s.i = 0; s.al = None; s.n = ntag; s.ink = np.zeros((ntag, len(s.ws), NB), np.int64); s.bare = np.zeros_like(s.ink); s.rim = np.zeros_like(s.ink); s.L = np.full((2, len(RS), ntag, len(K)), np.nan)
    def maps(s, *a): s.c += 1; s.i = 0; s.al = None; return s.m0(*a)
    def allow(s, *a): s.al = s.a0(*a); return s.al
    def smooth(s, M):
        sm = s.s0(M)
        if s.al is None: Q.stop('the map came before its bare px')
        w = s.ws[s.c]; E = [(j, e) for j, e in enumerate(s.K) if e['w'] == w]; cut = lambda m, e, p: m[p[0]:p[0] + e['k'].shape[0], p[1]:p[1] + e['k'].shape[1]][e['k']]; ink = np.zeros(M.shape, bool)
        for _, e in E: y, x = e['own']; ink[y:y + e['k'].shape[0], x:x + e['k'].shape[1]] |= e['k']
        s.ink[s.i, s.c] = hist(sm[ink]); s.bare[s.i, s.c] = hist(sm[s.al]); far = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); s.rim[s.i, s.c] = hist(sm[(far > 0) & (far <= RIM)])
        for q, r in enumerate(RS):
            m = sm if r == 0 else s.s0(width(np.ascontiguousarray(M), r)); sb = np.sort(m[s.al]); rk = lambda e, p: float(s.px.rank_in(sb, cut(m, e, p)).mean())
            for j, e in E: s.L[0, q, s.i, j] = rk(e, e['own']); s.L[1, q, s.i, j] = float(np.mean([rk(e, p) for p in e['near']]))
        s.i += 1; return sm
def score(lst, start, wd, f, go, *tags):
    t = open(go).read() if os.path.exists(go) else ''; any('[the judge]' in l and 'TWO PRINTS MAY RUN' in l and Q.md5f(ME) in l for l in t.splitlines()) or Q.stop("GO lacks the judge's 'TWO PRINTS MAY RUN' with this file's md5"); os.path.exists(f + '.two.npz') and Q.stop('done already'); run(lst, start, wd, f, go, tags, C.score)
def run(lst, start, wd, f, go, tags, scorer):
    H = {}; fr, m0 = Q.frozen, S.maps
    def frozen():
        R2, px, a2, torch = fr()
        if 'px' not in H: H['px'] = px; H['old'] = px.smooth, px.allow_of; px.smooth = lambda M: H['h'].smooth(M); px.allow_of = lambda *a: H['h'].allow(*a)
        return R2, px, a2, torch
    def maps(*a):
        if 'h' not in H: px = H['px']; new = px.smooth, px.allow_of; px.smooth, px.allow_of = H['old']; H['h'] = Hook(px, m0, Q.letters(H['half'])[1], len(tags)); px.smooth, px.allow_of = new
        return H['h'].maps(*a)
    H['half'] = json.load(open(lst))['half']; Q.frozen, S.maps = frozen, maps
    try: scorer(lst, start, wd, f, go, *tags)
    finally:
        Q.frozen, S.maps = fr, m0
        if 'px' in H: H['px'].smooth, H['px'].allow_of = H['old']
    h = H['h']; z = np.load(f, allow_pickle=False); (h.c == len(h.ws) - 1 and h.i == len(tags) and np.isfinite(h.L).all() and np.array_equal(h.L[0, 2], z['letter']) and np.array_equal(h.L[1, 2], z['bare'])) or Q.stop('width 0 is not the scorer itself')
    pl = np.array([next(e['place'] for e in h.K if e['w'] == w) for w in h.ws]); np.savez(f + '.tmp.npz', letter=h.L[0], near=h.L[1], ink=h.ink, bare=h.bare, rim=h.rim, wplace=pl, place=z['place'], names=z['names'], start=int(start), half=z['half'], code=Q.md5f(ME), scored=Q.md5f(f)); os.replace(f + '.tmp.npz', f + '.two.npz'); print('TWO PRINTS SAVED', Q.md5f(f + '.two.npz'))
def same(f, g):
    a, b = np.load(f, allow_pickle=False), np.load(g, allow_pickle=False); n = [str(x) for x in b['names']]; ii = [(i, i) for i in range(len(n))] if n == [str(x) for x in a['names']] else [(i, n.index(str(x))) for i, x in enumerate(a['names']) if str(x) in n]; ii and np.array_equal(a['place'], b['place']) or Q.stop('nothing to compare'); d = max(float(np.abs(a[k][i] - b[k][j]).max()) for i, j in ii for k in ('letter', 'bare')); print(f'KNOWN ANSWER: {len(ii)} readers, {a["letter"].shape[1]} letters, largest difference {d:.1e}:', 'PASS' if d <= 1e-4 else 'FAIL'); return d <= 1e-4
class Wt:
    """one set of draws for all readers: places (rng 59) and whole segments (rng 60), as in segerr.py"""
    def __init__(s, wpl, N=1000):
        s.u, s.g = np.unique(wpl, return_inverse=True); s.sn, sg = np.unique([segerr.segment(p) for p in s.u], return_inverse=True); n, G = len(s.u), len(s.sn); s.G = G; r = np.random.default_rng(59); s.P = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(N)]).astype(np.float32); r = np.random.default_rng(60); s.S = np.stack([np.bincount(r.integers(0, G, G), minlength=G) for _ in range(N)]).astype(np.float32)[:, sg]; s.k = (G / (G - 1)) ** .5
    def by(s, H): o = np.zeros((len(s.u), NB), np.float32); np.add.at(o, s.g, H.astype(np.float32)); return o
    def draws(s, I, B): i, b = s.by(I), s.by(B); return share(s.P @ i, s.P @ b), share(s.S @ i, s.S @ b)
def interval(est, dp, ds, k, G, npl):
    """est = one gap a start; dp, ds = draws of the mean gap over places and segments. The larger error, start spread added, degrees of freedom by Welch-Satterthwaite; 95 %, this row's own"""
    n = len(est); a, b = float(dp.std(ddof=1)), float(ds.std(ddof=1)) * k; e, d = (b, G - 1) if b > a else (a, npl - 1); v = float(np.var(est, ddof=1)) / n; df = (e * e + v) ** 2 / (e ** 4 / d + v * v / (n - 1)) if e * e + v > 0 else 1.; return float(np.mean(est)), float(stats.t.ppf(.975, df) * (e * e + v) ** .5), df, 'segments' if b > a else 'places'
def analyse(Z, parent, cands):
    """Z = one dict a start: name -> (ink, bare, letter - near by width), with wplace, place"""
    w = Wt(Z[0]['wplace']); arms = [parent] + cands; T = []; J = {}; val, D = {}, {}
    for a in arms: val[a] = [float(share(z[a][0].sum(0), z[a][1].sum(0))) for z in Z]; D[a] = [w.draws(z[a][0], z[a][1]) for z in Z]
    T.append(f"(a) BARE PAPYRUS CALLED INK, at the cut that keeps half of the clear letters' ink px ({len(Z)} starts, {len(w.u)} places, {w.G} segments). Lower is better; no vote.")
    for a in arms:
        T.append(f"    {a}: {np.mean(val[a]):.3f}, starts {' / '.join(f'{x:.3f}' for x in val[a])}"); J[a] = dict(share=val[a])
        if a != parent: g, h, df, un = interval(np.subtract(val[a], val[parent]), np.mean([x[0] - y[0] for x, y in zip(D[a], D[parent])], 0), np.mean([x[1] - y[1] for x, y in zip(D[a], D[parent])], 0), w.k, w.G, len(w.u)); word = 'MORE FALSE INK than the parent: carry this line into T3 and 0211' if g - h > 0 else 'less than the parent' if g + h < 0 else 'no difference shown'; T.append(f'        minus {parent} {g:+.3f} [{g - h:+.3f}, {g + h:+.3f}], error from {un}, {df:.1f} degrees of freedom: {word}'); J[a].update(gap=g, hw=h, df=df, unit=un, word=word)
    T.append(f"(b1) HOW WIDE IT DRAWS: share of the {RIM} px just outside a clear letter's outline that lies above the same cut. Half of the inside does, in every reader. No vote.")
    for a in arms:
        rv = [float(share(z[a][0].sum(0), z[a][3].sum(0))) for z in Z]; T.append(f"    {a}: {np.mean(rv):.3f}, starts {' / '.join(f'{x:.3f}' for x in rv)}"); J[a]['rim'] = rv
        if a != parent: x = [w.draws(z[a][0], z[a][3]) for z in Z]; y = [w.draws(z[parent][0], z[parent][3]) for z in Z]; g, h, df, un = interval(np.subtract(rv, J[parent]['rim']), np.mean([p[0] - q[0] for p, q in zip(x, y)], 0), np.mean([p[1] - q[1] for p, q in zip(x, y)], 0), w.k, w.G, len(w.u)); rw = 'DRAWS WIDER than the parent' if g - h > 0 else 'draws narrower' if g + h < 0 else 'no difference shown'; T.append(f'        minus {parent} {g:+.3f} [{g - h:+.3f}, {g + h:+.3f}], {df:.1f} degrees of freedom: {rw}'); J[a].update(rimgap=g, rimhw=h, rimword=rw)
    P = Q.Places(Z[0]['place']); m = {a: np.array([[P.f(x) for x in z[a][2]] for z in Z]).mean(0) for a in arms}; best = {a: int(np.argmax(m[a])) for a in arms}; T.append('(b2) WIDTH, map widened (+) or narrowed (-) by px; what the clear-letter score gains against the map as drawn. No vote.')
    for a in arms: T.append(f"    {a}: " + ', '.join(f'{r:+d} px {m[a][q] - m[a][2]:+.4f}' for q, r in enumerate(RS) if r)); J[a]['width'] = [float(x - m[a][2]) for x in m[a]]
    for a in cands:
        g0, q = m[a][2] - m[parent][2], best[parent]; g1, g2 = m[a][q] - m[parent][q], m[a][best[a]] - m[parent][q]; word = "no gain as drawn, so no word" if g0 <= 0 else 'PARTLY WIDTH' if g1 < g0 / 2 else 'not flagged as width'; T.append(f"    {a} minus {parent}: as drawn {g0:+.4f}; both at the parent's best width ({RS[q]:+d} px) {g1:+.4f}: {word}. Beside, each at its own best ({RS[best[a]]:+d} px) {g2:+.4f}"); J[a].update(gap0=float(g0), gap1=float(g1), gap2=float(g2), wword=word)
    return T, J
def read(lst, out, go, parent, cands, *F):
    t = open(go).read(); any('[the judge]' in l and 'TWO PRINTS MAY RUN' in l and Q.md5f(ME) in l for l in t.splitlines()) or Q.stop('no line of the judge'); os.path.exists(out + '.json') and Q.stop('read already'); len(F) >= 2 or Q.stop('two starts at least'); C4 = cands.split(','); Z, st = [], []
    for f in F:
        z = np.load(f + '.two.npz', allow_pickle=False); str(z['code']) == Q.md5f(ME) and str(z['scored']) == Q.md5f(f) or Q.stop(f'{f}: other code or another score file'); all(map(Q.even, z['place'])) or Q.stop('odd place'); s = int(z['start']); st.append(s); n = [str(x) for x in z['names']]; at = lambda a: n.index(a if a == 'START' else f'{a}_p{s}_b{s}'); Z.append(dict({a: (z['ink'][at(a)], z['bare'][at(a)], z['letter'][:, at(a)] - z['near'][:, at(a)], z['rim'][at(a)]) for a in [parent] + C4}, wplace=z['wplace'], place=z['place']))
    len(set(st)) == len(st) and all(np.array_equal(z['place'], Z[0]['place']) and np.array_equal(z['wplace'], Z[0]['wplace']) for z in Z) or Q.stop('starts or letters differ'); T, J = analyse(Z, parent, C4); T.append('Clear letters only, raw screen units. Two prints beside the score; they decide nothing. The word of (b2) is weak: on made-up maps winners by width alone lost only 24 to 32 % when marks were faint, and winners by contrast alone up to 68 % when they were clear. Read (b1) first; it sees ink drawn beyond the outline, not a parent that draws too narrow.'); print('\n'.join(T)); open(out + '.log', 'w').write('\n'.join(T) + '\n'); json.dump(dict(rows=J, starts=st, code=Q.md5f(ME), list=Q.md5f(lst)), open(out + '.json', 'x'), indent=1)
def selftest():
    import selftest_two as X; return X.main(sys.modules[__name__])
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; sys.exit(0 if selftest() else 1) if c == 'selftest' else sys.exit(0 if same(*a) else 1) if c == 'same' else dict(score=score, read=read)[c](*a)
