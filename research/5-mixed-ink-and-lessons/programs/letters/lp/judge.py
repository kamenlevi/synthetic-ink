"""judge.py (lab letters, the test page + A1): one reading of a finished letter part on used judge windows, places of 32 x 32 cells.
 test                 made-up windows only
 read NAME GO         GO = file with the judge's line; needs JUDGE of NAME not to exist. Writes out/lp/JUDGE_NAME.json/.txt"""
import os, sys, json, time; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, torch, ground as G, teach as T
ME, OUT = G.ME, T.OUT; FW, RV = 'DISK/Prizes/scale128_maps/seen576', 'DISK/Prizes/LAB_LETTERS/rev576'; KEY = 'LABS/scale128/out/big1/look/KEY.json'; S3 = (511, 512, 513); SM = (1.5, 6, 12, 24)
def cells(z): a = z.reshape(128, 8, 128, 8).transpose(0, 2, 1, 3).reshape(128, 128, -1).astype(np.float32); f = np.isfinite(a); return np.where(f.mean(-1) >= .5, np.where(f, a, 0).sum(-1) / np.maximum(f.sum(-1), 1), np.nan)
def share(m): return m.reshape(128, 8, 128, 8).mean((1, 3))
PT = 'DISK/Prizes/LAB_LETTERS/lp'
def net(name): d = torch.load(f'{PT}/{name}.pt', weights_only=True); two = any(k.startswith('net.') for k in d['model']); n = __import__('teach2').Net2(d['width']) if two else T.Net(d['width']); n.two = two; n.load_state_dict(d['model']); return n.eval()
def feed(n, q):
    if getattr(n, 'two', False): import teach2; return teach2.tensor(np.stack([v[0] for v in q]), np.stack([v[1] for v in q]))
    return T.tensor(np.stack([G.norm(*v) for v in q]), np.stack([v[1] for v in q]))
def ask(n, Z):
    """cells with nan -> the letter part's map on 128 cells and its one number"""
    q = [G.fill(z) for z in Z]
    with torch.inference_mode(): o = [n(feed(n, q[i:i + 4])) for i in range(0, len(q), 4)]
    m, one = (torch.cat([v[j] for v in o]).numpy() for j in (0, 1)); return np.repeat(np.repeat(m, 2, 1), 2, 2), one
def smooth(z, px): f = np.isfinite(z); g = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), px / 8) if px / 8 > .3 else a.astype(np.float32); return np.where(f, g(np.where(f, z, 0)) / np.maximum(g(f), 1e-3), np.nan)
def scaled(z): k = np.isfinite(z); a, m, b = np.percentile(z[k], [25, 50, 75]); return (z - m) / max(b - a, .05)
def marks(m, ok, less):
    """16 squares: mean of the strongest 5 % of cells, less the square's middle or not; nan if under half is papyrus"""
    o = np.full(16, np.nan)
    for i in range(16):
        y, x = 32 * (i // 4), 32 * (i % 4); v = m[y:y + 32, x:x + 32][ok[y:y + 32, x:x + 32]]
        if len(v) >= 512: v = np.sort(v); o[i] = v[-max(len(v) // 20, 1):].mean() - (np.median(v) if less else 0)
    return o
def views(n, Z):
    """name of a mark -> windows x 16"""
    m, _ = ask(n, Z); K = [np.isfinite(z) for z in Z]; o = {'LETTER PART': np.array([marks(a, k, False) for a, k in zip(m, K)])}
    for s in SM:
        for h, g in (('eye', scaled), ('raw eye', lambda z: z)): q = [smooth(g(z), s) for z in Z]; [o.__setitem__(f"{h} {s} px{' less middle' if l else ''}", np.array([marks(a, k, l) for a, k in zip(q, K)])) for l in (False, True)]
    return o, m
ALPHA = 2.5
def compare(F, R, W, pl, B=2000):
    """F, R: lists over starts of views; W: windows x 16, written square; pl: place of each window. -> auc of each mark, letter part minus the best opponent with its interval over places"""
    pl = np.asarray(pl); u = np.unique(pl); names = list(F[0]); g = np.random.default_rng(3)
    def one(ix):
        o = {}
        for k in names: o[k] = np.mean([T.auc((a := f[k][ix])[W[ix] & np.isfinite(a)], (b := r[k][ix])[np.isfinite(b)]) for f, r in zip(F, R)])
        return o
    A = one(np.arange(len(pl))); best = max(names[1:], key=A.get); D, E, S = [], [], []
    for _ in range(B): o = one(np.concatenate([np.flatnonzero(pl == p) for p in g.choice(u, len(u))])); D.append(o[names[0]] - max(o[k] for k in names[1:])); E.append(o[names[0]] - o[best]); S.append(o[names[0]])
    assert np.isfinite(D).all() and np.isfinite(E).all(); lo, hi = np.percentile(D, [ALPHA, 100 - ALPHA]); return A, best, A[names[0]] - A[best], lo, hi, 'HELPS' if lo > 0 and np.percentile(S, ALPHA) > .5 else 'NOT SHOWN TO HELP'
def false(n, H, turned, fwd=(), bare=()):
    """share of cells over the level that 1 % of counted cells pass on the held-back turned-round teaching windows: on turned-round windows never met, and on known bare cells of forward windows"""
    o = {}
    for k in ('LETTER PART', 'eye 12 px'):
        f = (lambda Z: ask(n, Z)[0]) if k[0] == 'L' else (lambda Z: [smooth(scaled(z), 12) for z in Z]); t = np.quantile(np.concatenate([m[c] for m, c in zip(f(H[0]), H[1])]), .99); s = [float((m[np.isfinite(z)] > t).mean()) for m, z in zip(f(turned), turned)]; o[k] = [float(np.mean(s)), float(np.max(s))]
        if len(fwd): o[k].append(float(np.mean([(m[c] > t).mean() for m, z, b in zip(f(fwd), fwd, bare) if (c := np.isfinite(z) & b).sum() > 200])))
    return o
def flips(n, Z):
    """how often the one number is higher for a map as it stands than for each of its three flips (.5 = no habit), and than all three (.25)"""
    a = ask(n, Z)[1]; q = [ask(n, [z[f].copy() for z in Z])[1] for f in ((slice(None, None, -1), slice(None)), (slice(None), slice(None, None, -1)), (slice(None, None, -1),) * 2)]; return [float(np.mean(a > b)) for b in q] + [float(np.mean(a > np.max(q, 0)))]
def held():
    """held-back maps whole, upside down (as taught: never upright), and the cells that count"""
    B = G.Bare('check', near=5); return [np.where(ok, z, np.nan)[::-1].copy() for z, ok, u, _ in B.W], [(ok & ~u)[::-1] for z, ok, u, _ in B.W]
def big():
    """0343P's and 0500P2's judge windows of the quick check, RALLP_S 511 and 512 -> (windows, maps by start)"""
    sys.path.insert(0, 'LABS/bigjudge'); import quick as Q; W = [w for w in Q.windows() if w['scroll'] != '0814']; lo = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); return W, [[cells(lo(np.load(f"{Q.T9}/maps/RALLP_S_s{s}/fwd/{w['win']}.npy").astype(np.float64))) for w in W] for s in (511, 512)]
def sq(m): return m.reshape(4, 256, 4, 256).mean((1, 3)).ravel()
def inside(V, W, B, sc):
    """number 2: written squares against squares without known ink (at least half known bare) of the same scroll, mean over scrolls and starts"""
    sc = np.asarray(sc); o = {}
    for k in V[0]: o[k] = {c: float(np.mean([T.auc((a := v[k][sc == c])[W[sc == c] & np.isfinite(a)], a[B[sc == c] & np.isfinite(a)]) for v in V])) for c in np.unique(sc)}
    return o
def read(name, go):
    pt = f'{PT}/{name}.pt'; m5 = T.md5(pt); d = torch.load(pt, weights_only=True); rec = [json.loads(l) for l in open(f'{OUT}/{name}_RECORD.jsonl')]; assert max(q.get('step', 0) for q in rec) == [q['steps'] for q in rec if 'steps' in q][-1], 'REFUSED: not finished'; t = open(go).read(); assert '[the judge]' in t and name in t and m5 in t, 'REFUSED: GO must hold the judge\'s line, the name and the md5 of the net'; f = f'{OUT}/JUDGE_{name}'; assert not os.path.exists(f + '.json'), 'REFUSED: read already'
    global ALPHA; done = [q for q in os.listdir(OUT) if q.startswith('JUDGE_') and q.endswith('.json')]; ALPHA = 2.5 / (len(done) + 1); n = net(name); Z = np.load(f'{ME}/out/LAB57.npz'); P = json.load(open(f'{ME}/out/WIN57.json')); K = {v: int(i) for i, v in json.load(open(KEY)).items()}; w = sorted(json.load(open(f'{ME}/JUDGE_PART1.json'))['judge_0814']); pl = [P[q]['place'] for q in w]; assert len(w) == 28 and len(set(pl)) == 17; F, R, FZ, RZ, FM = [], [], [], [], []; un = lambda q, k: np.unpackbits(Z[f'{q}|{k}'], axis=-1)[:, :1024].astype(bool)
    for s in S3: j = json.load(open(f'{FW}/SEEN576__RALLP_S__s{s}.json'))['windows']; assert json.load(open(f'{RV}/REV576__RALLP_S__s{s}.json'))['windows'] == w; a, b = np.load(f'{FW}/SEEN576__RALLP_S__s{s}.npy', mmap_mode='r'), np.load(f'{RV}/REV576__RALLP_S__s{s}.npy', mmap_mode='r'); FZ.append([cells(np.asarray(a[j.index(K[q])])) for q in w]); RZ.append([cells(np.asarray(b[i])) for i in range(28)]); v, m = views(n, FZ[-1]); F.append(v); FM.append(m); R.append(views(n, RZ[-1])[0])
    ink, bare = np.array([sq(un(q, 'ink')) for q in w]), np.array([sq(un(q, 'bare')) for q in w]); W, U = ink >= .05, (ink == 0) & (bare >= .5); r = compare(F, R, W, pl); H = held(); bc = [share(un(q, 'bare')) >= .99 for q in w]; X = [false(n, H, q, z, bc) for q, z in zip(RZ, FZ)]; fa = float(np.mean([x['LETTER PART'][0] for x in X])); word = r[5] if fa <= .02 else f'NOT USED: false letters {100 * fa:.2f} %'
    L = [f'{name} {m5}: version {len(done) + 1} read, interval {100 - 2 * ALPHA:.1f} %. Written squares {W.sum()} of {W.size}. NUMBER 1, how often a written square stands above a turned-round one, mean of three starts'] + [f'  {k:24s}{v:.3f}' for k, v in sorted(r[0].items(), key=lambda q: -q[1])] + [f'letter part minus the best of sixteen simple marks ({r[1]}): {r[2]:+.3f} [{r[3]:+.3f}, {r[4]:+.3f}] -> {word}']
    if U.sum() >= 5: q = {k: float(np.mean([T.auc((a := f[k])[U & np.isfinite(a)], (b := g[k])[np.isfinite(b)]) for f, g in zip(F, R)])) for k in (list(F[0])[0], r[1])}; L.append(f'control, forward squares WITHOUT known ink ({U.sum()}) above turned-round ones, .5 wanted: ' + ', '.join(f'{k} {v:.3f}' for k, v in q.items()))
    L += [f'false letters, 1 % wanted, {k}: turned round {100 * np.mean([x[k][0] for x in X]):.2f} % (worst window {100 * max(x[k][1] for x in X):.1f} %), known bare cells of forward windows {100 * np.mean([x[k][2] for x in X]):.2f} %' for k in X[0]]
    fl = {k: np.mean([flips(n, z) for z in q], 0).round(3).tolist() for k, q in (('forward', FZ), ('turned round', RZ))}; L.append(f"NUMBER 3, the map as it stands above its flips (upside down, mirrored, both; all three): forward {fl['forward']}, turned round {fl['turned round']}")
    px = [[T.auc(a[(i := share(un(q, 'ink')) >= .5) & (g := np.isfinite(z))], a[c & g]), T.auc((e := smooth(scaled(z), 12))[i & g], e[c & g])] for M, Q_ in zip(FM, FZ) for a, z, q, c in zip(M, Q_, w, bc) if (share(un(q, 'ink')) >= .5).sum() > 20 and (c & np.isfinite(z)).sum() > 100]; px = np.mean(px, 0); L.append(f'side line, cells of 8 px inside a window, 0814, ink above bare: letter part {px[0]:.3f}, eye at 12 px {px[1]:.3f}')
    BW, BZ = big(); V = [views(n, z)[0] for z in BZ]; bi, bb = np.array([sq(q['mask']('ink')) for q in BW]), np.array([sq(q['mask']('bare')) for q in BW]); two = inside([{k: np.concatenate([F[s][k], V[s][k]]) for k in V[s]} for s in (0, 1)], np.concatenate([W, bi >= .05]), np.concatenate([U, (bi == 0) & (bb >= .5)]), ['0814'] * 28 + [q['scroll'] for q in BW]); L.append('NUMBER 2, side line, written squares above squares without known ink, forward only: ' + '; '.join(f"{k} " + ', '.join(f'{c} {x:.3f}' for c, x in v.items()) for k, v in two.items()))
    json.dump(dict(auc=r[0], best=r[1], gap=r[2:5], word=word, false=X, flips=fl, px=px.tolist(), number2=two, go=T.md5(go), net=m5), open(f + '.json', 'x'), indent=1); open(f + '.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print('PART DONE read')
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); r = np.random.default_rng(9); ink, bare = G.Ink('check'), G.Bare('check'); n = T.Net(32); nn = lambda: [np.where(b[1], b[0], np.nan) for b in (bare.draw(r) for _ in range(24))]; pl = np.repeat(np.arange(12), 2); W = np.ones((24, 16), bool)
    a, b = nn(), nn(); z = np.full((1024, 1024), np.nan, np.float32); z[:512] = 2; c = cells(z); say('cells: read half 2, the rest unread', np.nanmin(c) == 2 and np.isfinite(c).mean() == .5)
    va, vb = views(n, a)[0], views(n, b)[0]; q = compare([va], [vb], W, pl, 200); say(f'bare against bare gives no word ({q[5]}), best simple mark {q[0][q[1]]:.2f}', q[5] != 'HELPS' and q[0][q[1]] < .68)
    fake = {k: v.copy() for k, v in vb.items()}; fake['LETTER PART'] = va['LETTER PART'] + 50; say('a letter part that is right wins', compare([fake], [vb], W, pl, 200)[5] == 'HELPS'); fake['LETTER PART'] = va['LETTER PART'] - 50; say('one that is wrong does not', compare([fake], [vb], W, pl, 200)[5] != 'HELPS')
    keep = G.norm; G.norm = lambda z, ok: np.where(ok, z, 0).astype(np.float32); s = [G.make(ink, bare, r, 1, 6.) for _ in range(24)]; G.norm = keep; v = views(n, [np.where(k[1], k[0], np.nan) for k in s])[0]; q = compare([v], [vb], np.array([share(np.repeat(np.repeat(k[2] == 1, 8, 0), 8, 1)).reshape(4, 32, 4, 32).mean((1, 3)).ravel() >= .05 for k in s]), pl, 50); print({k: round(x, 2) for k, x in q[0].items()}); say(f'strong made writing stands out by a simple mark ({q[1]} {q[0][q[1]]:.2f})', q[0][q[1]] > .8)
    fb = [np.isfinite(z) for z in a]; f = false(n, held(), b, a, fb); say('false letters on forward bare cells are counted', len(f['LETTER PART']) == 3 and np.isfinite(f['LETTER PART'][2])); say(f'flips give four numbers {flips(n, b)}', len(flips(n, b)) == 4); q = inside([v], np.array([sq(np.repeat(np.repeat(k[2] == 1, 8, 0), 8, 1)) >= .05 for k in s]), np.array([sq(np.repeat(np.repeat(k[2] == 1, 8, 0), 8, 1)) == 0 for k in s]), ['x'] * 24); say(f"number 2 counts ({q['eye 12 px']['x']:.2f})", q['eye 12 px']['x'] > .6)
    say(f"false letters are counted: {f['eye 12 px'][0]:.3f}", 0 <= f['eye 12 px'][0] < .2); print('SELFTEST', 'PASS' if all(ok) else 'FAIL', f'{sum(ok)} of {len(ok)}')
def flipcheck(name):
    """the judge 14:47: the flip count on made-up maps first: bare ones (a third each way wanted: .5) and made lines (well above .5 wanted)"""
    n = net(name); ink, bare = G.Ink('check'), G.Bare('check'); r = np.random.default_rng(21)
    for t, k, s in (('bare', 0, None), ('creases', 4, 1.), ('thrown letters', 2, 1.), ('faint lines', 1, .5), ('lines', 1, 1.), ('strong lines', 1, 2.)): Z = [np.where(q[1], q[0], np.nan) for q in (G.make(ink, bare, r, k, s) for _ in range(120))]; print(f'{t:15s} as it stands above its flips (upside down, mirrored, both; all three): {np.round(flips(n, Z), 2).tolist()}', flush=True)
if __name__ == '__main__': flipcheck(sys.argv[2]) if sys.argv[1] == 'flips' else test() if sys.argv[1:] == ['test'] else read(sys.argv[2], sys.argv[3])
