"""lab notink spoil.py: 'what is not ink', food for Atra v9 (coord/READERWORK9.md). Damaged papyrus made from the very windows v9 learns from, as finished crops in the form of lab scale128's atra/v9.py. This Mac only; nothing of 0211; no reader is run.
TWO HALVES THAT BELONG TOGETHER, same kinds, same strengths, same places: BARE crops, damaged, label bare; and LETTER crops whose papyrus is damaged just so, label ink stays ink. With the bare half alone a net learns 'damage = no ink' and drops real letters on damaged papyrus.
KINDS: blocks (4-32 px, shuffled, hard or soft seams) | steps in brightness | bends | cracks (dark lines, sometimes bright ridges) | plates (irregular fields of other brightness) | fine pattern taken out or made too strong | layers slid apart | gaps (dark as this crop's own darkest 1 %) and px without CT (0) | the edge of the sheet
WHERE: the whole crop, a blob, a letter's outline, or all but a blob. In letter crops the damage keeps 8 px away from every px that isn't surely bare (that rim is 'unknown'), except: bends, steps and thin cracks may run over ink as well; under a crack or in a gap ink becomes 'unknown'.
Labels: 0 bare, 1 ink, 255 unknown. Only px the straightened public labels call bare are used as bare.
  spoil.py test                  made-up crops and 40 real ones: labels, untouched ink, no ink moved into bare
  spoil.py make a|p N SEED DIR   N letter crops and N bare crops with the same damage (a = 0139, p = Paris 4, half P4A, even places)
  spoil.py sheet DIR PNG         a look at 24 crops"""
import os, sys, json, time, hashlib
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_v, '1')
LB = 'LABS/'; ME = f'{LB}/notink'; sys.path.insert(0, f'{LB}/argusft/code'); import numpy as np, cv2, ftbatch as B; cv2.setNumThreads(1); C, L = 256, 17; YX = np.stack(np.meshgrid(np.arange(C), np.arange(C), indexing='ij')).astype(np.float32); LIN = np.arange(L, dtype=np.float32)
md5 = lambda f: hashlib.file_digest(open(f, 'rb'), 'md5').hexdigest(); F32 = np.float32
noise = lambda g, sig: (lambda z: z / z.std())(cv2.GaussianBlur(g.standard_normal((C, C)).astype(F32), (0, 0), sig))
def sig(m): return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)          # px outside m: how far m is; 0 inside
def layers(g):
    """which layers a change reaches: all, or a run of at least 5"""
    if g.random() < .6: return np.ones(L, F32)
    n = int(g.integers(5, L)); a = int(g.integers(0, L - n + 1)); w = np.zeros(L, F32); w[a:a + n] = 1; return w
# ---------------------------------------------------------------- kinds: (X, bare, g, mild) -> new X, px whose ink label is lost, note; label moves are returned as a field
def blocks(X, bare, g, mild):
    t = int(g.choice([4, 6, 8, 8, 10, 12, 16, 24, 32])); h = int(g.integers(1, t // 2 + 1)) if g.random() < .4 else 0; match = g.random() < .5; u = t + 2 * h; bad = np.pad((~bare).astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1); a = np.arange(C - u + 1); P = np.argwhere(bad[a + u][:, a + u] - bad[a][:, a + u] - bad[a + u][:, a] + bad[a][:, a] == 0)
    if len(P) < 60: return None
    M = u + t; o = np.zeros((L, C + 2 * M, C + 2 * M), F32); n = np.zeros(o.shape[1:], F32); r = np.minimum(1, (np.minimum(np.arange(u), np.arange(u)[::-1]) + .5) / max(2 * h, .5)).astype(F32); W = np.outer(r, r); oy, ox = (int(v) for v in g.integers(0, t, 2)); bx = lambda l: cv2.blur(l, (u, u), anchor=(0, 0), borderType=cv2.BORDER_REFLECT); den = bx(bare.astype(F32)); mean = np.stack([bx(l * bare) for l in X]) / np.maximum(den, .05) if match else None          # a place's own brightness: from bare px only, so that ink beside it lends nothing
    for y in range(-oy, C, t):
        for x in range(-ox, C, t):
            a, b = P[int(g.integers(len(P)))]; s = X[:, a:a + u, b:b + u]; yy, xx = y - h + M, x - h + M
            if match and den[min(max(y - h, 0), C - 1), min(max(x - h, 0), C - 1)] > .2: s = s + (mean[:, min(max(y - h, 0), C - 1), min(max(x - h, 0), C - 1)] - mean[:, a, b])[:, None, None]
            o[:, yy:yy + u, xx:xx + u] += W * s; n[yy:yy + u, xx:xx + u] += W
    return (o / np.maximum(n, 1e-6))[:, M:M + C, M:M + C], None, f'blocks {t}/{h}' + ('m' if match else '')
def steps(X, bare, g, mild):
    t = int(g.integers(5, 33)); a = g.uniform(3, 15 if mild else 35); m = C // t + 3; oy, ox = (int(v) for v in g.integers(0, t, 2)); f = g.standard_normal((m, m)).astype(F32)[(np.arange(C) + oy) // t][:, (np.arange(C) + ox) // t]; f = cv2.GaussianBlur(f, (0, 0), g.uniform(.7, 3)) if g.random() < .5 else f; return X + a * (f / f.std())[None] * layers(g)[:, None, None], None, f'steps {t}/{a:.0f}'
def bend(X, bare, g, mild):
    a, s = (g.uniform(1, 2.5), g.uniform(6, 14)) if mild else (g.uniform(1.5, 6), g.uniform(4, 14)); d = np.stack([noise(g, s), noise(g, s)]) * F32(a); return np.stack([cv2.remap(l, YX[1] + d[1], YX[0] + d[0], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) for l in X]), d, f'bend {a:.1f}/{s:.0f}'
def cracks(X, bare, g, mild):
    """1 to 40 wandering lines, or a net of them; dark, now and then a bright ridge"""
    m = np.zeros((C, C), np.uint8); n = int(g.choice([1, 2, 3, 6, 12, 25, 40])); w = int(g.integers(1, 3 if mild else 6)); base = g.uniform(0, np.pi)
    for _ in range(n):
        p = g.uniform(-20, C + 20, 2); th = base + (g.normal(0, .25) if g.random() < .6 else g.uniform(0, np.pi)); q = [p]
        for _ in range(int(g.integers(4, 40))): th += g.normal(0, .25); p = p + 8 * np.array([np.cos(th), np.sin(th)]); q.append(p)
        cv2.polylines(m, [np.rint(np.array(q) * 8).astype(np.int32)], False, 255, w, cv2.LINE_AA, 3)
    f = cv2.GaussianBlur(m.astype(F32) / 255, (0, 0), g.uniform(.4, 1.6)); f = f / max(f.max(), 1e-6); a = g.uniform(8, 50) * (1 if g.random() < .2 else -1); return X + a * f[None] * layers(g)[:, None, None], f > .3, f'cracks {n}/{w}/{a:.0f}'
def plates(X, bare, g, mild):
    n = int(g.integers(6, 120)); p = g.uniform(0, C, (n, 2)).astype(F32); q = YX.reshape(2, -1).T + np.stack([noise(g, 6), noise(g, 6)], -1).reshape(-1, 2) * F32(g.uniform(0, 4)); i = ((q[:, None] - p[None]) ** 2).sum(-1).argmin(1).reshape(C, C); f = g.standard_normal(n).astype(F32)[i]; f = cv2.GaussianBlur(f, (0, 0), g.uniform(.5, 2)) if g.random() < .6 else f; a = g.uniform(3, 15 if mild else 30); return X + a * f[None] * layers(g)[:, None, None], None, f'plates {n}/{a:.0f}'
def fine(X, bare, g, mild):
    s = g.uniform(.8, 2.5); D = X - np.stack([cv2.GaussianBlur(l, (0, 0), s) for l in X]); a = g.uniform(-1, -.4) if g.random() < .5 else g.uniform(.4, 1.2 if mild else 4); return X + a * D, None, f'fine {s:.1f}/{a:+.1f}'
def slide(X, bare, g, mild):
    a = g.uniform(1, 2 if mild else 8); th = g.uniform(0, 2 * np.pi); z = (LIN - 8) / 8 if g.random() < .5 else (LIN >= g.integers(4, 13)).astype(F32); return np.stack([cv2.warpAffine(l, np.float32([[1, 0, a * np.cos(th) * q], [0, 1, a * np.sin(th) * q]]), (C, C), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for l, q in zip(X, z)]), ('slide', [np.float32([[1, 0, a * np.cos(th) * q], [0, 1, a * np.sin(th) * q]]) for q in z]), f'slide {a:.0f}'
def air(X, g):
    """how a gap looks here: this crop's own darkest 1 %, layer by layer, with a little of the papyrus's own noise"""
    v = X[:, ::4, ::4].reshape(L, -1); lo = np.percentile(v, 1, 1).astype(F32); return np.maximum(lo[:, None, None] + (X - X.mean((1, 2), keepdims=True)) * F32(.12) + noise(g, 1.)[None] * 2, 1)
def gaps(X, bare, g, mild, edge=False):
    if edge: th = g.uniform(0, 2 * np.pi); f = (YX[0] - C / 2) * np.cos(th) + (YX[1] - C / 2) * np.sin(th) + noise(g, g.uniform(4, 20)) * g.uniform(1, 10); m = f > g.uniform(.1, .42) * C
    else: f = noise(g, g.uniform(3, 18)); m = f > np.quantile(f, 1 - g.uniform(.01, .18))
    if g.random() < .5: Y = X.copy(); Y[:, m] = 0; return Y, m, ('edge' if edge else 'holes') + ' no CT'
    w = np.clip(1 - sig(m) / g.uniform(1, 4), 0, 1).astype(F32); return X + w[None] * (air(X, g) - X), w > .1, ('edge' if edge else 'gaps') + ' dark'
edge = lambda X, bare, g, mild: gaps(X, bare, g, mild, True)
KIND = dict(blocks=(blocks, .2), steps=(steps, .14), bend=(bend, .12), cracks=(cracks, .18), plates=(plates, .08), fine=(fine, .1), slide=(slide, .05), gaps=(gaps, .08), edge=(edge, .05)); NM = list(KIND); PR = np.array([KIND[k][1] for k in NM]); PR = PR / PR.sum(); OVER = ('steps', 'bend', 'cracks', 'plates', 'fine', 'gaps', 'edge')          # OVER: may run over ink (mild)
# ---------------------------------------------------------------- one crop
def where(g, outline):
    """soft map 0 .. 1 of the damaged part"""
    k = g.random()
    if k < .3:
        if outline is None or g.random() < .2: return np.ones((C, C), F32), 'whole'
        return np.clip((sig(np.roll(outline, tuple(int(v) for v in g.integers(0, C, 2)), (0, 1))) - 2) / 6, 0, 1).astype(F32), 'whole but islands'          # intact places in the shape of letters, WITHOUT ink, with the same soft rim: else 'the one intact patch' would mean ink
    if k < .55 and outline is not None: m = outline; n = 'letter-shaped'
    else: f = noise(g, g.uniform(8, 40)); m = f > np.quantile(f, 1 - g.uniform(.08, .6)); n = 'blob'
    if g.random() < .25: m = ~m; n = 'all but ' + n
    s = g.uniform(0, 4) if g.random() < .5 else 0; return (np.clip(1 - sig(m) / s, 0, 1) if s > .3 else m).astype(F32), n
def spoil(x, y, g, outline=None):
    """one crop of v9's own food (uint8, 17 x 256 x 256) and its label -> the same crop damaged, its label, notes. Ink px stay ink or become unknown, never bare; bare px stay bare or become unknown"""
    hole0 = (x == 0).all(0); X = x.astype(F32); y = y.copy(); y[hole0] = 255; H = hole0.copy(); note = []
    for _ in range(int(g.choice([1, 2, 3], p=[.6, .3, .1]))):
        k = NM[int(g.choice(len(NM), p=PR))]; over = k in OVER and g.random() < .4; r = KIND[k][0](X, (y == 0) & ~H, g, over)
        if r is None: k = 'steps'; r = steps(X, None, g, over)
        Y, lost, t = r; w, n = where(g, outline) if k not in ('gaps', 'edge') else (np.ones((C, C), F32), 'there')
        if over: safe = np.ones((C, C), F32)
        else: d = sig(y != 0); safe = np.clip((d - 2) / 6, 0, 1).astype(F32)          # keeps off every px that isn't surely bare
        w = w * safe; on = w > .02; new = y.copy(); near = on & (y != 0) if over else (sig(y == 1) <= 8) & on
        if isinstance(lost, np.ndarray) and lost.ndim == 3:          # bend: labels go along; where the change fades in or out the label must agree on both sides
            z = cv2.remap(y, YX[1] + lost[1], YX[0] + lost[0], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT); new = np.where(~on, y, np.where(z == y, y, np.where(w > .98, z, 255))).astype(np.uint8); Hz = cv2.remap(H.astype(np.uint8), YX[1] + lost[1], YX[0] + lost[0], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) > 0; new[on & Hz] = 255; D = cv2.remap(cv2.dilate((y != 0).astype(np.uint8), np.ones((5, 5), np.uint8)), YX[1] + lost[1], YX[0] + lost[0], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) > 0; new[on & D & (new == 0)] = 255
        elif isinstance(lost, tuple):          # slide: every layer brings its own papyrus
            D = cv2.dilate((y != 0).astype(np.uint8), np.ones((5, 5), np.uint8)); D = np.any([cv2.warpAffine(D, m, (C, C), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT) > 0 for m in lost[1]], 0); new[on & D & (new == 0)] = 255; new[on & (y == 1) & over] = 255
        elif isinstance(lost, np.ndarray): new[on & lost & (y == 1)] = 255
        if not over: new[near & (y != 1)] = 255
        if t.endswith('no CT'): cut = lost & (w > .5); X = X.copy(); X[:, cut] = 0; H = H | cut; new[cut] = 255
        else: X = X + w[None] * (Y - X)
        y = new; note.append(f"{t} {n}{' over ink' if over else ''}")
    X = np.clip(np.rint(X), 0, 255).astype(np.uint8); X[:, (X == 0).all(0)] = 1; X[:, H] = 0; y[H] = 255; return X, y, note
# ---------------------------------------------------------------- food
def pools(k):
    """the windows atra9.py itself takes (ftbatch.sources: KEEP list, EVEN places of half P4A)"""
    A, Q = B.sources('A'), B.sources('B') if k == 'a' else None
    if k == 'a': return list({v.name: v for v in A['K'] + A['N'] + Q['N']}.values())
    return A['P']          # 88 windows; the judge 13:40:44: all of half P4A may give ink, bare pieces and ground for v9 and its children
def draw(S, want, g): return B.draw(dict(z=S), 'z' + want, g)
def outline(S, g): w, r, c = draw(S, 'L', g); return w.ys[r:r + C, c:c + C] == 1
def one(S, want, seed, j):
    """crop number j. The damage is drawn from seed and j alone, so letter crop j and bare crop j get the same kinds, strengths and places: damage alone never tells whether ink is there"""
    g = np.random.default_rng([20261222, seed, want == 'L', j])
    for t in range(20):
        w, r, c = draw(S, want, g); x, y = np.array(w.x[:, r:r + C, c:c + C]), w.ys[r:r + C, c:c + C].copy(); d = np.random.default_rng([20261223, seed, j, t]); X, Y, n = spoil(x, y, d, outline(S, d))
        if (Y == 1).sum() >= 300 if want == 'L' else (Y == 0).sum() >= C * C // 5 and not (Y == 1).any(): return X, Y, (want, w.name, r, c, *n)
    sys.exit('REFUSED: no crop with enough left')
def make(k, n, seed, d):
    """lab scale128's form (atra/v9.py, Ready): v.npy b.npy = letter crops, v_bare.npy b_bare.npy = bare crops, pair.npy = the bare crop with the same damage; plus the record: INFO.json, CROPS.json, WINDOWS.txt"""
    import shutil; n, seed = int(n), int(seed); free = shutil.disk_usage('DISK/').free / 1e9; gb = 2 * n * 18 * C * C / 1e9; free - gb >= 90 or sys.exit(f'REFUSED: T9 has {free:.0f} GB'); os.makedirs(d); S = pools(k); t0 = time.time(); log = dict(L=[], B=[]); NMS = dict(L=('v', 'b'), B=('v_bare', 'b_bare')); f = {q: open(f'{d}/{q}.part', 'wb') for v in NMS.values() for q in v}
    for q in f: np.lib.format.write_array_header_1_0(f[q], dict(descr='|u1', fortran_order=False, shape=(n, L, C, C) if q[0] == 'v' else (n, C, C)))
    for j in range(n):
        for want in 'LB': X, Y, t = one(S, want, seed, j); f[NMS[want][0]].write(X.tobytes()); f[NMS[want][1]].write(Y.tobytes()); log[want].append(t[1:])
        if j % 200 == 199: print(j + 1, 'of', n, 'pairs', f'{time.time() - t0:.0f} s', flush=True)
    for q in f: f[q].close(); os.replace(f'{d}/{q}.part', f'{d}/{q}.npy')
    np.save(f'{d}/pair.npy', np.arange(n)); json.dump(log, open(f'{d}/CROPS.json', 'w')); W = sorted({t[0] for v in log.values() for t in v}); open(f'{d}/WINDOWS.txt', 'w').write('\n'.join(W) + '\n')
    json.dump(dict(name=f"notink_{'0139' if k == 'a' else 'p4'}", what=f"{n} letter crops on damaged papyrus and {n} bare crops with the same damage; {'0139, own scans, soft false' if k == 'a' else 'Paris 4, half P4A, even places, NOT filtered yet: soft true'}; labels straight; THIS MAC ONLY", seed=seed, pairs=n, windows=len(W), md5={q: md5(f'{d}/{q}.npy') for q in (*f, 'pair')}, code=md5(os.path.abspath(__file__)), ftbatch=md5(B.__file__), numpy=np.__version__, cv2=cv2.__version__), open(f'{d}/INFO.json', 'w'), indent=1); print('DONE', d, f'{time.time() - t0:.0f} s', flush=True)
def sheet(d, png):
    A = {q: np.load(f'{d}/{q}.npy', mmap_mode='r') for q in ('v', 'b', 'v_bare', 'b_bare')}; T = json.load(open(f'{d}/CROPS.json')); r = []
    for j in range(24): u, e_ = ('', 'L') if j % 2 == 0 else ('_bare', 'B'); i = np.asarray(A['v' + u][j // 2, 8]).copy(); q = cv2.cvtColor(i, cv2.COLOR_GRAY2BGR); m = np.asarray(A['b' + u][j // 2]); e = lambda v: (cv2.dilate((m == v).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (m != v); q[e(1)] = (0, 0, 255); q[(m == 255) & ((YX.sum(0) % 6) == 0)] = (200, 120, 0); cv2.putText(q, f'{j // 2} {e_} ' + ' | '.join(T[e_][j // 2][3:])[:42], (3, 11), 0, .32, (0, 255, 255), 1); r.append(q)
    cv2.imwrite(png, np.vstack([np.hstack(r[a:a + 6]) for a in range(0, 24, 6)]))
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); g = np.random.default_rng(3); T = []; bad = {k: 0 for k in ('ink to bare', 'bare to ink', 'ink grey in bare', 'zero')}; seen = {}; t0 = time.time()
    for j in range(240):          # made-up: bare papyrus 60 to 140 grey, 'ink' 230 to 250, so that any ink px that got into a bare place shows
        m = noise(g, 14) > .9; x = np.clip(100 + 12 * np.stack([noise(g, 1.5) for _ in range(L)]), 60, 140); x[:, m] = 240; y = np.where(m, 1, np.where(sig(m) <= 3, 255, 0)).astype(np.uint8); X, Y, n = spoil(x.astype(np.uint8), y, np.random.default_rng([5, j]), None); names = ' '.join(n); [seen.__setitem__(k, seen.get(k, 0) + 1) for k in ('blocks', 'steps', 'bend', 'cracks', 'plates', 'fine', 'slide', 'holes no', 'gaps dark', 'edge') if k in names]
        plain = not any(q in names for q in ('bend', 'slide')); bad['ink to bare'] += plain and int(((y == 1) & (Y == 0)).sum()); bad['bare to ink'] += plain and int(((y == 0) & (Y == 1)).sum()); T.append((names, Y))
        if all(q.split()[0] in ('blocks', 'bend', 'slide') for q in n) and not any('over ink' in q for q in n): bad['ink grey in bare'] += int((X.max(0)[Y == 0] > 185).sum())
        bad['zero'] += int(((X == 0).all(0) & (Y != 255)).sum())
    say(f'made-up crops: no ink px called bare, no bare px called ink, no ink grey under a bare label (blocks, bend, slide), px without CT always unknown: {bad}', not any(bad.values())); say(f'every kind drawn: {seen}', len(seen) == 10); print(f'{(time.time() - t0) / 240:.2f} s a crop')
    S = pools('a')[:12]; same = 0; tot = 0; kept = []
    for j in range(20):
        a = one(S, 'L', 1, j); b = one(S, 'L', 1, j); same += np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]); n = ' '.join(a[2][4:]); w = next(v for v in S if v.name == a[2][1]); r, c = a[2][2:4]; x, y = np.asarray(w.x[:, r:r + C, c:c + C]), w.ys[r:r + C, c:c + C]; kept.append((a[1] == 1).sum() / max((y == 1).sum(), 1))
        if 'over ink' not in n: tot += 1; m = (y == 1) & (a[1] == 1); assert np.array_equal(x[:, m], a[0][:, m]), n
    say(f'real letters: the same number gives the same crop, 20 of 20; ink untouched bit for bit in all {tot} crops without damage over ink; ink px kept, middle {np.median(kept):.2f}, least {min(kept):.2f}', same == 20); q = [one(S, 'B', 1, j) for j in range(20)]; say('real bare crops: no ink label', not any((v[1] == 1).any() for v in q)); print(sum(ok), 'of', len(ok), 'PASS'); sys.exit(sum(ok) != len(ok))
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(test=test, make=make, sheet=sheet)[c](*a)
