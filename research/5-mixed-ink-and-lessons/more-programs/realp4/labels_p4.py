"""
ink: share of ink per mesh cell on every piece, closed and repeated papyrus empty first -> out/ink/. marks: the 800-window sample of the 23 June pieces with both maps -> out/marks/. read: the tables."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, glob, numpy as np, cv2; from scipy import ndimage as ndi; cv2.setNumThreads(1); os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = str(1 << 40)
N, MINA, CLEAR, INK, BL = 512, 29, 208, 128, 64; K = 9.362 / 19.2
def pic(s, k): a = cv2.imdecode(np.fromfile(f'dl_maps/{s}__{k}.jpg', np.uint8), cv2.IMREAD_GRAYSCALE); assert a is not None, (s, k); return a
def up(m, y, x, h, w):
    """mesh-cell mask (cell = 40 x 10 px here) on px y..y+h, x..x+w"""
    r, c = np.arange(y, y + h) // 40, np.arange(x, x + w) // 10; ok = (r < m.shape[0])[:, None] & (c < m.shape[1])[None]; return m[np.ix_(np.minimum(r, m.shape[0] - 1), np.minimum(c, m.shape[1] - 1))] & ok
def ink(p, of):
    J = json.load(open('out/STOCK_AREA.json')); F = np.load('out/FREE_2mm.npz'); os.makedirs('out/ink', exist_ok=True)
    for s in J['order'][p::of]:
        if os.path.exists(f'out/ink/{s}.npz'): continue
        a = pic(s, 'new'); m = F[s]; R, C = m.shape; O = np.zeros((3, R, C), np.float32)
        for r in range(min(R, a.shape[0] // 40)):
            q = a[r * 40:r * 40 + 40]; c = min(C, q.shape[1] // 10); q = q[:, :c * 10] * m[r, :c].repeat(10)[None]; [O[i, r, :c].__iadd__((q >= t).reshape(40, c, 10).mean((0, 2))) for i, t in enumerate((INK, CLEAR, 64))]
        np.savez_compressed(f'out/ink/{s}.npz', ink=O[0], clear=O[1], over64=O[2], shape=a.shape); print(s, a.shape, 'ink share of free papyrus', round(float(O[0][m].mean()) if m.any() else 0, 4), flush=True)
def fit(cl, P, b):
    H, W = cl.shape; c = np.ones(W, bool); c[max(0, (b - 1) * BL):(b + 2) * BL] = False; r = ndi.gaussian_filter1d(cl[:, c].mean(1), 6); y = np.arange(H); A = np.c_[np.ones(H), np.cos(2 * np.pi * y / P), np.sin(2 * np.pi * y / P)]; k = np.linalg.lstsq(A, r, rcond=None)[0]; v = r.var()
    if v <= 0 or r.mean() < .01 or 1 - ((r - A @ k) ** 2).mean() / v < .3 or np.hypot(k[1], k[2]) < .5 * max(k[0], 1e-6): return None
    return np.arctan2(k[2], k[1])
dist = lambda y, ph, P: np.abs((y / P * 2 * np.pi - ph + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi)
def clear_of(t, p):
    lab, n = ndi.label((t >= INK) & p); a = np.bincount(lab.ravel(), minlength=n + 1); M = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if a[i] < MINA: continue
        k = lab[sl] == i; med = float(np.median(t[sl][k])); y, x = np.nonzero(k); M.append(dict(id=i, area=int(a[i]), med=med, clear=med >= CLEAR, y=float(y.mean() + sl[0].start), x=float(x.mean() + sl[1].start), sl=(sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)))
    return lab, M, np.isin(lab, [m['id'] for m in M if m['clear']])
def pitch(R):
    ac = []
    for r in R:
        r = ndi.gaussian_filter1d(r, 6)
        if r.max() < .05: continue
        r = r - r.mean(); n = len(r); ac.append(np.array([(r[:n - l] * r[l:]).sum() / (n - l) for l in range(0, 420)]) / max(r.var(), 1e-9))
    m = np.mean(ac, 0) if ac else None; return (122 + int(np.argmax(m[122:415])), float(m[122:415].max()), len(ac)) if ac else (350, 0., 0)
def seen(o, lab, m, fr, rng):
    a, b, c, d = m['sl']; k = lab[a:b, c:d] == m['id']; h, w = k.shape; me = float(o[a:b, c:d][k].mean()); V = []
    if h > N or w > N: return me, None
    for y, x in zip(rng.integers(0, N - h + 1, 600), rng.integers(0, N - w + 1, 600)):
        if fr[y:y + h, x:x + w][k].all(): V.append(o[y:y + h, x:x + w][k].mean())
        if len(V) == 40: break
    return me, (float(np.mean(np.array(V) < me)) if len(V) >= 20 else None)
def sample(J, F):
    """the windows: piece, y, x; at least 90 % free papyrus"""
    B = [s for s, g in zip(J['order'], J['group']) if g == 0]; rng = np.random.default_rng(970001); L = [(s, y, x) for s in B for y in range(0, F[s].shape[0] * 40 - N, N) for x in range(0, F[s].shape[1] * 10 - N, N) if up(F[s], y, x, N, N)[::16, ::4].mean() >= .9]; return [L[i] for i in np.sort(rng.permutation(len(L))[:800])], len(L)
def marks_of(s, wins, new, sec, free, rng):
    X = []; row = []
    for y, x in wins:
        t, p = new[y:y + N, x:x + N], up(free, y, x, N, N)
        if t.shape != (N, N): continue
        t = np.where(p, t, 0); lab, M, cl = clear_of(t, p); X.append((y, x, t, p, lab, M, cl)); row.append(cl.mean(1))
    P, h, n = pitch(row); O, A = [], []
    for y, x, t, p, lab, M, cl in X:
        o = sec[y:y + N, x:x + N].astype(np.float32); x2 = x + 156 if x + 156 + N <= sec.shape[1] else x - 156; o2 = sec[y:y + N, x2:x2 + N].astype(np.float32); fr = (t < 64) & p; ph = [fit(cl, P, b) for b in range(N // BL)]; yy = np.arange(N)
        for b, q in enumerate(ph):
            if q is not None: d = dist(yy, q, P); a = p[:, b * BL:b * BL + BL].sum(1); A.append([float(a[d < .2].sum()), float(a[d >= .35].sum())])
        for m in M:
            q = ph[min(int(m['x'] // BL), N // BL - 1)]; r = dict(area=m['area'], med=m['med'], clear=m['clear'], d=None if q is None else float(dist(m['y'], q, P))); r['me'], r['seen'] = seen(o, lab, m, fr, rng); r['me2'], r['seen2'] = seen(o2, lab, m, fr, rng); O.append(r)
    return dict(piece=s, pitch=P, rhythm=h, windows=len(X), ink=float(sum((t >= INK).sum() for _, _, t, *_ in X)), px=float(sum(p.sum() for _, _, _, p, *_ in X)), marks=O, area=A)
def marks(p, of):
    J = json.load(open('out/STOCK_AREA.json')); F = np.load('out/FREE_2mm.npz'); F = {s: F[s] for s, g in zip(J['order'], J['group']) if g == 0}; W, n = sample(J, F); os.makedirs('out/marks', exist_ok=True); print(len(W), 'of', n, 'windows')
    for i, s in enumerate(sorted(F)):
        if i % of != p or os.path.exists(f'out/marks/{s}.json'): continue
        w = [(y, x) for q, y, x in W if q == s]
        if not w: continue
        a = pic(s, 'new'); b = pic(s, 'mrg'); b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA if b.shape[1] > a.shape[1] else cv2.INTER_LINEAR); r = marks_of(s, w, a, b, F[s], np.random.default_rng([970002, i])); json.dump(r, open(f'out/marks/{s}.json', 'w')); print(s, 'windows', r['windows'], 'pitch mm', round(r['pitch'] * .0192, 2), 'rhythm', round(r['rhythm'], 2), 'marks', len(r['marks']), flush=True)
def table(R):
    g = np.random.default_rng(970003); n = len(R); I = np.r_[np.arange(n)[None], g.integers(0, n, (4000, n))]; ck = lambda m: m['clear']; fs = lambda m: not m['clear'] and m['seen'] is not None and m['seen'] > .95; fu = lambda m: not m['clear'] and m['seen'] is not None and m['seen'] <= .95; T = {}
    ci = lambda v: [float(v[0]), *map(float, np.nanpercentile(v[1:], [2.5, 97.5]))]; A = np.array([np.sum(r['area'], 0) if r['area'] else [0, 0] for r in R], float); S = lambda f: np.array([sum(f(m) for m in r['marks']) for r in R], float)
    def gl(sel): on, ga = S(lambda m: sel(m) and m['d'] is not None and m['d'] < .2), S(lambda m: sel(m) and m['d'] is not None and m['d'] >= .35); return ci((ga[I].sum(1) / A[:, 1][I].sum(1)) / np.maximum(on[I].sum(1) / A[:, 0][I].sum(1), 1e-12)) + [int(on.sum()), int(ga.sum())]
    sh = lambda f, w: ci(S(f)[I].sum(1) / np.maximum(S(w)[I].sum(1), 1)); al = lambda m: 1
    T['pieces'], T['windows'], T['marks'] = n, sum(r['windows'] for r in R), int(S(al).sum()); T['clear share of marks'] = sh(ck, al); T['clear share of ink px'] = sh(lambda m: ck(m) * m['area'], lambda m: m['area']); j = lambda m: m['seen'] is not None; j2 = lambda m: m.get('seen2') is not None
    for nm, q in (('clear', ck), ('faint', lambda m: not ck(m))): T[f'{nm} seen by the second map'] = sh(lambda m: q(m) and j(m) and m['seen'] > .95, lambda m: q(m) and j(m)); T[f'{nm} seen, second map moved 3 mm'] = sh(lambda m: q(m) and j2(m) and m['seen2'] > .95, lambda m: q(m) and j2(m)); T[f'{nm}: second map over 128 on average'] = sh(lambda m: q(m) and m['me'] >= 128, q)
    for nm, q in (('clear', ck), ('faint', lambda m: not ck(m)), ('faint, seen', fs), ('faint, not seen', fu)): T[f'gap/line {nm}'] = gl(q)
    keep = lambda m: ck(m) or fs(m); T['kept by the filter, share of marks'] = sh(keep, al); T['kept, share of ink px'] = sh(lambda m: keep(m) * m['area'], lambda m: m['area']); T['part 2 stands'] = bool(T['gap/line faint, seen'][2] < .5 * T['gap/line faint, not seen'][0]); return T
def show(T): [print(f'{k:46s}', ' '.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in v) if isinstance(v, list) else v) for k, v in T.items()]
def read(): T = table([json.load(open(f)) for f in sorted(glob.glob('out/marks/*.json'))]); json.dump(T, open('out/LABELS.json', 'w'), indent=1); show(T)
def selftest():
    R = []; g = np.random.default_rng(1)
    for i in range(6):          # lines 350 px apart; clear and half the faint marks on lines and on the second map, the other faint ones anywhere and only on the first
        H, W = 2048, 2560; a, b = g.integers(0, 40, (H, W)).astype(np.uint8), g.integers(0, 60, (H, W)).astype(np.uint8)
        for k in range(420):
            kind = k % 3; yl = 90 + 350 * g.integers(0, 5) + g.integers(-28, 28); y = yl if kind < 2 else g.integers(0, H - 30); x = g.integers(0, W - 40); y = int(min(y, H - 24)); v = 240 if kind == 0 else 160; a[y:y + 20, x:x + 14] = v
            if kind < 2: b[y:y + 20, x:x + 14] = 200
        R.append(marks_of(str(i), [(y, x) for y in range(0, H - N + 1, N) for x in range(0, W - N, N)], a, b, np.ones((H // 40 + 1, W // 10), bool), g)); print(i, 'pitch', R[-1]['pitch'], len(R[-1]['marks']))
    T = table(R); show(T); ok = abs(np.median([r['pitch'] for r in R]) - 350) < 12 and T['gap/line clear'][0] < .2 and .6 < T['gap/line faint, not seen'][0] < 1.6 and T['part 2 stands'] and T['clear seen by the second map'][0] > .9 and T['clear seen, second map moved 3 mm'][0] < .3; print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(not ok)
if __name__ == '__main__': dict(ink=lambda: ink(int(sys.argv[2]), int(sys.argv[3])), marks=lambda: marks(int(sys.argv[2]), int(sys.argv[3])), read=read, selftest=selftest)[sys.argv[1]]()
