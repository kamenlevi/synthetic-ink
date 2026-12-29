"""v4, part 1: training crops whose PLACE does not give the ink away (audit of 2026-12-16: the old cutter put every ink crop's ink in the middle; the place alone read painted crops at AUC .80-.84).
Ink crops, painted and real alike: pick class, letter and one of its ink px as before (by size if asked); then the crop is put so that this px lands anywhere in a square REACH px larger than the crop on every side (uniform). REACH is set per kind of crop from LABELS ONLY, so that a fixed map of the place reads AUC .50 (checked by test_cutter.py, allowed .48-.52): lone painted letters need less than real ink, which runs across the crop, inside the window; kept only if the crop holds at least MINK px labelled ink and MINB labelled blank; up to 30 tries with the same letter.
Painted letters are put into their WHOLE host window (1024 px), not a 160 px tile: labels outside the tile are the host's own blanks; the host's own real ink is ignored (255), never shown as ink or blank. Voxels of the paint: main4so.py's Ink, unchanged.
Blank crops, normalisation, flips, jitter: the frozen recipe."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S; A, M = S.A, S.M; REACH, MINK, MINB = dict(real=20, paint=6, size=11), 60, 200
def spot(r, yx, n, hw, lab, reach):
    """top-left corner of a crop of n px, or None"""
    for _ in range(30):
        o = r.integers(-reach, n + reach, 2); c = yx - o
        if (c < 0).any() or (c > hw - n).any(): continue
        q = lab[c[0]:c[0] + n, c[1]:c[1] + n]
        if (q == 1).sum() >= MINK and (q == 0).sum() >= MINB: return int(c[0]), int(c[1])
    return None
def make(a2, px, D, TU, W, seed, ink=None, src=None, power=0):
    """ink given: painted arm (8 painted ink crops); else real arm on the windows src. The 8 blank crops are the old ones"""
    z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]
    class Pool(a2.Pool):
        k = 0; tries = 0
        def one(s, r):
            """-> crop, labels, the same crop without paint, (window, class)"""
            for _ in range(400):
                s.tries += 1
                if ink is not None:
                    i, e, _, _ = ink.use(r, s.mix, px.CMIX); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); lab = np.where(s.lab[w] == 1, 255, s.lab[w]); t = ink.lab[i]; lab[ty:ty + 160, tx:tx + 160] = np.where((t == 255) & (np.unpackbits(ink.M[i]).reshape(160, 160) == 0), lab[ty:ty + 160, tx:tx + 160], t); p = np.flatnonzero(t == 1); a = np.array(divmod(int(p[r.integers(len(p))]), 160)) + (ty, tx)
                else: b = int(np.searchsorted(px.CMIX, r.random(), 'right')); L = s.ink[b]; q = r.random() * s.cum[b][-1]; w, p = L[int(np.searchsorted(s.cum[b], q, 'right').clip(0, len(L) - 1))]; a = np.array(divmod(int(p[r.integers(len(p))]), px.HW)); lab = s.lab[w]
                c = spot(r, a, px.TR, px.HW, lab, s.reach)
                if c is None: continue
                y, x = c; n = px.TR; V = np.array(s.v[w][:, y:y + n, x:x + n]); V0 = V; g = lambda a: (a.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                if ink is not None:
                    V = V.copy(); u = ink.crop(s.v[w][:, ty:ty + 160, tx:tx + 160], i, e); y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); V[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]
                return g(V), lab[y:y + n, x:x + n], g(V0), (s.w[w], int(ink.I[i, 0]) if ink is not None else b, ink.sc[i] if ink is not None else None)
            raise AssertionError('no crop found')
        def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
        def at(s, k):
            """batch number k; it depends on the seed and k only, so helpers may make batches ahead (Ahead)"""
            X, Y = super().batch(np.random.default_rng([seed, 7171, k]))
            for j in range(8):
                r = np.random.default_rng([seed, 8484, k, j]); v, l, _, _ = s.one(r); g, o, tl = r.standard_normal(3) * .1; v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; q = int(r.integers(4)); v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); f = r.random() < .5; X[j], Y[j] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
            return X, Y
    p = Pool(D, TU, W); p.mix = False; p.reach = REACH['real' if ink is None else 'size' if power else 'paint']; p.ix = {n: i for i, n in enumerate(p.w)}
    if ink is None: p = S.restrict(p, W, src); p.cum = [np.cumsum([len(q[1]) ** float(power) for q in L]) for L in p.ink]
    elif power: s_ = (ink.lab == 1).sum((1, 2)).astype(float); ink.by = [np.repeat(b, np.maximum(np.round(s_[b] ** power / (s_[b] ** power).sum() * 400000), 1).astype(int)) for b in ink.by]
    return p
class Ahead:
    """"""
    def __init__(s, pool, n, steps, slots=3):
        import mmap, multiprocessing as mp; ctx = mp.get_context('fork'); x, y = pool.at(0); s.sh, s.nx, s.n, s.slots, s.k = (x.shape, y.shape), x.nbytes, n, slots, 0; z = x.nbytes + y.nbytes; s.P = []
        for i in range(n): b = mmap.mmap(-1, z * slots); f, u = ctx.Semaphore(slots), ctx.Semaphore(0); q = ctx.Process(target=s.work, args=(pool, i, steps, b, f, u, z), daemon=True); s.P.append((q, b, f, u, z)); q.start()
    def view(s, b, o): return np.frombuffer(b, np.float32, int(np.prod(s.sh[0])), o).reshape(s.sh[0]), np.frombuffer(b, np.uint8, int(np.prod(s.sh[1])), o + s.nx).reshape(s.sh[1])
    def work(s, pool, i, steps, b, f, u, z):
        for c, k in enumerate(range(i, steps, s.n)): f.acquire(); X, Y = s.view(b, z * (c % s.slots)); X[:], Y[:] = pool.at(k); u.release()
    def batch(s, rng):
        k = s.k; s.k += 1; q, b, f, u, z = s.P[k % s.n]
        while not u.acquire(timeout=10): assert q.is_alive() or u.acquire(timeout=0) and not u.release(), 'a helper process ended'
        X, Y = s.view(b, z * ((k // s.n) % s.slots)); X, Y = X.copy(), Y.copy(); f.release(); return X, Y
