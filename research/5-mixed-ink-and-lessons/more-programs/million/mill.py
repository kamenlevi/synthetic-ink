"""lab million mill.py: many new letters out of real ink, planned first and made later. After lab endless's join2.py (d4a3f163), whose rules it keeps: whole pieces of real strokes, all 17 layers as one block, mirrored at most; one cut line for all layers; seams blended without losing strength; a bare twin from the same pieces' shapes, its papyrus bare and from the donor's own window; no piece from a host's place.
NEW: (1) Plan writes a recipe for every letter, one after the other, and keeps a LEDGER of every ink px: a px that has been used isn't taken again while level = 0. (2) Paint makes letter n from its recipe alone, so any number of helpers in any order give the same bits. (3) Work is done only in the box round a piece.
Letter and twin lie on two different bare spots at two different places.
as a module: B = Bank('all' | 'old'); P = Plan(B, seed); r = P.next(); ink, bare, qi, qb, label = Paint(B).make(r)"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, time, ctypes as ct, numpy as np, cv2; cv2.setNumThreads(1)
LB = 'LABS/'; OUT = f'{LB}/million/out'; KIT = 'LABS/first_painters/data/teach/paris4/kits/kit_P4B'; OLD = f'{LB}/endless/BANK_P4.npz'
N, G, RIM, CAP, W = 128, 240, 6, 12, 1024; E = 24; D = 2 * E + 1; PAD = 16; F = D + 2 * PAD          # E: how far a piece reaches; D: its box; F: box with the edge the blurs need
YY, XX = np.mgrid[:N, :N]; dy, dx = np.mgrid[-E:E + 1, -E:E + 1]; DISK = dy * dy + dx * dx <= E * E; ELL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); O7 = np.arange(-3, 4) * 8
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101); dist = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

LIB = ct.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mill.dylib')); ptr = lambda a: a.ctypes.data_as(ct.c_void_p)


def signed(K): p = np.pad(np.asarray(K, bool), 1); return (dist(~p) - dist(p))[1:-1, 1:-1]
def turn(a, f): return a[::-1 if f & 1 else 1, ::-1 if f & 2 else 1]


class Ink:
    """is this px clear ink? read from the distance map, so that the bank needs no second map"""
    def __init__(s, sd): s.sd = sd; s.shape = sd.shape
    def __getitem__(s, q): return s.sd[q] < 0
    def sum(s): return sum(int((v < 0).sum()) for v in s.sd)


class Bank:
    def __init__(s, which='all', plan=True):
        z = np.load(f'{OUT}/BANK_P4A.npz'); s.low, s.sd4, s.q = z['low'], z['sd4'], z['q'].astype(np.float32); s.n = len(s.q); _, s.pl = np.unique(z['place'], return_inverse=True); s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); s.base = ptr(s.V); s.shapes = np.load(OLD)['sd']; f = f'{OUT}/HOLE_P4A.npy'
        if not os.path.exists(f): np.save(f, np.array([cv2.resize((np.array(v) == 0).any(0).astype(np.uint8), (256, 256), interpolation=cv2.INTER_AREA) > 0 if 0 else (np.array(v) == 0).any(0).reshape(256, 4, 256, 4).any((1, 3)) for v in s.V]))
        s.hole = np.load(f); s.sd = None
        if plan:
            k = z['ink' if which == 'all' else 'old']; s.sd = np.empty((s.n, W, W), np.int8)
            for i, v in enumerate(k): s.sd[i] = (np.clip(signed(np.unpackbits(v, axis=-1)), -CAP, RIM) * 8).round()
            s.ink = Ink(s.sd)
    def at(s, k): return divmod(int(k), 65536)


class Plan:
    """recipes one after the other. use = how often each ink px was taken; level = how often a px may have been taken before (0: never). even = .05: as soon as 5 % of the ink of the last 50 letters had to break that, every px may be taken once more, so that re-use spreads over the whole stock"""
    def __init__(s, B, seed, tries=3000, level=0, even=None):
        s.even, s.last = even, []; s.B, s.seed, s.tries, s.level, s.n = B, seed, tries, level, 0; s.use = np.zeros(B.ink.shape, np.uint8); s.sd4 = np.pad(B.sd4, ((0, 0), (8, 8), (8, 8)), constant_values=RIM * 8).reshape(-1); s.use4 = np.zeros(s.sd4.shape, np.uint8); s.host_use = np.zeros((B.n, 256, 256), np.uint16); s.all = np.flatnonzero(B.ink[:, 2::4, 2::4].reshape(-1)); s.pool = s.all; s.bad = 0; s.ups = []
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)); m = 7; s.bare = []
        for v in B.low: b = cv2.erode((v == 255).astype(np.uint8), k, borderValue=0); b[:m] = b[-m:] = 0; b[:, :m] = b[:, -m:] = 0; s.bare.append(np.flatnonzero(b))
        s.has = np.array([len(b) > 0 for b in s.bare]); o = (np.arange(-3, 4) * 2); s.off = (o[:, None] * 272 + o[None]).reshape(-1).astype(np.int64)

    def shape(s, g, lo=.06, hi=.5):
        """join2.py's new outline: a real one stretched, slanted, bent, thicker or thinner, at times with a second one"""
        S = s.B.shapes; yy, xx = YY.astype(np.float32) - N / 2, XX.astype(np.float32) - N / 2
        def one():
            for _ in range(50):
                i, f = int(g.integers(len(S))), int(g.integers(4)); d = np.ascontiguousarray(turn(S[i], f)).astype(np.float32) / 8; a = g.uniform(-.35, .35); sy, sx = np.exp(g.normal(0, .18, 2)); k = g.normal(0, .15); c, z = np.cos(a), np.sin(a); b = [cv2.resize(blur(v, 3.5), (N, N), interpolation=cv2.INTER_CUBIC) for v in g.standard_normal((2, N // 4, N // 4)).astype(np.float32)]; b = [v / v.std() * g.uniform(0, 5) for v in b]; o = g.uniform(-40, 40, 2)
                Y = sy * (c * yy - z * (xx + k * yy)) + G / 2 + o[0] + b[0]; X = sx * (z * yy + c * (xx + k * yy)) + G / 2 + o[1] + b[1]; m = cv2.remap(d, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=RIM) <= g.uniform(-4, 4)
                if .02 < m.mean() < hi: return m
            return m
        for _ in range(50):
            m = one()
            if g.random() < .4: m = m | one()
            if lo <= m.mean() <= hi: return m
        raise AssertionError('no outline')

    def host(s, g, R4, no):
        """a spot whose papyrus is bare under the outline, without a hole in the whole crop, not at place no; of six the least used"""
        best = None; ok = 0; need = .97 * R4.sum() * 255
        for _ in range(3000):
            w, y, x = int(g.integers(s.B.n)), int(g.integers(225)), int(g.integers(225))
            if s.B.pl[w] == no: continue
            q = (w, slice(y, y + 32), slice(x, x + 32))
            if (s.B.low[q] * R4).sum() < need or s.B.hole[q].any(): continue
            u = int(s.host_use[q].sum()); ok += 1
            if best is None or u < best[0]: best = u, w, y, x
            if ok == 6: break
        assert best, 'no bare spot'
        _, w, y, x = best; s.host_use[w, y:y + 32, x:x + 32] += 1; return w, 4 * y, 4 * x

    def next(s):
        g = np.random.default_rng([943000, s.seed, s.n]); s.n += 1
        for t in range(60):
            K = s.shape(g); r = s.cover(K, g)
            if r:
                s.last.append((r['over'], r['px']))
                if s.even and len(s.last) >= 50 and sum(a for a, _ in s.last[-50:]) > s.even * sum(b for _, b in s.last[-50:]): s.level += 1; s.shrink(); s.ups.append((s.n, s.level)); s.last = []
                return r
            s.bad += 1
            if t % 6 == 5: s.level += 1; s.shrink(); s.ups.append((s.n, s.level))          # six outlines in a row can't be filled any more: each px may now come once more
        raise AssertionError('no letter')

    def cover(s, K, g, tol=3.5):
        B = s.B; sd = signed(K); T = np.clip(sd, -CAP, RIM).astype(np.float32); R = sd < RIM; IN = sd <= 0; R4 = R.reshape(32, 4, 32, 4).any((1, 3)).astype(np.int64); h1 = s.host(g, R4, -1); h2 = s.host(g, R4, B.pl[h1[0]]); no = (B.pl[h1[0]], B.pl[h2[0]]); U = R.copy(); k0 = max(20, int(.002 * R.sum())); P, take, again, over = [], [], 0, 0
        TP = np.pad(T, E, constant_values=RIM); RP = np.pad(R, E); UP = np.pad(U, E); left = U.sum(); fresh = 0
        for it in range(60):
            if left <= k0: break
            Q = np.flatnonzero(UP & (TP <= 0)) if it % 1 == 0 else Q
            if len(Q) <= k0: Q = np.flatnonzero(UP)
            cy, cx = divmod(int(Q[int(g.integers(len(Q)))]), N + 2 * E); box = (slice(cy - E, cy + E + 1), slice(cx - E, cx + E + 1)); t, rb, ub = TP[box], RP[box] & DISK, UP[box]; m = rb[::8, ::8]; lev = s.level if it < 44 else 255
            c = s.pool[g.integers(0, len(s.pool), s.tries)]; w = c >> 16; yx = c & 65535; ok = (s.use.reshape(-1)[(w.astype(np.int64) << 20) + ((yx >> 8) * 4 + 2) * W + (yx & 255) * 4 + 2] <= lev) & (B.pl[w] != no[0]) & (B.pl[w] != no[1]); c, w, yx = c[ok], w[ok], yx[ok]
            if not len(c): s.shrink(); continue
            fl = np.arange(len(c)) & 3; base = w * 272 * 272 + ((yx >> 8) + 8) * 272 + (yx & 255) + 8; t8 = (t[::8, ::8] * 8).astype(np.int16); base = base.astype(np.int64); e = np.empty(len(c), np.int32); tt = np.array([turn(t8, f) for f in range(4)]); mm = np.array([turn(m, f) for f in range(4)], np.uint8); LIB.fit(len(c), ptr(s.sd4), ptr(s.use4), min(lev, 255), ptr(base), ptr(s.off), ptr(tt), ptr(mm), ptr(e))
            got = None; top = np.argpartition(e, 6)[:6] if len(e) > 6 else np.arange(len(e))
            for j in top[np.argsort(e[top], kind='stable')]:
                wi, a, b, f = int(w[j]), int(yx[j] >> 8) * 4 + 2, int(yx[j] & 255) * 4 + 2, int(fl[j])
                if not (E <= a < W - E and E <= b < W - E): continue
                d = turn(B.sd[wi, a - E:a + E + 1, b - E:b + E + 1], f).astype(np.float32) / 8; u = turn(s.use[wi, a - E:a + E + 1, b - E:b + E + 1], f)
                fit = rb & (d - t <= (tol if it < 24 else 99)) & (t - d <= (tol if it < 2 else 99)) & ~((d <= 0) & (u > lev)); near = cv2.dilate((ub & fit).astype(np.uint8), ELL) > 0; n, C = cv2.connectedComponents((fit & near).astype(np.uint8), connectivity=4); z = C[E, E]
                if not z: continue
                A = C == z; gain = int((A & ub).sum())
                if (gain >= min(150, .5 * left) or it >= 14) and gain and (got is None or gain > got[0]): got = gain, wi, a, b, f, A, d, u
            if got is None: continue
            _, wi, a, b, f, A, d, u = got; z = A & (d <= 0) & (t < RIM); k = turn(z, f); q = (wi, slice(a - E, a + E + 1), slice(b - E, b + E + 1)); again += int((s.use[q][k] > 0).sum()); over += int((s.use[q][k] > s.level).sum()); fresh += int(z.sum()); take.append((q, k)); s.use[q] += k.astype(np.uint8); s.mark(wi, a, b)
            W2 = [v for v in [wi, *np.flatnonzero(B.pl == B.pl[wi])] if s.has[v]] or [v for v in g.permutation(B.n) if s.has[v] and B.pl[v] not in no]; v = int(W2[0]); ba, bb = divmod(int(s.bare[v][int(g.integers(len(s.bare[v])))]), 256); P.append((wi, a, b, f, v, 4 * ba + 2, 4 * bb + 2, cy - E, cx - E, np.packbits(A))); ub &= ~A; left = int(UP.sum())
        if left > .03 * R.sum():          # given back: the ledger holds only letters that were made
            for q, k in take: s.use[q] -= k.astype(np.uint8); s.mark(q[0], q[1].start + E, q[2].start + E)
            return None
        if s.n % 200 == 0: s.shrink()
        return dict(K=np.packbits(K), hosts=(h1, h2), pieces=P, empty=int(left), px=fresh, again=again, over=over, ink=int(IN.sum()))

    def mark(s, w, y, x):
        """the ledger on every 4th px, as the donor search reads it"""
        a, b = [(v - E + 1) // 4 for v in (y, x)]; u = s.use[w, 4 * a + 2:4 * a + 54:4, 4 * b + 2:4 * b + 54:4]; s.use4.reshape(s.B.n, 272, 272)[w, a + 8:a + 8 + u.shape[0], b + 8:b + 8 + u.shape[1]] = u

    def shrink(s):
        """leave used places out of the draw"""
        c = s.all; ok = s.use.reshape(-1)[((c >> 16).astype(np.int64) << 20) + (((c & 65535) >> 8) * 4 + 2) * W + (c & 255) * 4 + 2] <= s.level; s.pool = c[ok] if ok.any() else s.all


class Paint:
    def __init__(s, B, fine=1., c=True): s.B, s.fine, s.c = B, fine, c

    def fast(s, X, A, at):
        """join() in C"""
        X, A, at = np.ascontiguousarray(X, np.float32), np.ascontiguousarray(A, np.uint8), np.ascontiguousarray(at, np.int32); C, L = np.empty((N, N, 17), np.float32), np.empty((N, N), np.int16); LIB.join(len(X), ptr(X), ptr(A), ptr(at), ct.c_float(s.fine), ptr(C), ptr(L)); return C, L

    def px(s, w, y, x, f, e):
        """box of (2e + 1)^2 px round (y, x), layers last, mirrored; mirrored papyrus beyond the window's edge"""
        a, b, c, d = max(y - e, 0), min(y + e + 1, W), max(x - e, 0), min(x + e + 1, W); z = np.moveaxis(np.asarray(s.B.V[w, :, a:b, c:d]), 0, -1); n = 2 * e + 1
        if z.shape[:2] != (n, n): i = np.abs(np.arange(y - e, y + e + 1)); i = np.where(i >= W, 2 * W - 2 - i, i) - a; j = np.abs(np.arange(x - e, x + e + 1)); j = np.where(j >= W, 2 * W - 2 - j, j) - c; z = z[np.ix_(i, j)]
        return np.ascontiguousarray(turn(z, f)).astype(np.float32)

    def quick(s, r):
        """make() in C, the same bits"""
        B = s.B; K = np.unpackbits(r['K']).reshape(N, N).astype(bool); sd = signed(K); P = r['pieces']; n = len(P); A = np.array([np.unpackbits(p[9])[:D * D] for p in P], np.uint8); at = np.array([(p[7] - E, p[8] - E) for p in P], np.int32); w = np.ascontiguousarray(np.interp(sd, (0, RIM), (1, 0)), np.float32); o = []
        for h, i in zip(r['hosts'], (0, 4)): p = np.array([(*q[i:i + 3], q[3]) for q in P], np.int32); q = np.ascontiguousarray(B.q[p[:, 0]], np.float32); X, L = np.empty((17, N, N), np.uint8), np.empty((N, N), np.int16); LIB.view(n, B.base, ptr(p), ptr(q), ptr(A), ptr(at), ptr(np.array(h, np.int32)), ptr(np.ascontiguousarray(B.q[h[0]], np.float32)), ptr(w), ct.c_float(s.fine), ptr(X), ptr(L)); o.append((X, L))
        return o[0][0], o[1][0], tuple(B.q[r['hosts'][0][0]]), tuple(B.q[r['hosts'][1][0]]), K & (o[0][1] >= 0) & (o[1][1] >= 0)

    def join(s, X, A, at):
        """X: boxes (F, F, 17) with their edge, A: (D, D) where each may be used, at: corner of A in the crop -> block (N, N, 17), which piece each px comes from"""
        M = N + 2 * E; T = M + 2 * PAD; C = np.zeros((M, M, 17), np.float32); H = np.zeros_like(C); L = np.full((M, M), -1, np.int16); B1, B4 = [], []; inner = (slice(PAD, PAD + D),) * 2
        for j, (x, a, (y, z)) in enumerate(zip(X, A, at)):
            b1 = blur(x, 1.2); b4 = np.empty_like(x); LIB.wide_test(ptr(x), ptr(b4)); B1.append(b1); B4.append(b4); q = (slice(y + E, y + E + D), slice(z + E, z + E + D)); l = L[q]; xi = x[inner]; hi = xi - b4[inner]; o = a & (l >= 0); take = a & (l < 0)
            if o.any() and take.any():
                old = (l >= 0); d = hi - H[q]; gr = sum(np.abs(v[1:] - v[:-1]).mean(-1).sum() * 0 for v in ()) if 0 else 0; ci = C[q]; gr = np.zeros((D, D), np.float32)
                for v in (hi, H[q]): gr[:-1] += np.abs(v[1:] - v[:-1]).mean(-1); gr[:, :-1] += np.abs(v[:, 1:] - v[:, :-1]).mean(-1)
                c = np.sqrt((d * d).mean(-1)) / np.maximum(blur(gr, 1.), 1.); im = np.zeros((D, D, 3), np.float32); im[..., 0] = np.where(o, c, 0); z_ = cv2.detail_GraphCutSeamFinder('COST_COLOR').find([im, np.zeros_like(im)], [(0, 0), (0, 0)], [old.astype(np.uint8) * 255, a.astype(np.uint8) * 255])[1]; take = take | (o & ((z_.get() if hasattr(z_, 'get') else z_) > 0))
            l[take] = j; C[q][take] = xi[take]; H[q][take] = hi[take]
        on = [j for j in range(len(X)) if (L == j).any()]
        if len(on) < 2: return C[E:-E, E:-E], L[E:-E, E:-E]
        S = {k: np.zeros((T, T), np.float32) for k in ('f', 'm', 'l')}; box = {}; WW = {}
        for j in on:
            y, z = at[j]; q = (slice(y + E, y + E + F), slice(z + E, z + E + F)); m = np.zeros((F, F), np.float32); m[inner] = L[y + E:y + E + D, z + E:z + E + D] == j; box[j] = q; WW[j] = [blur(m, v) for v in (s.fine, 1.5, 5.)]
            for k, v in zip('fml', WW[j]): S[k][q] += v
        out = np.zeros((T, T, 17), np.float32)
        for k, (kk, band) in enumerate((('f', 0), ('m', 1))):
            md = np.zeros((T, T, 17), np.float32); var = np.zeros((T, T), np.float32); U, Y = {}, {}
            for j in on: U[j] = WW[j][k] / np.maximum(S[kk][box[j]], 1e-6); Y[j] = X[j] - B1[j] if band == 0 else B1[j] - B4[j]; md[box[j]] += U[j][..., None] * Y[j]; var[box[j]] += U[j] ** 2
            for n, i in enumerate(on):
                for j in on[:n]:
                    (a, b), (c, d) = ([v.start for v in box[t]] for t in (i, j)); y0, y1, x0, x1 = max(a, c), min(a, c) + F, max(b, d), min(b, d) + F
                    if y1 <= y0 or x1 <= x0: continue
                    qi, qj = (slice(y0 - a, y1 - a), slice(x0 - b, x1 - b)), (slice(y0 - c, y1 - c), slice(x0 - d, x1 - d)); uv = U[i][qi] * U[j][qj]; h = uv > .01
                    if h.any(): p, r = Y[i][qi][h], Y[j][qj][h]; rr = float((p * r).sum() / max(np.sqrt((p * p).sum() * (r * r).sum()), 1e-6)); var[y0:y1, x0:x1] += 2 * rr * uv
            out += md / np.sqrt(np.clip(var, .2, 1))[..., None]
        lo = np.zeros((T, T, 17), np.float32)
        for j in on: lo[box[j]] += (WW[j][2] / np.maximum(S['l'][box[j]], 1e-6))[..., None] * B4[j]
        q = (slice(E + PAD, E + PAD + N),) * 2; L = L[E:-E, E:-E]; return np.where((L >= 0)[..., None], (out + lo)[q], 0), L

    def make(s, r):
        B = s.B; K = np.unpackbits(r['K']).reshape(N, N).astype(bool); sd = signed(K); (h1, h2) = r['hosts']; q1, q2 = B.q[h1[0]], B.q[h2[0]]; H = [np.asarray(B.V[h[0], :, h[1]:h[1] + N, h[2]:h[2] + N]) for h in (h1, h2)]; A = [np.unpackbits(p[9])[:D * D].reshape(D, D).astype(bool) for p in r['pieces']]; at = [(p[7] - E + 0, p[8] - E + 0) for p in r['pieces']]; o = []
        for h, q, k in ((H[0], q1, 0), (H[1], q2, 4)):
            X = []
            for p in r['pieces']: w, y, x = (p[0], p[1], p[2]) if k == 0 else p[4:7]; a, b = B.q[w]; z = s.px(w, y, x, p[3], E + PAD); X.append(np.where(z > 0, np.clip((z - a) / b * q[1] + q[0], 1, 255), q[0]).astype(np.float32))
            C, L = (s.fast if s.c else s.join)(X, A, at); w = np.interp(sd, (0, RIM), (1, 0)).astype(np.float32) * (L >= 0); hf = np.moveaxis(h, 0, -1).astype(np.float32); o.append((np.moveaxis(np.clip(np.rint(hf + w[..., None] * (np.clip(C, 1, 255) - hf)), 1, 255), -1, 0).astype(np.uint8), L))
        return o[0][0], o[1][0], tuple(q1), tuple(q2), K & (o[0][1] >= 0) & (o[1][1] >= 0), sd, H, o[0][1], o[1][1]


if __name__ == '__main__':
    t0 = time.time(); B = Bank('all' if len(sys.argv) < 3 else sys.argv[2]); P = Plan(B, 1); print(f'loaded {time.time() - t0:.1f} s, places for pieces {len(P.pool):,}', flush=True); n = int(sys.argv[1]); t = time.process_time(); R = [P.next() for _ in range(n)]; t1 = time.process_time(); M = Paint(B); X = [M.quick(r) for r in R]; t2 = time.process_time(); pc = [len(r['pieces']) for r in R]; print(f'{n} letters: plan {(t1 - t) / n * 1e3:.0f} ms, paint with twin {(t2 - t1) / n * 1e3:.0f} ms each; pieces {np.mean(pc):.1f} ({min(pc)} to {max(pc)}); ink px a letter {np.mean([r["ink"] for r in R]):.0f}, taken from the bank {np.mean([r["px"] for r in R]):.0f}; used again {sum(r["again"] for r in R)}; left empty, most {max(r["empty"] for r in R)}; outlines given up {P.bad}')
    import resource; print('peak GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
