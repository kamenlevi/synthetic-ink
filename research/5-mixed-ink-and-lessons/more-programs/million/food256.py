"""lab million food256.py: letters made from pieces of real Paris 4 ink, with bare twins, as ready food for Atra v9 (scale128/atra/v9.py's 'ready': v.npy (n,17,256,256) and b.npy (n,256,256) letter rows, v_bare.npy and b_bare.npy their twins, pair.npy; to be loaded with "soft": true, the scan lies there raw). THIS MAC ONLY.
A row = a 256 px crop of bare papyrus with 1 to 4 NEW outlines on it (real ones stretched, slanted, bent), filled with pieces of real ink (reach 24 px, soft seams, mill.py's method). Its twin = a second row on another bare spot at another place: the same outlines filled the same way with bare papyrus. All its px are called bare.
BRIGHTNESS: a piece keeps its own grey values. All windows come from one scanner setting (air 42 to 45, papyrus 98 to 109 in all 50, 22 Dec 13:45); scaling by a window's middle and spread, as join2.py does, follows its share of air (likeness -.92) and gave air of 23 to 74 inside the outlines.
LABEL of a letter row: 1 where the outline is filled with a donor px that was clear ink; 0 where the ground's own public label says bare; 255 for the soft edge, for px left empty and for px under the outline whose donor wasn't clear ink. Twin: 0 under the outline too, 255 where nothing was laid.
WINDOWS: only those in the list given, checked by name against kit_P4B and half P4A (the judge 22 Dec 13:40:44), before any scan or label is opened; ink, bare pieces, ground and outlines all come from them.
  food256.py make LIST ROWS SEED DIR     | check LIST DIR     | see DIR FILE (reads the made rows only)"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import json, time, hashlib, ctypes as ct, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import mill as M, allow as AL
N = 256; M.N = N; M.YY, M.XX = np.mgrid[:N, :N]; M.LIB = LIB = ct.CDLL(f'{HERE}/mill256.dylib'); ptr = M.ptr; E, D, RIM, CAP, W, KIT, OUT = M.E, M.D, M.RIM, M.CAP, M.W, M.KIT, M.OUT
def md5(f):
    h = hashlib.md5()
    with open(f, 'rb') as q:
        for b in iter(lambda: q.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def drop(*A):
    """gives mapped file pages back, so that the program stays as small as it was booked (made1 grew to 9 GB, booked 2.2)"""
    import mmap
    for a in A: a._mmap.madvise(mmap.MADV_DONTNEED) if getattr(a, '_mmap', None) else None
class Out:
    """an .npy written row by row without mapping it"""
    def __init__(s, f, shape): s.f = open(f, 'wb'); np.lib.format.write_array_header_1_0(s.f, dict(descr='|u1', fortran_order=False, shape=shape))
    def add(s, a): s.f.write(np.ascontiguousarray(a, np.uint8).tobytes())


EXT_YES = 'the judge 22 Dec 13:40:44: all 180 windows of kit_P4B (half P4A) may give ink, bare pieces and ground for v9 and its children, odd places and the 54 at the kept band included. NOT for v10 and v12 (the judge 13:42:47)'


def windows(f):
    """names -> stop unless all are windows of kit_P4B and none is half P4B by the table of places; the one window without a row there holds no counted letter (the checker 13:35:42)"""
    A = open(f).read().split(); h, R, band = AL.table(); T = {r['win']: r for r in R}; K = json.load(open(f'{KIT}/STORES.json'))['stores']; test = set(json.load(open(f'{KIT}/SPLIT_P4.json'))['cells']['P4B']['test']); assert len(A) == len(set(A)) and set(A) <= set(K) and not test & set(A) and all(w not in T or T[w]['half'] == 'P4A' for w in A) and sum(w not in T for w in A) <= 1, 'a window that may not be used'
    return sorted(A), sum(w in T and AL.odd(T[w]['place']) for w in A)


def label(t, p):
    """ftbatch.py's to_label with clear = 208: 0 bare, 1 clear ink, 255 unknown"""
    y = np.full(t.shape, 255, np.uint8); y[(t < 64) & p] = 0; n, l, st, _ = cv2.connectedComponentsWithStats((t >= 128).astype(np.uint8), connectivity=4); ok = np.zeros(n, bool)
    for i in range(1, n): a, b, c, d, k = st[i]; q = (slice(b, b + d), slice(a, a + c)); ok[i] = k >= 120 and np.median(t[q][l[q] == i]) >= 208
    ink = ok[l]; y[ink & p] = 1; weak = (l > 0) & ~ink; y[(cv2.dilate(weak.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0) & ~ink] = 255; return y


class Bank:
    def __init__(s, names):
        z = np.load(f'{OUT}/BANK_P4A.npz'); a = {w: i for i, w in enumerate(z['wins'].astype(str))}; s.row = np.array([a[w] for w in names]); r = s.row; s.names = names; s.n = len(r); s.low, s.sd4 = z['low'][r], z['sd4'][r]; s.q = np.tile(np.float32([103, 1]), (s.n, 1)); _, s.pl = np.unique(z['place'][r], return_inverse=True); ink = z['ink'][r]; s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); s.base = ptr(s.V); st = json.load(open(f'{KIT}/STORES.json'))['stores']; assert [st[w][1] for w in names] == r.tolist()
        T, P = (np.load(f'{KIT}/{k}_0.npy', mmap_mode='r') for k in ('t', 'pap')); hole = np.load(f'{OUT}/HOLE_P4A.npy')[r]; s.sd = np.empty((s.n, W, W), np.int8); s.y = np.empty((s.n, W, W), np.uint8); s.spot = np.zeros((s.n, 193, 193), bool); s.shapes = []
        for i in range(s.n):
            if i % 20 == 0: drop(T, P)
            k = np.unpackbits(ink[i], axis=-1); s.sd[i] = (np.clip(M.signed(k), -CAP, RIM) * 8).round(); s.y[i] = label(np.array(T[r[i]]), np.unpackbits(np.array(P[r[i]]), axis=-1).astype(bool)); c4 = lambda v: v.reshape(256, 4, 256, 4).sum((1, 3)); box = lambda v: (lambda c: c[64:, 64:] - c[:-64, 64:] - c[64:, :-64] + c[:-64, :-64])(np.pad(v.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
            s.spot[i] = (box(c4((s.y[i] == 1) | (k > 0))) == 0) & (box(c4(s.y[i] == 0)) >= N * N // 2) & (box(hole[i]) == 0)
            n, l, stt, _ = cv2.connectedComponentsWithStats(k, connectivity=8)
            for j in range(1, n):
                x, y, a_, b, m = stt[j]
                if x < 2 or y < 2 or x + a_ > W - 2 or y + b > W - 2 or max(a_, b) > 230 or m < 2500: continue
                s.shapes.append((M.signed(np.pad(l[y:y + b, x:x + a_] == j, 12)).clip(-60, 60).astype(np.float32), i))
        s.ink = M.Ink(s.sd); s.at2 = np.argwhere(s.spot)


LARGE, WHAT, SOFT = False, 'pieces of real Paris 4 ink; raw grey as in kit_P4B; THIS MAC ONLY, never scored on half P4A', True          # LARGE: fewer, larger pieces (after made1; lab endless 22 Dec 14:19:31)


class Plan(M.Plan):
    LEAST = 2500          # px of the smallest outline

    def one(s, g):
        """one new outline: a real one turned over or not, stretched, slanted, bent, thicker or thinner -> mask on a 256 px sheet, and its box"""
        S = s.B.shapes; yy, xx = (v.astype(np.float32) - N / 2 for v in (M.YY, M.XX))
        for _ in range(50):
            d = np.ascontiguousarray(M.turn(S[int(g.integers(len(S)))][0], int(g.integers(4)))); a = g.uniform(-.35, .35); sy, sx = np.exp(g.normal(0, .15, 2)); k = g.normal(0, .15); c, z = np.cos(a), np.sin(a); b = [cv2.resize(M.blur(v, 3.5), (N, N), interpolation=cv2.INTER_CUBIC) for v in g.standard_normal((2, N // 4, N // 4)).astype(np.float32)]; b = [v / v.std() * g.uniform(0, 5) for v in b]
            Y = sy * (c * yy - z * (xx + k * yy)) + d.shape[0] / 2 + b[0]; X = sx * (z * yy + c * (xx + k * yy)) + d.shape[1] / 2 + b[1]; m = (cv2.remap(d, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=60) <= g.uniform(-3, 3)).astype(np.uint8)
            n, l, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n < 2: continue
            m = l == 1 + int(st[1:, 4].argmax()); x, y, a, b, k = st[1 + int(st[1:, 4].argmax())]
            if k >= s.LEAST and x > 0 and y > 0 and x + a < N and y + b < N: return m[y:y + b, x:x + a]
        raise AssertionError('no outline')

    def shape(s, g):
        """1 to 4 outlines beside each other, never nearer than 14 px, at times cut by the crop's edge as in a real crop -> mask, px of each inside the crop / px of the whole"""
        K = np.zeros((N, N), bool); far = np.full((N, N), 99.); s.parts = []
        for j in range(int(g.integers(2, 5))):
            for _ in range(12):
                m = s.one(g); h, w = m.shape; y, x = (int(g.integers(-int(.25 * v), N - int(.75 * v))) if N > v else int((N - v) // 2) for v in (h, w)); q = (slice(max(y, 0), min(y + h, N)), slice(max(x, 0), min(x + w, N))); c = m[q[0].start - y:q[0].stop - y, q[1].start - x:q[1].stop - x]
                if c.sum() < .8 * s.LEAST or (far[q][c] < 14).any() or K.sum() + c.sum() > .42 * N * N: continue
                K[q] |= c; far = M.dist(~K); s.parts.append((int(c.sum()), int(m.sum()))); break
        return K

    def host(s, g, R, no):
        """a 256 px spot without any ink, without holes, bare under the outlines, not at place no; of six the least used"""
        B = s.B; best, ok, need = None, 0, .97 * R.sum()
        for _ in range(3000):
            w, y, x = map(int, B.at2[int(g.integers(len(B.at2)))])
            if B.pl[w] == no: continue
            y0, x0 = 4 * y, 4 * x
            if ((B.y[w, y0:y0 + N, x0:x0 + N] == 0) & R).sum() < need: continue
            u = int(s.host_use[w, y:y + 64, x:x + 64].sum()); ok += 1
            if best is None or u < best[0]: best = u, w, y, x
            if ok == 6: break
        if best is None: return None
        _, w, y, x = best; s.host_use[w, y:y + 64, x:x + 64] += 1; return w, 4 * y, 4 * x

    def next(s):
        g = np.random.default_rng([947000, s.seed, s.n]); s.n += 1
        for t in range(60):
            K = s.shape(g); r = s.cover(K, g) if s.parts else None
            if r:
                r['parts'] = s.parts; s.last.append((r['over'], r['px']))
                if s.even and len(s.last) >= 30 and sum(a for a, _ in s.last[-30:]) > s.even * sum(b for _, b in s.last[-30:]): s.level += 1; s.shrink(); s.ups.append((s.n, s.level)); s.last = []
                return r
            s.bad += 1
            if t % 6 == 5: s.level += 1; s.shrink(); s.ups.append((s.n, s.level))
        raise AssertionError('no letter')

    def cover(s, K, g, tol=3.5):
        """mill.py's cover() on 256 px; more rounds, because there is more to fill"""
        B = s.B; sd = M.signed(K); T = np.clip(sd, -CAP, RIM).astype(np.float32); R = sd < RIM; IN = sd <= 0; h1 = s.host(g, R, -1); h2 = h1 and s.host(g, R, B.pl[h1[0]])
        if not h2: return None
        no = (B.pl[h1[0]], B.pl[h2[0]]); U = R.copy(); k0 = max(30, int(.002 * R.sum())); P, take, again, over, fresh = [], [], 0, 0, 0; TP = np.pad(T, E, constant_values=RIM); RP = np.pad(R, E); UP = np.pad(U, E); left = int(U.sum()); rounds = 40 + int(R.sum() // 250); f1, f2, f3 = rounds // 2, rounds * 3 // 4, rounds // 4
        for it in range(rounds):
            if left <= k0: break
            Q = np.flatnonzero(UP & (TP <= 0))
            if len(Q) <= k0: Q = np.flatnonzero(UP)
            cy, cx = divmod(int(Q[int(g.integers(len(Q)))]), N + 2 * E)
            if LARGE:
                C_ = [divmod(int(v), N + 2 * E) for v in Q[g.integers(0, len(Q), 24)]]; C_ = [(a, b) for a, b in C_ if E <= a < N + E and E <= b < N + E] or [(cy, cx)]; cy, cx = max(C_, key=lambda v: int((UP[v[0] - E:v[0] + E + 1, v[1] - E:v[1] + E + 1] & M.DISK).sum())) if min(cy, cx) >= E else (cy, cx)
            box = (slice(cy - E, cy + E + 1), slice(cx - E, cx + E + 1))
            if cy < E or cx < E or cy >= N + E or cx >= N + E: continue
            t, rb, ub = TP[box], RP[box] & M.DISK, UP[box]; most = int((ub & M.DISK).sum()); m = rb[::8, ::8]; lev = s.level if it < f2 else 255
            c = s.pool[g.integers(0, len(s.pool), s.tries)]; w = c >> 16; yx = c & 65535; ok = (s.use.reshape(-1)[(w.astype(np.int64) << 20) + ((yx >> 8) * 4 + 2) * W + (yx & 255) * 4 + 2] <= lev) & (B.pl[w] != no[0]) & (B.pl[w] != no[1]); c, w, yx = c[ok], w[ok], yx[ok]
            if len(c) and hasattr(s, 'suit'): c, w, yx = s.suit(c, w, yx, h1, cy - E, cx - E)
            if not len(c): s.shrink(); continue
            fl = np.arange(len(c)) & 3; base = (w * 272 * 272 + ((yx >> 8) + 8) * 272 + (yx & 255) + 8).astype(np.int64); t8 = (t[::8, ::8] * 8).astype(np.int16); e = np.empty(len(c), np.int32); tt = np.array([M.turn(t8, f) for f in range(4)]); mm = np.array([M.turn(m, f) for f in range(4)], np.uint8); LIB.fit(len(c), ptr(s.sd4), ptr(s.use4), min(lev, 255), ptr(base), ptr(s.off), ptr(tt), ptr(mm), ptr(e))
            got = None; nt = 16 if LARGE else 6; top = np.argpartition(e, nt)[:nt] if len(e) > nt else np.arange(len(e))
            for j in top[np.argsort(e[top], kind='stable')]:
                wi, a, b, f = int(w[j]), int(yx[j] >> 8) * 4 + 2, int(yx[j] & 255) * 4 + 2, int(fl[j])
                if not (E <= a < W - E and E <= b < W - E): continue
                d = M.turn(B.sd[wi, a - E:a + E + 1, b - E:b + E + 1], f).astype(np.float32) / 8; clean = ~M.turn(B.bad[wi, a - E:a + E + 1, b - E:b + E + 1], f) if hasattr(B, 'bad') else True; u = M.turn(s.use[wi, a - E:a + E + 1, b - E:b + E + 1], f)
                fit = rb & clean & (d - t <= (tol if it < f1 else 99)) & (t - d <= (tol if it < 6 else 99)) & ~((d <= 0) & (u > lev)); near = cv2.dilate((ub & fit).astype(np.uint8), M.ELL) > 0; n, C = cv2.connectedComponents((fit & near).astype(np.uint8), connectivity=4); z = C[E, E]
                if not z: continue
                A = C == z; gain = int((A & ub).sum())
                if (gain >= (.45 * most if LARGE and it < f1 else min(150, .5 * left)) or it >= f3 and not (LARGE and it < f1)) and gain and (got is None or gain > got[0]): got = gain, wi, a, b, f, A, d, u
            if got is None: continue
            _, wi, a, b, f, A, d, u = got; z = A & (d <= 0) & (t < RIM); k = M.turn(z, f); q = (wi, slice(a - E, a + E + 1), slice(b - E, b + E + 1)); again += int((s.use[q][k] > 0).sum()); over += int((s.use[q][k] > s.level).sum()); fresh += int(z.sum()); take.append((q, k)); s.use[q] += k.astype(np.uint8); s.mark(wi, a, b)
            W2 = [v for v in [wi, *np.flatnonzero(B.pl == B.pl[wi])] if s.has[v] and B.pl[v] not in no] or [v for v in g.permutation(B.n) if s.has[v] and B.pl[v] not in no]; v = int(W2[0]); v, ba, bb = s.calm(W2, h2, cy - E, cx - E, g) if hasattr(s, 'calm') else (v, *divmod(int(s.bare[v][int(g.integers(len(s.bare[v])))]), 256)); P.append((wi, a, b, f, v, 4 * ba + 2, 4 * bb + 2, cy - E, cx - E, np.packbits(A))); ub &= ~A; left = int(UP.sum())
        if left > .03 * R.sum():
            for q, k in take: s.use[q] -= k.astype(np.uint8); s.mark(q[0], q[1].start + E, q[2].start + E)
            return None
        if s.n % 100 == 0: s.shrink()
        return dict(K=np.packbits(K), hosts=(h1, h2), pieces=P, empty=left, px=fresh, again=again, over=over, ink=int(IN.sum()))


def paint(B, r, fine=1.):
    """-> letter row, its label, twin row, its label"""
    K = np.unpackbits(r['K']).reshape(N, N).astype(bool); sd = M.signed(K); P = r['pieces']; n = len(P); A = np.array([np.unpackbits(p[9])[:D * D] for p in P], np.uint8); at = np.array([(p[7] - E, p[8] - E) for p in P], np.int32); w = np.ascontiguousarray(np.interp(sd, (0, RIM), (1, 0)), np.float32); o = []
    for v, (h, i) in enumerate(zip(r['hosts'], (0, 4))):
        p = np.array([(B.row[q[i]], *q[i + 1:i + 3], q[3]) for q in P], np.int32); q = np.ascontiguousarray(B.q[[k[i] for k in P]], np.float32); X, L = np.empty((17, N, N), np.uint8), np.empty((N, N), np.int16); LIB.view(n, B.base, ptr(p), ptr(q), ptr(A), ptr(at), ptr(np.array((B.row[h[0]], h[1], h[2]), np.int32)), ptr(np.ascontiguousarray(B.q[h[0]], np.float32)), ptr(w), ct.c_float(fine), ptr(X), ptr(L))
        y = B.y[h[0], h[1]:h[1] + N, h[2]:h[2] + N].copy(); assert not (y == 1).any(); y[sd < RIM] = 255
        if v == 0:
            c = np.zeros((N + 2 * E,) * 2, bool); LP = np.pad(L, E, constant_values=-1)
            for j, q in enumerate(P): d = M.turn(B.sd[q[0], q[1] - E:q[1] + E + 1, q[2] - E:q[2] + E + 1], q[3]) <= 0; b = (slice(q[7], q[7] + D), slice(q[8], q[8] + D)); c[b] |= (LP[b] == j) & d
            y[K & c[E:-E, E:-E]] = 1
        else: y[(sd < RIM) & (L >= 0)] = 0
        o += [X, y]
    return o


def make(lst, rows, seed, dst):
    rows, seed = int(rows), int(seed); names, odd = windows(lst); assert os.path.abspath(dst).startswith('DISK/') and not os.path.exists(f'{dst}/v.npy'), 'T9 only, never over an old pack'; t0 = time.time(); B = Bank(names); P = Plan(B, seed, even=.05); print(time.strftime('%H:%M:%S'), f'{len(names)} windows ({odd} odd), {B.ink.sum():,} clear ink px, {len(B.shapes)} outlines, {len(B.at2):,} spots for ground in {len(set(B.at2[:, 0]))} windows at {len(set(B.pl[B.at2[:, 0]]))} places; {time.time() - t0:.0f} s', flush=True)
    os.makedirs(dst, exist_ok=True); F = ('v', 'b', 'v_bare', 'b_bare'); O = [Out(f'{dst}/{k}.npy.part', (rows, 17, N, N) if k[0] == 'v' else (rows, N, N)) for k in F]; R = []; c0 = time.process_time(); t1 = time.time()
    for i in range(rows):
        r = P.next()
        for o, a in zip(O, paint(B, r)): o.add(a)
        R.append(dict(row=i, ground=[(names[h[0]], h[1], h[2]) for h in r['hosts']], pieces=[(names[p[0]], *p[1:4], names[p[4]], *p[5:9]) for p in r['pieces']], letters=sum(a >= .75 * b for a, b in r['parts']), parts=r['parts'], ink_px=r['px'], again=r['again'], empty=r['empty']))
        if i % 100 == 99: print(time.strftime('%H:%M:%S'), i + 1, 'rows', sum(q['letters'] for q in R), 'letters', f'{(time.process_time() - c0) / (i + 1) * 1e3:.0f} ms of core a row with twin, level {P.level}, given up {P.bad}', flush=True)
        if i % 5 == 4: B.fresh() if hasattr(B, 'fresh') else drop(B.V)
    [o.f.close() for o in O]; [os.replace(f'{dst}/{k}.npy.part', f'{dst}/{k}.npy') for k in F]; np.save(f'{dst}/pair.npy', np.arange(rows, dtype=np.int32)); json.dump(R, open(f'{dst}/RECIPES.json', 'w')); u = P.use[P.use > 0].astype(float); h = np.zeros(B.n); [h.__setitem__(B.names.index(g[0]), h[B.names.index(g[0])] + 1) for q in R for g in q['ground']]
    marks = 0; mk = []
    for i in range(B.n):
        n_, l_ = cv2.connectedComponents(np.asarray(B.ink[i]).astype(np.uint8), connectivity=8); c_ = np.bincount(l_[P.use[i] > 0], weights=P.use[i][P.use[i] > 0], minlength=n_)[1:]; mk += c_[c_ > 0].tolist()
    mk = np.array(mk, float); given = {q['pieces'][j][0] for q in R for j in range(len(q['pieces']))}
    n = sum(q['letters'] for q in R); info = dict(name=os.path.basename(dst.rstrip('/')), what=f'{rows} letter rows and {rows} bare twins, {n} made letters (three quarters or more of the outline in the crop); {WHAT}', maker='lab million food256.py', rows=rows, twins=rows, letters=n, outlines=sum(len(q['parts']) for q in R), windows=names, odd_windows=odd, allowed_by=EXT_YES, in_band=len(AL.table()[2] & set(names)), seed=seed, ink_px_of_bank=int(B.ink.sum()), ink_px_touched=int((P.use > 0).sum()), ink_px_laid=int(P.use.sum(dtype=np.int64)), most_used_ink_px=int(P.use.max()), equal_ink_px=int(u.sum() ** 2 / (u * u).sum()), different_ink_px=int((P.use > 0).sum()), different_marks=len(mk), equal_marks=int(round(mk.sum() ** 2 / (mk * mk).sum())), windows_giving_ink=len(given), places_giving_ink=len({int(B.pl[names.index(w)]) for w in given}), honest='new outlines of old ink: variety, not new letters', code={k: md5(f'{HERE}/{k}') for k in ('food256.py', 'food0139.py', 'mill.py', 'allow.py', 'mill256.c', 'mill256.dylib')}, list_md5=md5(lst), md5={f'{k}.npy': md5(f'{dst}/{k}.npy') for k in (*F, 'pair')}, soft=SOFT, large=LARGE, recipes_md5=md5(f'{dst}/RECIPES.json')); json.dump(info, open(f'{dst}/INFO.json', 'w'), indent=1); import resource; print({k: v for k, v in info.items() if k not in ('windows', 'code', 'md5')}, f'wall {time.time() - t1:.0f} s, core {time.process_time() - c0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.2f} GB')


def check(lst, dst):
    """from the files alone, own code: names, places, labels, ground untouched outside the outlines, twins, md5"""
    ok = []; tell = lambda m, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', m, flush=True)); I = json.load(open(f'{dst}/INFO.json')); R = json.load(open(f'{dst}/RECIPES.json')); tell('md5 of all files', all(md5(f'{dst}/{f}') == k for f, k in (*I['md5'].items(), ('RECIPES.json', I['recipes_md5'])))); L = set(open(lst).read().split()); h, T, band = AL.table(); pl = {w['win']: w['comp'] for w in json.load(open(f'{KIT}/MANIFEST_V5.json'))['windows']}; assert all(pl[r['win']] == r['place'] for r in T if r['win'] in pl); half = {r['win']: r['half'] for r in T}; use = {w for r in R for w in [r['ground'][0][0], r['ground'][1][0]] + [p[0] for p in r['pieces']] + [p[4] for p in r['pieces']]}
    tell(f'{len(use)} windows used, all in the list, none of half P4B; {sum(AL.odd(pl[w]) for w in use)} on odd places, {len(use & band)} of the 38 in the band (allowed for v9: the judge 13:40:44)', use <= L and use <= set(pl) and all(half.get(w, 'P4A') == 'P4A' for w in use)); tell('letter and twin at two places, no piece from either ground\'s place', all(pl[r['ground'][0][0]] != pl[r['ground'][1][0]] and not {pl[g[0]] for g in r['ground']} & ({pl[p[0]] for p in r['pieces']} | {pl[p[4]] for p in r['pieces']}) for r in R))
    XX, YY = ([np.load(f'{dst}/{k}{e}.npy', mmap_mode='r') for e in ('', '_bare')] for k in 'vb'); st = json.load(open(f'{KIT}/STORES.json'))['stores']; V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); a = b = c = d = e = 0; g = np.random.default_rng(1); S = sorted(g.choice(len(R), min(150, len(R)), replace=False)); inside, share = [], []
    for i in S:
        r = R[i]; drop(*XX, *YY, V); y1, y2 = (np.array(v[r['row']]) for v in YY)
        for j, (n, u, v) in enumerate(r['ground']):
            x = np.array(XX[j][r['row']]); q = np.array(V[st[n][1], :, u:u + N, v:v + N]); ch = (x != q).any(0); y = (y1, y2)[j]; far = M.dist(y1 != 1) > RIM + 4 if j == 0 else None
            if j == 0: a += int((ch & far & (y1 == 0)).sum()); b += int(((y1 == 1) & ~ch).sum()); share.append(ch.mean()); inside.append((y1 == 1).mean())
            else: d += int((y2 == 1).any())
            e += int((x == 0).any())
        c += int((y1 == 1).sum() < 300)
    tell(f'{len(S)} rows drawn: ground unchanged wherever a letter row says bare ({a} px changed), {b} ink px equal to the ground by chance or fault', a == 0 and b < 1000); tell(f'every letter row has 300 ink px or more, no twin has any, no black px ({c}, {d}, {e})', c == d == e == 0); print(f'ink px in a letter row {np.mean(inside):.1%} [{min(inside):.1%}, {max(inside):.1%}]; letters {sum(r["letters"] for r in R)}, outlines {sum(len(r["parts"]) for r in R)}; empty px a row, most {max(r["empty"] for r in R)}'); print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)


def see(dst, f):
    X, Y = ([np.load(f'{dst}/{k}{e}.npy', mmap_mode='r') for e in ('', '_bare')] for k in 'vb'); o = []
    for i in range(6): v = [np.array(X[j][i][8]) for j in (0, 1)]; o.append(np.hstack([v[0], np.uint8([0, 255, 90])[np.minimum(np.array(Y[0][i]), 2)], v[1]]))
    cv2.imwrite(f, np.vstack([np.hstack(o[k:k + 2]) for k in range(0, 6, 2)]))


if __name__ == '__main__': {'make': make, 'large': lambda *a: (globals().__setitem__('LARGE', True), make(*a)), 'check': check, 'see': see}[sys.argv[1]](*sys.argv[2:])
