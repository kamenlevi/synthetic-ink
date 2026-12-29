"""lab endless join2.py = join.py c8aeb9ad with two changes. (1) cap = the farthest a piece may reach from the px it was chosen for, so that no single piece makes most of a letter (the skeptic, 22 Dec: in join.py the biggest piece fills about 70 % of the scored px). (2) fine = width (sigma, px) over which also the finest pattern is blended at a seam, without losing strength; 0 = join.py's way, cut hard (SEE1: joined bare papyrus scored 5 to 15 % of real ink).
New letters out of REAL ink. A new outline is covered by a few large pieces of real strokes (all 17 layers as one block, never bent, turned or resampled; mirrored at most) and laid on bare papyrus. Paris 4, half P4A only (kit_P4B, lab fine's 551 clear letters).
Joining: neighbours are cut along the cheapest line in the overlap (graph cut, one line for all layers). Pattern under about 2 px: on each side from ONE piece, unblended. 2 to 8 px: blended over a few px without losing strength. Coarser: blended softly.
Bare twin: the same outline, the same pieces' shapes, windows and mirrors, but bare papyrus of the donor's own window; its cuts are found in the same way on its own px.
"""
import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2
cv2.setNumThreads(1)
LB = 'LABS/'; HERE = f'{LB}/endless'; F = 'LABS/first_painters/'; KIT = f'{F}/data/teach/paris4/kits/kit_P4B'; LIST = f'{LB}/fine/big/FM_clearB.npz'; STB = f'{LB}/fine/big/FM_B.npz'; BANK = f'{HERE}/BANK_P4.npz'
G, N, RIM, CAP = 240, 128, 6, 12          # donor cut, crop, soft edge, deepest distance told apart
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)


def signed(K):
    """px to the outline, negative inside"""
    d = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); p = np.pad(np.asarray(K, bool), 1); return (d(~p) - d(p))[1:-1, 1:-1]


def rows(f):
    A = np.load(f, mmap_mode='r'); off, sh, dt = A.offset, A.shape[1:], A.dtype; del A; n = int(np.prod(sh)); return lambda i: np.fromfile(f, dt, n, offset=off + int(i) * n * dt.itemsize).reshape(sh)


def bank():
    """outlines, distances, scales and bare maps only; the papyrus itself stays in the kit"""
    t0 = time.time(); M = np.load(LIST); win, yx, place = M['win'].astype(str), M['yx'][:, 0].astype(int), M['place'].astype(str); Z = np.load(STB); q = dict(zip(Z['win'].astype(str), Z['st'])); st = json.load(open(f'{KIT}/STORES.json'))['stores']; T, P = rows(f'{KIT}/t_0.npy'), rows(f'{KIT}/pap_0.npy'); W = sorted(w for w in set(win) if w in q); K, keep, low = [], [], []
    for w in W:
        t, p = T(st[w][1]), np.unpackbits(P(st[w][1]), axis=-1).astype(bool); al = (t <= 64) & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & p; low.append(np.rint(cv2.resize(al.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)); C = np.pad(cv2.connectedComponents((t >= 128).astype(np.uint8), connectivity=8)[1], G)
        for i in np.flatnonzero(win == w): y, x = yx[i] + G; c = C[y, x] or -1; K.append(np.packbits(C[y - G // 2:y + G // 2, x - G // 2:x + G // 2] == c)); keep.append(i)
    far = [signed(np.unpackbits(k, axis=-1).reshape(G, G)) for k in K]; sd = np.stack([np.clip(d, -CAP, RIM) * 8 for d in far]).round().astype(np.int8); sd4 = np.stack([cv2.resize(d.astype(np.float32) / 8, (G // 4, G // 4), interpolation=cv2.INTER_AREA) for d in sd])          # ready made, so that a program starts in a moment
    np.savez(BANK, sd=sd, sd4=sd4, idx=np.array(keep), win=win[keep], place=place[keep], yx=yx[keep], wins=np.array(W), row=np.array([st[w][1] for w in W]), q=np.array([q[w] for w in W], np.float32), low=np.array(low), wplace=np.array([place[win == w][0] for w in W])); print('letters', len(keep), 'windows', len(W), 'places', len(set(place[keep])), f'{time.time() - t0:.0f} s, MB', os.path.getsize(BANK) >> 20)


class Maker:
    def __init__(s, f=BANK):
        z = np.load(f); s.idx, s.win, s.place, s.yx, s.q, s.low, s.wins = z['idx'], z['win'].astype(str), z['place'].astype(str), z['yx'], z['q'], z['low'], z['wins'].astype(str); s.wplace = z['wplace'].astype(str); s.row = z['row']; s.at = {w: j for j, w in enumerate(s.wins)}; s.w = np.array([s.at[w] for w in s.win]);
        s.sd, s.sd4 = z['sd'], z['sd4']; s.V = np.load(f'{KIT}/sv_0.npy', mmap_mode='r'); s.n = len(s.w)

    def px(s, w, y, x, fl, h=N):
        """h x h px of window w from (y, x) on, all layers last axis, mirrored as fl says; 0 outside the window"""
        V = s.V[s.row[w]]; H, X = V.shape[1:]; o = np.zeros((h, h, 17), np.float32); a, b, c, d = max(y, 0), min(y + h, H), max(x, 0), min(x + h, X)
        if b > a and d > c: o[a - y:b - y, c - x:d - x] = np.moveaxis(np.asarray(V[:, a:b, c:d]), 0, -1)
        return np.ascontiguousarray(o[::-1 if fl & 1 else 1, ::-1 if fl & 2 else 1])

    def scale(s, Z, w, q):
        a, b = s.q[w]; return np.where(Z > 0, np.clip((Z - a) / b * q[1] + q[0], 1, 255), 0).astype(np.float32)

    # ------------------------------------------------------------ outlines
    def shape(s, g, h=N, lo=.06, hi=.5):
        """a new outline: a real one stretched, slanted, bent and made thicker or thinner, at times joined with a second one. Only the outline is bent, never papyrus. -> distance map, the letters it comes from"""
        yy, xx = np.mgrid[:h, :h].astype(np.float32) - h / 2
        def one():
            for _ in range(50):
                i = int(g.integers(s.n)); f = int(g.integers(4)); d = s.sd[i].astype(np.float32) / 8; d = np.ascontiguousarray(d[::-1 if f & 1 else 1, ::-1 if f & 2 else 1]); a = g.uniform(-.35, .35); sy, sx = np.exp(g.normal(0, .18, 2)); k = g.normal(0, .15); c, z = np.cos(a), np.sin(a); B = [blur(v, 14.) for v in g.standard_normal((2, h, h)).astype(np.float32)]; B = [v / v.std() * g.uniform(0, 5) for v in B]; o = g.uniform(-40, 40, 2)
                Y = sy * (c * yy - z * (xx + k * yy)) + G / 2 + o[0] + B[0]; X = sx * (z * yy + c * (xx + k * yy)) + G / 2 + o[1] + B[1]; m = cv2.remap(d, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=RIM) <= g.uniform(-4, 4)
                if .02 < m.mean() < hi: return m, i
            return m, i
        for _ in range(50):
            m, i = one(); src = [i]
            if g.random() < .4: m2, j = one(); m = m | m2; src.append(j)
            if lo <= m.mean() <= hi: return signed(m), src
        raise AssertionError('no outline')

    # ------------------------------------------------------------ pieces
    def cover(s, sd, g, r=40, not_place=(), tol=3.5, tries=30, only=None, cap=999):
        """-> pieces (letter, y, x of the crop's corner in the letter's cut, mirror, where it may be used). r: how far round a still empty px a piece has to fit; large r = few large pieces"""
        h = sd.shape[0]; T = np.clip(sd, -CAP, RIM).astype(np.float32); R = sd < RIM; U = R.copy(); T4 = cv2.resize(T, (h // 4, h // 4), interpolation=cv2.INTER_AREA); yy, xx = np.mgrid[:h, :h]; free = np.flatnonzero(~np.isin(s.place, list(not_place))) if only is None else np.array(only); out = []; k0 = max(20, int(.002 * R.sum()))
        for it in range(40):
            if U.sum() <= k0: break
            deep = np.argwhere(U & (sd <= 0)) if (U & (sd <= 0)).sum() > k0 else np.argwhere(U); cy, cx = deep[int(g.integers(len(deep)))]; rr = r if it < 14 else 12; D = (yy - cy) ** 2 + (xx - cx) ** 2 <= rr * rr; m4 = cv2.resize((D & R).astype(np.float32), (h // 4, h // 4), interpolation=cv2.INTER_AREA); a, b = np.flatnonzero(m4.any(1)), np.flatnonzero(m4.any(0)); q = (slice(a[0], a[-1] + 1), slice(b[0], b[-1] + 1)); t, m = T4[q], m4[q]; best = []
            for i in g.choice(free, min(tries, len(free)), replace=False):
                f = int(g.integers(4)); d = np.ascontiguousarray(s.sd4[i][::-1 if f & 1 else 1, ::-1 if f & 2 else 1]); e = cv2.matchTemplate(d, t, cv2.TM_SQDIFF, mask=m) + g.random((d.shape[0] - t.shape[0] + 1, d.shape[1] - t.shape[1] + 1)) * .3 * m.sum(); j = int(e.argmin()); best.append((float(e.flat[j]), int(i), f, *(4 * (int(v) - int(u)) for v, u in zip(np.unravel_index(j, e.shape), (a[0], b[0])))))
            best.sort(); got = None
            for e, i, f, y, x in best[:6]:          # of the six that fit best the one that fills most
                d = np.full((h, h), RIM, np.float32); Q = s.sd[i][::-1 if f & 1 else 1, ::-1 if f & 2 else 1]; ya, yb, xa, xb = max(y, 0), min(y + h, G), max(x, 0), min(x + h, G); inside = np.zeros((h, h), bool); d[ya - y:yb - y, xa - x:xb - x] = Q[ya:yb, xa:xb] / 8.; inside[ya - y:yb - y, xa - x:xb - x] = True; fit = R & inside & ((yy - cy) ** 2 + (xx - cx) ** 2 <= cap * cap) & (d - T <= (tol if it < 24 else 99)) & (T - d <= (tol if it < 2 else 99));          # after two pieces with true edges, ink may also be cut through its middle (lab seen: a letter's ink cut to another outline scores in full); bare papyrus never stands in for ink
                near = cv2.dilate((U & fit).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17) if cap < 99 else (25, 25))) > 0; n, C = cv2.connectedComponents((fit & near).astype(np.uint8), connectivity=4); c = C[cy, cx]; A = C == c if c else np.zeros((h, h), bool)
                c = (A & U).sum()
                if (c >= min(150, .5 * U.sum()) or (it >= 14 and c)) and (got is None or c > gain): got, gain = (i, y, x, f, A), c
            if got is None: continue
            i, y, x, f, A = got; A = A & (s.px(s.w[i], *s.corner(got, h), f, h) > 0).all(-1)          # only where the donor's scan holds papyrus in every layer
            if not (A & U).any(): continue
            out.append((i, y, x, f, A)); U &= ~A
        return out, U

    def corner(s, p, h=N):
        """the crop's corner in its own window (mirrors undone)"""
        i, y, x, f, _ = p; a, b = s.yx[i] - G // 2; return int(a + (G - h - y if f & 1 else y)), int(b + (G - h - x if f & 2 else x))

    def bare_at(s, w, A, f, g, h=N, avoid=()):
        """a spot of window w (or of another window of the same place, then of any) whose px under A are bare"""
        B = np.ascontiguousarray(A[::-1 if f & 1 else 1, ::-1 if f & 2 else 1]); B = cv2.dilate(B.astype(np.uint8), np.ones((5, 5), np.uint8)); d = cv2.resize(B.astype(np.float32), (h // 4, h // 4), interpolation=cv2.INTER_AREA); a, b = np.flatnonzero(d.any(1)), np.flatnonzero(d.any(0)); t = d[a[0]:a[-1] + 1, b[0]:b[-1] + 1]; same = [v for v in np.flatnonzero(s.wplace == s.wplace[w]) if v != w]
        for v in [w, *same, *g.permutation(len(s.wins))]:
            if s.wplace[v] in avoid: continue
            e = cv2.matchTemplate(s.low[v].astype(np.float32) / 255, t, cv2.TM_CCORR); m = np.flatnonzero(e.ravel() >= .97 * t.sum())
            if len(m): y, x = divmod(int(m[int(g.integers(len(m)))]), e.shape[1]); return int(v), 4 * int(y - a[0]), 4 * int(x - b[0])
        raise AssertionError('no bare spot')

    def bare_px(s, w, A, f, g, h=N, avoid=()):
        """bare_at() and its px: at least 99.5 % of A without empty scan, the best of 12 draws otherwise"""
        best = None
        for _ in range(12):
            v, y, x = s.bare_at(w, A, f, g, h, avoid); Z = s.px(v, y, x, f, h); k = (Z > 0).all(-1)[A].mean()
            if best is None or k > best[0]: best = (k, v, y, x, Z)
            if k >= .995: break
        return best[1:]

    # ------------------------------------------------------------ joining
    def join(s, X, A, how='bands', fine=0):
        """X: pieces (h, h, 17), A: where each may be used -> one block (h, h, 17), which piece each px comes from (-1: none)"""
        h = X[0].shape[0]; L = np.full((h, h), -1); C = np.zeros_like(X[0])
        for j, (x, a) in enumerate(zip(X, A)):
            a = a & (x > 0).all(-1); o = a & (L >= 0); new = a & (L < 0)
            if o.any() and new.any() and how != 'over':
                d = x - C; d = d - blur(d, 4.); gr = sum(np.abs(np.diff(z, axis=e, append=np.take(z, [-1], e))).mean(-1) for z in (x, C) for e in (0, 1)); c = np.sqrt((d ** 2).mean(-1)) / np.maximum(blur(gr.astype(np.float32), 1.), 1.); im = np.zeros((h, h, 3), np.float32); im[..., 0] = np.where(o, c, 0); old = (L >= 0).astype(np.uint8) * 255; ma = a.astype(np.uint8) * 255; z = cv2.detail_GraphCutSeamFinder('COST_COLOR').find([im, np.zeros_like(im)], [(0, 0), (0, 0)], [old, ma]); take = new | (o & ((z[1].get() if hasattr(z[1], 'get') else z[1]) > 0))
            else: take = new
            L[take] = j; C[take] = x[take]
        if how != 'bands' or len(X) == 1: return C, L
        on = [j for j in range(len(X)) if (L == j).any()]
        if len(on) < 2: return C, L
        out = np.zeros_like(C); lo = np.zeros_like(C); wl = 0; U, B, W1, F1 = [], [], [], []
        for j in on:
            x = X[j]; ok = (x > 0).all(-1); x = np.where(ok[..., None], x, x[ok].mean(0)); a, b = blur(x, 1.2), blur(x, 4.); m = L == j; out[m] = (x - a)[m]; W1.append(blur((m & ok).astype(np.float32), fine) * ok if fine else 0); F1.append(x - a if fine else 0); U.append(blur((m & ok).astype(np.float32), 1.5) * ok); B.append(a - b); v = blur((m & ok).astype(np.float32), 5.)[..., None] * ok[..., None]; lo += v * b; wl = wl + v
        def mix(U, B):
            """a sum of two patterns is weaker than either; how much depends on how alike they are (r), so r is measured where the two meet"""
            t = np.maximum(sum(U), 1e-6); U = [u / t for u in U]; md = sum(u[..., None] * b for u, b in zip(U, B)); var = sum(u * u for u in U)
            for i in range(len(on)):
                for j in range(i):
                    z = U[i] * U[j] > .01
                    if z.any(): p, q = B[i][z], B[j][z]; r = float((p * q).sum() / max(np.sqrt((p * p).sum() * (q * q).sum()), 1e-6)); var = var + 2 * r * U[i] * U[j]
            return md / np.sqrt(np.clip(var, .2, 1))[..., None]
        o = (mix(W1, F1) if fine else out) + mix(U, B) + lo / np.maximum(wl, 1e-6); return np.where((L >= 0)[..., None], o, C).astype(np.float32), L

    def lay(s, H, C, L, sd):
        """on bare papyrus: full inside the outline, 0 from 6 px outside; empty px stay empty"""
        w = np.interp(sd, (0, RIM), (1, 0)).astype(np.float32) * (L >= 0); o = np.clip(np.rint(H + w[..., None] * (np.clip(C, 1, 255) - H)), 1, 255); return np.moveaxis(np.where(H == 0, 0, o), -1, 0).astype(np.uint8)

    def make(s, host, q, sd, seed, place=(), r=40, how='bands', pieces=None, cap=999, fine=0):
        """host (17, h, h) bare papyrus of a window with scale q = (median, IQR); sd distance map of the new outline; place: places no donor may come from"""
        g = np.random.default_rng(seed); H = np.moveaxis(np.asarray(host), 0, -1).astype(np.float32); h = H.shape[0]; P, U = s.cover(sd, g, min(r, cap), place, cap=cap) if pieces is None else (pieces, np.zeros((h, h), bool)); A = [p[4] for p in P]; I, B, info = [], [], []
        for p in P: w = s.w[p[0]]; y, x = s.corner(p, h); I.append(s.scale(s.px(w, y, x, p[3], h), w, q)); v, a, b, z = s.bare_px(w, p[4], p[3], g, h, place); B.append(s.scale(z, v, q)); info.append((int(p[0]), y, x, int(p[3]), int(p[4].sum()), int(w), int(v), a, b))
        (Ci, Li), (Cb, Lb) = s.join(I, A, how, fine), s.join(B, A, how, fine); return s.lay(H, Ci, Li, sd), s.lay(H, Cb, Lb, sd), dict(pieces=info, empty=int((U | (((Li < 0) | (Lb < 0)) & (sd < RIM))).sum()), label=Li, label_bare=Lb)


def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); t0 = time.time(); M = Maker(); print('loaded', M.n, f'{time.time() - t0:.1f} s'); g = np.random.default_rng(5); Z = np.load(f'{LB}/fine/big/F_clearB.npy', mmap_mode='r'); D = np.load(LIST)['sd']
    j = 7; i = int(M.idx[j]); x = np.moveaxis(M.px(M.w[j], *(M.yx[j] - 64), 0), -1, 0); say("a donor's px are lab fine's own crop, same layers", (x == Z[i, 0]).all()); say('its distance map too', np.abs(np.clip(D[i], -CAP, RIM) - M.sd[j][56:184, 56:184] / 8.).max() < .1)
    fl = 3; p = (j, 30, 50, fl, None); y, x_ = M.corner(p); whole = M.px(M.w[j], *(M.yx[j] - G // 2), fl, G); say('mirrored pieces lie where the mirrored outline says', (M.px(M.w[j], y, x_, fl) == whole[30:158, 50:178]).all())
    host, q = Z[i, 1], M.q[M.w[j]]; own = [(j, 56, 56, 0, D[i] < RIM)]; a, b, inf = M.make(host, q, D[i], 1, pieces=own, fine=1.); w = np.interp(D[i], (0, 6), (1, 0)); e = np.clip(np.rint(host + w * (Z[i, 0].astype(float) - host)), 0, 255); say(f'one piece, own place = the letter moved whole, to {np.abs(a - e).max():.0f} grey', np.abs(a - e).max() <= 1)
    cut = [(j, 56, 56, 0, (D[i] < RIM) & (np.mgrid[:N, :N][1] < 70)), (j, 56, 56, 0, (D[i] < RIM) & (np.mgrid[:N, :N][1] > 58))]; a2, _, inf = M.make(host, q, D[i], 1, pieces=cut, fine=1.); far = np.abs(a2.astype(float) - a); say(f'taken apart in two and joined again: the same letter (largest gap {far.max():.0f} grey, {len(set(inf["label"][D[i] < RIM].tolist()))} pieces)', far.max() <= 2)
    X = [M.shape(g) for _ in range(12)]; E = []; NP = []; t1 = time.process_time()
    for n, (sd, src) in enumerate(X): a, b, inf = M.make(host, q, sd, 100 + n, place=(M.place[j],), cap=24, fine=1.); E.append((inf['empty'] / (sd < RIM).sum(), (a[:, sd >= RIM] == host[:, sd >= RIM]).all() and (b[:, sd >= RIM] == host[:, sd >= RIM]).all(), all(M.place[k[0]] != M.place[j] and M.wplace[k[6]] != M.place[j] for k in inf['pieces']))); NP.append(len(inf['pieces']))
    dt = (time.process_time() - t1) / len(X); E = np.array(E, float); say(f'outlines filled, at most {E[:, 0].max():.1%} left empty', E[:, 0].max() < .03); say('untouched from 6 px outside on', E[:, 1].all()); say("no piece, inked or bare, from the host's place", E[:, 2].all()); say('the same seed gives the same letter', (M.make(host, q, X[0][0], 100, place=(M.place[j],), cap=24, fine=1.)[0] == M.make(host, q, X[0][0], 100, place=(M.place[j],), cap=24, fine=1.)[0]).all()); print(f'{dt:.2f} s a letter with its twin; pieces a letter {np.mean(NP):.1f} ({min(NP)} to {max(NP)}); ink share of the new outlines {np.mean([(d <= 0).mean() for d, _ in X]):.2f}')
    import resource; print(f'{sum(ok)} of {len(ok)} PASS, {time.time() - t0:.0f} s, peak GB {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f}'); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__': bank() if sys.argv[1] == 'bank' else test()
