"""quilt.py (lab ownink), road A: NEW STROKES out of the roll's own ink. A wanted outline (from another roll's label map, brought to this roll's stroke width) is only a guide: the crop is filled patch by patch with raw pieces of real strokes whose ink lies as the guide asks, each joined to what is already there along the cheapest line through all layers. Every px is a real px of the roll, grey untouched, and EVERY PX KEEPS ITS OWN LABEL from where it was taken, so the label is true whatever the guide was.
The twin: the same patch places in the same order, filled with bare papyrus. Mirrored and turned by half a turn at most: fibres keep their direction.
  Bank(wins, pieces)            coarse copies of the strokes' windows, four ways round
  make(S, G, i, seed)           -> dict as in maker.py, and src (T, T): where a px came from"""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, cv2; import own as O; from own import T, Z, W, edt, inner
P, STEP, EDGE = 64, 32, 28          # patch, step, overlap (px)
FIT, MANY = 2.5, 160          # how much the guide weighs against the seams; candidates that are weighed
WAYS4 = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
flip = lambda a, f: a[..., ::f[0], ::f[1]]
half = lambda m: m.reshape(m.shape[0] // 2, 2, m.shape[1] // 2, 2)
class Bank:
    def __init__(s, wins, pieces):
        """ink may be taken only from the pieces of the bank: other ink of these windows is shut. All searching on blocks of 8 px"""
        s.w = wins; s.k = []; n8 = P // 8; one = np.ones((n8, n8), np.float32); box = lambda m: cv2.matchTemplate(m.astype(np.float32), one, cv2.TM_CCORR)
        for w in wins:
            K = np.isin(w.lab, [p.k for p in pieces if p.w is w]); shut = ((w.b == 1) & ~K) | ~w.open; e8 = lambda m: m.reshape(W // 8, 8, W // 8, 8); ok = box(e8(shut).any((1, 3))) < .5; bare = e8(w.bare).all((1, 3)); unk = e8((w.b == 255) & ~shut).mean((1, 3))
            s.k.append(dict(K=K, ink8=e8(K.astype(np.float32)).mean((1, 3)).astype(np.float32), spots=np.argwhere(ok & (box(bare) > .97 * one.size)), more=1.2 * box(unk) + np.where(ok, 0, 1e9).astype(np.float32), any=bool(K.any()), mean=np.stack([cv2.boxFilter(l.astype(np.float32), -1, (P // 4, P // 4), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)[::2, ::2] for l in w.low]), grain=None))
    def spread(s, n):
        """how much grey swings inside a patch, by place (blocks of 8 px): flat patches fit everywhere, and a search for fitting joins would take nothing else"""
        if s.k[n].get('swing') is None:
            b = lambda a: cv2.boxFilter(a, -1, (P // 4, P // 4), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE); s.k[n]['swing'] = np.mean([np.sqrt(np.maximum(b(l * l) - b(l) ** 2, 0)) for l in s.w[n].low.astype(np.float32)], 0)[::2, ::2]
        return s.k[n]['swing']
    def find(s, want, seen, have, r, bare, best=3, few=MANY, aim=None, only=None, gaim=None, fair=False):
        """a patch. want (16, 16): share of ink asked for, by blocks of 4 px; seen (16, 16): blocks already laid, have (Z, 16, 16) their grey. First the FEW places whose ink lies best, over all windows and ways; of these the ones that fit what lies there, on every second block and layer. -> window, y, x (blocks of 4 px), way"""
        C = []; t0 = half(want).mean((1, 3)).astype(np.float32)
        for n in range(len(s.w)) if only is None else (only,):          # only: one sheet a stroke
            k = s.k[n]
            for f, w_ in enumerate(WAYS4):
                if bare: c = k['spots']; c = c[r.integers(0, len(c), min(few // 2, len(c)))] if len(c) else c; C += [(0., n, int(y), int(x), f) for y, x in c]
                elif k['any']: e = cv2.matchTemplate(k['ink8'], np.ascontiguousarray(flip(t0, w_)), cv2.TM_SQDIFF) + k['more']; c = np.argpartition(e.ravel(), few)[:few]; v = e.ravel()[c] / t0.size; C += [(float(q), n, *divmod(int(i), e.shape[1]), f) for q, i in zip(v, c) if q < 1e6]
        if not C: return None
        if bare: C = [C[i] for i in r.permutation(len(C))[:few]]
        else: C.sort(key=lambda e: e[0]); C = C[:few]
        C = np.array(C); v = C[:, 0] * (0 if bare else FIT)
        if aim is not None: v = v + np.array([np.abs(s.k[int(n)]['mean'][:, int(y), int(x)] - aim).mean() for _, n, y, x, _ in C]) / 12.          # a twin's patch: grey by layer as the bare papyrus round the stroke
        if gaim is not None:          # and as grainy
            for n in np.unique(C[:, 1]).astype(int):
                if s.k[n]['grain'] is None: s.k[n]['grain'] = np.stack([cv2.boxFilter(l, -1, (P // 4, P // 4), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)[::2, ::2] for l in s.w[n].grain])
            v = v + np.array([np.abs(s.k[int(n)]['grain'][:, int(y), int(x)] - gaim).mean() for _, n, y, x, _ in C]) * 20. / 12.
        if seen.any():
            for f, w_ in enumerate(WAYS4):
                sn = flip(seen, w_).copy(); sn[::2, 1::2] = sn[1::2, ::2] = False; yy, xx = np.nonzero(sn); h = flip(have, w_)[::2, yy, xx]
                for n in np.unique(C[C[:, 4] == f, 1]).astype(int): j = np.flatnonzero((C[:, 4] == f) & (C[:, 1] == n)); y, x = (2 * C[j, i].astype(int) for i in (2, 3)); v[j] += np.abs(s.w[n].low[::2][:, y[:, None] + yy, x[:, None] + xx].astype(np.float32) - h[:, None]).mean((0, 2)) / (12. if not fair else np.maximum(s.spread(n)[y // 2, x // 2], 4.) * .8)          # fair: a join is judged against the patch's own swing
        o = np.argsort(v, kind='stable')[:best]; q = C[o[int(r.integers(len(o)))]]; return int(q[1]), 2 * int(q[2]), 2 * int(q[3]), WAYS4[int(q[4])]
def join(V, L, S, done, v, l, k, y, x, first):
    """lay a patch (Z, P, P) on the crop: where nothing lies yet it comes whole, where it overlaps the cheapest line decides"""
    c = np.s_[y:y + P, x:x + P]; old = done[c]
    if first or not old.any(): m = np.ones((P, P), bool)
    else:
        G = np.abs(cv2.blur(np.moveaxis(V[(slice(None),) + c].astype(np.float32) - v.astype(np.float32), 0, -1), (3, 3))).sum(-1); core = np.zeros((P, P), bool); core[P // 2 - 6:P // 2 + 6, P // 2 - 6:P // 2 + 6] = True; edge = np.ones((P, P), bool); edge[7:-7, 7:-7] = False
        m = ~old | O.seam(G, ~old | core, old & ~core & (edge | (edt(old) >= EDGE)))
    u = V[(slice(None),) + c].copy(); u[:, ~old] = v[:, ~old]; V[(slice(None),) + c] = v if m.all() else O.bands(v, u, ~m, old); h = m; L[c] = np.where(h, l, L[c]); S[c] = np.where(h, k, S[c]); done[c] = True
def grid(): u = [min(i, T - P) for i in range(0, T - P + STEP, STEP)]; return [(y, x) for y in sorted(set(u)) for x in sorted(set(u))]
def fill(B, on, guide, r, bare, aim=None, only=None, gaim=None, best=3, fair=False):
    """the patches of the grid that 'on' names, laid one after another -> crop, label, src (n W W + y W + x of every px, -1 = nothing), covered px; None = no patch found"""
    V = np.zeros((Z, T, T), np.float32); L, S, done = np.full((T, T), 255, np.uint8), np.full((T, T), -1, np.int32), np.zeros((T, T), bool); g4 = O.quarter(guide.astype(np.float32)).mean((1, 3)); first = True
    for y, x in on:
        b = np.s_[y // 4:(y + P) // 4, x // 4:(x + P) // 4]; seen = O.quarter(done).all((1, 3))[b]; have = O.quarter(V[(slice(None), slice(y, y + P), slice(x, x + P))]).mean((2, 4)); q = B.find(g4[b], seen, have, r, bare, aim=aim, only=only, gaim=gaim, best=best, fair=fair)
        if q is None: return None
        n, by, bx, f = q; w = B.w[n]; c = np.s_[4 * by:4 * by + P, 4 * bx:4 * bx + P]; l = np.where(B.k[n]['K'][c], 1, np.where(w.b[c] == 0, 0, 255)).astype(np.uint8); at = n * W * W + (4 * by + np.arange(P))[:, None] * W + 4 * bx + np.arange(P); join(V, L, S, done, flip(np.array(w.v[(slice(None),) + c]), f).astype(np.float32), flip(l, f), flip(at, f), y, x, first); first = False
    return V, L, S, done
def make(s, G, i, seed=0, o={}):
    """s: maker.Side. A guide somewhere in the crop; its patches of ink, the twin's of bare papyrus; both laid on one ground along one line, the cheapest for both together"""
    import maker as M; r = np.random.default_rng([seed, i, 212]); s.B = B = getattr(s, 'B', None) or Bank(s.bank, s.P)
    for _ in range(40):
        g = G[int(r.integers(len(G)))]; g = flip(g, WAYS4[int(r.integers(4))]); h, w = g.shape; m = np.zeros((h + 2 * T, w + 2 * T), bool); m[T:T + h, T:T + w] = g; at = np.argwhere(g); y, x = at[r.integers(len(at))] + T - r.integers(32, 96, 2); q = m[y:y + T, x:x + T]
        if inner(q).sum() < 500: continue
        host = B.w.index(s.P[min(int(np.searchsorted(s.cum, r.random())), len(s.P) - 1)].w) if o.get('sheet') else None          # way 'sheet': the sheet drawn as 'band' draws its stroke, by size; all patches of stroke and twin come from it
        near = edt(~q); on = [(a, b) for a, b in grid() if q[a + 8:a + P - 8, b + 8:b + P - 8].any()]; one = fill(B, on, q, r, False, only=host, best=8 if o.get('grain') else 3, fair=bool(o.get('fair')))
        if one is None: continue
        V, L, S, done = one; K = (L == 1) & done
        if inner(K).sum() < 400: continue
        d = edt(~K); room = edt(np.pad(done, 1, constant_values=True))[1:-1, 1:-1] if not done.all() else np.full((T, T), 1e4, np.float32); sure = d <= 6; never = ~done | (room < 2) & (d > 6)
        collar = done & (d > 6) & (L == 0); collar = collar if collar.sum() > 200 else done & ~K
        if collar.sum() < 100: continue
        ga = None
        if o.get('grain'):          # way 'sew': twin and ground as deep and as grainy as the bare papyrus beside the ink
            cn = collar & (d <= 30) if (collar & (d <= 30)).sum() > 300 else collar; X = V.copy(); X[:, ~done] = V[:, done].mean(1)[:, None]; e_ = edt(np.pad(done, 1, constant_values=True))[1:-1, 1:-1] > 8 if not done.all() else done; qc = O.quarter(cn & e_).mean((1, 3))
            if qc.sum() < 12: continue
            ga = (O.grain(X) * qc).sum((1, 2)) / qc.sum(); collar = cn
        two = fill(B, on, q * 0, r, True, M.prof(V, collar), host, ga, fair=bool(o.get('fair')))
        if two is None: continue
        f = (d <= 12) & done; top = int(M.prof(V, f).argmax())
        if not 1 <= top <= 13 or abs(int(M.prof(two[0], f).argmax()) - top) > 1: continue          # the twin lies as deep as the stroke (lab breakink 17:49); look() holds the ground to the same layer
        need = O.quarter(done & (d < 28)).any((1, 3)); qq = O.quarter(f).mean((1, 3)); qq = (qq / qq.sum()).astype(np.float32); rg = O.quarter(done & (d > 12) & (d < 28)).mean((1, 3)); rg = (rg / max(rg.sum(), 1e-6) / Z).astype(np.float32); wr = (O.quarter(V).mean((2, 4)) + O.quarter(two[0]).mean((2, 4))) / 2
        u = M.look(s.ground, need, qq, rg, None if ga is None else M.prof(V, collar), wr, top, r, o.get('tries', 300), 3, 'ring', lambda w_, a_, b_: w_.open4[a_ // 4:a_ // 4 + 32, b_ // 4:b_ // 4 + 32].mean() < .8, *(() if ga is None else (3., (ga, 20.))))
        if u is None: continue
        gw = s.ground[u[1]]; D = gw.cut(*u[2:]); never |= d >= 28
        g_ = int(M.prof(D, f).argmax())
        if abs(g_ - top) > 1 or abs(int(M.prof(two[0], f).argmax()) - g_) > 1: continue          # counted again px by px
        cost = sum(np.abs(cv2.blur(np.moveaxis(X.astype(np.float32) - D.astype(np.float32), 0, -1), (3, 3))).sum(-1) for X in (V, two[0])) if not never.all() and never.any() else None; mk = np.ones((T, T), bool) if cost is None else O.seam(cost, sure, never & ~sure) & done
        a = cv2.blur(mk.astype(np.float32), (3, 3), borderType=cv2.BORDER_REPLICATE); a[~done] = 0; gl = gw.b[u[2]:u[2] + T, u[3]:u[3] + T]; ring = edt(a <= 0) <= 12; lab, labt = (np.where(a >= 1, l_, np.where(ring, 255, gl)).astype(np.uint8) for l_ in (L, two[1]))          # the blended px and 12 px beyond them are unknown (the test rules, 320; lab breakink 17:49)
        lay = lambda X: np.where(D > 0, O.bands(D, X, mk, done), D).astype(np.uint8)
        return dict(ink=lay(V), twin=lay(two[0]), ground=D, a=a, K=K & (a >= 1), lab=lab, labt=labt, src=np.where(a >= 1, S, -1), srct=np.where(a >= 1, two[2], -1), rec=(int(S[K][0]) // W, *u[1:], *([0] * 5), top))
    raise RuntimeError('forty guides without a crop')
def guides(packs=('new0841a', 'new0009b'), width=40., seed=0, most=400):
    """outlines from other rolls' label maps, marks of 1,500 px or more, scaled so that the stroke's width (twice the largest distance inside, middle of the ridge) is as this roll's -> list of bool arrays"""
    G = []
    for p in packs:
        b = np.load(f'{O.L}/{p}_b.npy', mmap_mode='r'); r = np.random.default_rng([seed, len(G)])
        for i in r.permutation(len(b)):
            n, lab, st, _ = cv2.connectedComponentsWithStats((np.asarray(b[i]) == 1).astype(np.uint8), connectivity=8)
            for c in range(1, n):
                x, y, w, h, a = st[c]
                if a < 1500 or min(x, y) == 0 or x + w == W or y + h == W or a > 60000: continue
                m = np.pad(lab[y:y + h, x:x + w] == c, 2).astype(np.uint8); d = cv2.distanceTransform(m, cv2.DIST_L2, 5); wide = 2 * float(np.percentile(d[(d == cv2.dilate(d, np.ones((5, 5)))) & (d > 3)], 60)) if d.max() > 3 else 0
                if wide < 8 or a < 1.6 * wide ** 2: continue
                s = width / wide
                if .5 < s < 2: G.append(cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) > 0)
            if len(G) >= most * (packs.index(p) + 1) / len(packs): break
    return G
