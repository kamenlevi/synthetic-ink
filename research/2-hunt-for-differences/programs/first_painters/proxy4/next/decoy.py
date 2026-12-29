"""BRIGHTNESS DECOYS (PLAN_BRIGHT.md 531cc1e1, the test rules, (97)): learn3d's letter-swap batches (swap4 11e5975b's Swap class, copied by script, two insertions marked DECOY / s.dr) with one addition: in BOTH crops of a pair BOTH letter regions, painted and bare, get their own random flat brightness change.
 decoys(): one value per layer, all layers drawn together from N(0, S), S = covariance of bare-spot differences (decoy_size.py, 0211 training folds only), in units of the window spread; full on the letter's outline K, straight line to 0 at the edge of the halo mask M. Four independent draws a pair; own random stream, so host, letters, labels and augmentation stay those of today's paint, seed for seed.
 chol = None or 0 gives today's batches byte for byte."""
import numpy as np, cv2; MIN = 60
def ramp(K, M):
    d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); e = float(d[M].max()) if M.any() else 0.; return np.where(M, np.clip(1 - d / (e + 1), 0, 1), K).astype(np.float32)
def decoys(r, chol, tiles, regions, spread):
    if chol is None or not np.any(chol): return tiles
    R = [ramp(k, m | k) for k, m in regions]; o = []
    for u in tiles:
        v = u.astype(np.float32)
        for q in R: v += ((chol @ r.standard_normal(len(chol))) * spread).astype(np.float32)[:, None, None] * q
        o.append(np.clip(np.rint(v), 0, 255).astype(np.uint8))
    return o
def decoyed(p, ink, px, seed, chol):
    un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool); ids = ink.I[:, 2]; z = np.linspace(-1, 1, px.NL, dtype=np.float32)[:, None, None]; n = px.TR
    def moved(a, dy, dx, fill): o = np.full_like(a, fill); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
    class Swap(type(p)):
        def duo(s, r):
            """-> crop with A, crop with B, labels of the first, labels of the second, bare crop, (window, class)"""
            for _ in range(400):
                i, e, _, _ = ink.use(r, False, px.CMIX); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = s.lab[w][ty:ty + 160, tx:tx + 160]; blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
                for _ in range(6):
                    j, f, _, _ = ink.use(r, False, px.CMIX)
                    if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                    dy, dx = (int(q) for q in r.integers(-40, 41, 2)); mb0 = un(ink.M, j); kb = moved(ink.lab[j] == 1, dy, dx, False); mb = moved(mb0, dy, dx, False); ea, eb = (t == 1) & ~mb, kb & ~ma & blank
                    if ea.sum() < 2 * MIN or eb.sum() < 2 * MIN: continue
                    lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                    for _ in range(30):
                        c = a - r.integers(-s.reach, n + s.reach, 2)
                        if (c < 0).any() or (c > px.HW - n).any(): continue
                        l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                        if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                    else: continue
                    y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = s.v[w][:, ty:ty + 160, tx:tx + 160]; ua = ink.crop(B, i, e); E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]]); ub = np.clip(np.rint(B.astype(np.float32) + moved(E, dy, dx, 0)), 0, 255).astype(np.uint8); y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                    def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                    ua, ub = decoys(s.dr, chol, (ua, ub), ((t == 1, ma), (kb, mb)), s.st[w][1])      # DECOY
                    return put(ua), put(ub), l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8), g(V), (s.w[w], int(h[0]))
            raise AssertionError('no pair found')
        def at(s, k):
            X, Y = np.empty((16, px.NL, n, n), np.float32), np.empty((16, n, n), np.uint8)
            for j in range(8):
                r = np.random.default_rng([seed, 8686, k, j]); s.dr = np.random.default_rng([seed, 9797, k, j]); va, vb, la, lb, _, _ = s.duo(r); g, o, tl = r.standard_normal(3) * .1; q = int(r.integers(4)); f = r.random() < .5
                for m, v, l in ((j, va, la), (8 + j, vb, lb)): v = v * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z; v, l = np.rot90(v, q, axes=(1, 2)), np.rot90(l, q); X[m], Y[m] = (v[..., ::-1], l[..., ::-1]) if f else (v, l)
            return X, Y
    p.__class__ = Swap; return p
