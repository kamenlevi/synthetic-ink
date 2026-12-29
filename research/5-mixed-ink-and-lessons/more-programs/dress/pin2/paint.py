"""paint.py STROKES SEED N: NEW shapes in the strokes' own look, on the bare papyrus of the strokes' own windows -> T9 OWNINK/teach/paint_x_STROKES_SEED.npy, teach.py's form.
From every real stroke of the draw: how much brighter or darker it is, layer by layer, than its own nearest bare papyrus (maker.home), and by how much its fine waves (under 3 px, 3 to 6 px) are stronger, by groups of layers. A painted stroke takes ONE real stroke's numbers (drawn by size), an outline of another roll (quilt.guides: new shapes), a bare place of the same windows; edge soft over 1.5 px. Its twin is the same bare place untouched."""
import sys, json, numpy as np, cv2, maker as M, own as O, quilt as Q, teach as E
n_s, seed, n = (int(a) for a in sys.argv[1:4]); T, Z = O.T, O.Z; S = M.Side(E.side('learn'), n_s, seed); GR = (slice(0, 5), slice(5, 11), slice(11, 17)); look = []; w8 = []
for p in S.P:
    h = M.home(p)
    if h is None: continue
    y0, x0 = p.at.min(0) // 4 * 4; y1, x1 = np.minimum(p.at.max(0) // 4 * 4 + 4, O.W); c = np.s_[y0:y1, x0:x1]; m = O.quarter((O.edt(p.w.lab[c] == p.k) > 1)).mean((1, 3)); m = np.where(m > .5, m, 0)
    if m.sum() < 8: continue
    g = np.s_[:, y0 // 4:y1 // 4, x0 // 4:x1 // 4]; f = lambda a: (a[g] * m).sum((1, 2)) / m.sum(); look.append((f(p.w.low) - h[0], np.clip(f(p.w.grain) - h[1], -1, 1))); w8.append(p.n)
w8 = np.cumsum(w8) / np.sum(w8); G = Q.guides(most=120, seed=seed); r = np.random.default_rng([seed, 13]); V, L = np.zeros((2 * n, Z, T, T), np.uint8), np.zeros((2 * n, T, T), np.uint8); i = 0
print(len(look), 'strokes measured; grey by layer, middle', np.median([a for a, _ in look], 0).round(1).tolist(), 'grain', np.median([b for _, b in look], 0).round(2).tolist(), flush=True)
while i < n:
    g = G[int(r.integers(len(G)))]; g = Q.flip(g, Q.WAYS4[int(r.integers(4))]); h, w = g.shape; m = np.zeros((h + 2 * T, w + 2 * T), bool); m[T:T + h, T:T + w] = g; at = np.argwhere(g); y, x = at[r.integers(len(at))] + T - r.integers(24, 104, 2); K = m[y:y + T, x:x + T]
    if O.inner(K).sum() < 500: continue
    v = M.real(None, r, False, S.bank)[0]; o = (v != 0).all(0); a = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.5) * o; d, e = look[min(int(np.searchsorted(w8, r.random())), len(look) - 1)]; f = np.moveaxis(v.astype(np.float32), 0, -1); b = [cv2.GaussianBlur(f, (0, 0), s) for s in (3., 6.)]; k = lambda j: np.exp(np.concatenate([np.full(z.stop - z.start, e[j + q]) for q, z in enumerate(GR)]) / 2)
    u = b[1] + d + (f - b[0]) * k(0) + (b[0] - b[1]) * k(3); x_ = np.clip(np.rint(f + a[..., None] * (u - f)), 1, 255); V[2 * i] = np.where(o, np.moveaxis(x_, -1, 0), v); V[2 * i + 1] = v; s = O.edt(K) > 1.5; L[2 * i] = np.where(~o, 255, np.where(s & K, 1, np.where(O.edt(~K) > 4, 0, 255))); L[2 * i + 1] = np.where(o, 0, 255); i += 1
E.keep(f'{E.D}/paint_x_{n_s}_{seed}', V, L); print('paint', n_s, seed, n, 'pairs CUT DONE')
