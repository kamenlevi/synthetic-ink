"""t_depth.py PACK N: ink minus bare patch, middle grey by layers inside the outline, for N marks of a pack. Patch (a) from another piece, as in moved139n_1, (b) from the letter's own window. Real answer to compare with: the letter's own near papyrus (bare px 12 to 40 px from the mark). Nothing stored; error by window"""
import sys; NAME, NN = sys.argv[1], int(sys.argv[2]); sys.argv = ['x', NAME]; sys.path.insert(0, 'LABS/moveteach/code'); import food_pack as G, food as F, numpy as np, cv2; S = G.Stock(); r = np.random.default_rng(7); W = 1024; P = {w: G.Place(i) for i, w in enumerate(F.WIN)}; GR = ((0, 4), (4, 8), (8, 11), (11, 14), (14, 17)); o = []
def patch(p, ws):
    h, b = p['K'].shape; k = F.quarter(p['near'], 0, 0, -(-h // 4), -(-b // 4))
    for w in ws:
        c = F.fits(S.low[w], k, .97, r)
        if c is None: continue
        y, x = min(4 * c[0], W - h), min(4 * c[1], W - b)
        if not (S.bad[w][y:y + h, x:x + b] & (p['w'] > 0)).any(): return S.cut(w, y, x, h, b)[:, p['K'] & S.bare[w][y:y + h, x:x + b]].mean(1)
for k in r.permutation(sorted(S.L))[:NN]:
    l = S.L[k]; w = l['win']; h = S.hole; S.hole = S.bad; p = S.piece(int(k), r); S.hole = h
    if p is None: continue
    a = patch(p, [v for v in r.permutation(F.WIN)[:60] if P[v] != P[w]]); b = patch(p, [w]); y, x = p['sy'], p['sx']; q = np.s_[max(y - 40, 0):y + p['K'].shape[0] + 40, max(x - 40, 0):x + p['K'].shape[1] + 40]; d = cv2.distanceTransform((S.C[w][q] != l['c']).astype(np.uint8), 2, 5); near = (d > 12) & (d < 40) & S.bare[w][q] & ~S.bad[w][q]
    if a is None or b is None or near.sum() < 300: continue
    ink = S.cut(w, y, x, *p['K'].shape)[:, p['K']].mean(1); n = np.array(S.V[S.row[w], :, q[0], q[1]])[:, near].mean(1); g = lambda v: [v[c:e].mean() for c, e in GR]; o.append((w, *g(ink - a), *g(ink - b), *g(ink - n)))
D = np.array([q[1:] for q in o]); w = np.array([q[0] for q in o]); u = np.unique(w); g = np.random.default_rng(0); ix = {v: np.flatnonzero(w == v) for v in u}; B = np.array([D[np.concatenate([ix[v] for v in g.choice(u, len(u))])].mean(0) for _ in range(2000)]); lo, hi = np.percentile(B, [2.5, 97.5], 0)
print(NAME, len(D), 'marks in', len(u), 'windows; grey, layers 0-3, 4-7, 8-10, 11-13, 14-16')
for j, n in enumerate(('ink - patch from another piece', "ink - patch from the letter's own window", 'ink - its own near papyrus (real)')): print(f'{n:42s}', '  '.join(f'{D[:, 5 * j + i].mean():+5.1f} [{lo[5 * j + i]:+.1f}, {hi[5 * j + i]:+.1f}]' for i in range(5)), '| spread', np.round(D[:, 5 * j:5 * j + 5].std(0)).astype(int).tolist())
