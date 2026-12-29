"""why.py PACK: the same marks in their own place, by the ruler of live.py's rule (ink less bare papyrus 9 to 80 px beside it), and why some marks are never laid"""
import sys, numpy as np, cv2, live as A
S = A.Stock.__new__(A.Stock, sys.argv[1]); D = (slice(0, 4), slice(4, 8), slice(8, 11), slice(11, 14), slice(14, 17))
if True:
    S.__init__(sys.argv[1]); g = np.random.default_rng(4); O = []; W = []
    for j in g.permutation(np.flatnonzero(S.allow))[:400]:
        w, y, x, h, b, k = map(int, S.M[j]); a, c = (int(np.clip(v + e // 2 - 160, 0, 1024 - 320)) for v, e in ((y, h), (x, b))); K = np.zeros((1024, 1024), np.uint8); K[y:y + h, x:x + b] = S.mark(j); K = K[a:a + 320, c:c + 320]; v = S.S.cut(w, a, c, 320, 320); d = cv2.distanceTransform(1 - K, cv2.DIST_L2, 5); r = (d >= 9) & (d <= 80) & S.look(S.bare, w, a, c, 320, 320)
        if K.sum() > 300 and r.sum() > 300: O.append([v[l][:, K > 0].mean() - v[l][:, r].mean() for l in D]); W.append(w)
    O, W = np.array(O), np.array(W); u = np.unique(W); B = [np.concatenate([O[W == q] for q in g.choice(u, len(u))]).mean(0) for _ in range(500)]; print(f'{len(O)} marks in their own place, ink less beside:', ' '.join(f'{m:+.1f}({2 * e:.1f})' for m, e in zip(O.mean(0), np.std(B, 0))))
    n = dict(piece=0, host=0, fine=0); z = []
    for j in np.flatnonzero(S.allow):
        p = [S.piece(j, np.random.default_rng([j, t]), False) for t in range(12)]
        if not len(S.host_ok[S.M[j][0]]): n['host'] += 1
        elif not any(q is not None for q in p): n['piece'] += 1; z.append(j)
        else: n['fine'] += 1
    miss = [(S.look(S.bad, *map(int, (S.M[j][0], S.M[j][1], S.M[j][2], S.M[j][3], S.M[j][4]))) & (S.mark(j) > 0)).mean() / max((S.mark(j) > 0).mean(), 1e-9) for j in z]
    print('a mark has a ground at all / can be cut in 12 tries:', n, '| of those never cut: share of the mark on px with a missing layer, middle', round(float(np.median(miss)), 3) if miss else None, '; no such px at all', sum(m == 0 for m in miss))
