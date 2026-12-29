"""NEAR-BARE PATCH, spots (skeptic's control, 17 Dec 16:40). GEOMETRY ONLY: labels and papyrus masks, no CT value, no reader. For every letter of PAIRS_P2: bare papyrus of the SAME outline from right beside the letter: crop corner within 80 px of the letter's own; on K + 8 px teacher value < 64 everywhere (so it can't touch the letter) and all papyrus; its K + 8 px area at least 8 px from the donor's and, in the same window, the target's. Corners sorted by distance (ties: y, x); the NEAREST that fits. Without one the letter is left out and counted.
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, away_spots as AS, away_pairs as AP; A, cg5 = AS.A, AS.cg5; R_ = 80
g = np.mgrid[-R_:R_ + 1, -R_:R_ + 1].reshape(2, -1).T; d2 = (g ** 2).sum(1); g = g[(d2 <= R_ ** 2) & (d2 > 0)]; OFF = g[np.lexsort((g[:, 1], g[:, 0], (g ** 2).sum(1)))]
def near(T, Pp, K, y, x, don, tgt):
    sd = AS.sdist(K); Km = sd <= AS.MPX; pad = R_; y0, x0 = y - pad, x - pad; bad = np.ones((160 + 2 * pad,) * 2, np.float32); ys, xs = slice(max(y0, 0), min(y0 + bad.shape[0], T.shape[0])), slice(max(x0, 0), min(x0 + bad.shape[1], T.shape[1])); bad[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = (T[ys, xs] >= 64) | ~Pp[ys, xs]; hit = cv2.filter2D(bad, cv2.CV_32F, Km.astype(np.float32), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    for dy, dx in OFF:
        if hit[dy + pad, dx + pad] > .5: continue
        q = int(y + dy), int(x + dx)
        if q[0] >= 0 and q[1] >= 0 and q[0] + 160 <= T.shape[0] and q[1] + 160 <= T.shape[1] and AP.apart(sd, q, don) and (tgt is None or AP.apart(sd, q, tgt)):
            assert (T[q[0]:q[0] + 160, q[1]:q[1] + 160][Km] < 64).all() and Pp[q[0]:q[0] + 160, q[1]:q[1] + 160][Km].all(); return q
if __name__ == '__main__':
    pack, pairs, out = sys.argv[1:4]; cv2.setNumThreads(2); Q = np.load(pairs); PK = {}; keep, rows, dist = [], [], []; t0 = time.time()
    for i, (s, r) in enumerate(zip(Q['set'].tolist(), Q['rows'])):
        f, b, j, w, y, x, n, dy, dx, tw, ty, tx = map(int, r); k = (s != 'SEL', f)
        if k not in PK: PK[k] = cg5.Pack(pack, f, 'inner' if s == 'SEL' else 'train')
        P = PK[k]; K = P.pos(np.random.default_rng([8101, f, j]), comp=j, r=cg5.R_APPLY, mode='own')['K'].astype(bool); assert K.sum() == n; q = near(np.asarray(P.t[w]), np.asarray(P.pap[w]).astype(bool), K, y, x, (dy, dx), (ty, tx) if tw == w else None)
        if q: z = r.copy(); z[7:9] = q; keep.append(i); rows.append(z); dist.append(np.hypot(q[0] - y, q[1] - x))
    keep, rows = np.array(keep), np.array(rows); np.savez(out, set=Q['set'][keep], rows=rows, comp=Q['comp'][keep], win=Q['win'][keep], twin=Q['twin'][keep], base=keep, pairs=np.array(A.md5f(pairs)), code=Q['code'], near_code=np.array(A.md5f(os.path.abspath(__file__)))); u, c = np.unique(Q['comp'][keep], return_counts=True); ww = np.sqrt(c); print(f'{len(keep)} of {len(Q["set"])} letters have a near spot: {dict(zip(*np.unique(Q["set"][keep], return_counts=True)))}; strengths {np.bincount(rows[:, 1], minlength=3).tolist()}; {len(u)} places, {1 / ((ww / ww.sum()) ** 2).sum():.1f} effective; distance median {np.median(dist):.0f}, 90 % {np.percentile(dist, 90):.0f} px; {time.time() - t0:.0f} s')
