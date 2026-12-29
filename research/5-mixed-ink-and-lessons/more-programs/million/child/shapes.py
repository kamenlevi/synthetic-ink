"""clear or middle marks by size and form, whole (no window border, no closed or strong px touching): how many are strokes?"""
import os; os.environ["OMP_NUM_THREADS"] = "1"; import numpy as np, cv2, childink as C, sys; cv2.setNumThreads(1)
for s in ('P4', '0009B'):
    S = C.Src(s); R = []
    for i in range(len(S.win)):
        if i % 20 == 0: S.open()
        if any(p in S.who[i] for p in C.LEFT): continue
        b = np.array(S.b[i]); T = np.array(S.t[S.row[i]]); n, L, st, _ = cv2.connectedComponentsWithStats((b == 1).astype(np.uint8), connectivity=8); shut = np.unpackbits(np.load(C.T9 + '/atra9/new0009b/shut.npy', mmap_mode='r')[i], axis=-1).astype(bool) if s == '0009B' else np.zeros(b.shape, bool); wall = (shut | ((T >= 128) & (b != 1)))
        for j in range(1, n):
            x, y, w, h, m = st[j]
            if not 1000 <= m <= 60000 or min(x, y) < 16 or x + w > 1008 or y + h > 1008 or max(w, h) > 240: continue
            g = np.s_[y - 3:y + h + 3, x - 3:x + w + 3]; K = L[g] == j; med = np.median(T[g][K])
            if med < 208: continue
            e = cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~K; d = 2 * cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, 5).max(); R.append((i, m, max(w, h), m / d ** 2, (wall[g] & e).sum()))
    R = np.array(R); print(s, len(R), 'clear or middle marks up to 240 px; touching closed or strong px:', (R[:, 4] > 0).sum())
    for lo, hi in ((0, 1.6), (1.6, 2.5), (2.5, 99)): k = (R[:, 4] == 0) & (R[:, 3] >= lo) & (R[:, 3] < hi); print(f'  form {lo} to {hi}: up to 160 px {(k & (R[:, 2] <= 160)).sum()}, 161 to 236 px {(k & (R[:, 2] > 160) & (R[:, 2] <= 236)).sum()}')
