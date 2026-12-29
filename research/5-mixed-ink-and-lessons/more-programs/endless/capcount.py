""""""
import numpy as np, time, sys; sys.path.insert(0, '.'); import join2 as J
M = J.Maker(); g = np.random.default_rng(77); S = [M.shape(g)[0] for _ in range(12)]; H = []
while len(H) < 12: v, y, x, Z = M.bare_px(int(g.integers(len(M.wins))), np.ones((128, 128), bool) & (S[len(H)] < 6), 0, g); H.append((v, np.moveaxis(Z, -1, 0).astype(np.uint8)))
fine = lambda A: A - J.blur(A, 1.2)
for cap, fi in ((999, 0), (24, 0), (24, .7), (24, 1.), (24, 1.4), (16, 1.)):
    t = time.process_time(); R = []
    for k, (sd, (v, h)) in enumerate(zip(S, H)):
        a, b, o = M.make(h, tuple(M.q[v]), sd, k, (M.wplace[v],), cap=cap, fine=fi); K = sd <= 0; L = o['label']; n = np.bincount(L[K & (L >= 0)]); q = []
        for V, l in ((a, o['label']), (b, o['label_bare'])):
            A = np.moveaxis(V, 0, -1).astype(np.float32); d = np.abs(np.diff(A, axis=1)).mean(-1); k2 = K[:, 1:] & K[:, :-1]; s = (l[:, 1:] != l[:, :-1]) & k2; f_ = np.abs(fine(A)).mean(-1); ns = J.cv2.dilate(np.pad(s, ((0, 0), (1, 0))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; q += [d[s].mean() / d[k2 & ~s].mean() if s.any() else np.nan, f_[K & ns].mean() / f_[K & ~ns].mean() if (K & ns).any() else np.nan]
        R.append((n.max() / n.sum(), (n > .1 * n.sum()).sum(), (n > 0).sum(), o['empty'] / (sd < 6).sum(), *q))
    R = np.array(R); print(f'cap {cap:3d} fine {fi}: biggest piece {R[:, 0].mean():.0%} (most {R[:, 0].max():.0%}), pieces over a tenth {R[:, 1].mean():.1f}, all {R[:, 2].mean():.1f}, empty at most {R[:, 3].max():.1%}, step across a seam against ordinary neighbours: ink {np.nanmean(R[:, 4]):.2f}, bare {np.nanmean(R[:, 6]):.2f}, strength of the finest pattern there: ink {np.nanmean(R[:, 5]):.2f}, bare {np.nanmean(R[:, 7]):.2f} | {(time.process_time() - t) / 12:.2f} core s a letter', flush=True)
import resource; print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
