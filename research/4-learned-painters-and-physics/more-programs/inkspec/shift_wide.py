"""shift_wide.py (lab inkspec, after shift.py; exploratory, no rule): 0343P, every window by itself: labels moved up to 128 px across and 64 px down or up (step 8) on the stored squares; the shift BOTH readers like best (mean of the two scores), at least 300 ink px left in the squares. Also: which columns of the window's scan and label are empty (windows cut from a negative corner)."""
from where import *
W, S = Q.windows(), Q.squares(); k = [n for n, w in enumerate(W) if w['scroll'] == '0343P']; T, L = ranks(S3, W, S, None), ranks('OURREADER2_5001', W, S, None); dy_, dx_ = range(-64, 65, 8), range(-128, 129, 8)
for n in k:
    w = W[n]; q = S[w['win']]; I, B = w['mask']('ink'), w['mask']('bare'); v = Q.layers(w); col = np.flatnonzero((v[4:9] > 0).any((0, 1))); rw = np.flatnonzero((v[4:9] > 0).any((0, 2))); f = np.isfinite(T[n]) & np.isfinite(L[n]); R = np.full((2, len(dy_), len(dx_)), np.nan)
    for i, dy in enumerate(dy_):
        for j, dx in enumerate(dx_):
            a, b = (np.stack([np.roll(m, (dy, dx), (0, 1))[y:y + N, x:x + N] for y, x in q]) & f for m in (I, B))
            if a.sum() >= 300 and b.sum() >= 2000: R[:, i, j] = Q.auc(T[n], a, b), Q.auc(L[n], a, b)
    c = R[:, len(dy_) // 2, len(dx_) // 2]; m = R.mean(0); i, j = np.unravel_index(np.nanargmax(m), m.shape); print(f"{w['win'][-24:]:25s}{w['place'][-2:]} ink {int(I.sum()):6d} | {c[0]:.3f} {c[1]:.3f} | best ({dy_[i]:+d},{dx_[j]:+d}): {R[0, i, j]:.3f} {R[1, i, j]:.3f} | likeness of the two readers' shift tables {np.corrcoef(R[0][np.isfinite(m)], R[1][np.isfinite(m)])[0, 1]:+.2f} | scan columns {col.min()}-{col.max()}, rows {rw.min()}-{rw.max()} | label columns {np.flatnonzero((I | B).any(0)).min()}-{np.flatnonzero((I | B).any(0)).max()}, ink columns {np.flatnonzero(I.any(0)).min()}-{np.flatnonzero(I.any(0)).max()}", flush=True)
print('WIDE DONE', flush=True)
