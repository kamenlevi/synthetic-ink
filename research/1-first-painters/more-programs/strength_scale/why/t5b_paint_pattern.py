"""lab why T5b (DESCRIPTIVE, added after T345's result, not pre-registered, no rule): the paint's own spatial pattern inside the letter, and its contrast against the papyrus.
The D2 paint is equalised by its mask-mean q0 level (paint_level_q0 equal in both cells); this asks whether the paint is as SMOOTH (coherent) inside the letter and as strong
against the papyrus at stroke scale. Per crop, q-image of the paint Dq = q0 . (X_H - X0) / IQR and of the papyrus Xq = q0 . (X0 - median) / IQR:
  fill coherence = mean(Dq) / sd(Dq) over ink px; share of ink px with Dq > 0; lag-1 / lag-3 correlation of Dq between neighbouring ink px;
  SNR plain = mean(Dq on ink) / sd(Xq on blank); SNR at stroke scale = same after a Gaussian blur s=2 of both (a local-average detector); band 1-4 px: rms DoG(Dq) on ink / rms DoG(Xq) on blank.
  v2 (13:4x, same run otherwise): that band ratio split into paint band rms, papyrus band rms, and a UNIFORM fill of the same letter mask at the paint's mean (geometry only);
  pattern_over_uniform = the paint's own internal pattern against a flat fill of the same shape; the same at band 2-8 px.
"""
import json, sys, time
import numpy as np, cv2
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import Bank, boot, boot_diff, boot_ratio, q0, md5f, fmt, fmtr, SCROLL
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def lagcorr(D, ink, k):
    a, b = [], []
    for dy, dx in ((0, k), (k, 0)):
        m = ink[:ink.shape[0] - dy, :ink.shape[1] - dx] & ink[dy:, dx:]; a.append(D[:D.shape[0] - dy, :D.shape[1] - dx][m]); b.append(D[dy:, dx:][m])
    a, b = np.concatenate(a), np.concatenate(b); return float(np.corrcoef(a, b)[0, 1]) if len(a) > 20 and a.std() > 0 and b.std() > 0 else np.nan


def main(out):
    q = q0(); O = dict(code=md5f(__file__), note='descriptive, added after T345, not pre-registered, no rule', cells={}); per = {}; t0 = time.time()
    for c in SCROLL:
        B = Bank(c); rows = []
        for i in range(B.n):
            x0, xh, y = np.asarray(B.X0[i]), np.asarray(B.XH[i]), np.asarray(B.Y[i]); m, iq = B.st[i]; ink, blank = y == 1, y == 0
            if ink.sum() < 20 or blank.sum() < 200: rows.append(None); continue
            Dq = np.tensordot(q, (xh.astype(np.float32) - x0) / iq, 1); Xq = np.tensordot(q, (x0.astype(np.float32) - m) / iq, 1)
            di, xb = Dq[ink], Xq[blank]; Ds, Xs = G(Dq, 2), G(Xq, 2); Db, Xb = G(Dq, 1) - G(Dq, 4), G(Xq, 1) - G(Xq, 4)
            rows.append(dict(fill_coherence=float(di.mean() / max(di.std(), 1e-6)), share_positive=float((di > 0).mean()), lag1_corr=lagcorr(Dq, ink, 1), lag3_corr=lagcorr(Dq, ink, 3),
                             snr_plain=float(di.mean() / max(xb.std(), 1e-6)), snr_blur2=float(Ds[ink].mean() / max(Xs[blank].std(), 1e-6)),
                             band_1_4_ratio=float(np.sqrt((Db[ink] ** 2).mean()) / max(np.sqrt((Xb[blank] ** 2).mean()), 1e-6))))
            U = np.where(ink, di.mean(), 0).astype(np.float32); Ub = G(U, 1) - G(U, 4); D2b, X2b = G(Dq, 2) - G(Dq, 8), G(Xq, 2) - G(Xq, 8); U2b = G(U, 2) - G(U, 8)
            rows[-1] |= dict(paint_band_rms=float(np.sqrt((Db[ink] ** 2).mean())), papyrus_band_rms=float(np.sqrt((Xb[blank] ** 2).mean())), uniform_fill_band_rms=float(np.sqrt((Ub[ink] ** 2).mean())),
                             pattern_over_uniform=float(np.sqrt((Db[ink] ** 2).mean()) / max(np.sqrt((Ub[ink] ** 2).mean()), 1e-6)), uniform_band_ratio=float(np.sqrt((Ub[ink] ** 2).mean()) / max(np.sqrt((Xb[blank] ** 2).mean()), 1e-6)),
                             band_2_8_ratio=float(np.sqrt((D2b[ink] ** 2).mean()) / max(np.sqrt((X2b[blank] ** 2).mean()), 1e-6)), uniform_band_2_8_ratio=float(np.sqrt((U2b[ink] ** 2).mean()) / max(np.sqrt((X2b[blank] ** 2).mean()), 1e-6)))
        per[c] = (rows, B.place); print(f'{time.time() - t0:5.0f}s {c}: {sum(r is not None for r in rows)} of {B.n} crops used', flush=True)
    print('\nper cell (crop mean, 95 % places) | 1B / 0B ratio | 1B - 0B difference')
    for k in ('fill_coherence', 'share_positive', 'lag1_corr', 'lag3_corr', 'snr_plain', 'snr_blur2', 'band_1_4_ratio', 'paint_band_rms', 'papyrus_band_rms', 'uniform_fill_band_rms', 'pattern_over_uniform',
              'uniform_band_ratio', 'band_2_8_ratio', 'uniform_band_2_8_ratio'):
        v, p = {}, {}
        for c, (rows, pl) in per.items(): ok = [j for j, r in enumerate(rows) if r is not None and np.isfinite(r[k])]; v[c] = np.array([rows[j][k] for j in ok]); p[c] = np.asarray(pl)[ok]
        b0, b1 = boot(v['0B'], p['0B'])[0], boot(v['1B'], p['1B'])[0]; df = boot_diff(v['1B'], p['1B'], v['0B'], p['0B'])
        rt = boot_ratio(v['1B'], p['1B'], v['0B'], p['0B']) if (v['0B'] > 0).all() and (v['1B'] > 0).all() else None
        O['cells'][k] = dict(c0B=b0, c1B=b1, diff_1B_0B=df, ratio_1B_0B=rt); print(f'  {k:16s} 0B {fmt(b0)} | 1B {fmt(b1)} | ratio {fmtr(rt) if rt else "n/a":24s} | diff {fmt(df)}')
    json.dump(O, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__': main(sys.argv[1])
