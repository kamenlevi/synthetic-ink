"""lab why T5c (DESCRIPTIVE, added after T5b, not pre-registered, no rule): does REAL ink carry stroke-scale texture that the paint does / does not reproduce?
Per crop, q-image Xq = q0 . (X - median) / IQR; DoG band 1-4 px; 'band excess' = rms DoG on label-ink px / rms DoG on blank px of the same crop.
  REAL: X_R with YR (real letters of the same source windows, training half; INPUTS (C) declared X_R as a depth reference: this is a second, descriptive use, disclosed).
  NULL: X0 with Y (the same label px but NO ink: location effect only).  PAINT: X_H (.170) and X_L (.068) with Y.
"""
import json, sys, time
import numpy as np, cv2
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import Bank, boot, boot_diff, q0, md5f, fmt, SCROLL
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def stats(X, y, m, iq, q):
    ink, blank = y == 1, y == 0
    if ink.sum() < 20 or blank.sum() < 200: return None
    Xq = np.tensordot(q, (np.asarray(X, np.float32) - m) / iq, 1); B = G(Xq, 1) - G(Xq, 4); B2 = G(Xq, 2) - G(Xq, 8)
    r = lambda a, k: float(np.sqrt((a[k] ** 2).mean()))
    return dict(level=float(Xq[ink].mean() - Xq[blank].mean()), excess_1_4=r(B, ink) / max(r(B, blank), 1e-6), excess_2_8=r(B2, ink) / max(r(B2, blank), 1e-6))


def main(out):
    q = q0(); O = dict(code=md5f(__file__), note='descriptive, added after T5b, not pre-registered, no rule', cells={}); t0 = time.time()
    for c in SCROLL:
        B = Bank(c); R = {k: ([], []) for k in ('REAL', 'NULL', 'PAINT_H', 'PAINT_L')}
        for i in range(B.n):
            m, iq = B.st[i]; y = np.asarray(B.Y[i])
            for k, X in (('NULL', B.X0), ('PAINT_H', B.XH), ('PAINT_L', B.XL)):
                s = stats(X[i], y, m, iq, q)
                if s: R[k][0].append(s); R[k][1].append(B.place[i])
            mr, qr = B.stR[i]; s = stats(B.XR[i], np.asarray(B.YR[i]), mr, qr, q)
            if s: R['REAL'][0].append(s); R['REAL'][1].append(B.placeR[i])
        O['cells'][c] = {}
        for k, (rows, pl) in R.items():
            pl = np.array(pl); O['cells'][c][k] = {f: boot(np.array([r[f] for r in rows]), pl)[0] for f in ('level', 'excess_1_4', 'excess_2_8')} | dict(crops=len(rows), places=len(set(pl)))
            O['cells'][c][f'_{k}'] = (np.array([r['excess_1_4'] for r in rows]), pl)
        d = O['cells'][c]; print(f"{time.time() - t0:5.0f}s {c} {SCROLL[c]}:", flush=True)
        for k in ('NULL', 'PAINT_L', 'PAINT_H', 'REAL'): print(f"   {k:8s} q-level {fmt(d[k]['level'])} | band excess 1-4 px {fmt(d[k]['excess_1_4'])} | 2-8 px {fmt(d[k]['excess_2_8'])} | {d[k]['crops']} crops, {d[k]['places']} places", flush=True)
    for c in SCROLL:
        for k in ('REAL', 'PAINT_H', 'PAINT_L'):
            v, p = O['cells'][c][f'_{k}']; v0, p0 = O['cells'][c]['_NULL']; dd = boot_diff(v, p, v0, p0); O['cells'][c][f'{k}_minus_NULL_excess_1_4'] = dd
            print(f"  {c} {k} band excess 1-4 px minus the location null: {fmt(dd)}")
    for c in SCROLL:
        for k in list(O['cells'][c]):
            if k.startswith('_'): O['cells'][c].pop(k)
    json.dump(O, open(out, 'w'), indent=1, default=float)


if __name__ == '__main__': main(sys.argv[1])
