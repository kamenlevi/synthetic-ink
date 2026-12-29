"""lab why T1c (checks asked by the skeptic review, 14:3x; descriptive, no rule):
(1) OWN SPOT: does any painted letter land on its own original spot (and so on its own real ink)? Per item: host window == source window and host tile corner within 16 / 80 px
    of the letter's own corner; items hosted in ANOTHER window cannot be on their own spot (counted apart).
(2) BANK: empty crops (all zeros) in EVERY array of bank_0B / bank_1B (X0, X_H, X_L, X_BL, X_R; labels Y, YBL, YR: no labelled px at all).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t1_counts import PIN, PACK, ITEMS, SCROLL
from why_common import md5f, BANK


def main(out):
    for p, m in PIN.items(): assert md5f(p) == m, f'{p}: md5 differs'
    W = json.load(open(PACK))['windows']; O = dict(code=md5f(__file__), own_spot={}, bank={})
    for c, sc in SCROLL.items():
        f = int(c[0]); names = [q['win'] for q in W if q['fold'] == f and q['part'] == 'train']; Q = {q['win']: q for q in W if q['fold'] == f and q['part'] == 'train'}
        z = np.load(ITEMS[c]); I = z['items']; col = {str(k): i for i, k in enumerate(z['cols'])}
        keep = np.array([Q[names[i]]['sample'] == sc for i in I[:, col['win']]]); J = I[keep]
        own = J[:, col['host']] == J[:, col['win']]; d = np.hypot(J[:, col['hy0']] - J[:, col['y0']], J[:, col['hx0']] - J[:, col['x0']])
        O['own_spot'][c] = dict(items=int(len(J)), hosted_in_own_window=int(own.sum()), hosted_elsewhere=int((~own).sum()), own_within_16px=int((own & (d <= 16)).sum()),
                                own_within_80px=int((own & (d <= 80)).sum()), median_distance_own_window=float(np.median(d[own])))
        print(c, sc, O['own_spot'][c], flush=True)
        bk = {}
        for n in ('X0', 'X_H', 'X_L', 'X_BL', 'X_R', 'Y', 'YBL', 'YR'):
            a = np.load(f'{BANK}/bank_{c}/{n}.npy', mmap_mode='r'); e = 0
            for i in range(len(a)):
                x = np.asarray(a[i])
                if n.startswith('Y'): e += int(not ((x == 0) | (x == 1)).any() or not (x == 1).any())
                else: e += int(not x.any())
            bk[n] = dict(crops=int(len(a)), empty=e)
        O['bank'][c] = bk; print(c, 'bank empty crops (labels: no ink px):', {k: v['empty'] for k, v in bk.items()}, 'of', {k: v['crops'] for k, v in bk.items()}, flush=True)
    json.dump(O, open(out, 'w'), indent=1)


if __name__ == '__main__': main(sys.argv[1])
