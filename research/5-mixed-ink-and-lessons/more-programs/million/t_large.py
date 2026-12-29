"""t_large.py: pieces an outline and net px a piece, old way against LARGE, 25 Paris 4 windows, 12 rows each; stores nothing"""
import sys, time, numpy as np; sys.path.insert(0, 'LABS/million/code'); import food256 as F
A = open('LABS/million/out/ALL180.txt').read().split()[::7]; names, _ = F.windows.__wrapped__(A) if hasattr(F.windows, '__wrapped__') else (sorted(A), 0); B = F.Bank(names)
for L in (False, True):
    F.LARGE = L; P = F.Plan(B, 5, even=.05); t = time.process_time(); R = [P.next() for _ in range(12)]; t = (time.process_time() - t) / 12; n = np.array([len(r['pieces']) for r in R]); o = np.array([len(r['parts']) for r in R]); px = []
    LIB = F.LIB
    for r in R:
        cap = []; y = F.paint(B, r); K = np.unpackbits(r['K']).reshape(256, 256) > 0; px.append(((F.M.signed(K) < 6).sum(), (y[1] == 1).sum() / K.sum()))
    q = np.array(px); print('LARGE' if L else 'old  ', f'pieces an outline {n.sum() / o.sum():.1f}, net px a piece {q[:, 0].sum() / n.sum():.0f}, labelled ink {q[:, 1].mean():.1%}, empty px most {max(r["empty"] for r in R)}, given up {P.bad}, level {P.level}, plan {t * 1e3:.0f} ms a row', flush=True)
