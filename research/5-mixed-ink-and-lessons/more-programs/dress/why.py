"""why.py: LEARN side: which measured features part dressed (fit1) from moved real strokes, ink, twin AND the untouched grounds they lie on; if the GROUNDS already differ, the choice of ground gives it away, not the ink"""
import sys; sys.path.insert(0, '.'); import dress, numpy as np, tracer as R; from found import auc
A, B = 'DISK/Prizes/DRESS/crops/learn_%s_%s_1.npy', 'DISK/Prizes/OWNINK/crops/learn_%s_v0_38_1.npy'
for k in ('ground', 'ink'):
    a, fam, nm = R.table(np.load(A % (k, 'fit1'), mmap_mode='r')[:200:2]); b, *_ = R.table(np.load(B % k, mmap_mode='r')[:200:2]); s = sorted(((abs(auc(a[:, j], b[:, j]) - .5), f'{nm[j]} {auc(a[:, j], b[:, j]):.2f}') for j in range(len(nm))), reverse=True)[:10]; print(k, {str(f): round(float(np.mean([abs(auc(a[:, j], b[:, j]) - .5) for j in np.flatnonzero(fam == f)])), 2) for f in dict.fromkeys(fam)}, '\n   ', [v for _, v in s])
