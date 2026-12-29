"""lk.py: what the grey curve does: its slope by layer (host spread over dressed spread, slow part) and where the links between layers fall, twin crops, fit1 / curv2 / real"""
import sys; sys.path.insert(0, '.'); import curve as C, numpy as np
f = lambda n: np.load(n, mmap_mode='r')[:200:5]
for n, p in (('fit1', 'DISK/Prizes/DRESS/crops/learn_twin_fit1_1.npy'), ('curv2', 'DISK/Prizes/DRESS/crops/learn_twin_curv2_1.npy'), ('curv3', 'DISK/Prizes/DRESS/crops/learn_twin_curv3_1.npy'), ('real', 'DISK/Prizes/OWNINK/crops/learn_twin_v0_38_1.npy')):
    A = [C.parts(v) for v in f(p)]; q = lambda k: np.array([[np.corrcoef(a[k][z, 40:88, 40:88].ravel(), a[k][z + 1, 40:88, 40:88].ravel())[0, 1] for z in range(16)] for a in A]).mean(0).round(2).tolist(); sd = lambda k: np.array([a[k][:, 40:88, 40:88].std((1, 2)) for a in A]).mean(0).round(1).tolist(); print(n, '\n  slow sd', sd(0), '\n  fine sd', sd(1), '\n  slow links', q(0), '\n  fine links', q(1))
