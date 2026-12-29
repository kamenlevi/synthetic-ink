"""depth.py (learn side): at which layer is the papyrus brightest under the 200 pieces, dressed against moved real, and how do both doors' misses hang on it"""
import numpy as np
a, b = np.load('DISK/Prizes/DRESS/crops/learn_m_fit1_1.npz')['rec'][:, 9], None
print('dressed tops', np.bincount(a, minlength=17))
V = np.load('DISK/Prizes/OWNINK/crops/learn_ink_v0_38_1.npy', mmap_mode='r')[:200:4]; W = np.load('DISK/Prizes/DRESS/crops/learn_ink_fit1_1.npy', mmap_mode='r')[::4]
for n, X in (('real', V), ('dressed', W)): m = np.array([x[:, 32:96, 32:96].reshape(17, -1).mean(1) for x in X]); print(n, 'tops', np.bincount(m.argmax(1), minlength=17), 'mean grey', m.mean(0).round(0).astype(int).tolist(), 'sd', m.std(0).round(0).astype(int).tolist())
