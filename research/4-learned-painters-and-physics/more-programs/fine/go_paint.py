"""
L1 / today / realB / bareB come from lab learned's Y_B (painted on bare site 1; realB = letter vs bare 1; bareB = bare 2 vs bare 1, the null in the same frame)."""
import sys; sys.path[:0] = ['LABS/fine/code', 'LABS/learned/code']
from meas import *; from prep import sdist
src, w, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); B = 'LABS/'
if src.startswith('dva4'):
    s = src[-1]; z = np.load(f'{B}/loop_r4/out/T0PRE_r4parent_{s}.npz'); P, K, oth, place = z['X'], z['K'], z['other'], z['place']; H = np.load(f'{B}/fine/big/HOST_{s}.npz')['H']; X = lambda i: np.stack([P[i], H[i]]); bad = lambda i: oth[i]
else:
    a, b = dict(L1=(3, 1), today=(4, 1), realB=(0, 1), bareB=(2, 1))[src]; Y = np.load(f'{B}/learned/big/Y_B.npy', mmap_mode='r'); M = np.load(f'{B}/learned/big/M_B.npz'); pk = np.sort(np.random.default_rng(850500).permutation(len(M['place']))[:400]); K, place = M['K'][pk], M['place'][pk]; ok = M['ok'][pk]; X = lambda i: np.array(Y[i][[a, b]]); bad = lambda i: np.zeros(K[i].shape, bool)
I = np.arange(len(K))[w::nw]; run(X, K, sdist, bad, I, f'{B}/fine/out/S_{src}_{w}.npz', dict(idx=I, place=place[I])); print(src, w, len(I))
