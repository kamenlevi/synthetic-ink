"""dressed.py: lab dress's strokes (0841's real ink fitted to 0139, learn side: fit1 and full, 200 pairs each) in teach.py's form: ink where the piece lies whole, bare in the twin there, all else unknown -> teach/dress_fit1.npy (its best) and dress_full.npy"""
import numpy as np, teach as E
C = 'DISK/Prizes/DRESS/crops'
for k in ('fit1', 'full'):
    z = np.load(f'{C}/learn_m_{k}_1.npz'); a, b = (np.load(f'{C}/learn_{q}_{k}_1.npy') for q in ('ink', 'twin')); n = len(a); V = np.zeros((2 * n,) + a.shape[1:], np.uint8); L = np.full((2 * n,) + a.shape[2:], 255, np.uint8); V[::2], V[1::2] = a, b; one = z['e'] == 2; L[::2][one & z['K']] = 1; L[1::2][one] = 0; L[(V == 0).all(1)] = 255; E.keep(f'{E.D}/dress_{k}', V, L); print(k, n, 'pairs CUT DONE; ink px', int((L == 1).sum()), 'bare', int((L == 0).sum()))
