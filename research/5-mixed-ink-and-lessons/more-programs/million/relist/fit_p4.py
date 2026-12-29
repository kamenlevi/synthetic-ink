"""how many joined marks of the 180 windows fit whole into a square of N px, clear or middle (median of the raw map 208 or more), 1,000 to 60,000 px, not cut by the window"""
import os, json; os.environ['OMP_NUM_THREADS'] = '1'; import numpy as np, cv2, relist_p4 as A
B = np.load(f'{A.P}/b1.npy', mmap_mode='r'); ST = json.load(open(f'{A.KIT}/STORES.json'))['stores']; R = []
for i in range(180):
    if i % 20 == 0: t = np.load(f'{A.KIT}/t_0.npy', mmap_mode='r'); B = np.load(f'{A.P}/b1.npy', mmap_mode='r')
    x = (np.array(B[i]) == 1).astype(np.uint8); T = np.array(t[ST[A.KEY[i]][1]]); n, L, s, _ = cv2.connectedComponentsWithStats(x, connectivity=8)
    for j in range(1, n):
        a, b, w, h, m = s[j]
        if 1000 <= m <= 60000 and a > 16 and b > 16 and a + w < 1008 and b + h < 1008: R.append((i, m, max(w, h), np.median(T[b:b + h, a:a + w][L[b:b + h, a:a + w] == j])))
R = np.array(R); print(len(R), 'whole marks,', (R[:, 3] >= 208).sum(), 'of them clear or middle; in windows', len(set(R[R[:, 3] >= 208, 0])))
for N in (96, 108, 128, 160, 200, 230): k = (R[:, 2] <= N) & (R[:, 3] >= 208); print('longest side up to', N, ':', k.sum(), 'marks in', len(set(R[k, 0])), 'windows, middle size', np.median(R[k, 1]) if k.any() else 0)
