"""pic.py NAME N OUT: rows of pairs: ink, twin, untouched ground, stroke mask; mean of the five layers round the brightest, one grey scale a row"""
import sys, numpy as np, cv2; from found import D
n, k, o = sys.argv[1], int(sys.argv[2]), sys.argv[3]; s, r = n.split('_')[0], n[n.index('_') + 1:]; A = {q: np.load(f'{D}/{s}_{q}_{r}.npy', mmap_mode='r') for q in ('ink', 'twin', 'ground', 'e')}; R = []
for i in range(5, 5 + k):
    v = {q: np.array(A[q][i], np.float32) for q in ('ink', 'twin', 'ground')}; t = int(np.argmax(v['ground'].mean((1, 2)))); z = slice(max(t - 1, 0), t + 4); m = {q: a[z].mean(0) for q, a in v.items()}; lo, hi = np.percentile(m['ground'], (1, 99)); e = A['e'][i]; R.append(np.hstack([np.pad(np.clip((m[q] - lo) / (hi - lo) * 255, 0, 255), 2) for q in m] + [np.pad(np.where(e == 2, 255, np.where(e == 3, 120, 0)).astype(np.float32), 2)]))
R = np.array(R); h = len(R) // 2; cv2.imwrite(o, cv2.resize(np.hstack([np.vstack(R[:h]), np.vstack(R[h:])]).astype(np.uint8), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))
