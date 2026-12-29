"""holes.py NAME: share of 4 px blocks in the laid piece darker than .6 of the piece's own middle grey (three layers round the brightest): stroke against twin"""
import sys, numpy as np, own as O; from found import D
n = sys.argv[1]; s, r = n.split('_')[0], n[n.index('_') + 1:]; A = {q: np.load(f'{D}/{s}_{q}_{r}.npy', mmap_mode='r') for q in ('ink', 'twin', 'ground', 'e')}; R = []
for i in range(len(A['e'])):
    m = O.quarter((np.array(A['e'][i]) == 2)).mean((1, 3)) > .9 if O.quarter(np.array(A['e'][i])).ndim == 4 else None
    if m.sum() < 30: continue
    x = []
    for q in ('ink', 'twin'):
        l = O.quarter(np.array(A[q][i], np.float32)).mean((2, 4))[:, m]; t = int(np.clip(l.mean(1).argmax(), 1, 15)); z = l[t - 1:t + 2].mean(0); x.append((z < .6 * np.median(z)).mean())
    R.append(x)
R = np.array(R); print(n, len(R), 'pairs; share of dark blocks, stroke and twin', R.mean(0).round(4), 'pairs with over 5 %', (R > .05).mean(0).round(3))
