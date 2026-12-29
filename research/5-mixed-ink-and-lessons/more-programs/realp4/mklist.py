"""mklist.py (lab realp4): REAL2's window list from geometry and the small copies of the ink maps. Downloads nothing.
Windows sit on whole 8 x 8 blocks of files (1050 px of 9.362 um apart). A window is listed if at least half of it is free papyrus (counted once, 2 mm from every closed place) and clear ink (map >= 208, 19 um copy) covers 2 % of it.
First a FRESH JUDGE set for lab scale128 (geometry and clear ink only, no reader's score): whole pieces' rows are set aside before the training list is drawn. Then the drawn order (seed 970020): every dose is the first part of it.
-> out/LIST_REAL2.json, out/MASKS_REAL2.npz, out/JUDGE_P4.json"""
import json, os, hashlib, numpy as np
J = json.load(open('out/STOCK_AREA.json')); F = np.load('out/FREE_2mm.npz'); A = np.load('out/AREA.npz'); L = json.load(open('out/LIST_P4.json')); U = 1024 * .9191 / 1024; W = []
S, G = J['order'], J['group']; WCM = (1024 * 9.362e-4) ** 2
for i, s in enumerate(S):
    f = F[s]; z = np.load(f'out/ink/{s}.npz'); n = 4096 // 320 + 1; H, X = f.shape[0] * 320 // 4096, f.shape[1] * 80 // 4096; r = np.arange(f.shape[0]) * 320 + 160; c = np.arange(f.shape[1]) * 80 + 40; a = A[s].astype(float) * f; by, bx = r // 4096, c // 4096
    def cell(v): o = np.zeros((by[-1] + 1, bx[-1] + 1)); np.add.at(o, (by[:, None].repeat(len(c), 1), bx[None].repeat(len(r), 0)), v); return o
    fr, ink, cl = cell(f * 1.) / cell(np.ones(f.shape)), cell(f * z['ink']) / cell(np.ones(f.shape)), cell(f * z['clear']) / cell(np.ones(f.shape)); ar = cell(a)
    for y in range(H):
        for x in range(X):
            W.append((i, y, x, fr[y, x], ink[y, x], cl[y, x], ar[y, x]))
W = np.array(W); np.save('out/WIN.npy', W); g = np.array(G)[W[:, 0].astype(int)]
print('aligned windows', len(W), 'half free', int((W[:, 3] >= .5).sum()))
for m in (.005, .01, .02, .04, .06, .08, .1): k = (W[:, 3] >= .5) & (W[:, 5] >= m); print(f'clear ink >= {m}: windows', int(k.sum()), 'by group', [int((k & (g == q)).sum()) for q in range(4)], 'area cm2', round(W[k, 6].sum()), 'clear ink cm2 (share x .919)', round(W[k, 5].sum() * WCM), 'all ink', round(W[k, 4].sum() * WCM), 'clear a window', round(W[k, 5].mean() * WCM, 3))
