"""scan_old22.py: nearest distance in the scan (voxels, cut at 140) between 0139's 22 older windows -> out/SCAN_old22.npz (d, names in sorted order); places from MANIFEST_V5, public meshes, scanplace.py's at()"""
import sys, json, numpy as np; sys.path.insert(0, 'LABS/moveteach/code'); sys.argv = ['x', 'DISK/Prizes/atra9/new213', 'PHerc0139', 'none']; import scanplace as SP; from scipy.spatial import cKDTree
W = sorted(np.load('LABS/endless/BANK_0139.npz')['wins'].astype(str)); N = {q['win']: q for q in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows'] if q['win'] in set(W)}; P = [SP.at(N[w], SP.yy, SP.xx) for w in W]; P = [p[~np.isnan(p[:, 0])] for p in P]; T = [cKDTree(p) for p in P]; d = np.zeros((len(W), len(W)), np.float32)
for a in range(len(W)):
    for c in range(a): d[a, c] = d[c, a] = min(999, T[a].query(P[c], distance_upper_bound=140)[0].min())
np.savez('LABS/moveteach/out/SCAN_old22.npz', d=d, names=W); print(len(W), 'windows, pairs nearer than 15 / 60 / 135:', [int((d[np.triu_indices(len(W), 1)] < k).sum()) for k in (15, 60, 135)])
