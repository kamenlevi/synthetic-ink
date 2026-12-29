"""lab learned4 slantfood.py FOLDER: how many ink px of the letter crops, and the same px in the twins, have 3 or more of 17 layers at 0 or 1 (lab realp4 14:50:47: layers missing on a slant), and how many laid strokes come from the six windows named there. Reads row by row, no reader."""
import sys, json, numpy as np; sys.path.insert(0, 'LABS/learned4/code'); import food_v11 as F; D = sys.argv[1]
SIX = ('PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE')
X, Y, P, L = F.Rows(D + '/x.npy'), F.Rows(D + '/y.npy'), np.load(D + '/pair.npy'), np.load(D + '/letters.npy'); n = a = b = 0; bad = []
for i in range(0, len(X), 2):
    m = Y[i] == 1; q, t = (X[i][:, m] <= 1).sum(0) >= 3, (X[i + 1][:, m] <= 1).sum(0) >= 3; n += m.sum(); a += q.sum(); b += t.sum()
    if max(q.mean(), t.mean()) > .02: bad.append((i // 2, round(float(q.mean()), 3), round(float(t.mean()), 3)))
I = json.load(open(D + '/INFO.json')); d = I['donors']; w = d['windows']; print('ink px', int(n), '| with 3+ layers missing: letter', int(a), f'{a / n:.4%}', 'twin', int(b), f'{b / n:.4%}', '| pairs over 2 %:', len(bad), bad[:12]); print('named windows among the donors:', [v for v in w if any(s in v for s in SIX)]); print({k: v for k, v in d.items() if k != 'windows'}, 'windows', len(w)); print(I['x_md5'], I['y_md5'])
