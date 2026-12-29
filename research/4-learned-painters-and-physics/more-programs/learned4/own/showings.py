"""lab learned4 own/showings.py FOLDER: in how many of the stored cuts does each letter show (100 px of its pure ink or more)? For the judge's limit of 650 showings a letter. Opens the released bank files only."""
import sys, numpy as np; sys.path.insert(0, 'LABS/learned4/own'); import ownletters as O; assert O.allowed() and O.allowed_fold(); L = np.load(sys.argv[1] + '/letters.npy'); pure, lab = (np.load(f'{O.BANK}/{k}.npy') for k in ('lab_pure', 'lab')); y = np.where(pure == 1, 1, 255).astype(np.uint8); g, ids = O.letters(lab, y); n = {i: 0 for i in ids}
for _, _, a, b, *_ in L.tolist():
    c = np.bincount(g[a:a + 256, b:b + 256][y[a:a + 256, b:b + 256] == 1].ravel(), minlength=g.max() + 1)
    for i in ids: n[i] += c[i] >= 100
v = np.array(list(n.values())); print('cuts', len(L), 'letters', len(ids), '| cuts a letter shows in: least', v.min(), 'middle', np.median(v), 'most', v.max(), '| so at most', int(650 * len(L) / v.max()), 'showings of this folder in all'); print('letters by line', np.unique([(L[L[:, 0] == i, 1][0]) for i in ids if (L[:, 0] == i).any()], return_counts=True))
