"""reref.py (lab inkspec): foodcheck.py's 0139 yardstick again without cuts of marks over 60,000 px (MARK_0139.npy, lab endless big139.py)."""
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, foodcheck as F
I = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s = np.load(f'{I}/MARK_0139.npy'); own = F.own0139
def small():
    X, B, M, g = own(); k = [j for j in g if s[j] <= 60000]; print('used before', len(g), '| from oversized patches', [j for j in g if s[j] > 60000], '| left', len(k), 'places', len(set(M['place'][k])), flush=True); return X, B, M, k
F.own0139 = small; F.RF = f'{I}/REF_0139_v2.json'; F.ref()
a, b = json.load(open(f'{I}/REF_0139.json')), json.load(open(F.RF)); print('n', a['n'], b['n'], 'far', a['far'], b['far'])
for n, c in (('brightness', slice(0, 5)), ('swing', slice(5, 10))): print(n, 'old', np.round(a['diff'][0][c], 3), 'new', np.round(b['diff'][0][c], 3), 'error of the mean', np.round(np.array(b['diff'][1][c]) / b['n'] ** .5, 3))
for w in ('ink', 'bare'): print(w, 'largest move of the middle, in letter-to-letter spreads', max((abs(q - p) / t, c) for p, q, t, c in zip(a[w][0], b[w][0], a[w][1], a['cols'])))
print('REREF DONE', flush=True)
