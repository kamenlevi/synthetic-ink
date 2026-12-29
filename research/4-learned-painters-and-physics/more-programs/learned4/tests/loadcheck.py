"""lab learned4 loadcheck.py: DROP.npy takes whole pairs only, x / y are still what INFO says, how many pairs and different marks stay."""
import sys, json, hashlib, numpy as np
def md5(f):
    h = hashlib.md5(); b = open(f, 'rb')
    while (c := b.read(1 << 22)): h.update(c)
    return h.hexdigest()
for D in sys.argv[1:]:
    I = json.load(open(D + '/INFO.json')); r = np.load(D + '/DROP.npy'); p = np.unique(r // 2); L = np.load(D + '/letters.npy'); k = ~np.isin(L[:, 0], p); print(D.split('/')[-1], 'whole pairs only:', sorted(r.tolist()) == sorted([v for i in p for v in (2 * i, 2 * i + 1)]), '| x, y as in INFO:', all(md5(f'{D}/{q}.npy') == I[q + '_md5'] for q in 'xy'), '| pairs left', 750 - len(p), 'laid strokes', int(k.sum()), 'different cuts', len(np.unique(L[k, 2])))
