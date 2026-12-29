"""count_new.py: where today's donor outlines come from, how many are usable, and what each unused set really adds under v6apart's own rules (usable box / px, not cut off, inside the real size classes). Outlines only."""
import os, sys, json; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H + '/../v6'); import numpy as np, dv; from collections import Counter
z = np.load(H + '/out/NEW.npz'); d = np.load(H + '/../v5/out/DONORS_A.npz'); MIN = int(d['MIN']); I = d['I']; F = 'LABS/first_painters/data/proxy4/grounds/full255/pack/MANIFEST_V5.json'
W = [q for q in json.load(open(F))['windows'] if q['fold'] == 0 and q['part'] == 'train']; old = d['lab'].astype(np.uint8); L1, CUT, c = dv.donor_only(old, I[:, 9]); sc = np.array([W[i]['sample'] for i in I[:, 3]])
m = z['meta']; new = z['lab'].astype(np.uint8); N1, ncut, nc = dv.donor_only(new, m[:, 4]); print('old donor_only', c); print('new donor_only', nc)
ns = z['scroll'][m[:, 0]] + np.array([' / '])  if False else np.array([f'{a} {b}' for a, b in zip(z['scroll'][m[:, 0]], z['group'][m[:, 0]])]); print('windows', Counter(f'{a} {b}' for a, b in zip(z['scroll'], z['group'])))
for s in 'AB':
    bins = json.load(open(f'{H}/../v6/dials/DIALS_{s}_v6apart.json'))['dials']['SP']; print('side', s)
    ok = dv.usable(L1, MIN) & ~CUT; it, sh = dv.bin_items(L1, ok, bins, I[:, 2]); u = {int(I[g[0], 2]): str(sc[g[0]]) for q in it for g in q}; print(' old letters in stock', Counter(str(sc[np.flatnonzero(I[:, 2] == q)[0]]) for q in np.unique(I[:, 2])), '| used by v6apart', Counter(u.values()), len(u)); print(' old per class', [len(q) for q in it])
    nk = dv.usable(N1, MIN) & ~ncut & ~m[:, 5].astype(bool); jt, _ = dv.bin_items(N1, nk, bins, np.arange(len(new))); v = np.concatenate([np.concatenate(q) for q in jt if len(q)]); print(' new, stored', Counter(ns), '| usable, uncut, in class', Counter(ns[v]), len(v)); print(' new per class', [len(q) for q in jt])
