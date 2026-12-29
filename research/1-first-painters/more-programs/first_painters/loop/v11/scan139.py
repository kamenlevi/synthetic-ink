"""the painter lab scan139.py: how much of the bare papyrus and of the ink in lab endless's BANK_0139 (22 windows) lies outside the label scan of 0139 (lab real3's LABELSCAN_0139.npz, 2 cells of 16 px taken off at its edge)?"""
import numpy as np, cv2, hashlib, json, collections
B = np.load('LABS/endless/BANK_0139.npz'); f = 'LABS/real3b/LABELSCAN_0139.npz'; print(hashlib.md5(open(f, 'rb').read()).hexdigest()); L = np.load(f, allow_pickle=False)
print('stores', collections.Counter(B['store'].astype(str).tolist())); K = np.load('LABS/first_painters/loop/v11/MARKS_0139.npz'); keep = K['size'] <= 60000; NO = {v: int(k.split(':')[1]) for k, v in json.load(open('DISK/Prizes/freegpu/pack1_KEY.json'))['names'].items() if k.startswith('0:')}          # by NAME: pack1's row is not the store's row
tot = np.zeros(2); ink = np.zeros(2); out = {}
for j, w in enumerate(B['wins'].astype(str)):
    m = np.unpackbits(L[f'pack1_{NO[w]}'], axis=-1).astype(np.uint8); p = np.pad(m, 2, mode='edge'); e = cv2.erode(p, np.ones((5, 5), np.uint8), borderValue=1)[2:-2, 2:-2]; big = np.repeat(np.repeat(e, 4, 0), 4, 1) > 0; b = B['low'][j] == 255; a, c = int(b.sum()), int((b & ~big).sum()); C = [i for i in np.flatnonzero(B['win'].astype(str) == w) if keep[i]]; o = 0
    for i in C: y, x = B['yx'][i]; o += int(e[min(max(y // 16, 0), 63), min(max(x // 16, 0), 63)] == 0)
    tot += (a, c); ink += (len(C), o); print(f'{j:2d} {w} in the scan {m.mean():.2f}  bare cells {a:6d}, outside {c / max(a, 1):6.1%}   cuts {len(C)}, middles outside {o}')
print(f'BARE outside: {tot[1] / tot[0]:.1%}; ink cuts with their middle outside: {int(ink[1])} of {int(ink[0])}')
np.savez('SCAN_0139.npz', **{w: cv2.erode(np.pad(np.unpackbits(L[f'pack1_{NO[w]}'], axis=-1).astype(np.uint8), 2, mode='edge'), np.ones((5, 5), np.uint8), borderValue=1)[2:-2, 2:-2] for w in B['wins'].astype(str)})          # 64 x 64 cells of 16 px, 1 = looked at, two cells inside the edge
