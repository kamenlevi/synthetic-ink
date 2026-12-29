"""labelscan.py (lab inkspec): where 0139's label map was read (lab real3 LABELSCAN_0139.npz 95acf0ad, 2 cells of 16 px more taken off), by window NAME (rows differ between the stores). mask(name) -> 1024 x 1024 bool."""
import numpy as np, json, cv2; LB = 'LABS/'
L = np.load(f'{LB}/real3b/LABELSCAN_0139.npz'); KEY = {v: 'pack1_' + k[2:] for k, v in json.load(open('DISK/Prizes/freegpu/pack1_KEY.json'))['names'].items() if k.startswith('0:')}
KEY |= {q['name']: f'new213_{i}' for i, q in enumerate(json.load(open('DISK/Prizes/atra9/new213/names.json')))}
def bykey(k): m = np.unpackbits(L[k], axis=-1).astype(np.uint8); assert m.shape == (64, 64), m.shape; return np.kron(cv2.erode(cv2.copyMakeBorder(m, 2, 2, 2, 2, cv2.BORDER_REPLICATE), np.ones((5, 5), np.uint8))[2:-2, 2:-2], np.ones((16, 16), np.uint8)) > 0
def mask(name): return bykey(KEY[name])
