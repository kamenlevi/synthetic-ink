"""lab history, 22 Dec 2026. Made-up data only. the painter lab's ReaderB (code/proxy/readers.py) turns / mirrors crop and label, THEN moves the label 8 px (to_argus).
Ink blob at a known spot, label blob 9 px down and right of it (the measured crookedness, whole px). Where does the label end up against the ink in each of the 8 views?"""
import numpy as np
OFF = 8
def to_argus(l): o = np.full_like(l, 255); o[:-OFF, :-OFF] = l[OFF:, OFF:]; return o      # copied from readers.py
def cen(a): y, x = np.nonzero(a == 1); return np.array([y.mean(), x.mean()])
v = np.zeros((256, 256), np.uint8); v[100:110, 140:150] = 1; l = np.zeros((256, 256), np.uint8); l[109:119, 149:159] = 1
print('view (quarter turns, mirrored) | label minus ink (down, right), px: turned THEN moved (15 Dec) | moved THEN turned | not moved (READERWORK8)')
for f in (0, 1):
    for k in range(4):
        t = lambda a: (np.rot90(a, k)[:, ::-1] if f else np.rot90(a, k))
        A = cen(to_argus(t(l))) - cen(t(v)); B = cen(t(to_argus(l))) - cen(t(v)); C = cen(t(l)) - cen(t(v)); g = lambda d: f'({d[0]:+.0f}, {d[1]:+.0f}) = {np.hypot(*d):4.1f}'
        print(k, f, '|', g(A), '|', g(B), '|', g(C))
