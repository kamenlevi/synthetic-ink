"""have.py: how many strokes the open donors hold (600 to 10,000 px), without windows that show a place of P's list again -> out/DONORS58.json"""
import json, numpy as np, re; from scipy import ndimage as nd
A = 'DISK/Prizes/atra9'; L = 'DISK/Prizes/OURREADER_W/labels'; nm = {p: json.load(open(f'{A}/{p}/names.json')) for p in ('y139a', 'y139b', 'y139c', 'y139d', 'new139up', 'new0841a', 'new0009b', 'new0009b2')}
key = lambda q: (q['seg'], q['y0'], q['x0']); near = lambda a, b: a[0] == b[0] and abs(a[1] - b[1]) < 1024 and abs(a[2] - b[2]) < 1024; shown = [key(q) for p in ('y139a', 'new139up') for q in nm[p]]; D = []
for p in ('y139b', 'y139c', 'y139d', 'new0841a', 'new0009b', 'new0009b2'):
    B = np.load(f'{L}/{p}_b.npy', mmap_mode='r'); n = 0; w = 0
    for i, q in enumerate(nm[p]):
        if p[:4] == 'y139' and any(near(key(q), s) for s in shown): continue
        l, k = nd.label(np.asarray(B[i])[::2, ::2] == 1); c = np.bincount(l.ravel())[1:]; m = int(((c >= 150) & (c <= 2500)).sum())
        if m and (np.asarray(B[i])[::4, ::4] == 0).sum() > 5000: D.append((p, i, m)); n += m; w += 1
    print(p, len(nm[p]), 'windows, of use', w, 'strokes', n)
json.dump(D, open('out/DONORS58.json', 'w'))
