"""lab learned4 marks_l.py: which mark of the public label map does each of lab ink139's 213 cuts come from, and how large is it (lab moveteach 14:14:50: 213 cuts are 114 marks, a few of them large patches run together)? Marks counted on the unmoved map (label >= 128) as the cuts were chosen. -> out/MARKS_L.npz"""
import sys, json, numpy as np; from scipy import ndimage as ndi; F = 'LABS/first_painters/data/cgen5/pack'; L4 = 'LABS/learned4'; A = np.load('LABS/ink139/big/META.npz'); st = json.load(open(f'{F}/STORES.json'))['stores']; w = A['win'].astype(str); yx = A['yx'][:, 0]; mk, ar, hit = np.full(len(w), -1), np.zeros(len(w), int), 0
for u in np.unique(w):
    i, r = st[u]; t = np.load(f'{F}/t_{i}.npy', mmap_mode='r')[r]; lab, n = ndi.label(np.asarray(t) >= 128); c = np.bincount(lab.ravel())
    for k in np.flatnonzero(w == u):
        y, x = yx[k]; o = [lab[min(max(y + d, 0), 1023), min(max(x + d, 0), 1023)] for d in (0, 9)]; q = o[0] or o[1]; hit += o[0] > 0; mk[k], ar[k] = q, c[q] if q else 0
name = np.array([f'{a}_{b}' for a, b in zip(w, mk)]); print(f'{len(w)} cuts, {hit} middles on ink of the unmoved map, {(mk <= 0).sum()} without a mark;', len(set(name)), 'different marks;', int((ar > 60000).sum()), 'cuts on marks over 60,000 px, from', len(set(name[ar > 60000])), 'marks'); np.savez(f'{L4}/out/MARKS_L.npz', mark=name, area=ar)
