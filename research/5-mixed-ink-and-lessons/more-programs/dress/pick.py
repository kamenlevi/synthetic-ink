"""pick.py: 0841's windows with their sheet's layer, strokes and bare share"""
import sys; sys.path.insert(0, '.'); import dress as D, own as O, numpy as np, json
n = len(np.load(f'{O.L}/new0841a_b.npy', mmap_mode='r')); N = json.load(open(f'{O.A}/new0841a/names.json'))
for i in range(n):
    w = O.Win('new0841a', i); P = [p for p in O.pieces(w) if p.n <= 10000]; m = w.v[:, w.bare].mean(1) if w.bare.sum() > 100 else np.zeros(17); print(i, N[i]['seg'], N[i]['y0'], N[i]['x0'], 'layer', N[i]['sheet_layer'], 'top', int(m.argmax()), 'pieces', len(P), 'ink', round(float((w.b == 1).mean()), 3), 'bare', round(float(w.bare.mean()), 3), 'open', round(float(w.open.mean()), 2), ' '.join(f'{x:.0f}' for x in m), flush=True)
