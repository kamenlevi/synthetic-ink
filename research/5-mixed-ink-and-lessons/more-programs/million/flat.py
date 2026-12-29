"""flat.py DIR: share of smooth px (spread under 2.5 grey in 9 x 9 px, layer by layer 2, 8, 14) inside made outlines, in the ground beside them, and in the donors' own px at the same pieces; and whether those px are black in the donor"""
import sys, json, numpy as np, cv2
sys.path.insert(0, 'LABS/million/code'); import mill as M
d = sys.argv[1]; X, Y = ([np.load(f'{d}/{k}{e}.npy', mmap_mode='r') for e in ('', '_bare')] for k in 'vb'); R = json.load(open(f'{d}/RECIPES.json')); st = json.load(open(f'{M.KIT}/STORES.json'))['stores']; V = np.load(f'{M.KIT}/sv_0.npy', mmap_mode='r'); g = np.random.default_rng(0); R = [R[i] for i in g.choice(len(R), min(40, len(R)), replace=False)]
def flat(a): a = a.astype(np.float32); m = cv2.blur(a, (9, 9)); return np.sqrt(np.maximum(cv2.blur(a * a, (9, 9)) - m * m, 0)) < 2.5, m
q = {k: [] for k in ('ink out', 'ground L', 'twin out', 'ground T')}; lev = {k: [] for k in q}; don, black, wild = [], [], []
for r in R:
    ink = np.array(Y[0][r['row']]) == 1; er = cv2.erode(ink.astype(np.uint8), np.ones((9, 9))) > 0
    for v, (a, b) in enumerate((('ink out', 'ground L'), ('twin out', 'ground T'))):
        gr = r['ground'][v]; far = M.dist(~ink) > 16
        for z in (2, 8, 14):
            f, m = flat(np.array(X[v][r['row']][z])); q[a].append(f[er].mean()); q[b].append(f[far].mean()); lev[a] += m[er & f][::50].tolist(); lev[b] += m[far & f][::50].tolist()
    for p in r['pieces']:
        for k, o in ((0, don), (4, wild)):
            w, y, x = (p[0], p[1], p[2]) if k == 0 else p[4:7]; y0, x0 = max(y - 24, 0), max(x - 24, 0); c = np.array(V[st[w][1], :, y0:y + 25, x0:x + 25]); o.append(np.mean([flat(c[z])[0].mean() for z in (2, 8, 14)])); black.append((c == 0).mean())
print({k: f'{np.mean(v):.1%}' for k, v in q.items()}, '| donors: ink pieces', f'{np.mean(don):.1%}', 'bare pieces', f'{np.mean(wild):.1%}', 'black px', f'{np.mean(black):.2%}'); print('grey of the smooth px, 10 / 50 / 90 %', {k: np.percentile(v, [10, 50, 90]).round().tolist() if v else None for k, v in lev.items()})
