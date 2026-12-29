"""fresh.py: windows of PHerc 0139 (open packs y139a to d, new139up) that no count has judged on: every point 200 voxels or more from every window of OWNINK's 'learn' side (strokes, twins, grounds, look), 100 or more from every window that has judged (judge: real, bank, ground), 60 or more from each other; at least 3 pieces of ink -> out/FRESH.json. Places and labels only, no scan"""
import json, os, numpy as np; from scipy.spatial import cKDTree as K; from scipy import ndimage as nd
GEO = 'LABS/TUNERS/data/geom'; A = 'DISK/Prizes/atra9'; L = 'DISK/Prizes/OURREADER_W/labels'; mesh = {}; miss = {}
g = np.arange(16, 1024, 32); yy, xx = (a.ravel() for a in np.meshgrid(g, g, indexing='ij'))
def at(n):
    s = n['seg']
    if s not in mesh:
        f = f'{GEO}/PHerc0139_{s}.npz'; mesh[s] = None
        if os.path.exists(f): z = np.load(f); mesh[s] = z['X'].astype('f4'), [int(v) for v in z['canvas']]
    if mesh[s] is None: miss[s] = miss.get(s, 0) + 1; return None
    X, c = mesh[s]; i = np.clip(((n['y0'] + yy) * X.shape[0] / c[0]).astype(int), 0, X.shape[0] - 1); j = np.clip(((n['x0'] + xx) * X.shape[1] / c[1]).astype(int), 0, X.shape[1] - 1); q = X[i, j]; return q[(q > 0).all(-1)]
P = {}
for p in ('y139a', 'y139b', 'y139c', 'y139d', 'new139up'):
    N = json.load(open(f'{A}/{p}/names.json'))
    for i, n in enumerate(N):
        q = at(n)
        if q is not None and len(q) > 200: P[(p, i)] = q
s = json.load(open('pin2/sides.json')); w = lambda k: [tuple(a) for v in s[k].values() if isinstance(v, list) for a in v if isinstance(a, list)]
learn, used = w('learn'), w('judge'); print(len(P), 'windows with a mesh; none for', miss, '; learn', len(learn), 'used', len(used), 'without place', [a for a in learn + used if a not in P])
TL, TU = K(np.concatenate([P[a] for a in learn if a in P])), K(np.concatenate([P[a] for a in used if a in P])); ok = []
for a, q in P.items():
    if a in learn or a in used: continue
    d, u = TL.query(q)[0].min(), TU.query(q)[0].min()
    if d >= 200 and u >= 100: ok.append((a, round(float(d)), round(float(u))))
print(len(ok), 'far enough'); B = {p: np.load(f'{L}/{p}_b.npy', mmap_mode='r') for p in ('y139a', 'y139b', 'y139c', 'y139d', 'new139up')}; c = []
for (p, i), d, u in ok:
    b = np.asarray(B[p][i]) == 1; l, n = nd.label(b); k = np.bincount(l.ravel())[1:]; c.append(((p, i), d, u, int(((k >= 600) & (k <= 10000)).sum()), int((np.asarray(B[p][i]) == 0).sum())))
c = sorted([x for x in c if x[3] >= 3 and x[4] > 200000], key=lambda x: -x[3]); take = []
for x in c:
    if not take or min(K(P[y[0]]).query(P[x[0]])[0].min() for y in take) >= 60: take.append(x)
json.dump([list(x[0]) for x in take], open('out/FRESH.json', 'w')); print(len(c), 'with ink,', len(take), 'apart from each other'); [print(x, 'height', P[x[0]][:, -1].min().round(), P[x[0]][:, -1].max().round()) for x in take]
