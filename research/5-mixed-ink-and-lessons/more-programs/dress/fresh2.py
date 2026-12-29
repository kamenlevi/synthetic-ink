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
C = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE'}
s = json.load(open('../ownink/nt/sides2.json')); used = [tuple(a) for a in s['judge']]; TU = K(np.concatenate([P[a] for a in used])); teach_ = [tuple(a) for v in ('ground', 'bank') for a in s['learn'][v]]; TL = K(np.concatenate([P[a] for a in teach_])); NM = {p: json.load(open(f'{A}/{p}/names.json')) for p in ('y139a', 'y139b', 'y139c', 'y139d', 'new139up')}; Z_ = np.load('../real3b/LABELSCAN_0139.npz', allow_pickle=True); print('scan', {k: Z_[k].shape for k in Z_.files}, [str(a)[:80] for a in Z_.files[:3]])
c = []
for (p, i), q in P.items():
    if NM[p][i]['seg'] not in C or (p, i) in used or (p, i) in teach_ or q[:, -1].min() < 5326: continue
    u, d = TU.query(q)[0], TL.query(q)[0].min(); b = np.load(f'{L}/{p}_b.npy', mmap_mode='r')[i]; l, n = nd.label(np.asarray(b) == 1); k = np.bincount(l.ravel())[1:]; c.append(((p, i), NM[p][i]['name'], NM[p][i]['seg'], int(q[:, -1].min()), round(float(u.min())), round(float((u < 20).mean()), 3), round(float(d)), int((k >= 600).sum()), int((np.asarray(b) == 0).sum()), int((np.asarray(b) == 1).sum())))
print(len(c), 'of the ten segments, high enough, not yet used'); [print(x) for x in sorted(c, key=lambda x: -x[4])[:60]]
