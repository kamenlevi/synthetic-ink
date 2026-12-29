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
sys_=__import__('sys'); sys_.path.insert(0,'../inkspec/code'); import labelscan as LS
def pick(ok_, tu, tl, dl, name):
    c = []
    for (p, i), q in P.items():
        if (p, i) in BAN or not ok_(p, i, q) or tu.query(q[::7])[0].min() < 40 or tl.query(q[::7])[0].min() < dl: continue
        b = np.asarray(np.load(f'{L}/{p}_b.npy', mmap_mode='r')[i]); l, n = nd.label(b[::2, ::2] == 1); k = np.bincount(l.ravel())[1:]; m = int(((k >= 150) & (k <= 2500)).sum()); f = lambda a: LS.mask(a) if a in LS.KEY else None; sc = f(NM[p][i]['name']); out = None if sc is None else round(float(((b == 0) & ~sc).sum() / max((b == 0).sum(), 1)), 3)
        if m >= 3 and (b == 0).sum() > 80000: c.append(((p, i), NM[p][i]['name'], int(q[:, -1].min()), m, int((b == 0).sum()), out))
    c.sort(key=lambda x: -min(x[3], 8) - x[4] / 3e5); take = []
    for x in c:
        if not take or min(K(P[y[0]]).query(P[x[0]][::7])[0].min() for y in take) >= 40: take.append(x)
    print(name, len(c), '->', len(take)); [print(x) for x in take]; json.dump([list(x[0]) for x in take], open(f'out/FRESH_{name}.json', 'w'))
BAN = set(used) | set(teach_); pick(lambda p, i, q: NM[p][i]['seg'] in C and q[:, -1].min() >= 5326, TU, TL, 190, 'NT')
S0 = json.load(open('pin2/sides.json')); w = lambda k: [tuple(a) for v, z in S0[k].items() for a in z if isinstance(a, list)]; le, us = w('learn'), w('judge'); BAN = set(le) | set(us); pick(lambda p, i, q: True, K(np.concatenate([P[a] for a in us])), K(np.concatenate([P[a] for a in le])), 200, 'A')
