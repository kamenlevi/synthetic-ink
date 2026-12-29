"""floor.py (learn side only, no word): how far apart are MOVED REAL strokes of 0139 when they come from DIFFERENT WINDOWS of 0139 itself? Three groups of windows (bank from place 0, bank from place 14, the 12 'real' windows), each laid by the same maker (v0), 200 crops a group, detector split by whole strokes, both ways round.
Beside it, the same count for dressed 0841 ink (fit1, full): ink, twin and untouched ground against group 1's. If the roll's own windows are told apart as well as dressed ink, the door measures 'other windows', not 'other roll'"""
import sys, json, time; sys.path.insert(0, '.'); import dress as D, own as O, maker as M, numpy as np, tracer as R; from found import auc
s = json.load(open('pinned/sides.json'))['learn']; way = dict(w='soft', tries=300, best=3); T, W, G = {}, {}, {}; t = time.time(); KS = ('ink', 'twin', 'ground')
def put(n, X, g, w=None): T[n] = {k: R.table(X[k])[0] for k in KS}; G[n] = np.asarray(g); W[n] = w or set(); print(n, 'strokes', len(set(g)), 'windows', len(W[n]), f'{time.time() - t:.0f} s', flush=True)
for n, seed, bank in (('own1', 0, s['bank']), ('own2', 2, s['bank']), ('own3', 0, s['real'])):
    S = M.Side(dict(s, bank=bank), 38, seed); q = [M.make(S, way, i, 77 + len(T)) for i in range(200)]; put(n, {k: [v[k] for v in q] for k in KS}, [v['rec'][0] for v in q], {w.id for w in S.bank}); S = q = None
for w in ('fit1', 'full'): put(w, {k: np.load(f'DISK/Prizes/DRESS/crops/learn_{k}_{w}_1.npy', mmap_mode='r') for k in KS}, np.load(f'DISK/Prizes/DRESS/crops/learn_m_{w}_1.npz')['rec'][:, 0])
_, fam, nm = R.table(np.load('DISK/Prizes/DRESS/crops/learn_ink_fit1_1.npy', mmap_mode='r')[:1]); np.savez('out/FLOOR_tables.npz', fam=fam.astype(str), nm=nm, **{f'{n}_{k}': T[n][k] for n in T for k in KS}, **{f'{n}_g': G[n] for n in T})
def cv(a, b, k):
    A, B = T[a][k], T[b][k]; out = []
    for seed in range(4):
        r = np.random.default_rng(seed); ha, hb = (np.isin(G[x], (u := r.permutation(np.unique(G[x])))[:len(u) // 2]) for x in (a, b))
        for f in (0, 1): i, j = ha ^ bool(f), hb ^ bool(f); out.append(auc(*R.rule(A[i], B[j], A[~i], B[~j])))
    return round(float(np.mean(out)), 3), round(float(np.std(out)), 3)
print('own1 and own2 share windows:', len(W['own1'] & W['own2']))
for a, b in (('own1', 'own2'), ('own1', 'own3'), ('own2', 'own3'), ('fit1', 'own1'), ('fit1', 'own2'), ('fit1', 'own3'), ('full', 'own1'), ('full', 'own2'), ('full', 'own3')): print('FLOOR', a, b, {k: cv(a, b, k) for k in KS}, f'{time.time() - t:.0f} s', flush=True)
print('FLOOR DONE')
