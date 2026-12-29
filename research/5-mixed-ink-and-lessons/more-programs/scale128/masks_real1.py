"""masks_real1.py MASK.npz OUTDIR [share]: the painter lab's px masks (cells of 16 px, 1 = a reader may see this papyrus) in REAL1's own form, and which windows show the same papyrus.
OUTDIR/MASKS_0139.npz: '<seg>_<y0>_<x0>' -> packed 1024 x 1024 mask. OUTDIR/TRAIN_0139.json: [{seg, y0, x0, spot, cells, new_cells}].
Same papyrus = surface points within 8 voxels on two pieces (TUNERS's stored geometry of the OPEN pieces named in the mask file; no scan, no label, no score). A window joins another's spot when they share at least `share` (default .25) of the smaller one's visible cells.
new_cells = visible cells whose papyrus neither today's 0B training windows nor an earlier window of the list show: the area counted once. now = 1: this is one of today's own training windows (they come first in the count and are never 'new'); other windows of today's pack that the painter lab's file holds are new (the judge 03:25:46: cell 0B's test half and the 18 in no cell are open to REAL1's readers)."""
import sys, os, json, collections, numpy as np
from scipy.spatial import cKDTree
G = 'LABS/TUNERS/data/geom'; src, out = sys.argv[1:3]; SHARE = float(sys.argv[3]) if len(sys.argv) > 3 else .25; RAD, C = 8., 16
Z = np.load(src); int(Z['cell_px']) == C or sys.exit('cells'); see = Z['see']; seg = Z['seg'].astype(str); y0, x0 = Z['y0'].astype(int), Z['x0'].astype(int); n = len(seg); segs = sorted(set(seg)); os.makedirs(out, exist_ok=True); len({(a, b, c) for a, b, c in zip(seg, y0, x0)}) == n or sys.exit('a window twice'); ((y0 % 1024 == 0) & (x0 % 1024 == 0)).all() or sys.exit('grid')
def points(X, cv, y, x):
    """the surface at canvas px (y, x), bilinear on the stored grid, as in the painter lab's masks.py"""
    gy, gx = (y + .5) * X.shape[0] / cv[0] - .5, (x + .5) * X.shape[1] / cv[1] - .5; iy, ix = np.floor(gy).astype(int), np.floor(gx).astype(int); fy, fx = (gy - iy)[:, None], (gx - ix)[:, None]; ok = (iy >= 0) & (iy < X.shape[0] - 1) & (ix >= 0) & (ix < X.shape[1] - 1); iy, ix = np.where(ok, iy, 0), np.where(ok, ix, 0); A = X[iy, ix], X[iy, ix + 1], X[iy + 1, ix], X[iy + 1, ix + 1]
    for a in A: ok &= (a > 0).all(-1)
    return ((1 - fy) * (1 - fx) * A[0] + (1 - fy) * fx * A[1] + fy * (1 - fx) * A[2] + fy * fx * A[3]).astype('f4'), ok
P = {}; T9 = (2., 7.5, 13.)
for s in segs:                                                              # the centre of every visible cell
    z = np.load(f'{G}/PHerc0139_{s}.npz'); W = np.flatnonzero(seg == s); w, i, j = np.nonzero(see[W]); yy, xx = y0[W][w] + i * C, x0[W][w] + j * C; c, ok = points(z['X'], z['canvas'].astype(float), yy + 7.5, xx + 7.5); P[s] = dict(c=c, ok=ok, win=W[w], yy=yy, xx=xx)
F = 'LABS/first_painters/'; half = set(json.load(open(f'{F}/data/proxy4/grounds/full255/SPLIT3.json'))['cells']['0B']['train']); mine = {(q['seg'], q['y0'], q['x0']): q['win'] in half for q in json.load(open(f'{F}/data/cgen5/pack/MANIFEST_V5.json'))['windows'] if q['sample'] == 'PHerc0139'}; now = np.array([mine.get((a, b, c), False) for a, b, c in zip(seg, y0, x0)]); oth = np.array([(a, b, c) in mine for a, b, c in zip(seg, y0, x0)]) & ~now; print(f'{now.sum()} of the {sum(mine.values())} windows of 0139 that today\'s readers train on are in the mask file; windows of today\'s pack outside that half, open to REAL1 only: {oth.sum()}')
area = see.sum((1, 2)); fresh = [np.ones(len(P[s]['c']), bool) for s in segs]; share = collections.Counter()
for b, t in enumerate(segs):                                                # one piece's surface at a time, nine points a cell
    q = P[t]; z = np.load(f'{G}/PHerc0139_{t}.npz'); X, cv = z['X'], z['canvas'].astype(float); D = [points(X, cv, q['yy'] + u, q['xx'] + v) for u in T9 for v in T9]; d = np.concatenate([x[o] for x, o in D]); dw = np.concatenate([q['win'][o] for _, o in D]); del D, X, z; lo, hi = d.min(0) - RAD, d.max(0) + RAD; tree = cKDTree(d, balanced_tree=False, compact_nodes=False); del d
    for a, s in enumerate(segs):
        if a == b: continue
        p = P[s]; m = np.flatnonzero(p['ok'] & (p['c'] > lo).all(-1) & (p['c'] < hi).all(-1))
        if not len(m): continue
        e, k = tree.query(p['c'][m], distance_upper_bound=RAD); f = np.isfinite(e); m, k = m[f], k[f]
        e_ = now[dw[k]]; h = now[p['win'][m]]; fresh[a][m[(e_ & ~h) | ((e_ == h) & (b < a))]] = False
        for (u, v), c in collections.Counter(zip(p['win'][m].tolist(), dw[k].tolist())).items(): share[u, v] = c
    del tree
new = np.zeros(n, int); [np.add.at(new, P[s]['win'], fresh[a]) for a, s in enumerate(segs)]; up = list(range(n))
def top(i):
    while up[i] != i: i = up[i]
    return i
def join(th):
    up[:] = range(n)
    for (u, v), c in share.items():
        if c >= th * min(area[u], area[v]) and top(u) != top(v): up[max(top(u), top(v))] = min(top(u), top(v))
    return [top(i) for i in range(n)]
for th in (.05, .25, .5, .75): g = join(th); q = np.array(sorted((sum(area[i] for i in range(n) if g[i] == r) for r in set(g)), reverse=True)) / 4096; print(f'   sharing at least {th:.2f} of the smaller window: {len(set(g))} spots, the largest hold {np.round(q[:4], 1).tolist()} full windows of {area.sum() / 4096:.0f}')
g = join(SHARE); key = lambda i: f'{seg[i]}_{y0[i]}_{x0[i]}'; J = [dict(seg=seg[i], y0=int(y0[i]), x0=int(x0[i]), spot=key(g[i]), cells=int(area[i]), new_cells=int(new[i]), now=int(now[i])) for i in range(n)]
json.dump(J, open(f'{out}/TRAIN_0139.json', 'w'), indent=0); np.savez_compressed(f'{out}/MASKS_0139.npz', **{key(i): np.packbits(see[i].repeat(C, 0).repeat(C, 1), axis=-1) for i in range(n)})
import hashlib; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); print(f'{n} windows on {len(segs)} pieces: {area.sum() / 4096:.0f} full windows of visible papyrus, {new.sum() / 4096:.0f} counted once; {len(set(g))} spots at share {SHARE}; visible at least 1/16: {(area >= 256).sum()}, at least a quarter: {(area >= 1024).sum()}'); v = ~now; print(f"NEW for today's readers: {v.sum()} windows, {area[v].sum() / 4096:.0f} full windows visible, {new[v].sum() / 4096:.0f} counted once and not shown by today's windows; today's own here: {now.sum()} windows, {area[now].sum() / 4096:.0f} visible; new windows with less than a quarter new papyrus: {(v & (new < .25 * area)).sum()}"); print('made from', md5(src), {f: md5(f'{out}/{f}') for f in ('TRAIN_0139.json', 'MASKS_0139.npz')})
