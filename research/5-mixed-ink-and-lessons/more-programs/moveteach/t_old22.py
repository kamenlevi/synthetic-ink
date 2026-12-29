"""t_old22.py DIR: three checks of a folder made of 0139's 22 older windows, written apart from own.py and food_0139.py's own tests
1 unread papyrus: LABELSCAN_0139.npz as stored (no cells taken off), rows by window NAME through pack1_KEY.json
2 true places: windows by MANIFEST_V5 (seg, y0, x0) in the public meshes; how near a laid letter lies to its own papyrus in the scan
3 patches: does a laid mark lie in a piece of label (at 128) of more than 60,000 px"""
import sys, json, numpy as np, cv2; DIR = sys.argv[1].rstrip('/'); sys.path.insert(0, 'LABS/moveteach/code')
sys.argv = ['x', 'DISK/Prizes/atra9/new213', 'PHerc0139', 'none']; import scanplace as SP; from scipy.spatial import cKDTree; sys.argv = ['x', 'none']; import food_0139 as G
Z = np.load(f'{DIR}/LETTERS.npz'); W = Z['windows'].astype(str); L, C = Z['laid'], Z['crop']; b, bb = (np.load(f'{DIR}/{k}.npy', mmap_mode='r') for k in ('b', 'b_bare'))
R = np.load('LABS/real3b/LABELSCAN_0139.npz'); row = {v: k[2:] for k, v in json.load(open('DISK/Prizes/freegpu/pack1_KEY.json'))['names'].items() if k[:2] == '0:'}
M = {w: np.unpackbits(R[f'pack1_{row[w]}'], axis=-1)[:64, :64].astype(bool).repeat(16, 0).repeat(16, 1) for w in W}; g = np.zeros(2); t = np.zeros(2)
for i, (s, y, x) in enumerate(C.tolist()): q = np.asarray(b[i]) == 0; g += [(q & ~M[W[s]][y:y + 256, x:x + 256]).sum(), q.sum()]
for i, k, s, y, x, pw, py, px, sy, sx, h, e in L.tolist(): m = M[W[pw]][py:py + h, px:px + e]; q = ((np.asarray(b[i][y:y + h, x:x + e]) == 1) & (np.asarray(bb[i][y:y + h, x:x + e]) == 0))[:m.shape[0], :m.shape[1]]; t += [(q & ~m).sum(), q.sum()]
print('1 unread share: ground', round(g[0] / g[1], 4), '| bare patches', round(t[0] / t[1], 4))
N = {q['win']: q for q in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows'] if q['win'] in set(W)}; assert set(N) == set(W); P = {}
for w in W: p = SP.at(N[w], SP.yy, SP.xx); P[w] = p[~np.isnan(p[:, 0])]
near = []; D22 = np.full((len(W), len(W)), 999., np.float32); T = {w: cKDTree(P[w]) for w in W}
for a in range(len(W)):
    for c in range(a + 1, len(W)): d = T[W[a]].query(P[W[c]], distance_upper_bound=140)[0].min(); D22[a, c] = D22[c, a] = d if np.isfinite(d) else 999; np.isfinite(d) and near.append((W[a][8:], W[c][8:], round(float(d), 1)))
np.fill_diagonal(D22, 0); print('2 window pairs nearer than 140 voxels:', len(near), 'of them nearer than 15:', [q for q in near if q[2] < 15])
r = []
for i, k, dw, y, x, pw, py, px, sy, sx, h, e in L.tolist():
    gy, gx = (v.ravel() for v in np.meshgrid(np.arange(0, h, 8), np.arange(0, e, 8), indexing='ij')); p, q = SP.at(N[W[dw]], sy + gy, sx + gx), SP.at(N[W[C[i][0]]], C[i][1] + y + gy, C[i][2] + x + gx); p, q = p[~np.isnan(p[:, 0])], q[~np.isnan(q[:, 0])]; r.append(cKDTree(p).query(q)[0].min() if len(p) and len(q) else np.nan)
r = np.array(r); print('  letters', len(r), 'without a mesh', int(np.isnan(r).sum()), '| nearest to own papyrus, voxels', np.nanmin(r).round(1), '| crops nearer than 130:', sorted({int(L[i][0]) for i in np.flatnonzero(r < 130)}))
src = {w: q for w, sc, m, q in G.S9.windows() if w in set(W)}; big = {}; bad = set(); tot = 0
for w in W:
    if w not in set(W[L[:, 2]]): continue
    _, cc, box, _ = cv2.connectedComponentsWithStats((np.asarray(G.S9.tp(src[w])[0]) >= 128).astype(np.uint8), connectivity=8); big[w] = np.isin(cc, np.flatnonzero(box[1:, 4] > 60000) + 1); tot += int((box[1:, 4] > 60000).sum())
for i, k, dw, y, x, pw, py, px, sy, sx, h, e in L.tolist():
    m = big[W[dw]][sy:sy + h, sx:sx + e]; q = (np.asarray(b[i][y:y + h, x:x + e]) == 1)[:m.shape[0], :m.shape[1]]; (m & q).sum() > .5 * max(q.sum(), 1) and bad.add(int(i))
print('3 patches over 60,000 px in the donor windows', tot, '| crops with a mark mostly inside one:', sorted(bad))
S = G.Stock(); A = {}
for k, l in S.L.items(): y, x, h, e = l['box']; yy, xx = np.nonzero(S.C[l['win']][y:y + h, x:x + e][::4, ::4] == l['c']); p = SP.at(N[l['win']], y + 4 * yy, x + 4 * xx); A[k] = p[~np.isnan(p[:, 0])]
root = {k: k for k in A}; pairs = 0
def top(k):
    while root[k] != k: k = root[k]
    return k
for a in A:
    for c in A:
        if c <= a or S.L[a]['win'] == S.L[c]['win'] or len(A[a]) < 5 or len(A[c]) < 5: continue
        s, g_ = sorted((a, c), key=lambda k: len(A[k])); near_ = (cKDTree(A[g_]).query(A[s], distance_upper_bound=10)[0] < 10).mean()          # t_samemark.py's rule
        if near_ > .2: pairs += 1; root[top(c)] = top(a)
G_ = {k: top(k) for k in A}; use = {}
for k in L[:, 1].tolist(): use[G_[k]] = use.get(G_[k], 0) + 1
u = np.array(list(use.values()), float); print('4 marks', len(A), '| pairs that are the same ink in the scan', pairs, '| different', len(set(G_.values())), '| in this folder', len(use), 'worth', round(float(u.sum() ** 2 / (u ** 2).sum()), 1), 'most used', int(u.max()))
