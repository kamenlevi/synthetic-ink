"""moved/check_moved.py MAKER_OUT [fault]: the moved crops against the test rules, counted anew from the judge's packs, his ground map and the scan's own mesh points; nothing of maker.py is used. 'fault' plants six errors, each must be seen"""
import os, sys, json; sys.dont_write_bytecode = True; import numpy as np, cv2; from scipy import ndimage as nd; from scipy.spatial import cKDTree
C = 'LABS/checks/work/runon/child'; E = 'LABS/checks/work'; G = 'DISK/Prizes/READERWORK11/INK0211_ground'; D = sys.argv[1]; COUNT = json.load(open(f'{D}/INFO.json'))['count']; NAMES = [k.split('/')[0] for k in json.load(open(f'{D}/INFO.json'))['sources'] if k.endswith('names.json')]; T = 128; V, B, R = np.load(f'{D}/v.npy', mmap_mode='r'), np.load(f'{D}/b.npy'), np.load(f'{D}/PAIRS.npy').astype(int); N = [json.load(open(f'{C}/{n}/names.json')) for n in NAMES]; PV = [np.load(f'{C}/{n}/v.npy', mmap_mode='r') for n in NAMES]; PB = [np.load(f'{C}/{n}/b0.npy') for n in NAMES]; GX, S = np.load(f'{G}/x.npy', mmap_mode='r'), [str(q).split('|') for q in np.load(f'{G}/src.npy')]; Z = np.load(f'{E}/ground/GROUND.npz'); K = {k['piece']: k for k in json.load(open('LABS/area0211/out_pre/KEPT.json'))}; import ground as Q; F = cKDTree(Q.fields()); REN = Q.REN; edt = lambda m: cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def home(s, y, x, H=T):
    """H x H px of a strip at (y, x), put together from the pack's windows"""
    v, b = np.zeros((17, H, H), np.uint8), np.full((H, H), 255, np.uint8)
    for i, q in enumerate(N[s]):
        a0, a1, c0, c1 = max(y, q['y0']), min(y + H, q['y0'] + 1024), max(x, q['x0']), min(x + H, q['x0'] + 1024)
        if a1 > a0 and c1 > c0:
            w = np.asarray(PV[s][i][:, a0 - q['y0']:a1 - q['y0'], c0 - q['x0']:c1 - q['x0']]); l = PB[s][i][a0 - q['y0']:a1 - q['y0'], c0 - q['x0']:c1 - q['x0']]; o = (w != 0).any(0); c = np.s_[a0 - y:a1 - y, c0 - x:c1 - x]; v[(slice(None),) + c][:, o] = w[:, o]; m = o & (l != 255); b[c][m] = l[m]
    return v, b
MESH = {}
def spot(i, oy, ox):
    """the judge's class, height and scan points for a ground crop's px, straight from map and mesh"""
    p, r, c = S[i]; r, c = int(r) + oy, int(c) + ox
    if p not in MESH: j = json.load(open(f'{REN}/{p}.json')); MESH[p] = (j['org'], Q.points(K[p]['mesh']))
    o, X = MESH[p]; g = np.repeat(np.repeat(Z[p], 16, 0), 16, 1); g = np.pad(g, ((0, 256), (0, 256)))[r:r + T, c:c + T]; yy, xx = np.meshgrid(np.arange(r, r + T, 4) / 16 + o[0], np.arange(c, c + T, 4) / 16 + o[1], indexing='ij'); u, w = np.minimum(yy.astype(int), X.shape[0] - 2), np.minimum(xx.astype(int), X.shape[1] - 2); a, b = (yy - u)[..., None], (xx - w)[..., None]; q = X[u, w] * (1 - a) * (1 - b) + X[u + 1, w] * a * (1 - b) + X[u, w + 1] * (1 - a) * b + X[u + 1, w + 1] * a * b; hole = (X[u, w].min(-1) <= 0) | (X[u + 1, w].min(-1) <= 0) | (X[u, w + 1].min(-1) <= 0) | (X[u + 1, w + 1].min(-1) <= 0); return p, r, c, g, q, hole
def one(j, V2, B2, R_):
    """all that can be wrong with pair j -> list of words"""
    bad = []; k, s, y, x, i, oy, ox, ts, ty, tx, ink, *_ = R_[j]; (x1, x0), (l1, l0) = V2, B2; hv, hl = home(s, y, x, T); tv, tl = home(ts, ty, tx, T); p, r, c, g, q, hole = spot(i, oy, ox); gv = np.asarray(GX[i][:, oy:oy + T, ox:ox + T]); shown = (x1 != 0).any(0); up = lambda m: np.repeat(np.repeat(m, 4, 0), 4, 1)
    if not np.isin(g[shown], (1, 2)).all(): bad.append('shows closed ground')
    e = up((q[..., 2] >= 3900) | hole) | up(F.query(q)[0] < 160)
    if (e & shown).any(): bad.append('too high or too near a bare field')
    plain = np.where(shown, gv, 0); d1, d0 = (x1 != plain).any(0), (x0 != plain).any(0); f = d1 | d0; body = (l1 == 1) | (l0 == 0) & f; full = (l1 == 1)
    if (g[f] != 1).any() or (~np.isin(g[edt(~f) <= 11], (1, 2))).any(): bad.append('not on class 1')
    if (x1[:, full] != hv[:, full]).any() or (hl[full] != 1).any(): bad.append("the stroke isn't the strip's own ink")
    m = (l0 == 0) & f
    if (tv[:, m] != x0[:, m]).any() or (tl[m] != 0).any(): bad.append("the twin isn't bare papyrus of a pack")
    if ((x0 != 0).any(0) != shown).any(): bad.append('twin and stroke show other ground')
    if (l0 == 1).any() or (l1[~shown] != 255).any() or (l0[~shown] != 255).any(): bad.append('label')
    out = ~f & (edt(~f) > 13.5)
    if (l1[out] != np.where(g[out] == 1, np.where(shown[out], 0, 255), 255)).any() or (l1[out] != l0[out]).any(): bad.append('ground label')
    inside = m | (l1 == 1); ring = ~inside & (edt(~f) <= 11.5)          # all within 11.5 px of any changed px, the pieces themselves apart, teaches nothing (the fade is 8 px wide, beside other ink 4)
    if (l0[ring] != 255).any() or (l1[ring] != 255).any(): bad.append('ring')
    pr = lambda v, w: int(v[:, w].astype(float).mean(1).argmax()); a, b, t = pr(x1, m), pr(gv, m), pr(x0, m)
    if abs(a - b) > 1 or abs(t - b) > 1: bad.append(f'layers {a} {b} {t}')
    if (l1[16:112, 16:112] == 1).sum() != ink: bad.append('ink count')
    return bad, (p, r, c), q[16, 16], (hl == 1)[16:112, 16:112].sum() > 0, q[(f if COUNT == 'all' else body)[::4, ::4]]
ST = []; n = len(R); bad, at, mid, px = {}, [], [], {}
if len(sys.argv) > 2:
    g = np.random.default_rng(1); v, b = np.array(V[:2]), B[:2].copy(); assert not one(0, v, b, R)[0], one(0, v, b, R)[0]; T_ = []
    def plant(t, f): v2, b2, r2 = v.copy(), b.copy(), R.copy(); f(v2, b2, r2); w = one(0, v2, b2, r2)[0]; T_.append(bool(w)); print('PASS' if w else 'FAIL', f'planted: {t}: seen as {w}')
    k = np.argwhere(b[0] == 1)[50]; plant('one ink px one grey brighter in one layer', lambda v, b, r: v[0, 5].__setitem__(tuple(k), v[0, 5][tuple(k)] + 1)); plant('stroke taken from 1 px beside', lambda v, b, r: r[0].__setitem__(3, r[0, 3] + 1)); plant('another place of ground named', lambda v, b, r: r[0].__setitem__(6, r[0, 6] + 4)); plant('an ink px in the twin label', lambda v, b, r: b[1].__setitem__(tuple(k), 1)); plant('ring taught as bare', lambda v, b, r: b.__setitem__(b == 255, 0)); plant('stroke two layers deeper', lambda v, b, r: v.__setitem__(0, np.where((b[0] == 1)[None], np.roll(v[0], 2, 0), v[0]))); print(sum(T_), 'of', len(T_), 'planted faults seen'); sys.exit(not all(T_))
def job(j): return one(j, np.asarray(V[2 * j:2 * j + 2]), B[2 * j:2 * j + 2], R)
import multiprocessing as mp
Z = {p: Z[p] for p in {str(S[i][0]) for i in set(R[:, 4].tolist())}}          # read before the workers start: they would share one open zip file
with mp.get_context('fork').Pool(int(os.environ.get('CORES', 3))) as pool: ALL = pool.map(job, range(n), 10)
for j in range(n):
    w, (p, r, c), m, _, z_ = ALL[j]; at.append((p, r, c)); mid.append(m); ST.append(z_); [bad.setdefault(q.split(' ')[0] if q.startswith('layers') else q, []).append(j) for q in w]
M = np.array(mid); d = cKDTree(M).query(M, k=2)[0][:, 1]; print(n, 'pairs;', 'FAULTS', {k: (len(v), v[:4]) for k, v in bad.items()} or 'none'); print('PASS' if d.min() >= 48 else 'FAIL', f'nearest two places {d.min():.1f} voxels: every place carries one pair, two crops')
for p, r, c in at: a = px.setdefault(p, np.zeros((Z[p].shape[0] * 16 + 256, Z[p].shape[1] * 16 + 256), np.uint8)); a[r + 16:r + 112, c + 16:c + 112] += 2
h = sum(np.bincount(a.ravel(), minlength=20)[:20] for a in px.values()); print('ground px by the number of crops that teach on them (inner 96 px, two a pair):', {i: int(v) for i, v in enumerate(h) if v and i}); A = np.concatenate(ST); I = np.repeat(np.arange(n), [len(s) for s in ST]); top = np.zeros(len(A), int); t = cKDTree(A); [top.__setitem__(slice(e, e + 20000), [len(set(I[w])) for w in t.query_ball_point(A[e:e + 20000], 4.)]) for e in range(0, len(A), 20000)]; four = [sorted(set(I[t.query_ball_point(a, 4.)].tolist())) for a in A[top > 3]]; json.dump(four, open(f'{D}/FOUR.json', 'w')); print('PASS' if top.max() <= 3 else 'FAIL', f'points of papyrus under strokes (every fourth px, other strokes within 4 voxels in the scan, all meshes): {np.bincount(top)[1:].tolist()} carry 1, 2, 3 ... strokes'); top.max() <= 3 or bad.setdefault('a point carries more than three strokes', []).append(int(top.max())); print('strokes laid', np.bincount(R[:, 0]).tolist(), '| ink px a crop, least', R[:, 10].min(), '| crops equal in pairs', all((B[1::2] != 1).all((1, 2))), '| places of a stroke all different', len(np.unique(R[:, [0, 2, 3, 4, 5, 6]], axis=0)) == n); sys.exit(int(bool(bad) or d.min() < 48))
