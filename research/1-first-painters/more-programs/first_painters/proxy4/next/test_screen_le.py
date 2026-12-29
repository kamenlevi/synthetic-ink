""""""
import json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen2d as S, screen_le as E; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); pack, split, root, c = sys.argv[1:5]; SP = json.load(open(split)); n = 0
def ok(s, x, more=''):
    global n; n += 1; print(f'{n:2d} {s}: {bool(x)} {more}', flush=True); assert x, s
s = E.SEEDS[c][0]; D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); w = SP['cells'][c]; W = a2.order(D, TU, {D.seg[q] for q in w['train']}, s); T = M.ts(c, s); old = M.Ink; K0 = old(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); K = E.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); B = {}; tm = {}; NB = 40
def go(pool): g = np.random.default_rng([T, 4242]); t = time.time(); o = [tuple(np.asarray(v).copy() for v in pool.batch(g)) for _ in range(NB)]; return o, (time.time() - t) / NB
ref, tm['old SO'] = go(E._pool(a2, px, D, TU, W, 'SO', T, K0))
for a in E.ARMS: B[a], tm[a] = go(E.pool_of(a2, px, D, TU, W, a, T, K))
same = lambda p, q, k: all(np.array_equal(u[k], v[k]) for u, v in zip(p, q)); cat = lambda p, k: np.concatenate([u[k] for u in p])
ok("SO = the first screen's SO, every voxel and label", same(ref, B['SO'], 0) and same(ref, B['SO'], 1)); ok('SD has the labels of SO, SLD those of SL', same(B['SO'], B['SD'], 1) and same(B['SL'], B['SLD'], 1)); ok('SD and SLD differ in the voxels', not same(B['SO'], B['SD'], 0) and not same(B['SL'], B['SLD'], 0))
ok('the blank crops are the same in all four arms', all(np.array_equal(u[0][8:], v[0][8:]) and np.array_equal(u[1][8:], v[1][8:]) for a in E.ARMS for u, v in zip(ref, B[a]))); sh = {a: float((cat(B[a], 1).reshape(NB, 16, -1)[:, :8] == 1).mean()) for a in E.ARMS}; ok('ink share of an ink crop: by size holds clearly more', sh['SL'] > 1.4 * sh['SO'] and sh['SLD'] == sh['SL'], {k: round(v, 3) for k, v in sh.items()})
cls = lambda a: [int(K.I[i, 0]) for i in a]; K.arm('SL'); r = np.random.default_rng(1); L = [K.use(np.random.default_rng([1, j]), False, px.CMIX)[0] for j in range(400)]; m = np.bincount(cls(L), minlength=3) / 400; ok('strength classes keep their mix .45 / .35 / .20', np.abs(m - np.array(px.MIX)).max() < .08, m.round(2).tolist())
import cv2; bad = ins = shift = 0; Z = {'SO': [], 'SD': []}; BIN = (-6, -3, 0, 2, 4, 6, 8, 11, 14, 18, 24); q = np.load(f'{root}/ink_{c}/UNIT.npz')['real']
for j in range(300):
    o = {}
    for a in ('SO', 'SD'): K.arm(a); o[a] = K.use(np.random.default_rng([2, j]), False, px.CMIX)
    (i, e, k, f), (i2, e2, k2, f2) = o['SO'], o['SD']; h, u = (np.unpackbits(v[i]).reshape(160, 160).astype(bool) for v in (K.M, K.K)); shift += (i, k, f) != (i2, k2, f2); ins += not np.array_equal(np.float32(e)[:, u[h]], np.float32(e2)[:, u[h]]); g = (cv2.distanceTransform((~u).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(u.astype(np.uint8), cv2.DIST_L2, 5))[h]
    for a, v in (('SO', e), ('SD', e2)): w = q @ v; w = w / w[g < 0].mean() if abs(w[g < 0].mean()) > 1e-6 else w * np.nan; Z[a].append([w[(g > x) & (g <= y)].mean() if ((g > x) & (g <= y)).any() else np.nan for x, y in zip(BIN[:-1], BIN[1:])])
    if j < 60: r = K.I[i]; v = np.array(D.V(K.w[i])[:, r[7]:r[7] + 160, r[8]:r[8] + 160]); x, y = K.crop(v, i, e), K.crop(v, i, e2); bad += not (np.array_equal(y[:, ~h], v[:, ~h]) and np.array_equal(x[:, u], y[:, u]))
ok('SO and SD agree use by use: item, layer shift, strength factor', shift == 0); ok('inside the outline the paint is the same, every value', ins == 0); ok('delivered crops: inside the outline and outside the halo equal', bad == 0); e1, e2 = (K.use(np.random.default_rng([2, 5]), False, px.CMIX)[1] for _ in '12'); ok('a use is repeatable', np.array_equal(e1, e2)); ok('finite', all(np.isfinite(u[0]).all() for a in B for u in B[a]))
print('   ink by distance from the outline (inside = 1), median of 300 uses; px', [f'{x}..{y}' for x, y in zip(BIN[:-1], BIN[1:])]); [print(f'   {a}:', np.nanmedian(Z[a], 0).round(2).tolist()) for a in Z]
y = np.nanmedian(Z['SD'], 0); ok('no ring: just outside is not brighter than the rim, and no step larger than .15', y[2] <= y[1] + .02 and np.abs(np.diff(y[1:8])).max() <= .15); print('   real ink, 0139, free-standing letters of the FIT places (inside = -12..0 px):', (np.array([.172, .152, .151, .153, .136, .130, .101, .081, .044, -.018]) / .171).round(2).tolist(), '+- about .4')
print('ALL', n, 'TRUE | ms a batch:', {k: round(1000 * v) for k, v in tm.items()}, '| screen_le.py', A.md5f(E.__file__))
