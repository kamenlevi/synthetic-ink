""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2, screen2d as S; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); pack, split, root = sys.argv[1:4]; nb = int(sys.argv[5]) if len(sys.argv) > 5 else 150; SP = json.load(open(split))
def crop(Y):
    ink, bl = Y == 1, Y == 0; n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); st = [s for s in st[1:] if s[4] >= 100]; e = sum(s[0] == 0 or s[1] == 0 or s[0] + s[2] == 128 or s[1] + s[3] == 128 for s in st); d = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) if ink.any() else np.full(Y.shape, 99.); return [ink.mean(), bl.mean(), 1 - ink.mean() - bl.mean(), not ink.any(), len(st), e, (d[bl] <= 15).mean() if bl.any() else np.nan]
print('per crop: ink px | blank px | ignored px | crops without ink | ink pieces | pieces cut by the edge | blank px within 15 px of ink')
for c, s in (('0B', 31), ('1B', 41)):
    D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); w = SP['cells'][c]; d = f'{root}/ink_{c}'; src = S.sources(D, d, c, w['train']); W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s)
    for arm in ('RP', 'SO'):
        if arm == 'SO': K = M.Ink(d, c, pack, D, A.md5f(split), False); pool = M.pool_of(a2, px, D, TU, W, arm, M.ts(c, s), K)
        else: pool = S.restrict(a2.Pool(D, TU, W), W, S.real_part(a2, D, TU, src, s, 100))
        g = np.random.default_rng([M.ts(c, s), 4242]); v = np.array([crop(y) for _ in range(nb) for y in np.asarray(pool.batch(g)[1])], float); print(f'{c} {arm}: {len(v)} crops  ' + ' | '.join(f'{x:.3f}' for x in np.nanmean(v, 0)), '  ink pieces 0/1/2/3+:', [round(float(np.mean(f)), 2) for f in (v[:, 4] == 0, v[:, 4] == 1, v[:, 4] == 2, v[:, 4] > 2)], flush=True)
