""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, cv2, region3d as R, edges3d as E
cg, px, a2, run = R.A.frozen(); R.T3.stem3.add(px, a2); R.T3.stem3.full_precision(); torch.set_num_threads(4); Z = json.load(open(sys.argv[2])); n = [x for x in Z['weights'] if '1B' in x][0]; m = px.build_net(a2.NETS[R.T3.NET]); m.load_state_dict(torch.load(f'{sys.argv[1]}/{n}.pt', map_location='cpu')); m.eval(); g = np.random.default_rng(3); v = np.stack([cv2.GaussianBlur(g.normal(0, 1, (448, 384)).astype(np.float32), (0, 0), 2) for _ in range(17)]); v[:, :, 200:] *= 1.6; v = np.clip(120 + 130 * v, 0, 255).astype(np.uint8); st = (120., 35.)
def go(x, s):
    with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(((x.astype(np.float32) - s[0]) / s[1])[None])))[0].float().numpy()
k = np.ones((448, 384), bool); whole = go(v, st); q = R.tiled_numbers(m, go, v, k, st, 256); print('tiles', len(R.tiler(448, 384, 256)), 'layers', len(q), 'largest difference of the scores, tiled with numbers against one usual pass:', float(np.abs(R.tiled_scores(m, go, v, (st, q), 256) - whole).max()))
c = np.zeros((448, 384), int)
for (a, b, y, z), (d, e, x, w) in R.tiler(448, 384, 256): c[y:z, x:w] += 1; assert (y == 0 or y - a >= 64) and (z == 448 or b - z >= 64) and (x == 0 or x - d >= 64) and (w == 384 or e - w >= 64)
for h, w in ((1024, 1024), (1024, 512), (768, 768)):
    o = np.zeros((h, w), int)
    for (a, b, y, z), (d, e, x, u) in R.tiler(h, w): o[y:z, x:u] += 1
    assert (o == 1).all()
print('every px owned once, 64 px of context at every cut:', (c == 1).all())
