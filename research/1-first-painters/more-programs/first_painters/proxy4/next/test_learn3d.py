""""""
import argparse, json, os, sys, collections; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, learn3d as L; T3, G, A = L.T3, L.G, L.A; pack, split, root, c, s, N = *sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6]); cg5, px, a2, run = A.frozen(); D, TU, W, src, ink = T3.world(argparse.Namespace(pack=pack, split=split, ink=root), px, a2, c, s, json.load(open(split)), True); rec = []; crop0 = ink.crop; n = px.TR
def crop(B, i, e): l = sys._getframe(1).f_locals; rec.append((l['s'].w[l['w']], int(l['y']), int(l['x']), ink.sc[i])); return crop0(B, i, e)
p = L.pool('XS', a2, px, D, TU, W, c, s, src, ink); R = [p.at(k) for k in range(12)]; print(c, 'XS batch', R[0][0].shape, '| labels of a pair opposite', all(((y[j] == 255) == (y[8 + j] == 255)).all() and (y[j][y[j] != 255] + y[8 + j][y[j] != 255] == 1).all() for _, y in R for j in range(8)), '| windows of the cell', len(set(W)))
ink.crop = crop; st = collections.defaultdict(list); ch = []
for arm in ('S', 'XS'):
    p = L.pool(arm, a2, px, D, TU, W, c, s, src, ink); I, K = {w: np.zeros((px.HW, px.HW), np.uint16) for w in W}, {w: np.zeros((px.HW, px.HW), np.uint16) for w in W}; used = collections.Counter(); keep = []
    for j in range(N):
        r = np.random.default_rng([T3.M.ts(c, s), 8686 if arm == 'XS' else 8484, j // 8, j % 8])
        if arm == 'S': v, l, b, _ = p.one(r); Z = [(v, l, b)]
        else: va, vb, la, lb, b, _ = p.duo(r); Z = [(va, la, b), (vb, lb, b)]
        w, y, x, sc = rec[-1]; used[w] += 1
        for v, l, b in Z: I[w][y:y + n, x:x + n] += l == 1; K[w][y:y + n, x:x + n] += l != 255
        if j % max(N // 300, 1) == 0:
            keep.append((w, y, x, Z[0][1].copy()))
            for v, l, b in Z: st[arm, sc].append(float(np.tensordot(ink.q0, v - b, 1)[l == 1].mean())); d = np.abs(v - b).max(0) > 0; ch.append((arm, d[l == 1].mean(), d[l == 0].mean()))
    au = [G.auc(I[w][y:y + n, x:x + n] / np.maximum(K[w][y:y + n, x:x + n], 1), l) for w, y, x, l in keep if (l == 1).any() and (l == 0).any()]; q = np.array([x[1:] for x in ch if x[0] == arm]); print(f"   {arm:2s}: {N} draws, {len(used)} windows used | perfect pixel memory {np.mean(au):.3f} | changed pixels at label ink {q[:, 0].mean():.3f}, at label blank {q[:, 1].mean():.4f} | strength at label ink " + ', '.join(f'{k[1]} {np.mean(v):.3f}' for k, v in sorted(st.items()) if k[0] == arm), flush=True)
