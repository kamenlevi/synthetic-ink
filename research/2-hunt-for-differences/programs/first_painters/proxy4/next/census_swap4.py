"""the test rules: WINDOW CENSUS of swap4.py's own draw, plus the memory check that test_swap4.py's head promised but did not do (it only tested the place inside the crop). No training, no reader.
 """
import collections, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, swap4 as X; G, A, T = X.G, X.A, X.T; pack, split, root, c, N = *sys.argv[1:5], int(sys.argv[5]); cg5, px, a2, run = A.frozen(); D, TU, W, src, ink = G.world(pack, px, a2, c, split, root, json.load(open(split)), 1); seed = 5; rec = []; crop0 = ink.crop
def crop(B, i, e): l = sys._getframe(1).f_locals; rec.append((l['s'].w[l['w']], int(l['y']), int(l['x']))); return crop0(B, i, e)
ink.crop = crop; n = px.TR; out = {}
for arm in ('L', 'XL'):
    p = G.pool(arm, a2, px, D, TU, W, seed, ink, src); I, K = {w: np.zeros((px.HW, px.HW), np.uint16) for w in W}, {w: np.zeros((px.HW, px.HW), np.uint16) for w in W}; use = collections.Counter(); keep = []
    for j in range(N):
        if arm == 'L': r = np.random.default_rng([seed, 8484, j // 8, j % 8]); _, l, _, _ = p.one(r); L = [l]
        else: r = np.random.default_rng([seed, 8686, j // 8, j % 8]); _, _, la, lb, _, _ = p.duo(r); L = [la, lb]
        w, y, x = rec[-1]; use[w] += 1
        for l in L: I[w][y:y + n, x:x + n] += l == 1; K[w][y:y + n, x:x + n] += l != 255
        if j % max(N // 400, 1) == 0: keep.append((w, y, x, L[0].copy()))
    au = []; [au.append(G.auc((I[w][y:y + n, x:x + n] / np.maximum(K[w][y:y + n, x:x + n], 1)), l)) for w, y, x, l in keep if (l == 1).any() and (l == 0).any()]; out[arm] = use; print(f"{c} {T.SCROLL[c]} {arm:2s}: {N} {'pairs' if arm == 'XL' else 'crops'}, {len(use)} of {len(set(W))} windows used | a perfect memory of every pixel ranks the labels inside a crop at {np.mean(au):.3f}", flush=True)
miss = sorted(set(W) - set(out['XL'])); both = [w for w in set(W) if out['L'][w]]; print(f"   never used by the swap: {len(miss)} windows, carrying {sum(out['L'][w] for w in miss) / N:.4f} of the usual crops | never used by the usual draw: {len(set(W) - set(out['L']))}"); print('   missing (window: usual crops):', {w: out['L'][w] for w in miss}); rare = [w for w in both if 0 < out['XL'][w] < .2 * out['L'][w]]; print(f"   used by the swap at under a fifth of their usual share: {len(rare)} windows, {sum(out['L'][w] for w in rare) / N:.4f} of the usual crops")
