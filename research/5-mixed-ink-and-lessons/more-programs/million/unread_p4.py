"""unread_p4.py: does Paris 4's raw label map have places where nothing was ever written (exactly 0 all round), as 0139's has outside its label scan? For each window: share of cells of 16 px with any value above 0; share of papyrus called bare that lies more than 100 px from any value above 0."""
import sys, json, numpy as np, cv2; sys.path.insert(0, 'LABS/million/code'); import food256 as F
K = json.load(open(F.KIT + '/STORES.json'))['stores']; T, P = (np.load(f'{F.KIT}/{k}_0.npy', mmap_mode='r') for k in ('t', 'pap')); r = []; names = sorted(K)
for i, w in enumerate(names):
    if i % 20 == 0: F.drop(T, P); print(i, 'of', len(names), flush=True)
    t = np.array(T[K[w][1]]); p = np.unpackbits(np.array(P[K[w][1]]), axis=-1) > 0; c = (t.reshape(64, 16, 64, 16) > 0).any((1, 3)); far = cv2.distanceTransform((t == 0).astype(np.uint8), cv2.DIST_L2, 5) > 100; b = p & (t < 64); r.append((c.mean(), (far & b).sum() / max(b.sum(), 1), (t > 0).mean(), b.sum()))
r = np.array(r); print('cells with any value, windows 1/5/25/50 %', np.percentile(r[:, 0], [1, 5, 25, 50]).round(3).tolist(), '| px above 0, same', np.percentile(r[:, 2], [1, 5, 25, 50]).round(3).tolist(), f'| bare px over 100 px from any value: {(r[:, 1] * r[:, 3]).sum() / r[:, 3].sum():.2%} of all; windows with over 5 %:', [(names[i], round(float(r[i, 1]), 2)) for i in np.argsort(-r[:, 1])[:8] if r[i, 1] > .05])
