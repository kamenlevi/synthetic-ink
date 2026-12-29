"""big_p4.py: do Paris 4's very large marks look like its other marks? Clear marks of the bank by size; grey over the bare papyrus of the same window by five depths, and swing of 3 to 7 px there. Raw scan, no reader. Errors by redrawing places. Also how much of made1's laid ink they gave (from RECIPES.json, 49 px disc round every piece's middle, so a little too wide)."""
import sys, json, collections as co, numpy as np, cv2; sys.path.insert(0, 'LABS/million/code'); import food256 as F, mill as M
z = np.load(f'{M.OUT}/BANK_P4A.npz'); V = np.load(f'{M.KIT}/sv_0.npy', mmap_mode='r'); G = [(0, 4), (4, 8), (8, 11), (11, 14), (14, 17)]; wins = z['wins'].astype(str).tolist(); R = json.load(open('DISK/Prizes/MILLION/made1/RECIPES.json')); by = co.defaultdict(list); [by[p[0]].append((p[1], p[2])) for r in R for p in r['pieces']]; rows, laid = [], co.Counter(); edge = [0, 5000, 15000, 30000, 60000, 1e9]
for i, w in enumerate(wins):
    if i % 10 == 0: F.drop(V)
    k = np.unpackbits(z['ink'][i], axis=-1); n, l, st, _ = cv2.connectedComponentsWithStats(k, connectivity=8); c = np.digitize(st[:, 4], edge); c[0] = 0; cl = c[l]
    for y, x in by[w]: b = cl[max(y - 24, 0):y + 25, max(x - 24, 0):x + 25]; [laid.update({int(a): int(m)}) for a, m in zip(*np.unique(b[b > 0], return_counts=True))]
    bare = cv2.resize(z['low'][i], (1024, 1024), interpolation=cv2.INTER_NEAREST) == 255
    if bare.sum() < 5000: continue
    v = np.asarray(V[i])[:, ::1, ::1]; s = []
    for a, b in G: m = v[a:b].astype(np.float32).mean(0); h = np.abs(cv2.GaussianBlur(v[(a + b) // 2].astype(np.float32), (0, 0), 1.) - cv2.GaussianBlur(v[(a + b) // 2].astype(np.float32), (0, 0), 2.5)); s.append((m, h))
    ref = [(m[bare].mean(), h[bare].mean()) for m, h in s]
    for g in range(1, 6):
        q = cl == g
        if q.sum() > 200: rows.append((g, int(z['place'][i].astype(str) in ()) , i, q.sum(), *[m[q].mean() - r[0] for (m, h), r in zip(s, ref)], *[100 * (h[q].mean() / r[1] - 1) for (m, h), r in zip(s, ref)]))
A = np.array(rows, float); g_ = np.random.default_rng(0); pl = np.unique(z['place'], return_inverse=True)[1]; t = sum(laid.values())
for g in range(1, 6):
    q = A[A[:, 0] == g]
    if not len(q): continue
    P = pl[q[:, 2].astype(int)]; u = np.unique(P); w = np.sqrt(q[:, 3]); T = np.array([(w[P == a, None] * q[P == a, 4:]).sum(0) for a in u]); S = np.array([w[P == a].sum() for a in u]); mid = T.sum(0) / S.sum(); b = g_.integers(0, len(u), (1000, len(u))); e = (T[b].sum(1) / S[b].sum(1)[:, None]).std(0)
    print(f'marks {edge[g - 1]:.0f} to {edge[g]:.0f} px: {len(q)} windows, {len(u)} places, share of made1 {laid[g] / t:.1%} | grey', ' '.join(f'{a:+.1f}({c:.1f})' for a, c in zip(mid[:5], e[:5])), '| swing %', ' '.join(f'{a:+.0f}({c:.0f})' for a, c in zip(mid[5:], e[5:])))
