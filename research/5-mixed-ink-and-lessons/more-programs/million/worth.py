"""worth.py FOLDER: from RECIPES.json and the kit's labels alone. How often is each real mark's ink laid (Kish: equal marks), how alike are two rows, how much of a row's ink comes from its biggest donor mark; and the same after the first 1/4, 1/2 and all rows. A mark = one connected clear ink mark of the bank."""
import sys, json, numpy as np, cv2, collections as co; sys.path.insert(0, 'LABS/million/code'); import mill as M
d = sys.argv[1]; R = json.load(open(f'{d}/RECIPES.json')); z = np.load(f'{M.OUT}/BANK_P4A.npz'); ix = {w: i for i, w in enumerate(z['wins'].astype(str))}; by = co.defaultdict(list)
for k, r in enumerate(R):
    for p in r['pieces']: by[p[0]].append((k, p[1], p[2]))
use = co.defaultdict(lambda: np.zeros(len(R), np.int32)); size = {}
for w, L in by.items():
    n, l, st, _ = cv2.connectedComponentsWithStats(np.unpackbits(z['ink'][ix[w]], axis=-1), connectivity=8); [size.__setitem__((w, i), int(st[i][4])) for i in range(1, n)]
    for k, y, x in L:
        b = l[y - 24:y + 25, x - 24:x + 25][M.DISK]; v, c = np.unique(b[b > 0], return_counts=True)
        for i, m in zip(v, c): use[(w, int(i))][k] += m
A = np.array(list(use.values())); K = lambda a: a.sum() ** 2 / (a.astype(float) ** 2).sum(); n = len(R); q = A.sum(0); top = A.max(0) / np.maximum(q, 1); print(len(A), 'real marks give ink; equal marks (Kish) after', {k: round(K(A[:, :k].sum(1))) for k in (n // 4, n // 2, n)}, '| marks a row, middle', int(np.median((A > 0).sum(0))), '| biggest donor mark gives', f'{np.median(top):.0%} of a row\'s ink in the middle, {np.quantile(top, .95):.0%} at the 95 % point')
F = A / np.maximum(q, 1); S = F.T @ F; D = np.diag(S).copy(); C = S / np.sqrt(D[:, None] * D[None]); C[np.diag_indices(n)] = 0; print('likeness of donors between two rows (0 none shared, 1 the same): mean', round(float(C.sum() / (n * (n - 1))), 4), 'the nearest other row, middle', round(float(np.median(C.max(1))), 2))
