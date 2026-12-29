"""save HALF.npz again compressed (same arrays, compared), write the list beside it, and count: px in old and added both, joined marks old/new and their equal worth, list read back"""
import numpy as np, os, hashlib, cv2, relist_p4 as A
f = f'{A.H}/HALF.npz'; z = {k: v for k, v in np.load(f).items()}
if os.path.getsize(f) > 5e7:
    g = f'{A.H}/HALF_c.npz'; np.savez_compressed(g, **z); y = np.load(g); assert all(np.array_equal(y[k], z[k], equal_nan=k == 'R') for k in z); os.replace(g, f)
print('HALF.npz', round(os.path.getsize(f) / 1e6), 'MB', hashlib.md5(open(f, 'rb').read()).hexdigest())
R, e, q = z['R'], z['e'], z['q']; m = A.m; B = np.load(f'{A.P}/b1.npy', mmap_mode='r'); old = {}
for c in range(3):
    q_, e_, w_ = m[f'q1_{c}'], m[f'e1_{c}'], m[f'w1_{c}']; [old.setdefault(int(w), []).append(q_[a:b]) for w, a, b in zip(w_, e_[:-1], e_[1:])]  # each array read ONCE (reading it per piece grew to 27 GB, 22 Dec 19:08)
both = tot = part = 0; mo, mn = {}, {}
import resource, sys; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
for i in np.unique(np.r_[R[:, 0].astype(int), list(old)])[:int(sys.argv[1]) if len(sys.argv) > 1 else None]:
    if peak() > 1: sys.exit(f'STOP: {peak():.1f} GB')
    x = np.zeros(1 << 20, bool); [x.__setitem__(p, True) for p in old.get(i, [])]; L = cv2.connectedComponents((np.array(B[i]) == 1).astype(np.uint8), connectivity=8)[1].ravel()
    for p in old.get(i, []): k = (i, int(np.bincount(L[p]).argmax())); mo[k] = mo.get(k, 0) + len(p); mn[k] = mn.get(k, 0) + len(p)
    for j in np.flatnonzero((R[:, 0] == i) & (R[:, 4] == 0) & (R[:, 2] <= 60000)): p = q[e[j]:e[j + 1]]; s = int(x[p].sum()); both += s; part += s > 0; tot += len(p); k = (i, int(np.bincount(L[p]).argmax())); mn[k] = mn.get(k, 0) + len(p)
w = lambda d: sum(d.values()) ** 2 / sum(v * v for v in d.values())
print(f'added px {tot}, of them already in an old piece {both} in {part} pieces | joined marks (counted once a window, windows that overlap not joined): old list {len(mo)} worth by ink {w(mo):.0f}, new list {len(mn)} worth {w(mn):.0f}')
print(f'peak {peak():.2f} GB')
