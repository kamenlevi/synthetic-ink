"""
Every surface point stands for its own patch (.77 x .19 mm, area from the mesh itself). Pieces are taken in ORDER; a point is a REPEAT if an earlier piece has the same sheet there: a point of it within .3 mm whose offset across the sheet is under TAU = 45 um (next wraps lie 110 um or more away). CLOSED: the same test against lab p4build's 399 windows, out to 75 um (8 voxels, the painter lab's distance for REAL1); NEXT = the sheet directly in front of or behind one of them (75 to 170 um). Rows are filled in to .19 mm between the fetched ones (along the scroll's height, where the sheet is straight).
-> out/uniq/slab_K.npz: piece index, row, column, area (cm2), repeat, closed, next"""
import sys, os, json, numpy as np; from scipy.spatial import cKDTree
V, TAU, TAUC, NEXT, LAT, SLAB = 2.4e-3, .045, .075, .170, .30, 8.                                          # mm
def order(S): f = lambda s: 0 if s[:8] == '20260623' and 'jordi' not in s and MRG[s] else 1 if s[:8] == '20260701' else 2 if s[:8] == '20260623' else 3; return sorted(S, key=lambda s: (f(s), s))
def fields(a):
    """a (3, rows, cols) in mm, nan where empty -> area per point cm2, unit normal"""
    dr = np.full_like(a, np.nan); dc = np.full_like(a, np.nan); dr[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2; dr[:, 0], dr[:, -1] = a[:, 1] - a[:, 0], a[:, -1] - a[:, -2]; dc[:, :, 1:-1] = (a[:, :, 2:] - a[:, :, :-2]) / 2; one = a[:, 1:] - a[:, :-1]
    f = np.full_like(a, np.nan); f[:, :-1] = one; f[:, 1:] = np.where(np.isfinite(f[:, 1:]), f[:, 1:], one); dr = np.where(np.isfinite(dr), dr, f); n = np.cross(dr, dc, axis=0); m = np.sqrt((n ** 2).sum(0)); return m / 100, n / np.maximum(m, 1e-9)
def load(s):
    z = np.load(f'out/mesh/{s}.npz'); a = z['xyz'].astype(np.float32); a = np.where((np.isfinite(a) & (a > 0)).all(0), a, np.nan) * V; return a, int(z['H']), int(z['W'])
def dense(a, lo, hi, keep=None):
    """rows filled in four times, points with z in [lo, hi)"""
    o = []
    for f in (0, .25, .5, .75):
        b = a[:, :-1] * (1 - f) + a[:, 1:] * f
        if keep is not None: b = np.where(keep[:-1] & keep[1:], b, np.nan)
        z = b[2]; k = (z >= lo) & (z < hi); o.append(b[:, k].T)
    return np.concatenate(o)
def across(T, P, N, lim, k=12):
    """smallest offset across the sheet to a point of tree T within lateral LAT and offset lim; inf if none"""
    if T is None or not len(P): return np.full(len(P), np.inf)
    d, i = T.query(P, k=min(k, T.n), distance_upper_bound=np.hypot(LAT, lim), workers=1); ok = np.isfinite(d); q = np.where(ok, i, 0); v = T.data[q] - P[:, None]; h = np.abs((v * N[:, None]).sum(-1)); lat = np.sqrt(np.maximum(d ** 2 - h ** 2, 0)); return np.where(ok & (lat <= LAT) & (h <= lim), h, np.inf).min(1)
def cut(s, lo, hi):
    """the rows of piece s that touch [lo, hi) mm, two spare rows on both sides -> first row, a (mm, nan where empty)"""
    a = np.load(f'out/meshn/{s}.npy', mmap_mode='r'); z0, z1 = ROWZ[s]; r = np.nonzero((z1 >= lo) & (z0 < hi))[0]
    if not len(r): return 0, None
    r0, r1 = max(0, r[0] - 2), min(a.shape[1], r[-1] + 3); b = np.array(a[:, r0:r1]); return int(r0), np.where((np.isfinite(b) & (b > 0)).all(0), b, np.nan) * np.float32(V)
def slab_small(k, S, C, SUB=8):
    os.makedirs('out/part', exist_ok=True); O = []
    for j in range(SUB):
        f = f'out/part/{k}_{j}.npy'
        if not os.path.exists(f): z = slab_thin(k + j / SUB, k + (j + 1) / SUB, S, C); np.save(f + '.tmp.npy', z); os.replace(f + '.tmp.npy', f)
        O.append(np.load(f))
    return np.concatenate(O)
def slab_thin(k, k1, S, C):
    """slab() on the rows it needs; same answer (checked against the slabs made with everything loaded)"""
    lo, hi = k * SLAB, k1 * SLAB; A, F, K, R, Q = {}, {}, {}, {}, []
    for s in S:
        r, a = cut(s, lo - 1.2, hi + 1.2)
        if a is None or a.shape[1] < 2: a, r = np.full((3, 2, C[s].shape[1] if s in C else 4), np.nan, np.float32), 0
        A[s], R[s] = a, r; f = fields(a); F[s] = f[0].astype(np.float32), f[1].astype(np.float32)
        if s in C: K[s] = C[s][r:r + a.shape[1]] if a.shape[1] > 2 or r else C[s][:2]
    Z = slab(k, S, A, F, K, hi); Z[:, 1] += np.array([R[s] for s in S], np.float32)[Z[:, 0].astype(int)]; return Z
def slab(k, S, A, F, C, hi=None):
    lo = k * SLAB; hi = (k + 1) * SLAB if hi is None else hi; m = .6; O = []; big = None; ct = [dense(A[s], lo - m, hi + m, K) for s, K in C.items()]; ct = np.concatenate(ct) if ct else np.zeros((0, 3)); ct = cKDTree(ct) if len(ct) else None; pts = []; grp = -1; last = []
    for i, s in enumerate(S):
        g = GROUP[i]
        if g != grp: big = cKDTree(np.concatenate(pts)) if pts and sum(map(len, pts)) else None; last = []; grp = g          # everything of the earlier groups in one tree
        a = A[s]; z = a[2]; w = np.isfinite(F[s][0]) & (z >= lo) & (z < hi); r, c = np.nonzero(w); P = a[:, w].T; N = F[s][1][:, w].T
        h = across(big, P, N, TAU)
        for t in last if g == 3 or g == 2 else last[-2:]: h = np.minimum(h, across(t, P, N, TAU))
        q = across(ct, P, N, NEXT, 40); O.append(np.c_[np.full(len(r), i), r, c, F[s][0][w], h <= TAU, q <= TAUC, (q > TAUC) & (q <= NEXT)].astype(np.float32)); d = dense(a, lo - m, hi + m); pts.append(d); last.append(cKDTree(d) if len(d) else None)
    return np.concatenate(O)
def closed_masks(A, HW):
    J = json.load(open('LABS/p4build/P4_INDEX.json')); K = {}
    for w in J['windows']:
        s = w['seg']; b = w['level0_box']; K.setdefault(s, np.zeros(A[s].shape[1:], bool)); y, x = [np.array(b[q]) / 20 for q in 'yx']; r, c = np.arange(A[s].shape[1]) * 16 + 8, np.arange(A[s].shape[2]) * 4 + 2; K[s] |= ((r >= y[0] - 8) & (r <= y[1] + 8))[:, None] & ((c >= x[0] - 2) & (c <= x[1] + 2))[None]
    return K
if __name__ == '__main__':
    if sys.argv[1] == 'selftest':
        # two spiral sheets 130 um apart; piece b repeats the right half of a, 10 um off; piece c is the next wrap; closed = a's upper rows
        rows = np.arange(40) * .768; th = np.arange(2000) * .192 / 8; mk = lambda R, t0: np.stack([(R * np.cos(th + t0))[None].repeat(40, 0) + 40, (R * np.sin(th + t0))[None].repeat(40, 0) + 40, rows[:, None].repeat(2000, 1) + 1]).astype(np.float32); T2 = 1000 * .192 / 8
        a, b, c = mk(8., 0)[:, :, :1000], mk(8.01, T2 / 2)[:, :, :1000], mk(8.13, 0)[:, :, :1000]; th0 = 1000 * .192 / 8; S = ['a', 'b', 'c']; GROUP = [0, 0, 0]; A = dict(a=a, b=b, c=c); F = {s: fields(v) for s, v in A.items()}; k0 = np.zeros((40, 1000), bool); k0[:20] = True; Z = np.concatenate([slab(k, S, A, F, {'a': k0}) for k in range(5)]); g = lambda i, j: Z[Z[:, 0] == i, j].mean(); full = 2 * np.pi / (th0)
        tr = np.abs(((np.arange(1000) * .024 + T2 / 2)) % (2 * np.pi)); print('area a cm2', Z[Z[:, 0] == 0, 3].sum(), 'true', 1000 * .192 * 40 * .768 / 100); print('repeat: a', g(0, 4), 'b', g(1, 4), 'c', g(2, 4)); print('closed: a', g(0, 5), 'b', g(1, 5), 'c', g(2, 5), 'next: c', g(2, 6)); ok = abs(Z[Z[:, 0] == 0, 3].sum() / 58.98 - 1) < .02 and g(0, 4) == 0 and g(1, 4) > .97 and g(2, 4) == 0 and abs(g(0, 5) - .5) < .03 and abs(g(1, 5) - .5) < .04 and g(2, 5) == 0 and abs(g(2, 6) - .5) < .04; print('SELFTEST', 'PASS' if ok else 'FAIL'); sys.exit(not ok)
    p, of = int(sys.argv[1]), int(sys.argv[2]); L = json.load(open('out/LIST_P4.json')); MRG = {s: any('mrg20736' in k for k, _ in v['ink']) for s, v in L.items()}; S = order(L); g = lambda s: 0 if s[:8] == '20260623' and 'jordi' not in s and MRG[s] else 1 if s[:8] == '20260701' else 2 if s[:8] == '20260623' else 3; GROUP = [g(s) for s in S]; os.makedirs('out/meshn', exist_ok=True); ROWZ, SH = {}, {}
    for s in S:
        q = f'out/meshn/{s}.npy'
        if not os.path.exists(q):
            with np.load(f'out/mesh/{s}.npz') as z: x = z['xyz'].astype(np.float32); np.save(f'{q}.{p}.tmp.npy', x); os.replace(f'{q}.{p}.tmp.npy', q)
        x = np.load(q, mmap_mode='r'); SH[s] = x.shape; z = np.array(x[2]) * V; z = np.where(np.isfinite(z) & (z > 0), z, np.nan); ok = np.isfinite(z).any(1); ROWZ[s] = np.where(ok, np.nanmin(np.where(np.isfinite(z), z, np.inf), 1), np.inf), np.where(ok, np.nanmax(np.where(np.isfinite(z), z, -np.inf), 1), -np.inf); del x
    C = closed_masks({s: np.broadcast_to(np.float32(0), v) for s, v in SH.items()}, None); os.makedirs('out/uniq', exist_ok=True); json.dump(dict(order=S, group=GROUP), open('out/ORDER.json', 'w')); import time, resource; t = time.time(); top = int(max(v[1].max() for v in ROWZ.values()) // SLAB) + 1
    for k in ([int(q) for q in sys.argv[3].split(',')] if len(sys.argv) > 3 else range(p, top, of)):
        q = f'out/uniq/slab_{k}.npy'; old = np.load(q) if os.path.exists(q) else None
        if old is not None and k not in (2, 5): continue
        Z = slab_small(k, S, C); so = lambda q: q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]; old, Z = None if old is None else so(old), so(Z); print(k, len(Z), round(time.time() - t), 's', 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), '' if old is None else f'same as before: {np.array_equal(old, Z)} {len(old)} cells, differing {[(float((old[:, j] != Z[:, j]).mean()) if len(old) == len(Z) else None) for j in range(7)]}', flush=True); np.save(q, Z) if old is None else None
