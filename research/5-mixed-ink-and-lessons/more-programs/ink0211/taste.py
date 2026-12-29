"""lab ink0211 taste.py (the test page): are marks the labeller made in the empty gaps between 0139's lines of writing as bright as its letters? If yes, brightness is the labeller's taste and not a sign of ink.
taste.py count      label maps only, no scan value -> out/TASTE_MARKS.npz
taste.py read       brightness, once -> print"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
H = 'LABS/ink0211'; F = 'LABS/first_painters/'; d = f'{F}/data/cgen5/pack'; at = json.load(open(f'{d}/STORES.json'))['stores']; W = {w['win']: w for w in json.load(open(f'{d}/MANIFEST_V5.json'))['windows']}; C = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']
WIN = sorted(x for x in C['train'] if '_0139_' in x); assert not set(WIN) & set(C['test'])
def tp(w): g, i = at[w]; return np.asarray(np.load(f'{d}/t_{g}.npy', mmap_mode='r')[i]), np.unpackbits(np.load(f'{d}/pap_{g}.npy', mmap_mode='r')[i], axis=-1).astype(bool)[:, :1024]
def runs(b): e = np.diff(np.r_[0, b.astype(int), 0]); return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))
HI, LO = .10, .02
def zones(t):
    """lab fine's linegap.py rule (LEARNED2's lines2.py): the line pattern of one half of the window tells lines (1) and gaps (2) in the OTHER half; only clear ink (>= 128) sets it"""
    mk = t >= 128; n = t.shape[1]; hs = n // 2; k33 = np.ones(33) / 33; Z = np.zeros(t.shape, np.uint8)
    for a, b in ((slice(0, hs - 64), slice(hs + 64, n)), (slice(hs + 64, n), slice(0, hs - 64))):
        p = np.convolve(np.pad(mk[:, a].mean(1), 16, mode='edge'), k33, 'valid'); L = [q for q in runs(p >= HI) if q[1] - q[0] >= 24]
        for q in L: Z[q[0]:q[1], b] = 1
        for (y0, y1), (z0, z1) in zip(L[:-1], L[1:]):
            g = runs(p[y1:z0] <= LO)
            if g and 48 <= z0 - y1 <= 480:
                u, v = max(g, key=lambda r: r[1] - r[0])
                if v - u >= 40: Z[y1 + max(u, 16):min(y1 + v, z0 - 16), b] = 2
    return Z
def marks(t, P, Z, lo=64, amin=200):
    """marks = joined px with t >= lo, 200 px or more; zone of the middle; at least 32 px from the border"""
    n, L, st, ce = cv2.connectedComponentsWithStats(((t >= lo) & P).astype(np.uint8), connectivity=8); o = []
    for c in range(1, n):
        x, y, w, h, a = st[c]
        if a < amin or max(w, h) > 160 or min(x, y) < 32 or x + w > 992 or y + h > 992: continue
        k = L[y:y + h, x:x + w] == c; z = np.bincount(Z[y:y + h, x:x + w][k], minlength=3); o.append((y, x, h, w, a, float(np.median(t[y:y + h, x:x + w][k])), int(z.argmax()) if z.max() > .8 * a else 0))
    return o, L
if __name__ == '__main__' and sys.argv[1] == 'count':
    R = []; zp = np.zeros(3)
    for w in WIN:
        t, P = tp(w); Z = zones(t); zp += np.bincount(Z[P], minlength=3); R += [(w, W[w]['comp'], W[w]['seg'], *m) for m in marks(t, P, Z)[0]]
    R = np.array(R, object); np.savez(f'{H}/out/TASTE_MARKS.npz', **{k: R[:, i].astype(str if i < 3 else float) for i, k in enumerate(('win', 'place', 'seg', 'y', 'x', 'h', 'w', 'area', 't', 'zone'))}); z, tm = R[:, 9].astype(int), R[:, 8].astype(float); print('windows', len(WIN), 'px with zone: unknown, line, gap', (zp / 1e6).round(2).tolist(), 'Mpx')
    for nm, q in (('line', 1), ('gap', 2), ('unknown', 0)): k = z == q; print(f'{nm:8s} marks {k.sum():4d} | places {len(set(R[k, 1]))} | median t by band 64-96 / 96-128 / 128-192 / 192+:', [int((k & (tm >= a) & (tm < b)).sum()) for a, b in ((64, 96), (96, 128), (128, 192), (192, 256))], '| median area', int(np.median(R[k, 7].astype(float))) if k.any() else None)

def contrast(X, k, y, x, free, ring_ok):
    """X (h, w) brightness; k mark shape at (y, x)"""
    a, b = k.shape; Y0, X0 = max(y - 17, 0), max(x - 17, 0); Y1, X1 = min(y + a + 17, 1024), min(x + b + 17, 1024); K = np.zeros((Y1 - Y0, X1 - X0), np.uint8); K[y - Y0:y - Y0 + a, x - X0:x - X0 + b] = k; D = cv2.distanceTransform(1 - K, cv2.DIST_L2, 5); q = (D > 5) & (D <= 16) & ring_ok[Y0:Y1, X0:X1]; m = (K > 0) & free[Y0:Y1, X0:X1]
    if q.sum() < 150 or m.sum() < .9 * k.sum(): return np.nan
    v = X[Y0:Y1, X0:X1]; return float(v[m].mean() - v[q].mean())
def boot(v, u, B=4000):
    k, ix = np.unique(u, return_inverse=True); n = np.bincount(ix); s = np.bincount(ix, v); g = np.random.default_rng(930600); j = g.integers(0, len(k), (B, len(k))); b = s[j].sum(1) / n[j].sum(1); return float(np.quantile(b, .025)), float(np.quantile(b, .975))
def read(plant=0.):
    rg = np.random.default_rng(930610); R, PB, PX = [], [], []
    for w in WIN:
        g, i = at[w]; t, P = tp(w); Z = zones(t); X = np.asarray(np.load(f'{d}/sv_{g}.npy', mmap_mode='r')[i][5:8], np.float32).mean(0); mk, L = marks(t, P, Z); low = P & (t < 64); sat = cv2.integral((~low).astype(np.uint8)); u = (W[w]['comp'], W[w]['seg'])
        for y, x, h, ww, a, tm, z in mk:
            if z == 0: continue
            c = L[y + h // 2, x:x + ww]; ids = L[y:y + h, x:x + ww][t[y:y + h, x:x + ww] >= 64]; k = L[y:y + h, x:x + ww] == np.bincount(ids).argmax(); X_ = X
            if plant and z == 2: X_ = X.copy(); X_[y:y + h, x:x + ww][k] += plant
            v = contrast(X_, k, y, x, P, low)
            if np.isfinite(v): R.append((*u, z, tm, v))
            n = 0
            for _ in range(200):
                yy, xx = int(rg.integers(17, 1007 - h)), int(rg.integers(17, 1007 - ww))
                if (sat[yy + h, xx + ww] - sat[yy, xx + ww] - sat[yy + h, xx] + sat[yy, xx]) > .02 * h * ww: continue
                q = contrast(X, k, yy, xx, low, low)
                if np.isfinite(q): PB.append((*u, z, q)); n += 1
                if n == 4: break
        G = (Z == 2) & P
        if G.sum() > 20000: ok = P.astype(np.float32); loc = X - cv2.GaussianBlur(X * ok, (0, 0), 24) / np.maximum(cv2.GaussianBlur(ok, (0, 0), 24), .05); hi, lo = G & (t >= 48) & (t < 128), G & (t < 24); (hi.sum() > 1000 and lo.sum() > 1000) and PX.append((*u, float(loc[hi].mean() - loc[lo].mean())))
    pl, sg, z, tm, v = (np.array(q) for q in zip(*R)); bz = np.array([q[2] for q in PB]); bv = np.array([q[3] for q in PB]); o = {}
    for nm, k, zz in (('A faint marks in gaps', (z == 2) & (tm < 192), 2), ('B faint marks on lines', (z == 1) & (tm < 192), 1), ('sure marks on lines', (z == 1) & (tm >= 192), 1)):
        x = v[k] - bv[bz == zz].mean(); a, b = boot(x, pl[k]), boot(x, sg[k]); o[nm[0]] = (x.mean(), min(a[0], b[0]), max(a[1], b[1])); print(f'{nm:24s} {k.sum():4d} marks, {len(set(pl[k]))} places, {len(set(sg[k]))} segments | {x.mean():+.2f} grey, places [{a[0]:+.2f}, {a[1]:+.2f}], segments [{b[0]:+.2f}, {b[1]:+.2f}]')
    print('same shapes on px under 64: gaps', bv[bz == 2].mean().round(2), 'lines', bv[bz == 1].mean().round(2), 'spread', bv.std().round(1)); x = np.array([q[2] for q in PX]); a, b = boot(x, np.array([q[0] for q in PX])), boot(x, np.array([q[1] for q in PX])); print(f'px by px in gaps, labeller 48-128 minus under 24: {x.mean():+.2f} grey, places [{a[0]:+.2f}, {a[1]:+.2f}], segments [{b[0]:+.2f}, {b[1]:+.2f}], {len(x)} windows')
    A, B = o['A'], o['B']; print('WORD:', 'THE LABELLER LIKES BRIGHT PAPYRUS' if A[1] > 0 and A[0] >= .5 * B[0] else 'THE BRIGHTNESS GOES WITH WRITING' if A[2] < .5 * B[0] and B[1] > 0 else "CAN'T TELL"); return A[0]
if __name__ == '__main__' and sys.argv[1] == 'read': a = read(); print('--- known answer: +6 planted on gap marks'); b = read(6.); print(f'came back as {b - a:+.2f}')
