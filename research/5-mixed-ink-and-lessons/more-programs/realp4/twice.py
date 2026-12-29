""""""
import sys, json, numpy as np, resource, time; from scipy.spatial import cKDTree; sys.path.insert(0, 'code'); import uniq as U
N = int(sys.argv[1]); t0 = time.time(); L = json.load(open('out/LIST_REAL2.json')); W = L['windows'][:N]; F = np.load('out/FREE_2mm.npz'); J = json.load(open('LABS/p4build/P4_INDEX.json'))['windows']; V = 2.4e-3; P, Nn, I, C, Wi = [], [], [], [], []
by = {}; [by.setdefault(w['p'], []).append((k, w['by'], w['bx'])) for k, w in enumerate(W)]
def mesh(s, r0, r1): a = np.load(f'out/meshn/{s}.npy', mmap_mode='r'); r0, r1 = max(0, r0), min(a.shape[1], r1); b = np.array(a[:, r0:r1], np.float32); return r0, np.where((np.isfinite(b) & (b > 0)).all(0), b, np.nan) * np.float32(V)
for p, ws in by.items():
    s = L['pieces'][p]['seg']; f = F[s]
    for k, y, x in ws:
        a0, a1, c0, c1 = int(y * 12.8), int((y + 1) * 12.8), int(x * 51.2), int((x + 1) * 51.2); r0, a = mesh(s, a0 - 1, a1 + 2)
        a = a[:, :, max(0, c0 - 1):c1 + 1]; n = U.fields(a)[1]; m = np.zeros(a.shape[1:], bool); q = f[a0:a1, c0:c1]; ia, ic = a0 - r0, c0 - max(0, c0 - 1); m[ia:ia + q.shape[0], ic:ic + q.shape[1]] = q[:m.shape[0] - ia, :m.shape[1] - ic]; m &= np.isfinite(a).all(0) & np.isfinite(n).all(0); r, c = np.nonzero(m); P.append(a[:, m].T); Nn.append(n[:, m].T.astype(np.float32)); I.append(np.full(len(r), p)); C.append((c + max(0, c0 - 1)) * .192); Wi.append(np.full(len(r), k))
P, Nn, I, C, Wi = map(np.concatenate, (P, Nn, I, C, Wi)); C = C.astype(np.float32); print(f'{N} windows, {len(P)} points = {len(P) * .768 * .192 / 100:.0f} cm2 of free papyrus on {len(by)} pieces, {time.time() - t0:.0f} s', flush=True)
Q = []
for w in J:
    b = w['level0_box']; r0, a = mesh(w['seg'], int(b['y'][0] // 320) - 1, int(b['y'][1] // 320) + 3); a = a[:, :, max(0, int(b['x'][0] // 80) - 1):int(b['x'][1] // 80) + 2]; Q.append(U.dense(a, -1e9, 1e9))
Q = np.concatenate(Q); o = np.argsort(P[:, 2]); P, Nn, I, C, Wi = (x[o] for x in (P, Nn, I, C, Wi)); T45 = np.zeros(len(P), bool); T75 = T45.copy(); CL = {k: 0 for k in ('45 um, .3 mm beside', '75 um, .3 mm beside', '75 um, 2 mm beside')}; near = np.inf; S = 6.
for lo in np.arange(np.floor(P[:, 2].min() / S) * S, P[:, 2].max(), S):
    a, b = np.searchsorted(P[:, 2], (lo, lo + S)); a2, b2 = np.searchsorted(P[:, 2], (lo - .9, lo + S + .9))
    if a == b: continue
    X, M = P[a:b].astype(float), Nn[a:b]; T = cKDTree(P[a2:b2].astype(float)); d, i = T.query(X, k=48, distance_upper_bound=.55); ok = np.isfinite(d); q = np.where(ok, i, 0) + a2; v = P[q] - X[:, None]; h = np.abs((v * M[:, None]).sum(-1)); lat = np.sqrt(np.maximum(d ** 2 - h ** 2, 0)); other = (I[q] != I[a:b, None]) | (np.abs(C[q] - C[a:b, None]) > 11); g = ok & other & (lat <= .5); T45[a:b] = (g & (h <= .045)).any(1); T75[a:b] = (g & (h <= .075)).any(1)
    k = (Q[:, 2] > lo - 2.2) & (Q[:, 2] < lo + S + 2.2)
    if k.any():
        T = cKDTree(Q[k]); near = min(near, T.query(X, k=1)[0].min())
        for nm, H, l in (('45 um, .3 mm beside', .045, .3), ('75 um, .3 mm beside', .075, .3)): d, i = T.query(X, k=24, distance_upper_bound=np.hypot(H, l)); ok = np.isfinite(d); v = Q[k][np.where(ok, i, 0)] - X[:, None]; h = np.abs((v * M[:, None]).sum(-1)); CL[nm] += int((ok & (h <= H)).any(1).sum())
        for z in np.array_split(np.arange(len(X)), max(1, len(X) // 4000)):
            for j, ii in zip(z, T.query_ball_point(X[z], 2.0)):
                if ii: v = Q[k][ii] - X[j]; CL['75 um, 2 mm beside'] += bool((np.abs(v @ M[j]) <= .075).any())
print(f'TWINS: {T45.mean():.2%} of the points at 45 um, {T75.mean():.2%} at 75 um (both partners counted; the papyrus that is too much is half of that)'); w = np.bincount(Wi, T75, N) / np.maximum(np.bincount(Wi, minlength=N), 1); print('windows with a tenth or more of their points twinned at 75 um:', int((w >= .1).sum()), '; half or more:', int((w >= .5).sum())); print('CLOSED WINDOWS (399): listed points on their sheet:', CL, f'| nearest closed papyrus in any direction {near:.3f} mm'); print(f'{time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
