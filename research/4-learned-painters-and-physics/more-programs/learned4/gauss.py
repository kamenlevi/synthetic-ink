"""lab learned4 gauss.py: how many letters does it take to learn ink's brightness AND pattern (every mean and every link between px and layers that averages can hold)? Closed form, no training, no reader, one core, about a minute. FILED BEFORE ITS FIRST NUMBER (22 Dec 2026).
A piece = 17 layers x 3 x 3 px (153 numbers) inside the stroke, less the ring 8 to 16 px outside the stroke, layer by layer (that is what a painter sees of the surroundings). From N letters and their far bare spots: one Gaussian for ink, one for bare (each a fifth pulled to their common one). On a letter: mean over its px of log(ink) - log(bare).
  NEW = letters at places never seen, OWN = the teaching letters. Printed: pairs right (letter above its bare spots), NEW and OWN; by heart = OWN - NEW
  the same with the mean only (one common spread): what brightness alone gives
Everything random is redrawn: 12 splits of the places into two thirds and one third, and the N letters. [ ] = middle 95 % of the 12 draws' mean by bootstrap; the draws share letters, so it is too narrow.
"""
import sys, os; H = 'LABS/'; sys.path[:0] = [f'{H}/match/code']; sys.argv = ['x']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, time; T9 = 'DISK/LAB_LEARNED4'; c = slice(16, 112); PX = 160; t0 = time.time()
def feat(x, sd, g):
    """x (3 spots, 17, 96, 96) -> (3, PX, 153)"""
    m = (sd <= -2); m[:1] = m[-1:] = 0; m[:, :1] = m[:, -1:] = 0; m[:14] = m[-14:] = 0; m[:, :14] = m[:, -14:] = 0; q = np.argwhere(m if m.sum() >= 40 else np.pad(sd[1:-1, 1:-1] <= 0, 1)); q = q[g.integers(0, len(q), PX)]; ring = (sd > 8) & (sd <= 16); x = x.astype(np.float32); r = x[:, :, ring if ring.sum() > 50 else sd > 6].mean(2); d = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]); y, z = q[:, 0, None] + d[:, 0], q[:, 1, None] + d[:, 1]; return ((x[:, :, y, z] - r[:, :, None, None]) / 25).transpose(0, 2, 1, 3).reshape(3, PX, 153)
def load(k):
    g = np.random.default_rng(972300)
    if k == 'Paris 4': X, M = np.load(f'{T9}/P4.npy', mmap_mode='r'), np.load(f'{T9}/P4_meta.npz'); I = np.flatnonzero(~M['test']); sd, pl = M['sd'], M['place']; return np.stack([feat(X[i], sd[i].copy(), g) for i in I]), pl[I]
    M = np.load(f'{H}/ink139/big/META.npz'); L, B = (np.load(f'{H}/ink139/big/{n}.npy', mmap_mode='r') for n in ('X_MOVED' if k == '0139 straight' else 'X_LIE', 'X_bare')); return np.stack([feat(np.concatenate([L[i][None], B[i][1:3]])[:, :, c, c], M['sd'][i][c, c].copy(), g) for i in range(len(L))]), M['place'].astype(str)
def moments(F):
    """per spot: mean and second moments over its px; everything after this is a sum of them"""
    return F.mean(2), (np.einsum('nskd,nske->nsde', F, F, optimize=True) / F.shape[2]).astype(np.float32)
def det(A): return 2 * np.log(np.diag(np.linalg.cholesky(A))).sum()
def fit(m, V):
    g = lambda a, v: (a.mean(0), v.mean(0) - np.outer(a.mean(0), a.mean(0))); m1, S1 = g(m[:, 0], V[:, 0].astype(float)); m0, S0 = g(m[:, 1:].reshape(-1, 153), V[:, 1:].reshape(-1, 153, 153).astype(float)); S = (S1 + S0) / 2; o = []
    for A, B in ((.8 * S1 + .2 * S, .8 * S0 + .2 * S), (S, S)): e = 1e-3 * np.eye(153); A, B = A + e, B + e; o.append((np.linalg.inv(A), det(A), np.linalg.inv(B), det(B)))
    return m1, m0, o
def llr(P, m, V):
    """mean over a spot's px of log(ink) - log(bare), from its moments"""
    m1, m0, o = P; W = V.reshape(-1, 153 * 153); f = m.reshape(-1, 153); q = lambda I, u: W @ I.ravel().astype(np.float32) - 2 * f @ (I @ u) + u @ I @ u; return [(.5 * (q(iB, m0) + dB - q(iA, m1) - dA)).reshape(m.shape[:2]) for iA, dA, iB, dB in o]
def pairs(s): d = s[:, :1] - s[:, 1:]; return ((d > 0) + .5 * (d == 0)).mean()
def ci(v): v = np.array(v); g = np.random.default_rng(0); b = v[g.integers(0, len(v), (1000, len(v)))].mean(1); return f'{v.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]'
g = np.random.default_rng(0); F = g.normal(0, 1, (6, 3, 50, 153)).astype(np.float32); F[:, 0] += .3; m, V = moments(F); P = fit(m, V); u = F.reshape(-1, 153).astype(float); A, dA, B, dB = P[2][0]; w = (.5 * ((((u - P[1]) @ B) * (u - P[1])).sum(1) + dB - (((u - P[0]) @ A) * (u - P[0])).sum(1) - dA)).reshape(6, 3, 50).mean(2); print('PASS' if np.abs(w - llr(P, m, V)[0]).max() < 1e-2 * np.abs(w).max() and pairs(w) == 1 else 'FAIL', 'the short cut by moments equals px by px')
for k in ('Paris 4', '0139 straight', '0139 crooked'):
    F, pl = load(k); m, V = moments(F); u = np.unique(pl); print(f'{k}: {len(F)} letters, {len(u)} places ({time.time() - t0:.0f} s)\n     N | places | NEW: all | NEW: brightness only | OWN: all | by heart', flush=True); R = {}
    for s in range(12):
        g = np.random.default_rng([972301, s]); w = g.permutation(u); te = np.isin(pl, w[:len(u) // 3]); tr = np.flatnonzero(~te); tr = g.permutation(tr)
        for N in (15, 30, 60, 120, 240, 480, 9999):
            if N < 9999 and N > .8 * len(tr): continue
            J = tr[:N]; P = fit(m[J], V[J]); a, b = llr(P, m[te], V[te]); o = llr(P, m[J], V[J])[0]; R.setdefault(N, []).append((len(J), len(set(pl[J])), pairs(a), pairs(b), pairs(o)))
    for N, r in R.items(): r = np.array(r); print(f'  {r[:, 0].mean():4.0f} | {r[:, 1].mean():4.0f} | {ci(r[:, 2])} | {ci(r[:, 3])} | {ci(r[:, 4])} | {ci(r[:, 4] - r[:, 2])}', flush=True)
print(f'{time.time() - t0:.0f} s, {time.process_time():.0f} s of processor')
