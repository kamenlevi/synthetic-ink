"""
Two Gaussians, moved ink and moved bare papyrus, learned on one half of the places, tested on the other (both ways). Per letter: mean log odds of its px; pairs = letters whose ink scores above their own bare twin. k = only the first k joint patterns, strongest difference first."""
import sys, time; from arms import *
P = int(sys.argv[1]); h = P // 2; t0 = time.time(); S, J = letters(); q = tabs(); AR = ('own', 'own_t', 'far2', 'tile8', 'bend4', 'v9'); PL = {'plus7': 1.07, 'plus15': 1.15}; AR0 = AR; AR = (*AR, *PL); X = {a: [] for a in AR}          # controls: the bare twin with its pattern under 2 px made 7 or 15 % stronger in layers 7-13
def vec(x, k, sc):
    f = (x - cv2.GaussianBlur(x, (0, 0), 2.)) / sc; ys, xs = np.nonzero(k); s = (ys + xs) % 2 == 0; ys, xs = ys[s], xs[s]; return np.concatenate([f[ys + a, xs + b] for a in range(-h, h + 1) for b in range(-h, h + 1)], 1)
for i in J:
    O, k = fakes(S, i, q, AR0); Z_ = O['own_t']; None; N = O['near']; f = N - cv2.GaussianBlur(N, (0, 0), 2.); sc = f[k].std(0) + .3          # every layer in units of its own bare spot
    B_ = Z_ - cv2.GaussianBlur(Z_, (0, 0), 2.); up = np.array([1. if 7 <= l <= 13 else 0. for l in range(17)], np.float32); O.update({a: Z_ + (v - 1) * up * B_ for a, v in PL.items()})
    for a in AR: X[a].append(vec(O[a], k, sc))
print('patches made', f'{time.time() - t0:.0f} s', X['own'][0].shape); tn = S.tune[J]; D = P * P * 17; KS = [k for k in (1, 3, 10, 30, 100, 300) if k < D] + [D]
for TEACH in ('own', 'plus7', 'plus15'):
    res = {}
    for half in (0, 1):
        tr = [j for j in range(len(J)) if tn[j] == (half == 0)]; te = [j for j in range(len(J)) if tn[j] != (half == 0)]; M, C = [], []
        for a in (TEACH, 'own_t'): Z = np.concatenate([X[a][j] for j in tr]); m = Z.mean(0); c = np.cov(Z.T); c += .02 * np.trace(c) / D * np.eye(D); M.append(m); C.append(c)
        W = np.linalg.cholesky(C[1]); Wi = np.linalg.inv(W); lam, U = np.linalg.eigh(Wi @ C[0] @ Wi.T); V = Wi.T @ U; dm = (M[0] - M[1]) @ V; info = .5 * (lam - 1 - np.log(lam) + dm ** 2 / 1); o = np.argsort(-info); lam, V, dm = lam[o], V[:, o], dm[o]
        for a in AR:
            for j in te: z = (X[a][j] - M[1]) @ V; l = -.5 * ((z - dm) ** 2 / lam - z ** 2 + np.log(lam)); res.setdefault(a, {})[j] = np.cumsum(l, 1).mean(0)[[x - 1 for x in KS]]
        print('half', half, 'strongest patterns, variance ink / bare:', np.round(lam[:8], 2), 'total gain a px', round(float(info.sum()), 3))
        TEACH == 'own' and np.savez(f'{ME}/out/SEP_{P}_{half}.npz', lam=lam, V=V.astype(np.float32), dm=dm, M=np.array(M), C1=C[1].astype(np.float32))
    R = {a: np.array([res[a][j] for j in range(len(J))]) for a in AR}; print('taught by', TEACH); print('share of letters above their own bare twin; k =', KS)
    for a in AR:
        if a != 'own_t': print(f'  {a:8s}', ' '.join('%.2f' % v for v in ((R[a] > R['own_t']) + .5 * (R[a] == R['own_t'])).mean(0)))
    print(f'{time.time() - t0:.0f} s')
