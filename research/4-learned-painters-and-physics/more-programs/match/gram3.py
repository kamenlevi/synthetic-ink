"""gram3 = gram2 with ALL letters and each side's and fold's own detail curve (WF_<side>.json). Pooled covariance of everything a linear paint can use, on the near spots, with a chosen edge curve for detail. Stack of 69 maps per letter: host x (17), wf*F1 (17), wf*F2 (17), wf*M (17), wb (1). For each of FINE, MID and the 8 narrow bands: 69 x 69 covariance in the core (letters weighted by 1 / far FINE power, as in excess.py); plus FINE products at 1-4 px. Any paint y = T stack then has covariance T C T'.
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as P
WF = None; SG = [.7, 1., 1.4, 2., 2.8, 4.]
def wf(sd): return np.interp(sd, WF['px'], WF['w']).astype(np.float32)
def bands(x): g = [x] + [P.G(x, s) for s in SG]; return [x - g[4], g[4] - g[6]] + [g[i] - g[i + 1] for i in range(6)]
def stack(x, sd):
    ok = x > 0; g1, g2, g4 = P.G(x, 1.), P.G(x, 2.), P.G(x, 4.); a = wf(sd)[..., None] * ok; return np.concatenate([x, a * (x - g1), a * (g1 - g2), a * (g2 - g4), P.weight(sd)[..., None]], -1)
def acf(f, m):
    o = []
    for L in (1, 2, 3, 4):
        for ax in (0, 1): a = [slice(None)] * 2; b = [slice(None)] * 2; a[ax] = slice(L, None); b[ax] = slice(None, -L); k = m[tuple(a)] & m[tuple(b)]; p, q = f[tuple(a)][k], f[tuple(b)][k]; o.append((p.T @ q + q.T @ p) / (2 * max(len(p), 1)))
    return np.stack([(o[2 * i] + o[2 * i + 1]) / 2 for i in range(4)])
if __name__ == '__main__':
    side, w0, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = Side(side); st = np.load(f'{HERE}/out/ST_{side}.npz')['o']; O = dict(C=np.zeros((2, 8, 69, 69)), L=np.zeros((2, 8, 17, 17)), CA=np.zeros((2, 4, 69, 69)), LA=np.zeros((2, 4, 17, 17)), HA=np.zeros((2, 4, 17, 17)), H=np.zeros((2, 8, 17, 17)), n=np.zeros(2))
    WA = json.load(open(f'{HERE}/out/WF_{side}.json'))
    for i in np.random.default_rng([900030, ord(side)]).permutation(S.n)[w0::nw]:
        A = S.x(i); m = core(S.sd[i]); f = int(S.fit[i]); WF = WA[str(f)]; u = 1 / st[i, 2:4, 1, 6:13].mean(); O['n'][f] += 1
        for key, z in (('C', stack(np.moveaxis(A[1], 0, -1).astype(np.float32), S.sd[i])), ('L', np.moveaxis(A[0], 0, -1).astype(np.float32)), ('H', np.moveaxis(A[2], 0, -1).astype(np.float32))):
            B = bands(z)
            for b, q in enumerate(B): v = q[m]; v = v - v.mean(0); O[key][f, b] += u * (v.T @ v) / len(v)
            O[dict(C='CA', L='LA', H='HA')[key]][f] += u * acf(B[0], m)
    np.savez(f'{HERE}/out/G3_{side}_{w0}.npz', **O); print(side, w0, O['n'])
