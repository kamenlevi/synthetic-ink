""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import gram3 as g3, cpaint as P
E = [1., 1.4, 2., 2.8, 4.]
def stack(x, sd, wf, wb):
    ok = x > 0; b = [x] + [P.G(x, s) for s in E]; a = wf[..., None] * ok; return np.concatenate([x] + [a * (b[i] - b[i + 1]) for i in range(5)] + [wb[..., None]], -1)
if __name__ == '__main__':
    side, w0, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = Side(side); st = np.load(f'{HERE}/out/ST_{side}.npz')['o']; n = 103; O = dict(C=np.zeros((2, 8, n, n)), L=np.zeros((2, 8, 17, 17)), CA=np.zeros((2, 4, n, n)), LA=np.zeros((2, 4, 17, 17)), HA=np.zeros((2, 4, 17, 17)), H=np.zeros((2, 8, 17, 17)), n=np.zeros(2)); W, V = (json.load(open(f'{HERE}/out/{k}_{side}.json')) for k in ('WF', 'WB'))
    for i in np.random.default_rng([900030, ord(side)]).permutation(S.n)[w0::nw]:
        A = S.x(i); sd = S.sd[i]; m = core(sd); f = int(S.fit[i]); u = 1 / st[i, 2:4, 1, 6:13].mean(); O['n'][f] += 1; cv = [np.interp(sd, q[str(f)]['px'], q[str(f)]['w']).astype(np.float32) for q in (W, V)]; X = [np.moveaxis(A[k], 0, -1).astype(np.float32) for k in (0, 1, 2)]
        for key, z in (('C', stack(X[1], sd, *cv)), ('L', X[0]), ('H', X[2])):
            B = g3.bands(z)
            for b, q in enumerate(B): v = q[m]; v = v - v.mean(0); O[key][f, b] += u * (v.T @ v) / len(v)
            O[dict(C='CA', L='LA', H='HA')[key]][f] += u * g3.acf(B[0], m)
    np.savez(f'{HERE}/out/G4_{side}_{w0}.npz', **O); print(side, w0, O['n'])
