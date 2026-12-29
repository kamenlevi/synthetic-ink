"""version 2 dials: paint = host + wf * SUM_X SUM_k g_X[l] h_X[|k|] X[l+k] (X = F1, F2, M; k = -3..3; h[0] = 1) + wb * d[l]. g per layer, h per band: 3 x 17 + 3 x 3 numbers a side.
Fit to the pooled covariances of gram2.py: power per layer and band, links to 1-4 layers away, products at 1-4 px. Targets = letter against the mean of near and far 1, carried to the near spot.
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; from scipy.optimize import least_squares; import glob
np.set_printoptions(linewidth=200, precision=3, suppress=True); NB = 5; NG = 85; RH = 4.; R0 = np.arange(17)
def load(s): p = [np.load(f) for f in sorted(glob.glob(f'{HERE}/out/G4_{s}_*.npz'))]; return {k: sum(q[k] for q in p) for k in p[0].files}
def T_of(p):
    g, h = p[:NG].reshape(NB, 17), p[NG:].reshape(NB, 3); T = np.zeros((17, 17 * NB + 18)); T[R0, R0] = 1
    for b in range(NB):
        for k in range(-3, 4):
            c = 1. if k == 0 else h[b, abs(k) - 1]
            for l in range(17):
                if 0 <= l + k < 17: T[l, 17 * (b + 1) + l + k] += g[b, l] * c
    return T
def feats(C, A):
    """C (8 bands,17,17), A (4,17,17) -> dict of arrays"""
    d = np.einsum('bll->bl', C); o = dict(pow=.5 * np.log(d)); r = lambda M: np.stack([np.concatenate([[np.nan] * L, [M[l, l - L] / np.sqrt(M[l, l] * M[l - L, l - L]) for l in range(L, 17)]]) for L in (1, 2, 3, 4)]); o['linkF'], o['linkM'] = r(C[0]), r(C[1]); o['acf'] = np.stack([np.diag(a) / d[0] for a in A]); return o
def solve(D, f, lam=.02):
    pick = lambda k: D[k][f] if f in (0, 1) else D[k].sum(0); C, CA = pick('C'), pick('CA'); N, L, H = feats(C[:, :17, :17], CA[:, :17, :17]), feats(pick('L'), pick('LA')), feats(pick('H'), pick('HA')); tg = {k: L[k] - (N[k] + H[k]) / 2 for k in N}
    wt = dict(pow=np.array([3, 3, 1, 1, 1, 1, 1, 1.])[:, None] / .03, linkF=np.array([1, 1.5, 1.5, 1])[:, None] / .012, linkM=np.array([.7, .7, .7, .7])[:, None] / .03, acf=1 / .008 * np.ones((4, 1))); lw = np.where((R0 >= 7) & (R0 <= 13), 1., .6)
    def got(p): T = T_of(p); q = feats(T @ C @ T.T, T @ CA @ T.T); return {k: q[k] - N[k] for k in q}
    def res(p): q = got(p); g = p[:NG].reshape(NB, 17); return np.concatenate([np.nan_to_num((q[k] - tg[k]) * wt[k] * lw).ravel() for k in q] + [np.diff(g, 2, axis=1).ravel() / lam, p[NG:] * RH, np.diff(g, axis=0).ravel() * 1.5, g[:, 0] * 10])
    s = least_squares(res, np.r_[np.full(NG, .1), np.zeros(3 * NB)], method='trf', max_nfev=25); return s.x, tg, got(s.x)
if __name__ == '__main__':
    out = {}
    for s in sys.argv[1]:
        D = load(s); out[s] = {}
        for f in (0, 1, 2):
            p, tg, q = solve(D, f); out[s][str(f) if f < 2 else 'all'] = dict(g=p[:NG].reshape(NB, 17).round(4).tolist(), h=p[NG:].reshape(NB, 3).round(4).tolist())
        r = slice(8, 13); print(s, 'n', D['n'], '\n h (F1, F2, M at 1, 2, 3 layers away)', p[NG:].reshape(NB, 3).round(2).tolist()); [print('  g', n, v) for n, v in zip(('0-1', '1-1.4', '1.4-2', '2-2.8', '2.8-4'), p[:NG].reshape(NB, 17))]
        for k in tg: print('  ', k, 'layers 8-12 target', np.nanmean(tg[k][:, r], 1), '| paint', np.nanmean(q[k][:, r], 1)); print('  ', k, 'layers 13-16 target', np.nanmean(tg[k][:, 13:], 1), '| paint', np.nanmean(q[k][:, 13:], 1))
    json.dump(out, open(f'{HERE}/out/D4g_{sys.argv[1]}.json', 'w'), indent=1)
