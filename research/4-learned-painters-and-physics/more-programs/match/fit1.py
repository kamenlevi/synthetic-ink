"""version 1: solve gF, gM, d per layer so that the painted near spots hit real's mean per layer (core). Each half of a side's places gets the dials of the OTHER half; dials_all = the whole side.
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as P
side = sys.argv[1]; S = Side(side); o = np.load(f'{HERE}/out/ST_{side}.npz')['o']; core_ = [core(S.sd[i]) for i in range(S.n)]
def stat(y, m): g2, g4 = P.G(y, 2.), P.G(y, 4.); return y[m].mean(0), ((y - g2)[m] ** 2).mean(0), ((g2 - g4)[m] ** 2).mean(0)
def solve(sel, n=160, it=5):
    T = np.stack([(o[sel, 0, 0] - o[sel, 1, 0]).mean(0), .5 * np.log(o[sel, 0, 1] / o[sel, 1, 1]).mean(0), .5 * np.log(o[sel, 0, 2] / o[sel, 1, 2]).mean(0)]); I = np.random.default_rng(900010).permutation(np.flatnonzero(sel))[:n]
    C = [(P.parts(S.x(i)[1]), P.weight(S.sd[i]), core_[i], o[i, 1]) for i in I]; D = dict(d=T[0] * 1.2, gF=np.maximum(T[1], 0) * 1.3, gM=np.maximum(T[2], 0) * 1.3)
    for k in range(it):
        A = []
        for (x, F, M), w, m, n0 in C: a = stat(P.view(x, F, M, w, D), m); A.append([a[0] - n0[0], .5 * np.log(a[1] / n0[1]), .5 * np.log(a[2] / n0[2])])
        E = T - np.mean(A, 0); print(side, 'step', k, 'largest miss: grey %.3f, FINE %.4f, MID %.4f' % tuple(abs(E).max(1)), flush=True); D = dict(d=D['d'] + 1.25 * E[0], gF=D['gF'] + 1.4 * E[1], gM=D['gM'] + 1.2 * E[2])
    return {k: [round(float(v), 4) for v in q] for k, q in D.items()}
R = dict(fit=solve(S.fit), test=solve(~S.fit), all=solve(np.ones(S.n, bool))); json.dump(R, open(f'{HERE}/out/D1_{side}.json', 'w'), indent=1)
X = np.stack([P.paint(S.x(i)[1], S.sd[i], R['test' if S.fit[i] else 'fit']) for i in range(S.n)]); np.savez(f'{HERE}/out/P1_{side}.npz', idx=np.arange(S.n), X=X); print(side, 'painted', S.n); [print(k, R['all'][k]) for k in R['all']]
