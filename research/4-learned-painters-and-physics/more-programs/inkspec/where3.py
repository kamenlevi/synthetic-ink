"""where3.py NAME [NAME ..] (lab inkspec, third part of where.py; same places, stored squares, no reader runs; written after the first two parts of OURREADER2_5001).
H  ONE GROUP OF PLAIN CLUES TAKEN OUT AT A TIME (straight line fitted on the window's bare px of two thirds of the blocks, applied to the third): score after less score before, by place. Above 0 = this clue HURTS the reader on these scrolls; below 0 = it helps. Fitting on bare px alone can't know the answer. Bars: 95 % over places; 8 groups are looked at, so one just clear of 0 says little.
K  WHICH INK PX OURREADER LOSES AGAINST RALLP_S: rank correlation, inside each window's letter px, of (Lector's rank less RALLP_S's) with each local map."""
from where import *
GR = {'brightness below the sheet, 11-16': [3, 4, 8, 9], 'brightness of the sheet, 4-10': [1, 2, 6, 7], 'brightness above, 0-3': [0, 5], 'roughness below, 11-16': [13, 14], 'roughness of the sheet, 4-10': [11, 12], 'layers alike, all': [15, 16, 17, 18, 19], 'depth and thickness of the sheet': [20, 21], 'dark spots and holes': [22, 23]}
def go(names):
    W, S = Q.windows(), Q.squares(); M = np.load(f'{O_}/WHERE_CUT.npz')['O']; T = ranks(S3, W, S, None); X = {'RALLP_S': T, **{n: ranks(n, W, S, None) for n in names}}; yy, xx = np.mgrid[:80, :80] // 20; H_, K_ = [], []
    for n, w in enumerate(W):
        q = S[w['win']]; i4, b4 = (Q.cut(w, k, q)[:, ::ST, ::ST] for k in ('ink', 'bare')); m = M[n][:len(q)].transpose(1, 0, 2, 3); bl = np.broadcast_to((yy + 2 * xx) % 3, i4.shape); Z = np.nan_to_num((m - np.nanmean(m[:, b4], 1)[:, None, None, None]) / (np.nanstd(m[:, b4], 1)[:, None, None, None] + 1e-3)).clip(-5, 5); r, kk = [], []
        for nm, x in X.items():
            u = x[n][:, ::ST, ::ST]; f0 = np.isfinite(u); s0 = Q.auc(u, i4 & f0, b4 & f0) if (i4 & f0).sum() >= 40 else np.nan; e = [s0]
            for g in GR.values():
                z = np.concatenate([Z[g], Z[g] ** 2 / 3]); o = np.full(u.shape, np.nan)
                for f in range(3):
                    a = b4 & (bl != f) & f0
                    if a.sum() < 300: continue
                    A = np.c_[z[:, a].T, np.ones(a.sum())]; k = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (u[a] - .5)); o[bl == f] = np.c_[z[:, bl == f].T, np.ones((bl == f).sum())] @ k
                ok = np.isfinite(o) & f0; e.append(Q.auc(u - o, i4 & ok, b4 & ok) - Q.auc(u, i4 & ok, b4 & ok) if (i4 & ok).sum() >= 40 and (b4 & ok).sum() >= 200 else np.nan)
            r.append(e)
            if nm != 'RALLP_S': k = i4 & f0 & np.isfinite(T[n][:, ::ST, ::ST]); d = (u - T[n][:, ::ST, ::ST])[k]; kk.append([np.corrcoef(rankdata(d), rankdata(z[k]))[0, 1] if k.sum() >= 60 and z[k].std() > 1e-3 else np.nan for z in m])
        H_.append(r); K_.append(kk)
    P, A = byplace(H_, W); _, B = byplace(K_, W); sc = np.array([p[0] for p in P]); f = lambda a: '%+.3f +-%.3f' % (np.nanmean(a), Q.half(a[np.isfinite(a)]))
    for s in ('all', '0814', '0343P'):
        k = np.ones(len(P), bool) if s == 'all' else sc == s; print(f'\nH  {s}, {k.sum()} places: score after less before' + ''.join(f'{n:>19s}' for n in X)); [print(f'     {g:36s}' + ''.join(f'{f(A[k, j, 1 + i]):>19s}' for j in range(len(X)))) for i, g in enumerate(GR)]
    print('\nK  letter px where Lector stands lower than RALLP_S (minus) or higher (plus)' + ''.join(f'{n:>19s}' for n in names)); [print(f'     {g:26s}' + ''.join(f'{f(B[:, j, i]):>19s}' for j in range(len(names)))) for i, g in enumerate(F)]; print('THIRD DONE', flush=True)
go(sys.argv[1:])
