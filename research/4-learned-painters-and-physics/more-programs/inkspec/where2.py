"""where2.py NAME [null|plant] (lab inkspec, second part of where.py; same places, same stored squares, no reader runs). Written after OURREADER2_2050r's first page and before any number of OURREADER2_5001.
D  EDGE AGAINST MIDDLE: letter px by distance to the edge of their stroke (0-4, 4-8, 8-14, over 14 px), only strokes at least 32 px wide at their widest, each against the window's bare px; mean over places. A net whose filters are divided by the unrest around them loses the middle of a wide stroke, not its edge (the judge's hint of 14:21).
E  WITHOUT THE PLAIN CLUES: the 24 local maps of where.py taken out of each answer (straight line fitted on the window's bare px alone, 2 of 3 blocks of 80 px; all px scored in the third, turned round), then the score again. What is left isn't brightness, roughness, depth or holes.
F  C and B's main rows by scroll. G  both readers together (mean of ranks).
CONTROLS: null = one start of RALLP_S against the other two; plant = RALLP_S with the middle of wide strokes (over 8 px from the edge) set back to its median: D must show it, and only there."""
import where as H; import sys; from where import *
def go(name, base=S3, L=None):
    W, S = Q.windows(), Q.squares(); M = np.load(f'{O_}/WHERE_CUT.npz')['O']; T = ranks(base, W, S, None); L = ranks(name, W, S, None) if L is None else L(W, S, T); D, E, C, g = [], [], [], np.random.default_rng(23); yy, xx = np.mgrid[:80, :80] // 20
    for n, w in enumerate(W):
        q = S[w['win']]; I, B = (Q.cut(w, k, q) for k in ('ink', 'bare')); ink = w['mask']('ink'); d = cv2.distanceTransform(np.pad(ink, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; nl, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8); top = np.zeros(nl); np.maximum.at(top, lab.ravel(), d.ravel()); top[0] = 0; wide = (2 * top)[lab]; c = lambda a: np.stack([a[y:y + N, x:x + N] for y, x in q]); d, wide = c(d), c(wide); r = []
        for X in (L, T): r.append([Q.auc(X[n], k, B) if (k := I & (wide >= 32) & (d > a) & (d <= b)).sum() >= 200 else np.nan for a, b in ((0, 4), (4, 8), (8, 14), (14, 999))] + [Q.auc(X[n], k, B) if (k := I & (wide >= a) & (wide < b)).sum() >= 200 else np.nan for a, b in ((0, 32), (32, 48), (48, 72), (72, 9999))])
        D.append(r); m = M[n][:len(q)].transpose(1, 0, 2, 3); i4, b4 = I[:, ::ST, ::ST], B[:, ::ST, ::ST]; bl = np.broadcast_to((yy + 2 * xx) % 3, i4.shape) + 0; e = []
        Z = np.nan_to_num((m - np.nanmean(m[:, b4], 1)[:, None, None, None]) / (np.nanstd(m[:, b4], 1)[:, None, None, None] + 1e-3)).clip(-5, 5); Z = np.concatenate([Z, Z ** 2 / 3])
        for X in (L, T):
            u = X[n][:, ::ST, ::ST]; o = np.full(u.shape, np.nan)
            for f in range(3):
                a = b4 & (bl != f) & np.isfinite(u); t = bl == f
                if a.sum() < 300: continue
                A_ = np.c_[Z[:, a].T, np.ones(a.sum())]; k = np.linalg.solve(A_.T @ A_ + 10 * np.eye(A_.shape[1]), A_.T @ (u[a] - .5)); o[t] = np.c_[Z[:, t].T, np.ones(t.sum())] @ k
            ok = np.isfinite(o) & np.isfinite(u); ii, bb = i4 & ok, b4 & ok; e += [Q.auc(z, ii, bb) if ii.sum() >= 40 and bb.sum() >= 200 else np.nan for z in (u, u - .5 - o, o)]
        s = (L[n] + T[n]) / 2; E.append(e + [Q.auc(s, I, B)])
    P, D = byplace(D, W); _, E = byplace(E, W); sc = np.array([p[0] for p in P]); f = lambda a: '%6.3f +-%5.3f (%2d)' % (np.nanmean(a), Q.half(a[np.isfinite(a)]), np.isfinite(a).sum()) if np.isfinite(a).sum() > 2 else '      -          '
    print(f'\n==== {name}: second part, 57 places (places that have such px in brackets)')
    for s in ('all', '0814', '0343P', '0500P2'):
        k = np.ones(len(P), bool) if s == 'all' else sc == s; print(f'  {s}')
        for t, a in (('D  strokes 32 px and wider, px by distance to the edge', ('0-4 px', '4-8 px', '8-14 px', 'over 14')), ('   strokes by widest place', ('under 32', '32-48', '48-72', 'over 72'))):
            print('   ', t); j0 = 0 if t[0] == 'D' else 4; [print(f'       {n_:9s} {f(D[k, 0, j0 + j])} | RALLP_S {f(D[k, 1, j0 + j])} | gap {f(D[k, 0, j0 + j] - D[k, 1, j0 + j])}') for j, n_ in enumerate(a)]
        x = D[k]; mid = lambda r: (x[:, r, 2] - x[:, r, 0]); print(f'       middle (8-14) less edge (0-4), same places: {f(mid(0))} | RALLP_S {f(mid(1))} | difference {f(mid(0) - mid(1))}')
        print(f'    E  score {f(E[k, 0])} | RALLP_S {f(E[k, 3])}\n       plain clues taken out {f(E[k, 1])} | {f(E[k, 4])}\n       the plain clues alone, as this reader uses them {f(E[k, 2])} | {f(E[k, 5])}\n    G  both together {f(E[k, 6])}')
    np.savez(f'{O_}/WHERE2_{name}.npz', D=D, E=E, sc=sc); print('SECOND DONE', flush=True)
def hollow(W, S, T):
    o = []
    for n, w in enumerate(W): d = cv2.distanceTransform(np.pad(w['mask']('ink'), 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; k = np.stack([d[y:y + N, x:x + N] for y, x in S[w['win']]]) > 8; t = T[n].copy(); t[k] = .5; o.append(t)
    return o
if __name__ == '__main__': a = sys.argv[1]; go('S_511', ('S_512', 'S_513')) if a == 'null' else go('HOLLOW', L=hollow) if a == 'plant' else go(a)
