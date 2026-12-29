"""PLAN_DIAG_0814 D1: stored scores of the magnifying glass (GLASS33_letters.npz), real / painted minus bare papyrus, PER SCROLL. 12 readers trained on real ink (A's, 3D, centred cut). Same mix of classes and the same redraws (places and readers) as glass33.py's boot(). Opens no reader, no voxel. Tuning ground, report-only.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, glass33 as G, a3data as A
z = np.load(sys.argv[1], allow_pickle=True); T = np.load(sys.argv[2], allow_pickle=True); I = T['items']; cols = [str(x) for x in T['cols']] if 'cols' in T.files else None; print('columns', cols, '| items', I.shape, '| keys', T.files); import items3
PK = {f: items3.cg5.Pack(sys.argv[3], f, 'inner') for f in (0, 1)}; cf, cb, cw = (cols.index(x) for x in ('fold', 'bin', 'win')) if cols else (0, 1, 3); sc = np.array([PK[int(r[cf])].w[int(r[cw])]['sample'] for r in I]); b, g = z['b'], z['g']; assert len(b) == len(I) and np.array_equal(b, I[:, cb]), 'another order of letters'
S = {n: z['D1 ' + n] for n in ('REAL', 'PAINTED', 'SCRAMBLED', 'BARE')}; p = lambda v: '%+.3f [%+.3f, %+.3f]' % tuple(G.rg(v))
for s in [None, *sorted(set(sc))]:
    for bn, bs in (('all', (0, 1, 2)), ('faint', (0,)), ('mid', (1,)), ('strong', (2,))):
        ok = np.isin(b, bs) & ((sc == s) if s else True); n, m = int(ok.sum()), len(set(g[ok]))
        if m < 3: print(f'{s or "ALL":12s} {bn:7s} {n} letters on {m} places: too few'); continue
        B = G.boot(b[ok], g[ok], 12); L = {k: G.lev({k: v[:, ok]}, k, B) for k, v in S.items()}; d = np.nanmean((S['REAL'] - S['BARE'])[:, ok], 0); print(f'{s or "ALL":12s} {bn:7s} {n:3d} letters on {m:2d} places: real - bare {p(L["REAL"] - L["BARE"])} | painted - bare {p(L["PAINTED"] - L["BARE"])} | letters above bare {np.mean(d > 0):.2f}')
