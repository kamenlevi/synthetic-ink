"""dose.py: which share of loosening under the light film measures like real ink of 0139, by lab mark's own rulers (level.py: F, real .68 [.56, .80], greys beneath 1.00 to 1.04; tie.py, greys 4 and 5 px down: A .73 [.55, .94], B .99). 74 bare fields of 'look', no net, no ink label. dose.py lay | say"""
import sys, os, json, time; H_ = 'LABS/'; sys.path[:0] = [f'{H_}/mark', f'{H_}/ownink/made']; import made as MD; import level as V, relief as L, twins as W, couple as CO, tie as TI, numpy as np; OUT = f'{H_}/ownink/made'
ARMS = (('film', 'film', None, 1), ('film + .37', 'both', .37, 1), ('film + .55', 'both', .55, 1), ('film + .74', 'both', .74, 1), ('slide .74', 'slide', .74, 1), ('moved .74', 'moved', .74, 1), ('film + .55, dose 1/3', 'both', .55, 1 / 3), ('film + .55, dose 2/3', 'both', .55, 2 / 3))
def lay(k=0, of=1):
    t = time.time(); o = {}
    for i, d in enumerate(L.full('look')):
        for j, s in enumerate(('tar', 'bar')):
            n = 2 * i + j
            if n % of != k: continue
            X = d[s]['V']; m = L.wide(d) > .5; Y = [X] + [MD.lay(X, m, D, np.random.default_rng([7, n]), kd, share=sh)[0] for _, kd, sh, D in ARMS]; o[f'F{n}'] = np.array([V.table(y, d['m'])[0] for y in Y]); o[f'T{n}'] = np.array([TI.table(y, d['m'])[0] for y in Y])
    np.savez(f'{OUT}/dose_{k}.npz', **o); print('DOSE LAID', k, len(o) // 2, 'fields', round(time.time() - t), 's')
def say():
    import glob; z = {}; [z.update(dict(np.load(f))) for f in glob.glob(f'{OUT}/dose_[0-9].npz')]; n = len(z) // 2; F = np.array([z[f'F{i}'] for i in range(n)]); T = np.array([z[f'T{i}'] for i in range(n)]); un = np.arange(n) // 2; r = np.random.default_rng(8).integers(0, n // 2, (4000, n // 2)); al = np.arange(n // 2); pl = lambda x: np.bincount(un, x, n // 2); c, d = map(pl, V.follow(F[:, 0], CO.WT, CO.S2)); print(n, 'fields; F as the test page (real .68 [.56, .80]) | greys beneath (real 1.00 to 1.04) | A height on greys 4, 5 (real .73 [.55, .94]) | B greys 2, 3 on 4, 5 (real .99)')
    for a, (t, *_) in enumerate(ARMS, 1): p, q = map(pl, V.follow(F[:, a], CO.WT, CO.S2)); G = lambda s: (p[s].sum(-1) / q[s].sum(-1)) / (c[s].sum(-1) / d[s].sum(-1)); R = TI.read(T[:, a], T[:, :1], T[:, 0], un); print(f'  {t:22s} {G(al):.2f} [{np.percentile(G(r), 2.5):.2f}, {np.percentile(G(r), 97.5):.2f}] | {np.sqrt(q.sum() / d.sum()):.2f} | {R[1][0]:.2f} [{R[1][1]:.2f}, {R[1][2]:.2f}] | {R[2][0]:.2f}')
if __name__ == '__main__': lay(*map(int, sys.argv[2:])) if sys.argv[1] == 'lay' else say()
