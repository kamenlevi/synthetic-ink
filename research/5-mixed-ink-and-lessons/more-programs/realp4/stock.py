"""
Each mesh cell (.77 x .19 mm) is FREE if it isn't a repeat of an earlier piece, not closed (75 um through the sheet), and farther than MARGIN from every closed cell on its own canvas. Windows are 1,024 px of 9.362 um, edge to edge, as in REAL1. Writes out/FREE_<margin>.npz (one mask a piece) and prints the sums."""
import sys, os, json, glob, numpy as np; from scipy.ndimage import distance_transform_edt as edt
WCM = (1024 * 9.362e-4) ** 2                                     # one full window, cm2
def grids():
    J = json.load(open('out/ORDER.json')); S = J['order']; G = {}
    for i, s in enumerate(S):
        with np.load(f'out/mesh/{s}.npz') as z: sh = z['xyz'].shape[1:]
        G[s] = [np.zeros(sh, np.float32)] + [np.zeros(sh, np.uint8) for _ in range(3)]                   # area, repeat, closed, next
    for f in sorted(glob.glob('out/uniq/slab_*.npy')):
        Z = np.load(f, mmap_mode='r')
        for i in np.unique(Z[:, 0]).astype(int): q = Z[Z[:, 0] == i]; r, c = q[:, 1].astype(int), q[:, 2].astype(int); [G[S[i]][k].__setitem__((r, c), q[:, 3 + k]) for k in range(4)]
    return S, J['group'], G
def free(g, mm, nxt=False):
    c = (g[2] > 0) | ((g[3] > 0) if nxt else False); far = edt(~c, sampling=(.768, .192)) > mm if c.any() else np.ones(c.shape, bool); return (g[0] > 0) & (g[1] == 0) & far
def opened(g, mm):
    """may be shown at all: farther than MARGIN from closed papyrus (repeats of other pieces stay visible)"""
    c = g[2] > 0; return edt(~c, sampling=(.768, .192)) > mm if c.any() else np.ones(c.shape, bool)
def windows(sh):
    """cell -> window number along rows and columns: cell centre in level-0 px, x 2.4 / 9.362 / 1024"""
    f = lambda n, st: ((np.arange(n) * st + st / 2) * 20 * 2.4 / 9.362 // 1024).astype(int); return f(sh[0], 16), f(sh[1], 4)
def per_window(v, sh): r, c = windows(sh); o = np.zeros((r[-1] + 1, c[-1] + 1)); np.add.at(o, (r[:, None].repeat(sh[1], 1), c[None].repeat(sh[0], 0)), v); return o
def area():
    S, grp, G = grids(); nm = ['23 June, both maps', '1 July, tall, one map', '23 June, one map or copies', 'older and small']; T = {}; tot = lambda f: [sum(f(G[s]) for s, k in zip(S, grp) if k == q) for q in range(4)]; J = {}
    A = tot(lambda g: g[0].sum()); print('all area on the meshes', [round(a) for a in A], round(sum(A)), 'cm2'); B = tot(lambda g: g[0][g[1] == 0].sum()); print('counted once        ', [round(a) for a in B], round(sum(B)), 'cm2 =', round(sum(B) / WCM), 'full windows'); C = tot(lambda g: g[0][(g[1] == 0) & (g[2] > 0)].sum()); print('of it closed papyrus', [round(a, 1) for a in C], round(sum(C)), 'cm2')
    for mm in (0., 1.2, 2., 5.):
        for nx in (False, True):
            D = tot(lambda g: g[0][free(g, mm, nx)].sum()); print(f'free, margin {mm} mm' + (', sheets in front and behind closed too' if nx else ''), [round(a) for a in D], round(sum(D)), 'cm2 =', round(sum(D) / WCM), 'full windows'); J[f'{mm}_{nx}'] = [D, sum(D) / WCM]
    np.savez_compressed('out/FREE_2mm.npz', **{s: free(G[s], 2.) for s in S}); np.savez_compressed('out/OPEN_2mm.npz', **{s: opened(G[s], 2.) for s in S}); np.savez_compressed('out/AREA.npz', **{s: G[s][0].astype(np.float16) for s in S}); Wn = {}
    for s, k in zip(S, grp): a = per_window(np.where(free(G[s], 2.), G[s][0], 0), G[s][0].shape) / WCM; Wn[s] = a.round(3).tolist()
    h = np.concatenate([np.ravel(a) for a in Wn.values()]); print('windows with half or more of their area free:', int((h >= .5).sum()), '| over a tenth:', int((h >= .1).sum())); json.dump(dict(order=S, group=grp, once=B, all=A, closed=C, free=J, windows=Wn), open('out/STOCK_AREA.json', 'w'), default=float)
if __name__ == '__main__': area(); import resource; print('peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
