""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np; from multiprocessing import Pool
def world(a):
    import rule59 as U; N, G, k, kind, i = a; N = np.array(N); m = len(N); r = np.random.default_rng([6059, int(1000 * G), k, kind == 'shared', i]); fx = r.normal(0, .052, (m, 1)); sh = kind == 'shared'; z = r.normal(0, G, k); D = np.zeros((2, k, m, 3))
    for c in range(2):
        for j in range(k): D[c, j] = (z[j] if sh else r.normal(0, G)) + fx + r.normal(0, .0235, (m, 1)) + r.normal(0, 1, (m, 3)) * .0815 / np.sqrt(np.maximum(N, 1))
    D = D * (N > 0); b = U.Rule(dict(a=D), N, nb=400, seed=i).bound('a'); return [(b['v'] > b[q]) + (b['v'] < -b[q]) for q in ('add', 'addc')] + [b['add'], b['addc']]
if __name__ == '__main__':
    import screen2d as S, rule59 as U; A = S.A; pack, sel, n, p = *sys.argv[1:3], *map(int, sys.argv[3:5]); cg5, px, a2, run = A.frozen(); J = S.real3.sel(sel); E = S.Sel(pack, J); import tempfile; TE = A.units(px, E, E.names, f'{tempfile.mkdtemp()}/u.pkl'); g, b = [], []
    for w in J['windows']:
        u = TE[w]
        if u: t = np.asarray(u['tmed']); g += [J['windows'][w]['comp']] * len(t); b += ((t >= 208.).astype(int) + (t >= 226.)).tolist()
    q, g = np.unique(g, return_inverse=True); _, N = U.table(np.zeros(len(g)), g, np.array(b), len(q)); print('letters', int(N.sum()), 'places', len(N), 'by class', N.sum(0).astype(int).tolist(), flush=True); bar = .025 + 2 * np.sqrt(.025 * .975 / (2 * n))
    with Pool(p) as P:
        for kind in ('own', 'shared'):
            for G in (.055, .033):
                for k in (3, 4, 5): o = np.mean(P.map(world, [(N.tolist(), G, k, kind, i) for i in range(n)], chunksize=20), 0); print(f'run shift {G}, {kind:6s} k {k}: ADD {50 * o[0]:.2f} % {"ok" if o[0] / 2 <= bar else "TOO MANY"} | ADDC {50 * o[1]:.2f} % {"ok" if o[1] / 2 <= bar else "TOO MANY"} | half-width ADD {100 * o[2]:.1f}, ADDC {100 * o[3]:.1f} points', flush=True)
