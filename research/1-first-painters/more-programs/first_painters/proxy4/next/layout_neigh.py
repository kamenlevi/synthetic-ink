""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, f'{H}/..']; import numpy as np, a3data as A, items3, main4so as M; cg5, px, a2, run = A.frozen(); pack, split, root = sys.argv[1:4]
for c, real in (('0B', .386), ('1B', .446)):
    D = A.Data(pack, int(c[0])); K = M.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); P = items3.cg5.Pack(pack, int(c[0]), 'train'); I = K.I; by = {}
    for i in np.unique(I[:, 2], return_index=True)[1]: by.setdefault(int(I[i, 3]), []).append(int(i))
    mk = {}
    def out(i):
        if i not in mk: k, m, _ = items3.outline(P, I[i]); mk[i] = (k, m)
        return mk[i]
    def put(a, dy, dx): o = np.zeros((160, 160), bool); y0, x0, y1, x1 = max(dy, 0), max(dx, 0), min(160 + dy, 160), min(160 + dx, 160); o[y0:y1, x0:x1] = a[y0 - dy:y1 - dy, x0 - dx:x1 - dx]; return o
    r = np.random.default_rng(1); R = []
    for _ in range(3000):
        L = K.by[int(np.searchsorted(px.CMIX, r.random(), 'right'))]; i = int(L[r.integers(len(L))]); q = I[i]; k, m = out(i); bare = ~P.bad[q[6]][q[7]:q[7] + 160, q[8]:q[8] + 160]; ink, hal = k.copy(), m.copy(); tr = np.asarray(P.t[q[3]][q[4]:q[4] + 160, q[5]:q[5] + 160]) >= 128; nb = fit = 0
        for j in by[int(q[3])]:
            if I[j, 2] == q[2]: continue
            dy, dx = int(I[j, 4] - q[4]), int(I[j, 5] - q[5])
            if max(abs(dy), abs(dx)) >= 160: continue
            kj, mj = (put(a, dy, dx) for a in out(j))
            if kj.sum() < 30: continue
            nb += 1
            if (mj & ~bare).any() or (kj & ink).any(): continue
            fit += 1; ink |= kj; hal |= mj
        z = np.flatnonzero(k); z = int(z[r.integers(len(z))]); y, x = (int(np.clip(v - 64 + r.integers(-16, 17), 0, 32)) for v in divmod(z, 160)); w = lambda a: a[y:y + 128, x:x + 128].mean(); R.append((w(k), w(ink), w(tr), nb, fit))
    v = np.mean(R, 0); print(f'{c}: ink share of an ink-holding crop: painted now {v[0]:.3f} | with neighbours that fit {v[1]:.3f} | the real window around the same letters {v[2]:.3f} | real training crops {real}; painted neighbours per crop {v[3]:.2f}, of them fit on bare ground {v[4]:.2f}', flush=True)
