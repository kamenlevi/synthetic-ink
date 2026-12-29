"""
Each real letter of the training pool: painted at all (any of its px inside a painted outline), and the ink share of a real 128 crop centred on it (+-16 px, as in training)."""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, f'{H}/..']; import numpy as np, screen2d as S, items3; A, M = S.A, S.M; cg5, px, a2, run = A.frozen(); pack, split, root = sys.argv[1:4]; SP = json.load(open(split)); HW = px.HW
for c, s in (('0B', 31), ('1B', 41)):
    D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); w = SP['cells'][c]; W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s); P = items3.cg5.Pack(pack, int(c[0]), 'train'); I = np.load(f'{root}/ink_{c}/ITEMS3_{c}.npz')['items']
    srcw = set(S.sources(D, f'{root}/ink_{c}', c, w['train'])); pool = S.restrict(a2.Pool(D, TU, W), W, S.real_part(a2, D, TU, sorted(srcw), s, 100)); lab = {}; view = {}
    for i in np.unique(I[:, 2], return_index=True)[1]: n = P.names[I[i, 3]]; k = items3.outline(P, I[i])[0]; lab.setdefault(n, np.zeros((HW, HW), bool))[I[i, 4]:I[i, 4] + 160, I[i, 5]:I[i, 5] + 160] |= k
    r = np.random.default_rng(3); ti = lambda n: pool.lab[W.index(n)] == 1; ink = {n: ti(n) for n in {W[q[0]] for L in pool.ink for q in L}}; O = []
    def share(a, p): q = int(p[r.integers(len(p))]); y, x = (int(np.clip(v - 64 + r.integers(-16, 17), 0, HW - 128)) for v in divmod(q, HW)); return a[y:y + 128, x:x + 128].mean(), y, x
    for b, L in enumerate(pool.ink):
        for q in L:
            n, p = W[q[0]], np.asarray(q[1]); h = lab.get(n, np.zeros((HW, HW), bool)).ravel()[p]; own = np.zeros(HW * HW, bool); own[p] = 1; own = own.reshape(HW, HW); e = [share(ink[n], p)[0] for _ in range(12)]; o = [share(own, p)[0] for _ in range(12)]; O.append((b, len(p), h.any(), h.mean(), np.mean(e), np.mean(o)))
    O = np.array(O, float); wt = np.array(px.MIX)[O[:, 0].astype(int)] / np.bincount(O[:, 0].astype(int), minlength=3)[O[:, 0].astype(int)]; av = lambda v, m=slice(None): float(np.average(v[m], weights=wt[m])); hit = O[:, 2] > 0
    print(f'{c}: {len(O)} real letters in the pool. Weighted as training draws them:\n   letters painted at all {av(O[:, 2]):.2f}; their px painted {av(O[:, 3]):.2f}\n   ink share of a real crop: all letters {av(O[:, 4]):.3f}; letters painted at all {av(O[:, 4], hit):.3f}; never painted {av(O[:, 4], ~hit) if (~hit).any() else float("nan"):.3f}; counting only the letter itself {av(O[:, 5]):.3f}')
    e = [0, 1500, 4000, 8000, 16000, 10 ** 9]
    for lo, hi in zip(e[:-1], e[1:]): m = (O[:, 1] >= lo) & (O[:, 1] < hi); print(f'   {lo}-{hi if hi < 1e8 else "up"} px: {av(m.astype(float)):.2f} of draws; painted at all {av(O[:, 2], m):.2f}; px painted {av(O[:, 3], m):.2f}; real crop holds {av(O[:, 4], m):.3f}', flush=True)
    K = M.Ink(f'{root}/ink_{c}', c, pack, D, A.md5f(split), False); z = np.array([len(P.lab[a][P.lab[a] == int(P.comps[j, 1])]) for a, j in I[:, [3, 2]]]); a = (np.asarray(K.lab) == 1).mean((1, 2)); cw = np.array(px.MIX)[I[:, 0]] / np.bincount(I[:, 0], minlength=3)[I[:, 0]]
    for lo, hi in zip(e[:-1], e[1:]): m = (z >= lo) & (z < hi); print(f'   painted pool, source letter {lo}-{hi if hi < 1e8 else "up"} px: {cw[m].sum():.2f} of draws; ink of the 160 crop {a[m].mean() if m.any() else 0:.3f}')
