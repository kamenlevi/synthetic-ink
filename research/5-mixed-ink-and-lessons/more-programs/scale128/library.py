"""library.py (lab scale128): THE LIBRARY READER. Nothing is squeezed into a fixed set of weights: every painted letter piece it was given stays in a library, so its memory grows with the data.
  1 STUDY    two bare crops of the scroll -> how its layers and its neighbouring pixels move together (grain2.study), one strength (floor)
  2 LOOKS    K depth profiles of ink, learned from the painted crops of the training scrolls (EM, closed form); their number may grow with the data
  3 LIBRARY  the outlines of all painted training crops
  4 READ     for every outline x look: how much more likely is this crop if that piece of ink lay here than if it were bare papyrus. The outlines are averaged with those weights: one ink chance a pixel
Learned from training crops only: looks, their weights, the floor (chosen on 60 training scrolls kept apart). The test scrolls are wall.py's (seed 5), never used for a choice. Honest limit: the formula in 4 assumes ink ADDS to the scan and papyrus is Gaussian; true in this made-up world by construction, not on a real scan.
"""
import sys, time, json, math; sys.path.insert(0, 'LABS/scale128/code'); import torch, wall; from toy import auc, L, S; from grain2 import study; torch.set_num_threads(1); D = torch.float64; N = S * S; I = torch.eye(N, dtype=D)
seed, mx, fl = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); wrong = 'wrong' in sys.argv; REF = next((int(a[4:]) for a in sys.argv if a[:4] == 'bare'), 2); LAST = 'last' in sys.argv; t0 = time.time(); ONE = 320          # 1x = 320 painted crops = 20 steps of 16, as in wall.py
def scrolls(G, n, g):
    X, m, f, A, u = wall.world(G, n, REF, g, raw=True)
    if fl: Z = torch.randn(G, n + REF, L, N, generator=g) * fl ** .5; Z = torch.einsum('gij,gnjp->gnip', A, Z).view(G, n + REF, L, S, S); X = X + Z[:, :n].reshape(X.shape); f = f + Z[:, n:]
    return X.view(G, n, L, N), m.view(G, n, N), f          # raw units: the ink's strength is part of what is learned
def know(f, floor): m, Pl, Sg = study(f, S, S, 3, True); t = Sg.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1); return m, Pl, torch.cholesky_inverse(torch.linalg.cholesky(Sg + floor * t * I)).float()
def stats(X, m, f, floor):
    """per training scroll: h = evidence for each layer inside the true outline, q = that outline's strength"""
    mu, C, P = know(f, floor); y = (X - mu[:, None]) @ P[:, None]; h = torch.einsum('gij,gnjp,gnp->gi', C, y, m); q = torch.einsum('gnp,gpr,gnr->g', m, P, m); return h, q, C
def looks(h, q, C, K, it=40):
    """EM for K ink looks (depth profile x strength): scroll g chose look k; v_k = (sum r q C)^-1 sum r h, with a mild pull to zero"""
    g = torch.Generator().manual_seed(7); v = torch.linalg.solve(C * q[:, None, None] + 5 * torch.eye(L), h[..., None])[..., 0]; V = v[torch.randperm(len(v), generator=g)[:K]].clone(); w = torch.full((K,), 1 / K)
    for _ in range(it): l = h @ V.T - .5 * torch.einsum('ki,gij,kj->gk', V, C, V) * q[:, None] + w.log(); r = torch.softmax(l, 1); w = (r.sum(0) + .1) / (len(h) + .1 * K); V = torch.linalg.solve(torch.einsum('gk,g,gij->kij', r, q, C) + 5 * torch.eye(L), (r.T @ h)[..., None])[..., 0]
    return V, w, float(torch.logsumexp(l, 1).mean())
def read(X, f, floor, V, w, M, sizes):
    """-> {library size: ink chance (G,n,N)}, and the evidence that a crop holds ink at all"""
    mu, C, P = know(f, floor); G, n = X.shape[:2]; out = {s: torch.zeros(G, n, N) for s in sizes}; ev = torch.zeros(G, n)
    for g in range(G):
        H = V @ C[g] @ (X[g] - mu[g]) @ P[g]; k = torch.einsum('ki,ij,kj->k', V, C[g], V); q = ((M @ P[g]) * M).sum(1)
        for i in range(n):
            l = H[i] @ M.T - .5 * k[:, None] * q + w.log()[:, None]; l = torch.logsumexp(l, 0)
            for s in sizes: out[s][g, i] = torch.softmax(l[:s], 0) @ M[:s]
            ev[g, i] = torch.logsumexp(l, 0) - math.log(len(l))
    return out, ev
if __name__ == '__main__':
    g = torch.Generator().manual_seed(1000 + seed); dose = [2 ** i for i in range(9) if 2 ** i <= mx]; sc = min(80 * mx, 1280); X, m, f = scrolls(sc, 4, g); Xv, mv, fv = scrolls(60, 2, torch.Generator().manual_seed(77 + seed)); score = lambda p, m: (lambda a: sum(a) / len(a))(auc(p.reshape(-1, N), m.reshape(-1, N)))
    M = m.reshape(-1, N); extra = ONE * mx - len(M)
    if extra > 0: M = torch.cat([M] + [wall.world(256, 4, 0, g, raw=True)[1].view(-1, N) for _ in range(math.ceil(extra / 1024))])[:ONE * mx]          # the later letters: their outlines only join the library
    Xt, mt, ft, _, _ = wall.world(150, 2, REF, torch.Generator().manual_seed(5), raw=True); Xt, mt = Xt.view(150, 2, L, N), mt.view(150, 2, N)
    if fl: Xt, mt, ft = scrolls(150, 2, torch.Generator().manual_seed(5))
    for i, d in enumerate(dose):
        if LAST and d != mx: continue
        c = min(80 * d, sc); best = None
        for floor in (.01, .03, .1):
            h, q, C = stats(X[:c], m[:c], f[:c], floor); K = min(6 + 6 * i, 40); V, w, _ = looks(h, q, C, K); a = score(read(Xv, fv, floor, V, w, M[:min(ONE * d, 2560)], [min(ONE * d, 2560)])[0][min(ONE * d, 2560)], mv); best = max(best or (0,), (a, floor, V, w), key=lambda z: z[0])
        a, floor, V, w = best; r = ft.roll(1, 0) if wrong else ft; o, ev = read(Xt, r, floor, V, w, M[:ONE * d], [ONE * d]); print(json.dumps(dict(arm='library' + ('_wrong' if wrong else ''), seed=seed, noise=fl, bare=REF, dose=d, score=round(score(o[ONE * d], mt), 4), looks=len(V), floor=floor, outlines=ONE * d, sec=round(time.time() - t0))), flush=True)
