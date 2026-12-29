"""
For half HALF's letters (never taught) and their near bare spots: noise is added to the stroke, L4 takes it off once with the switch on ink, once on bare. FILED BEFORE THE TRAINING, 22 Dec:
  main number   gain = loss(bare switch) - loss(ink switch), mean of 8 noise levels, same noise for all four; AUC real letter against its near bare spot
  second        loss(bare switch) alone: 'how badly does papyrus explain this patch'; tests whether ink is papyrus out of order
Both also per noise level (8 levels each: no correction, leads only). Control: far bare against near bare must hold .50"""
import sys; av = sys.argv[1:]; sys.argv = ['x', 'none']; sys.path.insert(0, 'LABS/learned4/code'); import gen4c as G, numpy as np, torch
LEV = (5., 3.5, 2., .5, -1., -2.5, -4., -5.5)
@torch.no_grad()
def losses(M, x, R, K, seed):
    """-> (n, 2 switches (bare, ink), 8 levels)"""
    n = len(x); o = []
    for j, l in enumerate(LEV):
        g = torch.Generator().manual_seed(int(seed) * 100 + j); e = torch.randn((1,) + x.shape[1:], generator=g).to(x.device).expand_as(x); lam = torch.full((n,), l, device=x.device); a, s = (v[:, None, None, None] for v in G.al(lam)); xt = a * x + s * e; xin = torch.where(R[:, None] > 0, xt, x); v = a * e - s * x; w = K[:, None]; o.append(torch.stack([(((M(xin, R, K, torch.full((n,), q, device=x.device), lam) - v) ** 2) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)) / x.shape[1] for q in (0., 1.)], 1))
    return torch.stack(o, 2).cpu().numpy()
def auc(a, b): return float((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean())
def boot(a, b, pl, B=1000):
    """places redrawn; paired by letter within place"""
    g = np.random.default_rng(920950); u, inv = np.unique(pl, return_inverse=True); I = [np.flatnonzero(inv == k) for k in range(len(u))]; r = [auc(a[j], b[j]) for j in (np.concatenate([I[k] for k in g.integers(0, len(u), len(u))]) for _ in range(B))]; return '%.3f [%.3f, %.3f]' % (auc(a, b), *np.quantile(r, (.025, .975)))
def show(L, pl):
    """L (n, 3 arms real near far, 2, 8)"""
    gain = L[:, :, 0] - L[:, :, 1]; bad = L[:, :, 0]
    for n, q in (('gain of the ink switch', gain), ('how badly papyrus explains it', bad)): m = q.mean(2); print(f'{n:32s} real against near {boot(m[:, 0], m[:, 1], pl)} | control far against near {boot(m[:, 2], m[:, 1], pl)}'); print('      per noise level, little to much:', ' '.join(f'{auc(q[:, 0, j], q[:, 1, j]):.2f}' for j in range(len(LEV))))
def alone(M):
    """the linear painter by itself: gen4c.Net.forward without the learned network (the checker 08:31:04, C; the test page point 11)"""
    def f(x, R, K, ink, lam): a, q = (v[:, None, None, None] for v in G.al(lam)); return G.LI.v(dict(W=M.W, b=M.b), torch.where(R[:, None] > 0, x, a * x + q * M.Z), K, ink, lam)
    return f
def main(side, half, seed, part=0, of=1):
    """part p of q = every q-th letter; each letter has its own noise number, so parts side by side give the same numbers as one run"""
    from base import Side, BOX; S = Side(side); A = np.load(S.fn, mmap_mode='r'); te = np.flatnonzero(S.fit if half == '0' else ~S.fit)[int(part)::int(of)]; tag = '' if int(of) == 1 else f'_part{part}'; T = []; M = G.Net().to(G.DEV); M.load_state_dict(torch.load(f'{G.H3}/big/G4C_{side}_{half}_{seed}.pt')); M.eval(); c = G.c; f = lambda v: torch.from_numpy(np.stack(v)).float().to(G.DEV); o = []
    for i in te: x = f([(A[i, a][:, c, c].astype(np.float32) - G.MU) / G.SD for a in (0, 1, 2)]); r, k = G.region(S.sd[i][c, c]); k = k * BOX[c, c]; o.append(losses(M, x, f([r] * 3), f([k] * 3), 920950 + int(i))); T.append(losses(alone(M), x, f([r] * 3), f([k] * 3), 920950 + int(i)))
    L = np.array(o); np.savez(f'{G.H3}/big/RATIOC_{side}_{half}_{seed}{tag}.npz', L=L, T=np.array(T), idx=te, place=S.place[te]); of == 1 and tell(L, np.array(T), S.place[te], side)
def tell(L, T, pl, side): print(f'side {side}, {len(pl)} letters never taught, {len(set(pl))} places\nTHE TRAINED PAINTER (the gate)'); show(L, pl); print('THE LINEAR TABLES ALONE, same letters, same noise (no gate)'); show(T, pl); g = lambda q: ((q[:, 0, 0] - q[:, 0, 1]).mean() / q[:, 0, 0].mean() * 100, (q[:, 1, 1] - q[:, 1, 0]).mean() / q[:, 1, 1].mean() * 100); print('gain of the switch, %% of the loss, on letters / on bare spots: trained %+.2f / %+.2f, tables alone %+.2f / %+.2f' % (*g(L), *g(T)))
def join(side, half, seed, of): Z = [np.load(f'{G.H3}/big/RATIOC_{side}_{half}_{seed}_part{p}.npz') for p in range(int(of))]; q = {k: np.concatenate([z[k] for z in Z]) for k in ('L', 'T', 'idx', 'place')}; j = np.argsort(q['idx']); q = {k: v[j] for k, v in q.items()}; assert len(set(q['idx'])) == len(j); np.savez(f'{G.H3}/big/RATIOC_{side}_{half}_{seed}.npz', **q); tell(q['L'], q['T'], q['place'], side)
def test():
    g = np.random.default_rng(0); L = g.normal(1, .1, (200, 3, 2, 8)); L[:, 0, 0] += .1; show(L, g.integers(0, 40, 200)); r = auc((L[:, 0, 0] - L[:, 0, 1]).mean(1), (L[:, 1, 0] - L[:, 1, 1]).mean(1)); k = auc((L[:, 2, 0] - L[:, 2, 1]).mean(1), (L[:, 1, 0] - L[:, 1, 1]).mean(1)); print('PASS' if abs(r - .921) < .04 and abs(k - .5) < .08 else 'FAIL', f'planted gain is found: {r:.3f}, .921 by calculation (.1 / (.05 x sqrt 2) sd apart); control {k:.3f}')
    M = G.Net(w=(16, 16, 16), L=5).eval(); x = torch.randn(3, 5, 32, 32); R = torch.ones(3, 32, 32); a, b = losses(M, x, R, R, 1), losses(M, x, R, R, 1); print('PASS' if a.shape == (3, 2, 8) and np.array_equal(a, b) else 'FAIL', 'same noise, same numbers')
if __name__ == '__main__': test() if av[0] == 'test' else join(*av[1:5]) if av[0] == 'join' else main(*av[:3], *map(int, av[3:5]))
