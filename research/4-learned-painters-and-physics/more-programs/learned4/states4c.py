"""lab learned4 states4c.py (the checker 08:04:44, note a): the held-out losses of the ten kept states once more ON THE PROCESSOR, from the kept files; prints the card's pick and the processor's and, if they differ, uses the processor's. Beside them, for reading only: state 0 = the linear painter alone. Every state sees the same noise; the sum is as in gen4b.choose(): real letters, switch ink + bare spots, switch bare.
"""
import sys, os, glob; av = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
import numpy as np, torch, gen4c as G; F = f'{L4}/big/G4C_B_0_0'; LEV = (4., 1., -2.)
def held():
    pl, X, D, get = G.store('B', '0'); u = np.unique(pl); hp = set(np.random.default_rng([919900, ord('B')]).permutation(u)[:max(len(u) // 8, 2)]); return get, np.flatnonzero([p in hp for p in pl])
@torch.no_grad()
def losses(M, get, hold):
    """-> (letters, 4): real ink, real bare, bare bare, bare ink; loss in the outline plus rim as in training, mean of three noise levels"""
    o = []
    for k in range(0, len(hold), 8):
        J = hold[k:k + 8]; row = []
        for a in (0, 2):
            q = [get(i, a) for i in J]; x = torch.from_numpy(np.stack([v[0] for v in q])); R, K = (torch.from_numpy(v) for v in G.region(np.stack([v[1] for v in q]))); w = R[:, None]; l = torch.zeros(2, len(J))
            for i, lv in enumerate(LEV):
                e = torch.randn(x.shape, generator=torch.Generator().manual_seed(972300 + k * 10 + i)); L = torch.full((len(J),), lv); al, s = (v[:, None, None, None] for v in G.al(L)); xin = torch.where(w > 0, al * x + s * e, x); v = al * e - s * x
                for t in (0, 1): l[t] += (((M(xin, R, K, torch.full((len(J),), float(t)), L) - v) ** 2) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)) / 17 / len(LEV)
            row += [l[1], l[0]] if a == 0 else [l[0], l[1]]
        o.append(torch.stack(row, 1))
    return torch.cat(o).numpy()
def one(t):
    get, hold = held(); M = G.Net(); t = int(t); f = sorted(glob.glob(F + '_s*.pt')); z = torch.load(f'{F}_s{t}.pt' if t else f[0], weights_only=False)['E']; M.load_state_dict(z)
    if not t: [p.zero_() for p in M.core.o[-1].state_dict().values()]
    r = losses(M.eval(), get, hold); np.save(f'{L4}/out/ST_{t}.npy', r); print(t, r.mean(0).round(5).tolist())
def pick(write=True):
    S = sorted((torch.load(p, weights_only=False) for p in glob.glob(F + '_s*.pt')), key=lambda q: q['t']); T = [q['t'] for q in S]; assert len(T) == 10; P = [np.load(f'{L4}/out/ST_{t}.npy') for t in T]; c = [q['held'][0] + q['held'][2] for q in S]; p = [r[:, 0].mean() + r[:, 2].mean() for r in P]; z = np.load(f'{L4}/out/ST_0.npy'); g = lambda r: ((r[:, 1] - r[:, 0]).mean() / r[:, 1].mean() * 100, (r[:, 3] - r[:, 2]).mean() / r[:, 3].mean() * 100)
    print('   linear alone: sum %.4f, switch gains %+.2f %% on letters, %+.2f %% on bare spots' % (z[:, 0].mean() + z[:, 2].mean(), *g(z))); [print('   step %d: card %.4f, processor %.4f, switch gains %+.2f %% / %+.2f %%' % (t, a, b, *g(r))) for t, a, b, r in zip(T, c, p, P)]; i, j = int(np.argmin(c)), int(np.argmin(p)); print(f'picked on the card: step {T[i]}; on the processor: step {T[j]}', '(the same)' if i == j else '-> THE PROCESSOR\'S IS USED'); torch.save(S[j]['E'], F + '.pt')
if __name__ == '__main__':
    if av[0] == 'test':
        get, hold = held(); import lin as LI; T = np.setdiff1d(np.arange(275), hold)[:80]; tab = LI.tables([get(i, 0) for i in T], [get(i, 2) for i in T], 2, 4); M = G.Net(); M.set(tab); a = losses(M.eval(), get, hold[:8]); b = losses(M, get, hold[:8]); print('PASS' if np.array_equal(a, b) and a.shape == (8, 4) and 0 < a.mean() < .8 else 'FAIL', 'same noise, same numbers:', a.mean(0).round(4).tolist())
    else: dict(one=lambda: one(av[1]), pick=pick)[av[0]]()
