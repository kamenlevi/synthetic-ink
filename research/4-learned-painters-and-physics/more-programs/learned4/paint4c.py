"""lab learned4 paint4.py: painting with L4 on the processor, with a sampler that keeps the fine pattern's strength. WHY: 'cgen v4' (15 Dec, the judge ledger E2313) lost 5 % of its spread to too coarse a sampler; ink's own mark in the finest pattern is only 6 to 13 %, so 5 % would ruin it. gen4b's fill() takes the same kind of coarse steps.
Way: the same path from noise to papyrus, each step also uses the step before (DPM-Solver++ 2M, no extra cost).
"""
import sys, os, time; AV = sys.argv[1:]; sys.argv = ['x']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import gen4c as G, numpy as np, torch; torch.set_num_threads(1); c = G.c; KINDS = ('plain', 'two')
@torch.no_grad()
def fill(net, x, R, K, ink, z, steps, kind):
    """net(xin, R, K, ink, lam) -> v. x true papyrus, z noise. kind plain = gen4b's own steps, two = with the step before"""
    lam = torch.linspace(G.LMIN, G.LMAX, steps + 1); y = z; old = None
    for i in range(steps):
        l0, l1 = lam[i], lam[i + 1]; (a, s), (a1, s1) = G.al(l0), G.al(l1); v = net(torch.where(R[:, None] > 0, y, x), R, K, ink, l0.expand(len(x))); x0 = a * y - s * v; D = x0 if kind == 'plain' or old is None else 1.5 * x0 - .5 * old; y = s1 / s * y + (a1 - a * s1 / s) * D; old = x0
    v = net(torch.where(R[:, None] > 0, y, x), R, K, ink, lam[-1].expand(len(x))); a, s = G.al(lam[-1]); x0 = a * y - s * v
    if kind == 'two': x0 = .5 * (x0 + y / a)   # the clean guess is a mean and too weak, y / a still holds the last noise and is too strong; half way is right to second order
    return torch.where(R[:, None] > 0, x0, x)
def test():
    """papyrus made of independent grains of strength sg has an exact 'network'; what strength comes out?"""
    ok = True
    for sg in (.15, .3, 1.):
        def net(y, R, K, ink, lam): a, s = (q[:, None, None, None] for q in G.al(lam)); x0 = a * sg ** 2 / (a ** 2 * sg ** 2 + s ** 2) * y; return a * (y - a * x0) / s - s * x0
        z = torch.randn((4, 5, 64, 64), generator=torch.Generator().manual_seed(1)); O = torch.ones(4, 64, 64); r = {(k, n): float(fill(net, 0 * z, O, O, O[:, 0, 0], z, n, k).std() / z.std() / sg) for k in KINDS for n in (30, 60)}; print(f'  true strength {sg}: comes out x', {f'{k} {n}': round(v, 3) for (k, n), v in r.items()}); ok &= abs(r['two', 60] - 1) < .02 and abs(r['two', 60] - 1) <= abs(r['plain', 30] - 1) + 1e-3
    y = torch.zeros(1, 5, 8, 8); R = torch.zeros(1, 8, 8); R[0, :4] = 1; o = fill(net, y + 7, R, R, R[:, 0, 0], y + 1, 10, 'two'); print('PASS' if ok and float((o[:, :, 4:] - 7).abs().max()) == 0 else 'FAIL', 'sampler: strength within 2 % with 60 steps that look back, papyrus outside untouched')
def net(): M = G.Net(); M.load_state_dict(torch.load(f'{L4}/big/G4C_B_0_0.pt')); return M.eval()
def fine(x, m): import cv2; return np.array([np.sqrt(((l - cv2.GaussianBlur(l, (0, 0), 2.))[m] ** 2).mean()) for l in x])
def steps(n=16):
    pl, X, D, get = G.store('B', '0'); u = np.unique(pl); hp = set(np.random.default_rng([919900, ord('B')]).permutation(u)[:max(len(u) // 8, 2)]); J = [i for i in range(len(pl)) if pl[i] in hp][:n]; M = net(); x = torch.from_numpy(np.stack([get(i, 2)[0] for i in J])).float(); q = [G.region(D[i]) for i in J]; R, K = (torch.from_numpy(np.stack([v[j] for v in q])) for j in (0, 1)); z = torch.randn(x.shape, generator=torch.Generator().manual_seed(972400)); T = np.stack([fine(a.numpy(), k.numpy() > 0) for a, k in zip(x, K)]); print(len(J), 'bare spots at held-out teaching places; fine strength of the refilled spot against the true one, layers 4-12, and every layer', flush=True)
    for kind, s in (('plain', 30), ('two', 30), ('two', 60)): t = time.time(); y = torch.cat([fill(M, x[k:k + 4], R[k:k + 4], K[k:k + 4], torch.zeros(len(x[k:k + 4])), z[k:k + 4], s, kind) for k in range(0, len(x), 4)]); r = np.exp(np.log(np.stack([fine(a.numpy(), k.numpy() > 0) for a, k in zip(y, K)]) / T).mean(0)); print(f'  {kind} {s}: {np.exp(np.log(r[4:13]).mean()):.3f} |', r.round(2).tolist(), f'| {time.time() - t:.0f} s', flush=True)
def alone(M):
    """the linear painter by itself: gen4c.Net.forward without the learned network"""
    def f(x, R, K, ink, lam): a, q = (v[:, None, None, None] for v in G.al(lam)); return G.LI.v(dict(W=M.W, b=M.b), torch.where(R[:, None] > 0, x, a * x + q * M.Z), K, ink, lam)
    return f
def paint(kind, n, part=0, of=1):
    """part p of q: every q-th batch of four letters; each batch has its own noise number, so parts side by side give the same paint as one run"""
    from base import Side; S = Side('B'); A = np.load(S.fn, mmap_mode='r'); Z = np.load('LABS/fine/big/FM_B.npz'); st = set(Z['win'].astype(str)); J = np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in st])[280:]; J = [int(i) for i in J if S.fit[i]][:80]; M = net(); O = {(q, w): [] for q in (0, 1) for w in (1., 0.)}; t = time.time(); N = (M, alone(M))
    for k in range(4 * int(part), 80, 4 * int(of)):
        q = [G.region(S.sd[i][c, c]) for i in J[k:k + 4]]; R, K = (torch.from_numpy(np.stack([v[j] for v in q])) for j in (0, 1)); x = torch.from_numpy(np.stack([(A[i, 1][:, c, c].astype(np.float32) - G.MU) / G.SD for i in J[k:k + 4]])); z = torch.randn(x.shape, generator=torch.Generator().manual_seed(972500 + k))
        for q, w in O: O[q, w].append(np.clip(np.rint(fill(N[q], x, R, K, torch.full((len(x),), w), z, int(n), kind).numpy() * G.SD + G.MU), 1, 255).astype(np.uint8))
    if int(of) > 1: J = [J[k + h] for k in range(4 * int(part), 80, 4 * int(of)) for h in range(4)]
    np.savez(f'{L4}/big/G4PC_B_0_0.npz' if int(of) == 1 else f'{L4}/big/G4PC_part{part}.npz', idx=np.array(J), ink=np.concatenate(O[0, 1.]), bare=np.concatenate(O[0, 0.]), lin=np.concatenate(O[1, 1.]), lin_t=np.concatenate(O[1, 0.]), kind=kind, steps=int(n)); print(f'painted {len(J)} letters,', kind, n, f'{time.time() - t:.0f} s')
def join(of):
    Z = [np.load(f'{L4}/big/G4PC_part{p}.npz') for p in range(int(of))]; q = [k for k in Z[0].files if k not in ('kind', 'steps')]; A = {k: np.concatenate([z[k] for z in Z]) for k in q}; assert len(set(A['idx'])) == 80 and len({(str(z['kind']), int(z['steps'])) for z in Z}) == 1; np.savez(f'{L4}/big/G4PC_B_0_0.npz', **A, kind=Z[0]['kind'], steps=Z[0]['steps']); print('joined', len(A['idx']), 'letters')
if __name__ == '__main__': dict(test=test, steps=steps, paint=lambda: paint(*AV[1:]), join=lambda: join(AV[1]))[AV[0]]()
