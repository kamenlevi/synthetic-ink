"""ceil2.py (lab scale128): the made-up world's best possible score, done right. wall.py's `ceil` assumed ONE stroke a crop, the world draws TWO, so its .778 was too low. Here: annealed Markov chains over both strokes (any place, any angle), ink look summed over 80 looks. Not converged = too low, so read every number as 'at least'.
"""
import sys, time, math; sys.path.insert(0, 'LABS/scale128/code'); import torch, wall; from toy import prof, auc, L, S; torch.set_num_threads(1); D = torch.float64; t0 = time.time(); fl = float(sys.argv[1]); N = S * S; amp = 1.1; G = 100
ker = torch.zeros(N, (S + 2) ** 2, dtype=D)
for y in range(S):
    for x in range(S):
        for a in range(3):
            for b in range(3): ker[y * S + x, (y + a) * (S + 2) + x + b] = wall.K3[0, 0, a, b]
SS = ker @ ker.T; P = torch.eye(N, dtype=D); ev = torch.linalg.eigvalsh(SS); print(f'grain: weakest direction carries {ev[0]/ev.mean():.1e} of the average noise, {(ev < .03*ev.mean()).float().mean():.0%} of directions under 3 %')
Si = torch.linalg.inv(SS + (fl + 1e-4) * P); U = prof(80, 1.5, 4., torch.Generator().manual_seed(9)).to(D); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij'); cy, cx = yy.flatten() - 7.5, xx.flatten() - 7.5
X, m, f, A, u = wall.world(G, 2, 16, torch.Generator().manual_seed(5), raw=True); ng = torch.Generator().manual_seed(3); add = lambda T, n: T + (A.to(D) @ (torch.randn(T.shape, generator=ng, dtype=D).reshape(G, n, L, N).transpose(1, 2).reshape(G, L, -1))).view(G, L, n, N).transpose(1, 2).reshape(T.shape) * fl ** .5
X = add(X.to(D).view(2 * G, L, N), 2); C = torch.linalg.inv((A @ A.transpose(1, 2)).to(D)).repeat_interleave(2, 0)
def mask(p): t, o = p[..., ::2], p[..., 1::2]; return ((cx * t.cos()[..., None] + cy * t.sin()[..., None] - o[..., None]).abs().amin(-2) < 1.6).float()
def run(C, Q, ch=32, burn=250, keep=350):
    H = (U @ C @ X @ Q).float(); k = torch.einsum('kl,blm,km->bk', U, C, U).float(); Qf = Q.float(); g = torch.Generator().manual_seed(4); B = 2 * G
    def lp(M): q = ((M.view(-1, N) @ Qf) * M.view(-1, N)).sum(1).view(B, ch, 1); return torch.logsumexp(amp * M @ H.transpose(1, 2) - .5 * amp ** 2 * k[:, None] * q, 2)
    new = lambda: torch.stack([torch.rand(B, ch, generator=g) * math.pi, (torch.rand(B, ch, generator=g) - .5) * 10], -1); p = torch.cat([new(), new()], -1); M = mask(p); l = lp(M); tot = torch.zeros(B, 2, N)
    for s in range(burn + keep):
        be = min(1., ((s + 1) / burn) ** 2); w = torch.randint(0, 2, (B, ch), generator=g); q = p.clone(); fresh = (torch.rand(B, ch, generator=g) < .3)[..., None]; sc = 10 ** (-1.6 * torch.rand(B, ch, 1, generator=g)); step = torch.randn(B, ch, 2, generator=g) * sc * torch.tensor([.5, 1.5]); cur = p.view(B, ch, 2, 2).gather(2, w[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]; nw = torch.where(fresh, new(), cur + step); wrap = nw[..., 0].div(math.pi).floor(); nw = torch.stack([nw[..., 0] - wrap * math.pi, nw[..., 1] * (1 - 2 * (wrap.abs() % 2))], -1); ok = nw[..., 1].abs() <= 5
        q = q.view(B, ch, 2, 2).scatter(2, w[..., None, None].expand(-1, -1, 1, 2), nw[:, :, None]).view(B, ch, 4); Mq = mask(q); lq = lp(Mq); acc = ok & (torch.rand(B, ch, generator=g).log() < be * (lq - l)); p = torch.where(acc[..., None], q, p); M = torch.where(acc[..., None], Mq, M); l = torch.where(acc, lq, l)
        if s >= burn: tot += torch.stack([M[:, ::2].sum(1), M[:, 1::2].sum(1)], 1)
    a = lambda z: sum(auc(z, m)) / len(auc(z, m)); return a(tot.sum(1)), a(tot[:, 0]), a(tot[:, 1])
def say(n, r): print(f'plain noise {fl:.2f} | {n:46s} {r[0]:.4f}  (half the chains {r[1]:.4f}, other half {r[2]:.4f})  {time.time()-t0:.0f} s', flush=True)
say('knows the papyrus, not the ink look', run(C, Si)); say('ONE AVERAGE papyrus for all', run(C.mean(0, keepdim=True).expand_as(C), Si))
