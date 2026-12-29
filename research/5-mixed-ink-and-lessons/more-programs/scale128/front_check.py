"""front_check.py: how well can the grain be learned from bare crops? Same test crops as wall.py; the back end is the exact one, so any loss is the front end's. Also times each part."""
import sys, time; sys.path.insert(0, 'LABS/scale128/code'); import torch, wall; from toy import prof, auc, L, S; torch.set_num_threads(1); D = torch.float64; t0 = time.time()
ker = torch.zeros(S * S, (S + 2) ** 2, dtype=D)
for y in range(S):
    for x in range(S):
        for a in range(3):
            for b in range(3): ker[y * S + x, (y + a) * (S + 2) + x + b] = wall.K3[0, 0, a, b]
SS = ker @ ker.T; P = torch.eye(S * S, dtype=D); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij'); g = torch.Generator().manual_seed(1); t = torch.rand(700, generator=g) * 3.1416; o = (torch.rand(700, generator=g) - .5) * 10
M = (((xx - 7.5) * t.cos()[:, None, None] + (yy - 7.5) * t.sin()[:, None, None] - o[:, None, None]).abs() < 1.6).to(D).flatten(1); U = prof(100, 1.5, 4., torch.Generator().manual_seed(9)).to(D); G = 150; amp = 1.1
Y, X = yy.flatten().long(), xx.flatten().long(); dy, dx = (Y[:, None] - Y).abs(), (X[:, None] - X).abs(); lag = 9 * dy + dx
def grain_of(R, C, floor, joint=None, maxlag=2):
    """lags averaged over the whitened layers and, by symmetry, over left/right and up/down"""
    e, V = torch.linalg.eigh(C); Z = ((V * e.sqrt()) .T @ R.reshape(L, -1)).view(L, -1, S, S); ac = torch.zeros(9 * 3 + 3, dtype=D)
    for a in range(maxlag + 1):
        for b in range(maxlag + 1): u = (Z[..., a:, b:] * Z[..., :S - a, :S - b]).mean(); v = (Z[..., a:, :S - b] * Z[..., :S - a, b:]).mean(); ac[9 * a + b] = (u + v) / 2
    q = torch.where((dy <= maxlag) & (dx <= maxlag), ac[(9 * dy.clamp(max=2) + dx.clamp(max=2))], torch.zeros((), dtype=D)); e, V = torch.linalg.eigh(q); return (V / (e.clamp(min=0) + floor * e.mean())) @ V.T
Xr, m, f, A, u = wall.world(G, 2, 16, torch.Generator().manual_seed(5), raw=True); Xr = Xr.to(D).flatten(2); f = f.to(D)
def post(x, c, Q): s = U @ c @ x; k = ((U @ c) * U).sum(1); MS = M @ Q; l = amp * (s @ MS.T) - .5 * amp ** 2 * k[:, None] * (MS * M).sum(1)[None]; return torch.softmax(l.flatten(), 0).view_as(l).sum(0) @ M
res = {}; true = torch.linalg.inv(SS + 1e-4 * P)
for j in range(G):
    for K in (2, 16):
        R = f[j, :K].transpose(0, 1); R = R - R.mean((1, 2, 3), keepdim=True); z = R.reshape(L, -1); c = torch.linalg.inv(z @ z.T / z.shape[1] + .02 * torch.eye(L, dtype=D)); Q = {f'{K} bare crops, true grain': true, f'{K} bare crops, grain learned, floor .3 %': grain_of(R, c, 3e-3), f'{K} bare crops, grain learned, floor 3 %': grain_of(R, c, 3e-2)}
        for i in (2 * j, 2 * j + 1):
            for n, q in Q.items(): res.setdefault(n, []).extend(auc(post(Xr[i], c, q)[None], m[i][None]))
for n, v in res.items(): print(f'{n:44s} {sum(v)/len(v):.4f}')
for fl in (0., .01, .03, .1):          # honesty check on the made-up world itself: what if the scanner adds a little plain noise, as real ones do?
    Q = torch.linalg.inv(SS + (1e-4 + fl) * P); n = torch.randn(Xr.shape, generator=torch.Generator().manual_seed(3), dtype=D) * fl ** .5; v = []
    for i in range(0, 2 * G, 2): AA = (A[i // 2] @ A[i // 2].T).to(D); v += auc(post(Xr[i] + (A[i // 2].to(D) @ n[i]), torch.linalg.inv(AA), Q)[None], m[i][None])
    print(f'perfect reader when the scanner adds {fl:.0%} plain noise: {sum(v)/len(v):.4f}')
print(f'{time.time()-t0:.0f} s')
