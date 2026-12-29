"""ceil_f.py (lab scale-NET): the best possible score in fw.py's world. Papyrus (A and grain) known, ink look unknown (300 looks from its usual range) unless 'look'.
The chance of ink at a pixel = average of all stroke pairs, each weighted by its exact likelihood; N random pairs from the world's own rule, each with its OWN pixel covariance. The two halves of the pairs are scored apart: if they agree with the whole, N is large enough. Too few pairs = too low, so read every number as 'at least'.
"""
import sys, time, math; sys.path.insert(0, 'LABS/scale_net/code'); import torch, fw; torch.set_num_threads(1); D = torch.float64
N, gam, fl, bl = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), bool(int(sys.argv[4])); look = 'look' in sys.argv; t0 = time.time(); cfg = dict(amp=1.1, blur=bl, fl=fl, gam=gam); G, n = 100, 2
x, m, _, A, u = fw.world(G, n, 0, torch.Generator().manual_seed(5), cfg); B = G * n; W = torch.linalg.inv(torch.linalg.cholesky((A @ A.transpose(1, 2)).to(D)))
Y = (W[:, None] @ x.view(G, n, fw.L, -1).to(D)).view(B, fw.L, 256); U = fw.prof(300, 1.5, 4., torch.Generator().manual_seed(9)).to(D)
V = (u[:, None].to(D) if look else U[None].expand(G, -1, -1)) @ W.transpose(1, 2) * cfg['amp']; V = V.repeat_interleave(n, 0); k = (V ** 2).sum(2); VY = V @ Y; YY = (Y.transpose(1, 2) @ Y).reshape(B, -1).float()
g = torch.Generator().manual_seed(77); half = [torch.full((B,), -math.inf, dtype=D) for _ in range(2)]; acc = [torch.zeros(B, 256, dtype=D) for _ in range(2)]; BS = 250
if not gam: P0 = torch.cholesky_inverse(torch.linalg.cholesky(fw.cov(torch.zeros(1, 256), 0., fl)[0] + 1e-6 * torch.eye(256))); VP = (VY @ P0).float()
for i in range(0, N, BS):
    M = fw.bars(BS, g); b = fw.soft(M, bl).reshape(BS, -1); M = M[:, 1:-1, 1:-1].reshape(BS, -1)
    if gam: C = fw.cov(b, gam, fl).float() + 1e-5 * torch.eye(256); c = torch.linalg.cholesky(C); P = torch.cholesky_inverse(c); ld = 2 * c.diagonal(dim1=1, dim2=2).log().sum(1).to(D); Pb = (P @ b[:, :, None])[..., 0]; q = (Pb * b).sum(1).to(D); base = -.5 * fw.L * ld[None] - .5 * (YY @ P.reshape(BS, -1).T).to(D); s = torch.einsum('bkp,np->bkn', VY.float(), Pb).to(D)
    else: q = ((b @ P0.float()) * b).sum(1).to(D); base = 0; s = torch.einsum('bkp,np->bkn', VP, b).to(D)
    l = base + torch.logsumexp(s - .5 * k[:, :, None] * q, 1); h = (i // BS) % 2; top = torch.maximum(half[h], l.amax(1)); acc[h] = acc[h] * (half[h] - top).exp()[:, None] + (l - top[:, None]).exp() @ M.to(D); half[h] = top
    if i == 0: tot = [torch.zeros(B, dtype=D)] * 2
y = m.reshape(B, -1); top = torch.maximum(*half); a = lambda p: float(fw.auc(p, y).nanmean()); full = acc[0] * (half[0] - top).exp()[:, None] + acc[1] * (half[1] - top).exp()[:, None]
print(f'N {N} gam {gam} noise {fl} blur {bl} look known {look}: best possible {a(full):.4f} (halves {a(acc[0]):.4f} {a(acc[1]):.4f}) on {B} crops, {time.time()-t0:.0f} s', flush=True)
