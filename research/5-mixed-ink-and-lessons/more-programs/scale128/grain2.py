"""grain2.py (lab scale128): THE GRAIN READER, second build. What bare papyrus can teach is worked out exactly for each scroll; only what must be learned is learned.
  1 STUDY    bare crops of the same scroll (own=True: the crop itself): how its 17 layers move together, how neighbouring pixels move together (its grain, up to `lag` px)
  2 CANCEL   Sigma^-1 x: from every voxel, take away what its neighbours in depth and in the page predict. Several strengths side by side (floors), because a grain learned from few crops can't be trusted to the last per cent
  3 LOOKS    K learned depth profiles of ink read the result; each value comes with its exact signal strength on THIS scroll
  4 STROKES  sums along short learned lines, turned into 'how much more likely is ink than papyrus here' (a z - a^2 s^2 / 2, s = the strength of this look and line on this scroll: fix of grain.py, which used the line's length). Looks compete.
  5 NET      ingestor.py's blocks turn that into one ink number a pixel; they also get the raw crop
No outline of the made-up world is built in: short lines of 13 px start straight and are free to change. grain=False: step 2 between pixels off."""
import math, sys, torch, torch.nn as nn, torch.nn.functional as F; sys.path.insert(0, 'LABS/scale128/code'); from ingestor import Ingest; from grain import lines
D = torch.float64
def study(R, H, W, lag, grain):
    G, K, L, h, w = R.shape; X = R.transpose(1, 2).reshape(G, L, -1).to(D); m = X.mean(2, keepdim=True); X = X - m; C = X @ X.transpose(1, 2) / X.shape[2]; C = C + .02 * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) * torch.eye(L, dtype=D); ch = torch.linalg.cholesky(C); Pl = torch.cholesky_inverse(ch)
    if not grain: return m.float(), Pl.float(), None
    Z = torch.linalg.solve_triangular(ch, X, upper=False).reshape(G, L * K, h, w); T = torch.zeros(G, 2 * H, 2 * W, dtype=D); yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'); dy, dx = yy.flatten()[:, None] - yy.flatten(), xx.flatten()[:, None] - xx.flatten()
    for a in range(lag + 1):
        for b in range(-lag if a else 0, lag + 1):          # pairs (a,b) and (-a,-b) are the same number
            u, v = (Z[:, :, a:, b:], Z[:, :, :h - a, :w - b]) if b >= 0 else (Z[:, :, a:, :b], Z[:, :, :h - a, -b:]); T[:, a, b] = T[:, -a, -b] = (u * v).mean((1, 2, 3))
    T = torch.fft.irfft2(torch.fft.rfft2(T).real.clamp(min=0), s=(2 * H, 2 * W)); S = T[:, dy % (2 * H), dx % (2 * W)]          # no direction may carry less than no noise: keeps the matrix a true covariance
    return m.float(), Pl.float(), S
class Grain2(nn.Module):
    def __init__(s, K=10, A=12, r=6, floors=(.01, .05, .3), ch=(48, 96, 144), deep=1, lag=3, own=False, grain=True, L=17):
        super().__init__(); s.own, s.grain, s.lag, s.A, s.floors = own, grain, lag, A, floors if grain else (0,); c = torch.linspace(2, 15, K)[:, None]; w = torch.tensor([1.5, 3.])[torch.arange(K) % 2][:, None]; s.looks = nn.Parameter(torch.exp(-.5 * ((torch.arange(L) - c) / w) ** 2)); s.line = nn.Parameter(lines(A, r)); s.amp = nn.Parameter(torch.zeros(len(s.floors))); n = len(s.floors); s.net = Ingest(ch=ch, refs=False, deep=deep, L=n * (K + A + 1) + L); s.sc = nn.Parameter(torch.full((n * (K + A + 1) + L, 1, 1), .5))
    def forward(s, x, refs=None):
        B, L, H, W = x.shape; R = x[:, None] if s.own else refs; G = R.shape[0]; n = B // G; V = s.looks / s.looks.norm(dim=1, keepdim=True); K = V.shape[0]; r = s.line.shape[-1]; o = []; I = torch.eye(H * W, dtype=D)
        with torch.no_grad(): m, Pl, S = study(R, H, W, s.lag, s.grain); y0 = Pl @ (x.view(G, n, L, -1).transpose(1, 2).reshape(G, L, -1) - m)
        k = torch.einsum('kl,glm,km->gk', V, Pl, V)          # signal strength of each look on this scroll
        for i, f in enumerate(s.floors):
            with torch.no_grad():
                if S is None: y, dg, q = y0, x.new_ones(G), lambda l: (l ** 2).sum((1, 2)).expand(G, -1)
                else:
                    t = S.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1); P = torch.cholesky_inverse(torch.linalg.cholesky(S + f * t * I)).float(); y = (y0.reshape(G, L, n, -1) @ P[:, None]).view(G, L, -1); c = H // 2 * W + W // 2; dg = P[:, c, c]; ker = P[:, c].reshape(G, 1, H, W); q = None
            if q is None: l = s.line[:, None]; lp = F.pad(l, [1] * 4); cl = F.conv2d(ker.expand(-1, 1, -1, -1), lp, padding=r // 2 + 1); q = lambda l: torch.stack([(cl[:, a:a + 1] * F.pad(s.lineflip(l, a, H, W), [0, 0, 0, 0])).sum((1, 2, 3)) for a in range(s.A)], 1)
            e = torch.einsum('kl,glp->gkp', V, y).view(G, K, n, H, W).transpose(1, 2).reshape(B * K, 1, H, W); s2 = (k[:, :, None] * q(s.line).clamp(min=1e-3)[:, None]).repeat_interleave(n, 0).view(B, K, s.A, 1, 1); a = torch.exp(s.amp[i]); z = F.conv2d(e, s.line[:, None], padding=r // 2).view(B, K, s.A, H, W); l = (a * z - .5 * a * a * s2).logsumexp(1) - math.log(K)
            o += [e.view(B, K, H, W) / (k * dg[:, None]).sqrt().repeat_interleave(n, 0)[..., None, None], l, l.logsumexp(1, keepdim=True)]
        return s.net(torch.cat(o + [x], 1) * s.sc)
    def lineflip(s, l, a, H, W): r = l.shape[-1]; t = l.new_zeros(1, 1, H, W); y0, x0 = H // 2 - r // 2, W // 2 - r // 2; return F.pad(l[a].flip(0, 1)[None, None], (x0, W - r - x0, y0, H - r - y0)) if min(x0, y0, W - r - x0, H - r - y0) >= 0 else t
