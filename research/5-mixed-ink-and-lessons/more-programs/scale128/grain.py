"""grain.py (lab scale128): THE GRAIN READER. The known best way to find a weak signal in patterned noise, built as a network: what bare papyrus can teach is worked out exactly for each scroll, only what must be learned is learned.
  1 STUDY     from bare crops of the same scroll (or from the crop itself, own=True): how its layers move together (17 x 17) and how neighbouring pixels move together (its grain)
  2 CANCEL    subtract from every voxel what the papyrus around it predicts; what is left can't be explained by papyrus. (Sigma^-1 x: exactly the residual of predicting each voxel from all others)
  3 COMPARE   K learned ink looks (depth profiles), each read out in units of its own noise, so a score means the same on every scroll
  4 STROKES   the evidence of each look is added up along short lines at A angles; then the looks and angles compete (log-sum-exp)
  5 a small net (ingestor.py's blocks) turns that into one ink number a pixel
grain=False leaves step 2's neighbour part out; strokes=False leaves step 4 out: for measuring what each is worth."""
import math, sys, torch, torch.nn as nn, torch.nn.functional as F; sys.path.insert(0, 'LABS/scale128/code'); from ingestor import Ingest
def study(R, H, W, eps=.02, lag=4, grain=True):
    """R (G,K,L,h,w) bare crops -> layer precision (G,L,L), pixel precision (G,HW,HW), both exact inverses"""
    G, K, L, h, w = R.shape; X = R.transpose(1, 2).reshape(G, L, -1).double(); m = X.mean(2, keepdim=True); X = X - m; C = X @ X.transpose(1, 2) / X.shape[2]; C = C + eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) * torch.eye(L).double(); e, V = torch.linalg.eigh(C); Pl = (V / e[:, None]) @ V.transpose(1, 2)
    if not grain: return m.float(), Pl.float(), None
    Z = ((V / e.sqrt()[:, None]).transpose(1, 2) @ X).view(G, L, K, h, w); f = torch.fft.rfft2(Z, s=(2 * h, 2 * w)); ac = torch.fft.irfft2((f.abs() ** 2).sum((1, 2)), s=(2 * h, 2 * w)); o = torch.fft.rfft2(torch.ones(h, w).double(), s=(2 * h, 2 * w)); n = torch.fft.irfft2(o.abs() ** 2, s=(2 * h, 2 * w)) * L * K; r = ac / n.clamp(min=1)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'); yy, xx = yy.flatten(), xx.flatten(); dy, dx = yy[:, None] - yy, xx[:, None] - xx; near = (dy.abs() <= lag) & (dx.abs() <= lag); S = r[:, dy % (2 * h), dx % (2 * w)] * near * (1 - dy.abs() / (4 * lag + 4.)).clamp(min=0) * (1 - dx.abs() / (4 * lag + 4.)).clamp(min=0)
    e, V = torch.linalg.eigh(S); e = e.clamp(min=0) + 3e-3 * e.mean(1, keepdim=True); return m.float(), Pl.float(), ((V / e[:, None]) @ V.transpose(1, 2)).float()
def lines(A=12, r=6, width=1.6):
    y, x = torch.meshgrid(torch.arange(-r, r + 1.), torch.arange(-r, r + 1.), indexing='ij'); t = torch.arange(A) * math.pi / A; d = (x * t.cos()[:, None, None] + y * t.sin()[:, None, None]).abs(); return ((d < width) & (x ** 2 + y ** 2 <= r * r + 1)).float()
class Grain(nn.Module):
    def __init__(s, K=24, A=12, r=6, ch=(48, 96, 144), deep=1, bank=1, own=False, grain=True, strokes=True, L=17):
        super().__init__(); s.own, s.grain, s.strokes = own, grain, strokes; c = torch.rand(K, 1) * 13 + 2; w = 1 + 3 * torch.rand(K, 1); s.looks = nn.Parameter(torch.exp(-.5 * ((torch.arange(L) - c) / w) ** 2)); s.gain = nn.Parameter(torch.zeros(1)); s.line = nn.Parameter(lines(A, r)[:, None]); s.A = A; n = K + (A + 1 if strokes else 0); s.net = Ingest(ch=ch, refs=False, bank=bank, deep=deep, L=n); s.sc = nn.Parameter(torch.tensor(.3))
    def forward(s, x, refs=None):
        B, L, H, W = x.shape; R = x[:, None] if s.own else refs; G = R.shape[0]; n = B // G
        with torch.no_grad(): m, Pl, Ps = study(R, H, W, grain=s.grain); y = x.view(G, n, L, -1).transpose(1, 2).reshape(G, L, -1) - m; y = (Pl @ y).view(G, L, n, -1); y = y if Ps is None else torch.einsum('glnp,gpq->glnq', y, Ps); y = y.transpose(1, 2).reshape(B, L, -1); d = 1. if Ps is None else Ps.diagonal(dim1=1, dim2=2).mean(1)
        V = s.looks / s.looks.norm(dim=1, keepdim=True); k = torch.einsum('kl,glm,km->gk', V, Pl, V); u = (k * (d if Ps is None else d[:, None])).clamp(min=1e-6).sqrt().repeat_interleave(n, 0); e = (torch.einsum('kl,blp->bkp', V, y) / u[..., None]).view(B, -1, H, W)          # evidence of each look, noise = 1
        if not s.strokes: return s.net(e)
        K = e.shape[1]; q = F.conv2d(e.reshape(B * K, 1, H, W), s.line, padding=s.line.shape[-1] // 2) / s.line.flatten(1).pow(2).sum(1).sqrt().view(1, -1, 1, 1); q = q.view(B, K, s.A, H, W); a = torch.exp(s.gain) * q; return s.net(torch.cat([e, a.logsumexp(1), a.flatten(1, 2).logsumexp(1, keepdim=True)], 1) * s.sc)
