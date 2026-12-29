"""door_addon.py (lab scale-NET): a drop-in for kill.py's Addon (lab scale128): x (B,17,H,W) -> one number a px, exactly zero at the start, about 10 M weights, the same 7 blocks at 32 x 32.
What differs is only the first step. Before anything is learned, the crop's own papyrus is studied and cancelled:
  z = layers un-linked (what layer l holds that layers 0..l-1 don't foretell)      y = z with the grain cancelled (what the 7 x 7 px around don't foretell), divided by its MEASURED spread in this crop (theory is off by up to 2.7 x on fibres: lab scale-BIG's skeptic), at two strengths (.1 gentle, .005 sharp; measured on 8 bare Paris 4 crops, t_floor2.py)
  DOOR 1  learned depth looks read z and y: brightness, in units of this papyrus's own noise
  DOOR 2  small learned filters of z times small learned filters of y, summed over the layers with learned weights: how strong the fine pattern is here, whether the ink sharpens the papyrus's pattern or adds its own
Each 4 px cell keeps means, and log energy of the looks; as such and against the crop's own quiet part, as in kill.py.
`wide` = number of front channels. front(x) = everything before the first learned mixing (s.p's input), always in full precision, whatever autocast says around it; body(h) = the rest, may run in half precision; forward = body(front(x)).
The study uses the crop itself (16,384 px), so ink in the crop is studied too: that blunts it a little, and needs no reference crops."""
import torch, torch.nn as nn, torch.nn.functional as F
D = torch.float64; R = 3; LAG = 2 * R          # a 7 x 7 window needs the links between px up to 6 apart
def tables():
    w = torch.arange(-R, R + 1); dy, dx = [t.flatten() for t in torch.meshgrid(w, w, indexing='ij')]; ay, ax = dy[:, None] - dy, dx[:, None] - dx; return (ay + LAG) * (2 * LAG + 1) + ax + LAG
IDX = tables()
@torch.no_grad()
def study(x, floors, eps=.01):
    """x (B,L,H,W) -> z (B,L,H,W), [grain filter (B,1,7,7) per floor]. Products on x's own device, the small matrices on the CPU in double precision"""
    B, L, H, W = x.shape; X = x.flatten(2).float(); X = X - X.mean(2, keepdim=True); C = (X @ X.transpose(1, 2) / X.shape[2]).cpu().to(D); C = C + (eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-6) * torch.eye(L, dtype=D); ch = torch.linalg.cholesky(C); Wh = torch.linalg.solve_triangular(ch, torch.eye(L, dtype=D).expand(B, -1, -1), upper=False).float().to(x.device); z = (Wh @ X).view(B, L, H, W); f = torch.fft.rfft2(z, s=(2 * H, 2 * W)); a = torch.fft.irfft2((f.real ** 2 + f.imag ** 2).mean(1), s=(2 * H, 2 * W)) / (H * W); o = []
    i, j = (torch.arange(-LAG, LAG + 1, device=x.device) % (2 * n) for n in (H, W)); T = a[:, i[:, None], j].flatten(1).cpu().to(D); t = T[:, T.shape[1] // 2].view(-1, 1, 1); I = torch.eye(len(IDX), dtype=D); S = T[:, IDX]          # links divided by the full px count: always a true covariance
    for f in floors: p = torch.linalg.solve(S + (f * t + 1e-9) * I, I[len(I) // 2].expand(B, -1)[..., None])[..., 0]; p = p / p[:, len(I) // 2:len(I) // 2 + 1].clamp(min=1e-9).sqrt(); o.append(p.view(B, 1, 2 * R + 1, 2 * R + 1).float().to(x.device))
    return z, Wh, o
class Block(nn.Module):
    """kill.py's block, unchanged"""
    def __init__(s, w): super().__init__(); s.d = nn.Conv2d(w, w, 7, padding=3, groups=w); s.g = nn.Parameter(torch.ones(1, w, 1, 1)); s.a = nn.Conv2d(w, 4 * w, 1); s.c = nn.Parameter(torch.zeros(1, 4 * w, 1, 1)); s.b = nn.Conv2d(4 * w, w, 1)
    def forward(s, x):
        h = s.d(x); h = (h - h.mean(1, keepdim=True)) * s.g / torch.sqrt(h.var(1, keepdim=True) + 1e-5); h = F.gelu(s.a(h)); e = torch.sqrt((h * h).mean((2, 3), keepdim=True) + 1e-6); return x + s.b(h + s.c * h * e / (e.mean(1, keepdim=True) + 1e-6))
class DoorAddon(nn.Module):
    def __init__(s, w=416, depth=7, K=24, J=16, floors=(.005, .1), L=17):
        super().__init__(); s.fl, s.J, n = floors, J, len(floors); c = torch.linspace(1, 16, K)[:, None]; wd = torch.tensor([1., 2., 4.])[torch.arange(K) % 3][:, None]; s.looks = nn.Parameter(torch.exp(-.5 * ((torch.arange(L) - c) / wd) ** 2)); s.a = nn.Parameter(torch.randn(J, 1, 3, 3) * .15); s.b = nn.Parameter(torch.randn(n * J, 1, 3, 3) * .15); s.lw = nn.Parameter(torch.zeros(n * J, L))
        with torch.no_grad(): s.a[:, 0, 1, 1] += 1; s.b[:, 0, 1, 1] += 1; s.lw.normal_(0, .5)
        m = 2 * (n + 1) * K + n * J; s.wide = 2 * m; s.q = nn.Conv2d(m, 1, 1); s.p = nn.Conv2d(2 * m, w, 1); s.t = nn.ModuleList([Block(w) for _ in range(depth)]); s.o = nn.Conv2d(w, 16, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def front(s, x):
        """x (B,17,H,W) -> (B, 2m, H/4, W/4), float32; autocast is switched off inside"""
        with torch.autocast(x.device.type, enabled=False): return s._front(x.float())
    def _front(s, x):
        B, L, H, W = x.shape; z, Wh, P = study(x, s.fl); V = s.looks @ Wh.transpose(1, 2); V = V / V.norm(dim=2, keepdim=True); za = F.conv2d(z.reshape(B * L, 1, H, W), s.a, padding=1).view(B, L, s.J, H, W); ez = (V @ z.flatten(2)).view(B, -1, H, W); f = [F.avg_pool2d(ez, 4), .5 * torch.log(F.avg_pool2d(ez * ez, 4) + 1e-3)]; zp = F.pad(z, [R] * 4, mode='reflect')          # looks before cancelling too: wide strokes that are only brighter live in the long waves that cancelling mutes
        for i, p in enumerate(P):
            y = F.conv2d(zp.transpose(0, 1), p, groups=B).transpose(0, 1); y = y / y.std((1, 2, 3), keepdim=True).clamp(min=1e-3); e = (V @ y.flatten(2)).view(B, -1, H, W); yb = F.conv2d(y.reshape(B * L, 1, H, W), s.b[i * s.J:(i + 1) * s.J], padding=1).view(B, L, s.J, H, W); lw = torch.softmax(s.lw[i * s.J:(i + 1) * s.J], 1); q = torch.einsum('bljhw,bljhw,jl->bjhw', za, yb, lw); f += [F.avg_pool2d(e, 4), .5 * torch.log(F.avg_pool2d(e * e, 4) + 1e-3), F.avg_pool2d(q, 4)]
        h = torch.cat(f, 1); a = torch.softmax(s.q(h).flatten(2), 2).view(B, 1, H // 4, W // 4); return torch.cat([h, h - (h * a).sum((2, 3), keepdim=True)], 1)
    def body(s, h):
        h = s.p(h)
        for b in s.t: h = b(h)
        return F.pixel_shuffle(s.o(h), 4)[:, 0]
    def forward(s, x): return s.body(s.front(x))
if __name__ == '__main__':
    import sys, time; torch.set_num_threads(1); torch.manual_seed(0); dev = sys.argv[1] if len(sys.argv) > 1 else 'cpu'; g = torch.Generator().manual_seed(1)
    # papyrus with known links: grain (3 x 3 blur) and layers (random mix); one half of the picture has its finest pattern turned up by 17 %
    A = torch.eye(17) + .4 * torch.randn(17, 17, generator=g); k = torch.tensor([[.3, .5, .3], [.5, 1, .5], [.3, .5, .3]]); e = F.conv2d(torch.randn(2 * 17, 1, 130, 130, generator=g), k[None, None] / k.norm())[:, 0].view(2, 17, 128, 128); e = e + .3 * torch.randn(e.shape, generator=g); fine = e - F.avg_pool2d(e, 3, 1, 1); up = e.clone(); up[..., 64:] += .3 * fine[..., 64:]; x = torch.einsum('ij,bjhw->bihw', A, up).to(dev)
    z, Wh, P = study(x, (.005, .1)); C = torch.cov(z[0].flatten(1).cpu()); print('layers un-linked: largest link left', float((C - torch.eye(17)).abs().max()))
    y = F.conv2d(z.transpose(0, 1), P[0], padding=R, groups=2).transpose(0, 1); s = lambda t: float((t[..., 1:] * t[..., :-1]).mean() / (t ** 2).mean()); print(f'link between neighbouring px: before {s(z):+.3f}, after cancelling {s(y):+.3f} (the inverse is negative by design)'); r = lambda t: float((t[..., 70:122] ** 2).mean() / (t[..., 6:58] ** 2).mean()) ** .5; print(f'the 17 % turned-up half shows as x {r(z):.3f} in z, x {r(y):.3f} in y')
    m = DoorAddon().to(dev); print('weights', sum(p.numel() for p in m.parameters()) / 1e6, 'M'); o = m(x); assert o.shape == (2, 128, 128) and float(o.detach().abs().max()) == 0; print('zero effect at the start: OK'); t = time.time(); m(x).sum().backward(); print('largest gradient at the last layer', float(m.o.weight.grad.abs().max())); torch.nn.init.normal_(m.o.weight, 0, .01); m.zero_grad(); m(x).pow(2).mean().backward(); print('every part gets a gradient:', all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())); print(f'{time.time()-t:.1f} s')
