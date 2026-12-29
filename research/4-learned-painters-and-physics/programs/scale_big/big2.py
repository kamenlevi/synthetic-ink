"""big.py (lab scale-BIG): THE WHOLE-SCROLL READER, two designs from one set of parts. Sizes run from .2M (made-up world, 16 px crops) to 100M+ (128 px crops).
DOOR (no weights to learn from labels; everything comes from bare papyrus of the same scroll):
  1 depth: how the 17 layers of bare papyrus move together (17 x 17), inverted
  2 grain: how neighbouring px move together, turned into a small filter that takes away what the neighbours predict; made from the bare crops' own spectrum, so it costs the same at any crop size
  3 energy: how strong the papyrus's OWN fine pattern is here, against bare papyrus (real clear ink sharpens it: lab match, lab learned). A linear reader can't see this
  4 looks: K learned depth profiles of ink, each read out in units of ITS OWN noise on THIS scroll, with its signal strength beside it (matched filter, once with and once without step 2)
A 'trans': patches -> tokens; every token sees every other (strokes add up); SCROLL TOKENS look at ALL crops of the scroll at once and hand back what ink and papyrus look like here
B 'hybrid': convolution blocks at full and half detail, attention only at the coarse level, the same scroll tokens; the same body runs `loops` times, each time seeing its own last ink guess
No running averages anywhere. forward(x, refs): x (G,n,L,H,W) n crops of each of G scrolls, refs (G,K,L,h,w) bare -> logits (G,n,H,W)"""
import math, torch, torch.nn as nn, torch.nn.functional as F
def isqrt(C, it=15):
    n = C.flatten(1).norm(dim=1).view(-1, 1, 1); I = torch.eye(C.shape[1], device=C.device, dtype=C.dtype).expand_as(C); Y, Z = C / n, I
    for _ in range(it): T = .5 * (3 * I - Z @ Y); Y, Z = Y @ T, T @ Z
    return Z / n.sqrt()
class Door(nn.Module):
    def __init__(s, K=16, L=17, lag=3, r=4, floor=(.03, .3), grain=True, refs=True, J=8, M=3):
        super().__init__(); s.lag, s.r, s.floor, s.grain, s.refs, s.J, s.M = lag, r, floor if grain else (), grain, refs, J, M; c = torch.linspace(1, L - 1, K)[:, None]; w = torch.tensor([1.5, 3., 5.])[torch.arange(K) % 3][:, None]
        s.look = nn.Parameter(torch.exp(-.5 * ((torch.arange(L) - c) / w) ** 2)); s.K = K; nf = max(1, len(s.floor)); s.out = K * (2 + len(s.floor)) + L + J * M * nf
        if J: s.a, s.b = [nn.Parameter(torch.randn(nf, J, 1, 3, 3) * .15) for _ in range(2)]; s.lay = nn.Parameter(torch.exp(-.5 * ((torch.arange(L) - torch.linspace(3, 13, M)[:, None]) / 5.) ** 2))
        if J:
            with torch.no_grad(): s.a[..., 1, 1] += 1; s.b[..., 1, 1] += 1
    @torch.no_grad()
    def study(s, R):
        G, K, L, h, w = R.shape; X = R.transpose(1, 2).reshape(G, L, -1); m = X.mean(2, keepdim=True); Z = X - m; C = Z @ Z.transpose(1, 2) / Z.shape[2]; C = C + (.02 * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-6) * torch.eye(L, device=X.device); W = isqrt(C); ks = []
        if s.grain:
            Y = (W @ Z).view(G, L * K, h, w); n = 32; S = (h + 2 * s.lag, w + 2 * s.lag); f = torch.fft.rfft2(Y, s=S); ac = torch.fft.irfft2((f.abs() ** 2).sum(1), s=S); d = torch.arange(-s.lag, s.lag + 1, device=X.device); cnt = (h - d.abs())[:, None] * (w - d.abs()) * L * K; a = ac[:, d][:, :, d] / cnt; T = a.new_zeros(G, n, n); T[:, d[:, None], d] = a; P = torch.fft.rfft2(T).real.clamp(min=0); q = torch.arange(-s.r, s.r + 1, device=X.device); t = a[:, s.lag, s.lag].view(-1, 1, 1)
            for fl in s.floor: k = torch.fft.irfft2(1 / (P + fl * t), s=(n, n))[:, q[:, None], q]; ks.append((k, k[:, s.r, s.r]))          # the filter's own noise: about k(0)
        return m, W, ks
    def filt(s, t, k):
        """t (G,C,H,W), k (G,k,k): every scroll its own filter; edges are filled by mirroring"""
        G, C, H, Wd = t.shape; return F.conv2d(F.pad(t, [s.r] * 4, mode='reflect').transpose(0, 1), k[:, None], groups=G).transpose(0, 1)
    def energy(s, z, y, i):
        """how strong the papyrus's own fine pattern is at every px: J products of two small learned filters, summed over the layers with M learned layer weights. z, y (G,n,L,H,W) -> (G,n,J*M,H,W)"""
        G, n, L, H, Wd = z.shape; f = lambda t, k: F.conv2d(t.reshape(-1, 1, H, Wd), k, padding=1).view(G * n, L, -1, H * Wd); q = f(z, s.a[i]) * f(y, s.b[i]); return torch.einsum('ml,bljp->bjmp', s.lay / L, q).reshape(G, n, -1, H, Wd)
    def forward(s, x, R):
        G, n, L, H, Wd = x.shape; R = x if not s.refs else R; K = R.shape[1]; m, W, ks = s.study(R.float()); un = lambda t: (W @ (t.transpose(1, 2).reshape(G, L, -1).float() - m)).view(G, L, -1, *t.shape[-2:]); z, zr = un(x), un(R); V = s.look @ W; k = V.norm(dim=2, keepdim=True); g = lambda t: t.reshape(G, -1, n, H, Wd).transpose(1, 2).reshape(G * n, -1, H, Wd); e = ((V / k) @ z.flatten(2)).view(G, s.K, n, H, Wd); o = [g(e), g(z)]
        for i, (q, v) in enumerate(ks or [(None, None)]):
            if q is not None:          # units: the spread each look really has on this scroll's bare papyrus after the same filter (the formula was off by .5 to 2.7 x: SKEPTIC_BIG_1.md 6)
                v = v.clamp(min=1e-4).sqrt(); er = s.filt(((V / k) @ zr.flatten(2)).view(G, s.K * K, *zr.shape[-2:]), q).reshape(G, s.K, -1).std(2) + 1e-4; o.append(g((s.filt(e.flatten(1, 2), q).reshape(e.shape)) / er.view(G, s.K, 1, 1, 1)))
            if s.J:
                y, yr = [t if q is None else (s.filt(t.flatten(1, 2), q) / v.view(-1, 1, 1, 1)).view_as(t) for t in (z, zr)]; E, B = [s.energy(a.transpose(1, 2), b.transpose(1, 2), i) for a, b in ((z, y), (zr, yr))]; mu = B.mean((1, 3, 4), keepdim=True); sd = B.std((1, 3, 4), keepdim=True) + 1e-3; o.append(((E - mu) / sd).flatten(0, 1).clamp(-6, 6))          # in units of this scroll's own bare papyrus
        o.append(k.log().view(G, 1, -1, 1, 1).expand(G, n, s.K, H, Wd).reshape(G * n, s.K, H, Wd)); return torch.cat(o, 1)
class Norm(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return x * s.g / (x.float().pow(2).mean(-1, keepdim=True) + 1e-6).sqrt().to(x.dtype)
class Att(nn.Module):
    def __init__(s, d, h, cross=False): super().__init__(); s.h, s.n = h, Norm(d); s.m = Norm(d) if cross else None; s.q, s.kv, s.o = nn.Linear(d, d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False); s.qn, s.kn = Norm(d // h), Norm(d // h)
    def forward(s, x, y=None, rot=None):
        B, T, d = x.shape; a = s.n(x); y = a if y is None else s.m(y); f = lambda t: t.view(t.shape[0], -1, s.h, d // s.h).transpose(1, 2); q = s.qn(f(s.q(a))); k, v = map(f, s.kv(y).chunk(2, -1)); k = s.kn(k)
        if rot is not None: q, k = spin(q, rot), spin(k, rot)
        return s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, d))
def spin(q, rot): c, si = rot; a, b = q.chunk(2, -1); return torch.cat([a * c - b * si, a * si + b * c], -1)
def rope(H, W, dh, dev, base=30.):
    """rotary positions in the page: half the pairs turn with y, half with x, along several directions, so 'on the same line' is easy to express"""
    p = dh // 2; f = base ** (-torch.arange(p, device=dev).float() / p) * 1.5; th = torch.arange(p, device=dev).float() * 2.39996; yy, xx = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing='ij'); a = (yy.flatten()[:, None] * th.sin() + xx.flatten()[:, None] * th.cos()) * f; return a.cos(), a.sin()
class MLP(nn.Module):
    def __init__(s, d, r=4): super().__init__(); s.n, s.a, s.b = Norm(d), nn.Linear(d, r * d, bias=False), nn.Linear(r * d, d, bias=False)
    def forward(s, x): return s.b(F.gelu(s.a(s.n(x))))
class Block(nn.Module):
    """crop tokens look at each other and at the scroll tokens; scroll tokens look at every token of every crop of their scroll"""
    def __init__(s, d, h, scroll=True):
        super().__init__(); s.a, s.f = Att(d, h), MLP(d); s.ga, s.gf = nn.Parameter(torch.full((d,), .1)), nn.Parameter(torch.full((d,), .1)); s.sc = scroll
        if scroll: s.r, s.w, s.u = Att(d, h, True), Att(d, h, True), MLP(d); s.gr, s.gw, s.gu = [nn.Parameter(torch.full((d,), .1)) for _ in range(3)]
    def forward(s, x, t, rot, G):
        x = x + s.ga * s.a(x, rot=rot)
        if s.sc: t = t + s.gw * s.w(t, x.reshape(G, -1, x.shape[-1])); t = t + s.gu * s.u(t); x = x + s.gr * s.r(x, t.repeat_interleave(x.shape[0] // G, 0))
        return x + s.gf * s.f(x), t
class CNX(nn.Module):
    def __init__(s, c, k=5, r=3): super().__init__(); s.d, s.n, s.a, s.b, s.g = nn.Conv2d(c, c, k, padding=k // 2, groups=c), nn.GroupNorm(1, c), nn.Conv2d(c, r * c, 1), nn.Conv2d(r * c, c, 1), nn.Parameter(torch.full((1, c, 1, 1), .1))
    def forward(s, x): return x + s.g * s.b(F.gelu(s.a(s.n(s.d(x)))))
class Res(nn.Module):
    """plain residual convolution, two 3 x 3 layers (v2: the net family that won the closest published test, 2411.17386)"""
    def __init__(s, c): super().__init__(); s.n, s.a, s.b, s.g = nn.GroupNorm(1, c), nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1), nn.Parameter(torch.full((1, c, 1, 1), .3))
    def forward(s, x): return x + s.g * s.b(F.gelu(s.a(F.gelu(s.n(x)))))
CNX = Res
class Big(nn.Module):
    def __init__(s, kind='trans', d=96, depth=4, heads=4, patch=2, fine=32, nt=8, scroll=True, loops=1, conv=1, K=16, grain=True, refs=True, L=17, J=8, half=0):
        super().__init__(); s.kind, s.p, s.loops = kind, patch, loops; s.door = Door(K=K, L=L, grain=grain, refs=refs, J=J); q = s.door.out + (1 if loops > 1 else 0); s.inp = nn.Conv2d(q, fine, 3, padding=1); s.fine = nn.Sequential(*[CNX(fine) for _ in range(conv)]); s.nt = nt; s.tok = nn.Parameter(torch.randn(1, nt, d) * .5); s.code = nn.Linear(L * L, d)
        if kind == 'trans': s.down = nn.Conv2d(fine, d, patch, patch); s.mid = None; up = d
        else: c = half or max(fine, d // 2); s.mid = nn.ModuleList([nn.Conv2d(fine, c, 2, 2), nn.Sequential(*[CNX(c) for _ in range(2 * conv)])]); s.down = nn.Conv2d(c, d, patch // 2, patch // 2); s.upm = nn.ModuleList([nn.Linear(d, c * (patch // 2) ** 2), nn.Sequential(*[CNX(c) for _ in range(2 * conv)])]); up = c
        s.bl = nn.ModuleList([Block(d, heads, scroll) for _ in range(depth)]); s.on = Norm(d); s.up = nn.Linear(d, fine * patch ** 2) if kind == 'trans' else nn.Conv2d(up, fine * 4, 1); s.last = nn.Sequential(*[CNX(fine) for _ in range(conv)]); s.o = nn.Conv2d(fine, 1, 1); s.h = heads
        nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def body(s, a, G, t):
        h = s.fine(s.inp(a)); H, W = h.shape[-2:]
        if s.mid is None: x = s.down(h)
        else: m = s.mid[1](s.mid[0](h)); x = s.down(m)
        hh, ww = x.shape[-2:]; x = x.flatten(2).transpose(1, 2); rot = rope(hh, ww, x.shape[-1] // s.h, x.device)
        for b in s.bl: x, t = b(x, t, rot, G)
        x = s.on(x).transpose(1, 2).reshape(x.shape[0], -1, hh, ww)
        if s.mid is None: u = F.pixel_shuffle(s.up(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(len(x), -1, hh, ww), s.p)
        else: y = s.upm[0](x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(len(x), -1, hh, ww); u = F.pixel_shuffle(s.up(s.upm[1](m + F.pixel_shuffle(y, s.p // 2))), 2)
        return s.o(s.last(h + u)), t
    def forward(s, x, refs=None):
        G, n, L, H, W = x.shape; a = s.door(x, refs)
        with torch.no_grad(): w = s.door.study((refs if s.door.refs else x).float())[1]; w = w / w.flatten(1).norm(dim=1).view(-1, 1, 1) * 4
        t = s.tok.expand(G, -1, -1) + s.code(w.flatten(1))[:, None]; z = None
        for i in range(s.loops): z, t = s.body(torch.cat([a, torch.tanh(z) if z is not None else a[:, :1] * 0], 1) if s.loops > 1 else a, G, t)
        return z.view(G, n, H, W)
SIZES = dict(A_small=dict(kind='trans', d=96, depth=3, fine=24), B_small=dict(kind='hybrid', d=96, depth=2, fine=24),
             A_18=dict(kind='trans', d=384, depth=4, heads=6, patch=4, fine=64, nt=32, conv=2, K=32), A_100=dict(kind='trans', d=640, depth=9, heads=10, patch=4, fine=96, nt=64, conv=2, K=48),
             B_19=dict(kind='hybrid', d=384, depth=4, heads=6, patch=4, fine=48, half=144, nt=32, conv=1, K=32), B_79=dict(kind='hybrid', d=640, depth=6, heads=10, patch=4, fine=64, half=224, nt=48, conv=2, K=32))
size = lambda m: sum(p.numel() for p in m.parameters())
fan = lambda p: p.shape[1] if p.dim() >= 2 else 0          # numbers that flow into one output number
def groups(net, kw, lr=2e-3, wd=.02):
    """a rate for every weight: lr x (width of the same weight in the small net lr was found on / width here), as in 2203.03466"""
    import re; key = lambda n: re.sub(r'\.\d+(?=\.|$)', '.#', n); ref, g, new = {}, {}, []
    with torch.device('meta'): b = Big(**{**SIZES['B_small' if kw.get('kind') == 'hybrid' else 'A_small'], **{k: kw[k] for k in ('scroll', 'loops', 'grain', 'refs', 'J') if k in kw}})
    for n, p in b.named_parameters(): ref[key(n)] = max(ref.get(key(n), 0), fan(p))
    for n, p in net.named_parameters(): k, f = key(n), fan(p); k in ref or new.append(n); r = min(1., ref.get(k, 0) / f) if f and ref.get(k) else 1.; g.setdefault((round(r, 4), p.dim() >= 2), []).append(p)
    if new: raise ValueError(f'no small counterpart: {new[:5]}')
    return [dict(params=v, lr=lr * r, base=lr * r, weight_decay=wd if d else 0.) for (r, d), v in g.items()]
if __name__ == '__main__':
    import fw, time; torch.set_num_threads(1); g = torch.Generator().manual_seed(1); x, m, r, A, u = fw.world(3, 4, 2, g); torch.manual_seed(0)
    # door: step 1 whitens depth; step 2 against the exact answer inside a crop; strength
    d = Door(); _, W, ks = d.study(fw.world(6, 0, 40, g)[2]); a = d(x, r); print('door channels', a.shape, 'spread of the read-outs on bare papyrus, without / with grain step (1 = right):', [round(float(v), 2) for v in (d(r, r)[:, :16].std(), d(r, r)[:, 33:49].std(), d(r, r)[:, 49:65].std())])
    for n in ('A_small', 'B_small'):
        q = Big(**SIZES[n]); [nn.init.normal_(q.o.weight, 0, .1)]; t = time.time(); z = q(x, r); z.sum().backward(); r2 = r.clone(); r2[1] *= 1.7; x2 = x.clone(); x2[2, 0] += 1; dz = (q(x, r2) - z).abs().amax((1, 2, 3)); dx = (q(x2, r) - z).abs().amax((2, 3)); print(n, round(size(q) / 1e6, 2), 'M', tuple(z.shape), 'scroll 1 papyrus moves scrolls', [bool(v > 1e-5) for v in dz], '| one crop of scroll 2 moves', [[bool(v > 1e-5) for v in w] for w in dx], round(time.time() - t, 1), 's')
