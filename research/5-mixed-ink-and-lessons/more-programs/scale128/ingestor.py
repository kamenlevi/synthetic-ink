"""ingest.py (lab scale128): THE INGESTOR, a reader rebuilt so that nothing in it caps what more letters can teach. Four parts, each can be switched off to see what it is worth.
  wide   WIDE DOOR: all 17 layers go in side by side as channels and stay available; today's stem hands on 16 numbers a pixel, made by 1,985 weights
  refs   KNOWS THE PAPYRUS: the same crop, whitened by bare papyrus of its own scroll, goes through the door beside the raw one
  bank   FILTERS MADE TO ORDER: every block owns a bank of E weight sets and mixes ONE filter set for each scroll from them. The weights grow with E, the work a crop hardly does; different papyri use different weights, so new lessons need not overwrite old ones
  no running averages anywhere (group norm); evidence map only: one number a pixel, no letter knowledge
forward(x, refs): x (B,17,H,W), refs (G,K,17,h,w) as in reader128.py (same caller's duties: one scroll a group, references far from every crop)"""
import torch, torch.nn as nn, torch.nn.functional as F, sys; sys.path.insert(0, 'LABS/scale128/code'); from reader128 import isqrt, Reader128, size
def white(x, refs, eps=.02):
    G, K, L = refs.shape[:3]; R = refs.transpose(1, 2).reshape(G, L, -1).float(); m = R.mean(2, keepdim=True); Z = R - m; C = Z @ Z.transpose(1, 2) / Z.shape[2]; C = C + eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) * torch.eye(L, device=x.device); W = isqrt(C); f = lambda t: (W @ (t.reshape(G, -1, L, *t.shape[-2:]).transpose(1, 2).reshape(G, L, -1) - m)).view(G, L, -1, *t.shape[-2:]).transpose(1, 2).reshape(-1, L, *t.shape[-2:]); return f(x), W
class Mix(nn.Module):
    """1x1 layer whose weights are mixed for each crop from a bank of E sets; E = 1 is a plain layer"""
    def __init__(s, a, b, E): super().__init__(); s.w = nn.Parameter(torch.randn(E, b, a) * a ** -.5); s.b = nn.Parameter(torch.zeros(E, b))
    def forward(s, x, g): W = torch.einsum('be,eoi->boi', g, s.w); B, c, H, Q = x.shape; return (W @ x.reshape(B, c, -1) + (g @ s.b)[..., None]).view(B, -1, H, Q)
class Block(nn.Module):
    def __init__(s, c, E, d): super().__init__(); s.n = nn.GroupNorm(max(1, c // 12), c); s.s = nn.Conv2d(c, c, 3, padding=1, groups=max(1, c // 12), bias=False); s.u, s.v = Mix(c, 2 * c, E), Mix(2 * c, c, E); s.g = nn.Linear(d, E) if E > 1 else None; s.k = nn.Parameter(torch.full((1, c, 1, 1), .2)); s.E = E
    def forward(s, x, code): g = torch.softmax(s.g(code), 1) if s.g is not None else x.new_ones(x.shape[0], 1); return x + s.k * s.v(F.gelu(s.u(s.s(s.n(x)), g)), g)
class Ingest(nn.Module):
    def __init__(s, ch=(24, 48, 72, 96), wide=True, refs=True, bank=1, deep=1, L=17, d=64):
        super().__init__(); s.refs, s.wide = refs, wide; q = L * (2 if refs else 1)
        if wide: s.door = nn.Conv2d(q, ch[0], 3, padding=1)
        else: import stem3; s.stem = stem3.Stem(); s.door = nn.Conv2d(16, ch[0], 3, padding=1)          # today's narrow first stage, for comparison
        s.code = nn.Sequential(nn.Linear(L * L if refs else L * 2, d), nn.GELU(), nn.Linear(d, d), nn.GELU()); B = lambda c: nn.ModuleList([Block(c, bank, d) for _ in range(deep)])
        s.e = nn.ModuleList([B(c) for c in ch]); s.dn = nn.ModuleList([nn.Conv2d(a, b, 1) for a, b in zip(ch, ch[1:])]); s.up = nn.ModuleList([nn.Conv2d(b + a, a, 1) for a, b in zip(ch, ch[1:])]); s.d = nn.ModuleList([B(c) for c in ch[:-1]]); s.o = nn.Sequential(nn.GroupNorm(max(1, ch[0] // 12), ch[0]), nn.GELU(), nn.Conv2d(ch[0], 1, 1))
    def forward(s, x, refs=None):
        B = x.shape[0]
        if s.refs: z, W = white(x, refs); code = s.code((W / W.flatten(1).norm(dim=1).view(-1, 1, 1) * 4).flatten(1)).repeat_interleave(B // refs.shape[0], 0)
        else: code = s.code(torch.cat([x.mean((2, 3)), x.std((2, 3))], 1))
        h = s.door(torch.cat([x, z], 1) if s.refs else x) if s.wide else s.door(s.stem(x[:, None])); H = []
        for i, bl in enumerate(s.e):
            h = h if i == 0 else s.dn[i - 1](F.max_pool2d(h, 2))
            for b in bl: h = b(h, code)
            H.append(h)
        h = H.pop()
        for i in reversed(range(len(s.d))):
            h = s.up[i](torch.cat([H.pop(), F.interpolate(h, scale_factor=2., mode='nearest')], 1))
            for b in s.d[i]: h = b(h, code)
        return s.o(h)[:, 0]
if __name__ == '__main__':
    torch.set_num_threads(1); x = torch.randn(4, 17, 32, 32); f = torch.randn(2, 3, 17, 32, 32)
    for n, k in dict(narrow=dict(wide=False, refs=False), wide=dict(refs=False), refs={}, bank=dict(bank=8), big=dict(ch=(96, 192, 384, 768), deep=2, bank=32)).items(): m = Ingest(**k); print(f'{n:7s} {size(m)/1e6:7.2f} M weights, output', tuple(m(x, f).shape))
