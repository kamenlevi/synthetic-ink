"""reader128.py (lab scale128): today's reader with four switches. All off = the painter lab's px.build_net(HS) itself, untouched: same modules, same start weights, same output.
  refs    the COMPARER: the reader also gets K bare-papyrus crops of the same scroll (no labels) and judges each spot by how it differs from them. On the 17 raw layers (before the stem squeezes the depth away) and at every level: features whitened by the
          references' own mean and covariance (the textbook best detector of a weak signal in patterned noise); at the two coarsest levels also attention from the spot to the references.
          Every added path ends in a zero-start layer, so at step 0 the reader equals the one without references.
  width   channel multiplier of the 2D body (1 = today)
  deep    extra residual blocks a level (0 = today), zero-start
  norm    'bn' = today's running averages; 'gn' = group norm: nothing is averaged over the batch or remembered between scrolls
forward(x, refs=None): x (B,17,H,W); refs (G,K,17,h,w), one set for each group of B/G crops in order. THE CALLER must sort crops so that a group holds ONE scroll, and must keep every reference away from every crop, its twin and every scored letter (check_refs)."""
import sys, types
F = 'LABS/first_painters/code'
for p in ('/proxy', '/proxy4'):
    if F + p not in sys.path: sys.path.insert(0, F + p)
import px, stem3, torch, torch.nn as nn, torch.nn.functional as Fn
_a2 = types.SimpleNamespace(NETS=dict(S=(24, 48, 72, 96), L=(44, 88, 132, 176))); stem3.add(px, _a2)
BASE = (24, 48, 72, 96)
def isqrt(C, it=15):
    """inverse square root of covariance matrices (G,c,c): the coupled Newton-Schulz form (the plain form stops short at 5 rounds and blows up at 12; SKEPTIC_1 point 5). Products only, so it runs on the Mac's GPU"""
    n = C.flatten(1).norm(dim=1).view(-1, 1, 1); I = torch.eye(C.shape[1], device=C.device, dtype=C.dtype).expand_as(C); Y, Z = C / n, I
    for _ in range(it): T = .5 * (3 * I - Z @ Y); Y, Z = Y @ T, T @ Z
    return Z / n.sqrt()
class Compare(nn.Module):
    def __init__(s, c, attend, cout=None, d=32, heads=4, eps=.05):
        super().__init__(); s.eps, s.attend, s.h = eps, attend, heads; s.out = nn.Conv2d(c * (2 if attend else 1), cout or c, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        if attend: s.d = max(d, c // 2) // heads * heads; s.q, s.k, s.v = nn.Conv2d(c, s.d, 1), nn.Conv2d(c, s.d, 1), nn.Conv2d(c, c // heads * heads, 1); s.back = nn.Conv2d(c // heads * heads, c, 1)
    def forward(s, x, r, G):
        """x (B,c,H,W), r (G*K,c,h,w) from the same level; returns what to ADD"""
        B, c, H, W = x.shape; n = B // G; R = r.view(G, -1, c, *r.shape[-2:]).transpose(1, 2).reshape(G, c, -1).float(); m = R.mean(2, keepdim=True); Z = R - m; C = Z @ Z.transpose(1, 2) / Z.shape[2]
        C = C + (s.eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-5) * torch.eye(c, device=x.device); q = (x.view(G, n, c, H * W).transpose(1, 2).reshape(G, c, -1) - m); z = (isqrt(C) @ q).view(G, c, n, H, W).transpose(1, 2).reshape(B, c, H, W).clamp(-8, 8); o = [z]
        if s.attend:
            sp = lambda t, g: t.reshape(g, s.h, t.shape[1] // s.h, -1).transpose(2, 3); K = r.shape[0] // G; f = lambda t: t.view(G, K, t.shape[1], -1).transpose(1, 2).reshape(G, t.shape[1], 1, -1)
            Q = s.q(x).view(G, n, s.d, H * W).transpose(1, 2).reshape(G, s.d, 1, -1); a = Fn.scaled_dot_product_attention(sp(Q, G), sp(f(s.k(r)), G), sp(f(s.v(r)), G)); a = a.transpose(2, 3).reshape(G, -1, n, H, W).transpose(1, 2).reshape(B, -1, H, W); o.append(x - s.back(a))
        return s.out(torch.cat(o, 1))
def check_refs(crops, refs, G, gap):
    """crops [(scroll, y, x)] (for painted pairs: the place of BOTH twins), refs G lists of the same, gap in px between centres; stops on a mixed group or a reference too near ANY crop of the batch"""
    n = len(crops) // G; assert len(crops) == n * G and len(refs) == G
    for g in range(G):
        S = {c[0] for c in crops[g * n:(g + 1) * n]} | {q[0] for q in refs[g]}; assert len(S) == 1, f'group {g} mixes scrolls {S}'
        for q in refs[g]:
            for c in crops: assert c[0] != q[0] or max(abs(c[1] - q[1]), abs(c[2] - q[2])) >= gap, f'reference {q} lies too near crop {c}'
class Res(nn.Module):
    def __init__(s, c): super().__init__(); s.f = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=max(1, c // 24), bias=False), nn.GroupNorm(max(1, c // 12), c), nn.GELU(), nn.Conv2d(c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, c, 1)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s, x): return x + s.f(x)
def to_gn(m):
    for n, q in m.named_children():
        if isinstance(q, nn.BatchNorm2d): setattr(m, n, nn.GroupNorm(max(1, q.num_features // 12), q.num_features))
        else: to_gn(q)
class Reader128(nn.Module):
    def __init__(s, refs=False, width=1, deep=0, norm='bn'):
        super().__init__(); assert norm == 'gn' or not refs, 'references need group norm: batch norm would mix them into the crops\' statistics (SKEPTIC_1 point 11)'
        ch = tuple(int(round(c * width / 12)) * 12 for c in BASE); s.net = px.build_net(('stem',) + ch); s.on = bool(refs or deep)          # today's network first, so its start weights don't depend on the switches
        if norm == 'gn': to_gn(s.net.body)
        s.deep = nn.ModuleList([nn.Sequential(*[Res(c) for _ in range(deep)]) for c in ch]) if deep else None; s.cmp = nn.ModuleList([Compare(c, i >= 2) for i, c in enumerate(ch)]) if refs else None; s.raw = Compare(17, False, 16) if refs else None
    def enc(s, x, add=None):
        x = s.net.stem(x[:, None]); x = x if add is None else x + add; h = []
        for i, b in enumerate(s.net.body.e):
            x = b(x if i == 0 else Fn.max_pool2d(x, 2)); x = s.deep[i](x) if s.deep is not None else x; h.append(x)
        return h
    def forward(s, x, refs=None):
        if not s.on: return s.net(x)
        if s.cmp is None: h = s.enc(x)
        else:
            G, K = refs.shape[:2]; B = x.shape[0]; f = refs.flatten(0, 1); ax, af = s.raw(x, f, G), s.raw(f, f, G)
            if f.shape[-2:] == x.shape[-2:]: a = s.enc(torch.cat([x, f]), torch.cat([ax, af])); h, r = [t[:B] for t in a], [t[B:] for t in a]
            else: h, r = s.enc(x, ax), s.enc(f, af)
            h = [t + c(t, u, G) for c, t, u in zip(s.cmp, h, r)]
        x = h.pop(); b = s.net.body
        for d in b.d: x = d(torch.cat([Fn.interpolate(x, scale_factor=2.0, mode='nearest'), h.pop()], 1))
        return b.o(x)[:, 0]
def size(m): return sum(p.numel() for p in m.parameters())
if __name__ == '__main__':          # OFF = SAME: today's reader and the switched-off one, same seed: equal start, equal output, equal weights after 5 training steps
    torch.set_num_threads(1); import numpy as np
    def tr(make, n=5, **k):
        torch.manual_seed(7); m = make(); o = torch.optim.AdamW(m.parameters(), lr=px.LR, weight_decay=px.WD); g = torch.Generator().manual_seed(3); y0 = None
        for i in range(n):
            x = torch.randn(4, 17, 32, 32, generator=g); y = (torch.rand(4, 32, 32, generator=g) > .5).float(); z = m(x, **k); y0 = z.detach() if y0 is None else y0; l = Fn.binary_cross_entropy_with_logits(z, y); o.zero_grad(set_to_none=True); l.backward(); o.step()
        return y0, {q: v for q, v in m.state_dict().items()}, m
    a0, A, m = tr(lambda: px.build_net(('stem',) + BASE)); b0, B, r = tr(Reader128); B = {k[4:]: v for k, v in B.items()}; assert A.keys() == B.keys() and torch.equal(a0, b0) and all(torch.equal(A[k], B[k]) for k in A); print('OFF = SAME: start, output and weights after 5 steps identical;', size(r), 'weights')
    for k in (dict(deep=1), dict(refs=True, norm='gn'), dict(refs=True, deep=1, norm='gn')):
        b = dict(norm=k.get('norm', 'bn'))
        for mode in ('train', 'eval'):
            torch.manual_seed(7); p = Reader128(**b); torch.manual_seed(7); q = Reader128(**k); getattr(p, mode)(); getattr(q, mode)(); x = torch.randn(4, 17, 32, 32); f = torch.randn(2, 3, 17, 32, 32); d = float((p(x) - q(x, f)).detach().abs().max()); print(k, mode, ': at step 0 differs from the same reader without it by at most', d); assert d < 1e-5
    for c in (17, 24, 96, 384):          # HARD case: strongly linked channels, as real layers are; the floor eps is the one Compare uses; judged against the exact answer
        L = torch.randn(2, c, 4) * 3; X = L @ torch.randn(2, 4, 4 * c) + .3 * torch.randn(2, c, 4 * c); C = X @ X.transpose(1, 2) / (4 * c); C = C + (.05 * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-5) * torch.eye(c); e, V = torch.linalg.eigh(C.double()); E = (V / e.sqrt()[:, None]) @ V.transpose(1, 2); P = isqrt(C); err = float((P.double() - E).norm() / E.norm()); w = torch.linalg.eigvalsh(P.double() @ C.double() @ P.double()); print(f'whitening, {c} linked channels: relative error {err:.1e}, whitened variances {float(w.min()):.4f} to {float(w.max()):.4f}'); assert err < 1e-3
    x = torch.randn(4, 17, 32, 32); f = torch.randn(2, 3, 17, 32, 32); torch.manual_seed(1); q = Reader128(refs=True, norm='gn').eval(); [nn.init.normal_(c.out.weight, 0, .05) for c in list(q.cmp) + [q.raw]]; f2 = f.clone(); f2[1] += 1; f2[1, :, 3] *= 2; d = (q(x, f) - q(x, f2)).detach().abs().amax((1, 2)); assert float(d[:2].max()) == 0 and float(d[2:].min()) > 0; print('group 2 references touch only group 2 crops')
    check_refs([('a', 0, 0), ('a', 0, 500), ('b', 0, 0), ('b', 9, 9)], [[('a', 900, 0)], [('b', 900, 0)]], 2, 256)
    for bad in ([[('a', 100, 0)], [('b', 900, 0)]], [[('b', 900, 0)], [('b', 900, 0)]]):
        try: check_refs([('a', 0, 0), ('a', 0, 500), ('b', 0, 0), ('b', 9, 9)], bad, 2, 256); raise SystemExit('check_refs let a bad reference through')
        except AssertionError as e: print('refused, as it should:', e)
    for k in (dict(width=2, deep=1, norm='gn', refs=True), dict(width=4, deep=2, norm='gn', refs=True)): print(k, size(Reader128(**k)), 'weights')
