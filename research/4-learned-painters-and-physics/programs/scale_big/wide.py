"""wide.py (lab scale-BIG): made-up worlds with a dial for BREADTH, built on fw.py. A scroll = its layer texture A, its grain (a small blur with its own widths and direction), its scanner noise, and its ink: brightness, sharpening, depth.
narrow = every scroll has F0's grain, noise and ink strength (only A and the ink's depth profile vary, as in F0)      broad = every scroll draws its own
Test kinds: F0 (lab scale-NET's file) | bright (ink only brightens, twice as strong, no sharpening: like 0139's clear ink) | fibre (long fibres on a 15 px kernel: a grain NEITHER world trains on, the only kind that gives a word) | rough (F0's ink, three times the scanner noise, finer grain) | broad"""
import math, torch, torch.nn.functional as F, fw
L, S, P = 17, 16, 5
def kern(sx, sy, th, P=P):
    """(G,) widths and angle -> (G,P,P) kernels with unit energy"""
    r = torch.arange(-(P // 2), P // 2 + 1).float(); y, x = torch.meshgrid(r, r, indexing='ij'); c, s = th.cos().view(-1, 1, 1), th.sin().view(-1, 1, 1); a, b = x * c + y * s, -x * s + y * c; k = torch.exp(-.5 * ((a / sx.view(-1, 1, 1)) ** 2 + (b / sy.view(-1, 1, 1)) ** 2)); return k / k.flatten(1).norm(dim=1).view(-1, 1, 1)
def draw_scrolls(G, g, kind):
    u = lambda a, b: a + (b - a) * torch.rand(G, generator=g); one = torch.ones(G); f0 = F.pad(fw.K3, [1] * 4).expand(G, -1, -1)
    if kind == 'narrow': return f0, .1 * one, 1.1 * one, .3 * one
    if kind == 'broad':
        amp = u(.3, 2.); gam = torch.where(torch.rand(G, generator=g) < .3, 0 * one, u(0, .6)); return kern(u(.45, 1.3), u(.45, 1.3), u(0, math.pi)), u(0, .25), amp, gam
    if kind == 'bright': return f0, .1 * one, 2.2 * one, 0 * one
    if kind == 'fibre': return kern(5. * one, .5 * one, u(0, math.pi), 15), .1 * one, 1.1 * one, .3 * one
    if kind == 'rough': return kern(.5 * one, .5 * one, 0 * one), .3 * one, 1.1 * one, .3 * one
def world(G, n, K, g, kind):
    """-> x (G,n,L,S,S), m, refs (G,K,L,S,S)"""
    A, u = fw.scroll(G, g); k, fl, amp, gam = draw_scrolls(G, g, kind); T = n + K; q = S + 2 + k.shape[-1] - 1; e = torch.randn(T * L, G, q, q, generator=g); X = F.conv2d(e, k[:, None], groups=G).transpose(0, 1).reshape(-1, 1, S + 2, S + 2); H = F.conv2d(X, fw.HP[None, None]).view(G, T, L, S, S); X = X[..., 1:-1, 1:-1].reshape(G, T, L, S, S); M = fw.bars(G * n, g); b = fw.soft(M).view(G, n, 1, S, S); v = lambda t: t.view(G, 1, 1, 1, 1)
    X[:, :n] += v(gam) * b ** 2 * H[:, :n]; X = X + v(fl) ** .5 * torch.randn(X.shape, generator=g); X = torch.einsum('gij,gtjp->gtip', A, X.reshape(G, T, L, -1)).view(G, T, L, S, S); X[:, :n] += v(amp) * u[:, None, :, None, None] * b; return X[:, :n], M[:, 1:-1, 1:-1].reshape(G, n, S, S), X[:, n:]
if __name__ == '__main__':
    torch.set_num_threads(1); f = lambda x, r: float((x.std((1, 2, 3, 4)) / r.std((1, 2, 3, 4))).mean())
    a = fw.world(60, 2, 2, torch.Generator().manual_seed(1), dict(amp=1.1, blur=True, fl=.1, gam=.3)); b = world(60, 2, 2, torch.Generator().manual_seed(1), 'narrow'); print('narrow against F0: spread of papyrus', round(float(a[2].std()), 3), round(float(b[2].std()), 3), '| crop / bare', round(f(a[0], a[2]), 3), round(f(b[0], b[2]), 3))
    nb = lambda t: float((t[..., 1:] * t[..., :-1]).mean() / (t ** 2).mean()); print('link between neighbouring px, F0 / narrow:', round(nb(a[2]), 3), round(nb(b[2]), 3), {k: round(nb(world(60, 2, 2, torch.Generator().manual_seed(1), k)[2]), 3) for k in ('broad', 'bright', 'fibre', 'rough')})
