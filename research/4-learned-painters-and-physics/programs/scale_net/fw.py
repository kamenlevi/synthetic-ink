"""fw.py (lab scale-NET): THE FAIR MADE-UP WORLD 'F0', built on lab scale128's wall.py (same scroll textures, same ink looks, two strokes a crop, amp 1.1).
Papyrus: 17 layers mixed by a scroll's own matrix A, pixels linked by the grain K3.  Changes against wall.py, all switches:
  blur   the outline is blurred with the papyrus's own grain kernel (sum 1) before the ink is added: ink has no sharper edges than papyrus
  fl     plain scanner noise, share of the grain's own variance (layer-mixed, so the best possible score stays computable)
  gam    real ink's signature: inside strokes the papyrus's own finest pattern (X minus its 3x3 binomial blur) is turned up by gam x (blurred outline)^2
  var    papyrus's own strength wanders from spot to spot by this much (log units, `vlen` px): a stroke must then be told from a naturally strong spot. No exact best score with it (only an upper bound: field known)
Without var everything stays Gaussian given the outline, so ceil_f.py can compute the best possible score."""
import sys, math, torch, torch.nn.functional as F
L, S = 17, 16; AX = torch.arange(L).float()
K3 = torch.tensor([[.3, .5, .3], [.5, 1, .5], [.3, .5, .3]]); K3 = K3 / K3.norm(); KB = K3 / K3.sum(); BN = torch.tensor([1., 2, 1]); BN = BN[:, None] * BN / 16; HP = -BN.clone(); HP[1, 1] += 1
CFG = dict(amp=1.1, blur=True, fl=.10, gam=0.)
def prof(n, lo, hi, g): c = 2 + 13 * torch.rand(n, 1, generator=g); w = lo + (hi - lo) * torch.rand(n, 1, generator=g); p = torch.exp(-.5 * ((AX - c) / w) ** 2); return p / p.norm(dim=1, keepdim=True)
P2 = 20; _y, _x = torch.meshgrid(torch.arange(-1, S + 1).float(), torch.arange(-1, S + 1).float(), indexing='ij')
def bars(n, g):
    """n crops -> outline on 18 x 18 (one px margin for the blur)"""
    t = torch.rand(n, 2, generator=g) * 3.1416; o = (torch.rand(n, 2, generator=g) - .5) * 10; d = ((_x - 7.5) * t.cos()[..., None, None] + (_y - 7.5) * t.sin()[..., None, None] - o[..., None, None]).abs().amin(1); return (d < 1.6).float()
def soft(M, blur=True): return F.conv2d(M[:, None], KB[None, None])[:, 0] if blur else M[:, 1:-1, 1:-1]
def field(n, g, sd, s):
    """n smooth maps exp(sd x h), h of unit spread and correlation length s px: papyrus's own pattern is stronger here, weaker there (real spots differ by about 23 %, lab fine)"""
    r = int(3 * s); k = torch.exp(-.5 * (torch.arange(-r, r + 1.) / s) ** 2); k = k / k.norm(); z = torch.randn(n, 1, S + 2 + 2 * r, S + 2 + 2 * r, generator=g); return torch.exp(sd * F.conv2d(F.conv2d(z, k[None, None, None]), k[None, None, :, None])[:, 0])
def scroll(G, g, r=4, lo=1.5, hi=4.):
    V = prof(G * r, .8, 4., g).view(G, r, L); a = 1.5 + 3 * torch.rand(G, r, 1, generator=g); return torch.eye(L) + ((V * a).transpose(1, 2) @ V), prof(G, lo, hi, g)
def world(G, n, K, g, cfg=CFG, draw=bars):
    """G scrolls -> x (G,n,L,S,S) raw units, m (G,n,S,S) outline, refs (G,K,L,S,S) bare, A, u"""
    A, u = scroll(G, g); T = n + K; e = torch.randn(G * T * L, 1, S + 4, S + 4, generator=g); X = F.conv2d(e, K3[None, None]); H = F.conv2d(X, HP[None, None]).view(G, T, L, S, S); X = X[:, :, 1:-1, 1:-1].reshape(G, T, L, S, S); M = draw(G * n, g); b = soft(M, cfg['blur']).view(G, n, 1, S, S)
    if cfg.get('var'): h = field(G * T, g, cfg['var'], cfg.get('vlen', 3.)).view(G, T, 1, S + 2, S + 2); H = H * h[..., 1:-1, 1:-1]; X = X * h[..., 1:-1, 1:-1]
    if cfg['gam']: X[:, :n] += cfg['gam'] * b ** 2 * H[:, :n]
    if cfg['fl']: X = X + cfg['fl'] ** .5 * torch.randn(X.shape, generator=g)
    X = torch.einsum('gij,gtjp->gtip', A, X.reshape(G, T, L, -1)).view(G, T, L, S, S); X[:, :n] += cfg['amp'] * u[:, None, :, None, None] * b
    return X[:, :n], M[:, 1:-1, 1:-1].reshape(G, n, S, S), X[:, n:], A, u
def auc(p, m):
    """p, m (B,N): per crop, nan where under 9 ink or bare px (toy.auc's rule)"""
    N = p.shape[1]; m = (m > .5).double(); r = (p.argsort(stable=True, dim=1).argsort(1).double() + N - 1 - (-p).argsort(stable=True, dim=1).argsort(1).double()) / 2; k = m.sum(1); a = ((r * m).sum(1) / k.clamp(min=1) - (k - 1) / 2) / (N - k).clamp(min=1); a[(k <= 8) | (k >= N - 8)] = float('nan'); return a
def opmat(ker, a, b):
    """matrix of 'valid' correlation from an a x a field to b x b"""
    I = torch.eye(a * a, dtype=torch.float64).view(a * a, 1, a, a); return F.conv2d(I, ker.double()[None, None])[:, 0].reshape(a * a, b * b).T
E0 = opmat(K3, 20, 18); IN = torch.arange(18 * 18).view(18, 18)[1:-1, 1:-1].flatten(); B0 = E0[IN]; HB = opmat(HP, 18, 16) @ E0; P00, Q, R = B0 @ B0.T, HB @ B0.T, HB @ HB.T
def cov(b, gam, fl):
    """(B,N) blurred outlines -> pixel covariance of each crop, exact"""
    c = b.double() ** 2; I = torch.eye(S * S, dtype=torch.float64); q = c[:, :, None] * Q; T = (P00 + fl * I).expand(len(b), -1, -1); return T + gam * (q + q.transpose(1, 2)) + gam ** 2 * c[:, :, None] * R * c[:, None] if gam else T
if __name__ == '__main__':
    torch.set_num_threads(1); g = torch.Generator().manual_seed(0); cfg = dict(CFG, gam=.5)
    # covariance formula against 40,000 drawn crops with one fixed outline
    M = bars(1, g); f = lambda n, g: M.expand(n, -1, -1); n = 0; C = 0
    import types; e = 0
    for _ in range(20): x, m, r, A, u = world(125, 1, 0, g, dict(cfg, amp=0.), f); z = torch.linalg.solve(A, x.view(125, L, -1)).reshape(-1, 256).double(); C = C + z.T @ z; n += len(z)
    T = cov(soft(M).view(1, -1), .5, .1)[0]; print('cov check: largest gap', float((C / n - T).abs().max()), 'expected noise about', float(T.diagonal().max() * (2 / n) ** .5 * 4))
    # size of the signature: log rise of FINE strength in the stroke's core
    v = opmat(HP, 16, 14); core = lambda b: b.view(-1, 16, 16)[:, 1:-1, 1:-1].reshape(len(b), -1) > .95
    b = soft(bars(300, g)).view(300, -1)
    for gam in (.1, .15, .2, .25, .3):
        for fl in (0., .1): c1 = torch.einsum('ij,bjk,ik->bi', v, cov(b, gam, fl), v); c0 = torch.einsum('ij,jk,ik->i', v, cov(b[:1], 0, fl)[0], v); k = core(b); print(f'gam {gam} noise {fl}: FINE log ratio in the core {float((.5 * (c1 / c0).log())[k].mean()):+.3f}, outside {float((.5 * (c1 / c0).log())[b.view(-1, 16, 16)[:, 1:-1, 1:-1].reshape(300, -1) < .05].mean()):+.3f}')
