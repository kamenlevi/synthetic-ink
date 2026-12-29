"""big5.py (lab scale-BIG): the door with the FULL grain step. big4 un-links the layers first and cancels page grain after, the same for every layer. Here every pattern size gets its own 17 x 17 inverse, so a layer can be foretold from the other layers' neighbourhoods too.
How: products of all layer pairs up to `lag` px, faded in a straight line (stays a true covariance, up to edge counts), a floor, the inverse at every pattern size, and the finished filter faded out at `r` px. The fade of a true covariance is a true covariance: so a stroke's own answer can never turn negative.
Needs bare papyrus: K crops of the scroll; the more the better (full_study can be run once a scroll, over all its bare spots, and be kept)"""
import sys, torch, torch.nn.functional as F, big2 as big, big3, big4
def tri(lag, dev): d = torch.arange(-lag, lag + 1, device=dev); p = 1 - d.abs() / (lag + 1.); return d, p[:, None] * p
def cross(Z, lag):
    """Z (G,L,K,h,w) with mean 0 -> products (G,L,L,2lag+1,2lag+1), divided by the number of px pairs"""
    G, L, K, h, w = Z.shape; S = (h + lag, w + lag); P = 0
    for c in Z.split(8, 2): f = torch.fft.rfft2(c, s=S); P = P + torch.einsum('gikyx,gjkyx->gijyx', f, f.conj())
    d, _ = tri(lag, Z.device); a = torch.fft.irfft2(P, s=S)[..., d[:, None], d]; return a / ((h - d.abs())[:, None] * (w - d.abs()) * K)
MIX = (0., .1, .25, .5, .75, 1.)          # share of the simple description (same grain in every layer) mixed in
def spectra(Z, lag, n):
    """(G,L,K,h,w) -> S full (G,n,n/2+1,L,L) and its simple version: page grain averaged over the layers x layer links"""
    a = cross(Z, lag).to('cpu', torch.float64); d, p = tri(lag, 'cpu'); G, L = a.shape[:2]; f = lambda a: (lambda T: (T.__setitem__((..., (d % n)[:, None], d % n), a * p), torch.fft.rfft2(T).permute(0, 3, 4, 1, 2))[1])(a.new_zeros(*a.shape[:-2], n, n)); S = f(a); S = (S + S.mH) / 2; C0 = a[..., lag, lag]; I = torch.eye(L, dtype=a.dtype); q = f((a * torch.linalg.inv(C0 + 1e-3 * I)[..., None, None]).sum((1, 2)).view(G, 1, 1, 2 * lag + 1, -1) / L).real.clamp(min=0); return S, (q * C0[:, None, None]).to(S.dtype), C0.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1, 1)
def misfit(S, P, n, lo):
    """how badly S foretells papyrus with products P (Whittle: log det S + tr S^-1 P), a scroll"""
    wt = torch.full((n // 2 + 1,), 2.); wt[0] = wt[-1] = 1; w, v = torch.linalg.eigh(S); w = w.clamp(min=lo); return (((w.log() + ((v.mH @ P @ v).diagonal(dim1=3, dim2=4).real / w)).sum(-1)) * wt).sum((1, 2))
def full_study(Z, lag, r, floors):
    """-> [filter spectrum (G,L,L,n,n/2+1) per floor], n. In double precision on the processor: small and done once a step"""
    n = 2 * (lag + r) + 2; G, L, K = Z.shape[:3]; S, M, tr = spectra(Z, lag, n); I = torch.eye(L, dtype=torch.float64); best = torch.zeros(G, dtype=torch.long)
    if K > 1:          # the papyrus says itself how much detail it can carry: made from one half of the crops, tried on the other, both ways
        sc = 0; c = 2 * lag + 2          # a coarse grid holds everything links up to `lag` can say
        for a, b in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))): A, B, ta = spectra(Z[:, :, a], lag, c); P, _, _ = spectra(Z[:, :, b], lag, c); sc = sc + torch.stack([misfit((1 - m) * A + m * B + .1 * ta[..., None] * I, P + .1 * ta[..., None] * I, c, .1 * ta) for m in MIX])
        best = sc.argmin(0)
    else: best += len(MIX) - 1
    m = torch.tensor(MIX, dtype=torch.float64)[best].view(-1, 1, 1, 1, 1); full_study.mix = m.flatten().tolist(); w, v = torch.linalg.eigh((1 - m) * S + m * M); w = w.clamp(min=0); t = tr; o = []; e, q = tri(r, 'cpu')
    for fl in floors: k = torch.fft.irfft2(((v / (w + fl * t)[..., None, :]) @ v.mH).permute(0, 3, 4, 1, 2), s=(n, n))[..., (e % n)[:, None], e % n] * q; o.append(k.float().to(Z.device))
    return o
def full_filt(z, k):
    """z (G,L,N,H,W), k (G,L,L,2r+1,2r+1) -> the same shape; edges mirrored. By the Fourier transform: cost doesn't grow with r"""
    G, L, N, H, W = z.shape; r = k.shape[-1] // 2; q = F.pad(z.reshape(G * L, N, H, W), [r] * 4, mode='reflect').view(G, L, N, H + 2 * r, W + 2 * r); S = q.shape[-2:]; K = k.new_zeros(G, L, L, *S); e = torch.arange(-r, r + 1, device=k.device); K[..., (e % S[0])[:, None], e % S[1]] = k; return torch.fft.irfft2(torch.einsum('gijyx,gjnyx->ginyx', torch.fft.rfft2(K), torch.fft.rfft2(q)), s=S)[..., r:r + H, r:r + W]
class FullGrain(big4.SafeDoor):
    glag, gr = 12, 24          # the filter must reach further than a stroke is wide: cut at 6 px it undoes its own work (t_scan5.py)
    def forward(s, x, R):
        if not s.grain: return super().forward(x, R)
        G, n, L, H, Wd = x.shape; R = (x if not s.refs else R).float(); g0, s.grain = s.grain, False
        m, W, _ = s.study(R); s.grain = g0; un = lambda t: (W @ (t.transpose(1, 2).reshape(G, L, -1).float() - m)).view(G, L, -1, *t.shape[-2:]); z, zr = un(x), un(R); V = s.look @ W; k = V.norm(dim=2, keepdim=True); Vk = V / k; look = lambda t: torch.einsum('gkl,glnyx->gknyx', Vk, t); g = lambda t: t.reshape(G, -1, n, H, Wd).transpose(1, 2).reshape(G * n, -1, H, Wd); o = [g(look(z)), g(z)]
        lag, r = min(s.glag, zr.shape[-1] // 2 - 1), min(s.gr, zr.shape[-1] // 2 - 1)
        with torch.no_grad(): ks = full_study(zr, lag, r, s.floor)
        s.mix = full_study.mix
        for i, q in enumerate(ks):
            y, yr = full_filt(z, q), full_filt(zr, q); er = look(yr).reshape(G, s.K, -1).std(2) + 1e-4; o.append(g(look(y) / er.view(G, s.K, 1, 1, 1)))
            if s.J:
                sd = yr.reshape(G, L, -1).std(2).view(G, L, 1, 1, 1) + 1e-4; E, B = [s.energy(a.transpose(1, 2), b.transpose(1, 2), i) for a, b in ((z, y / sd), (zr, yr / sd))]; mu = B.mean((1, 3, 4), keepdim=True); sb = B.std((1, 3, 4), keepdim=True) + 1e-3; o.append(((E - mu) / sb).flatten(0, 1).clamp(-6, 6))
        o.append(k.log().view(G, 1, -1, 1, 1).expand(G, n, s.K, H, Wd).reshape(G * n, s.K, H, Wd)); return torch.cat(o, 1)
def mend(net): net.door.__class__ = FullGrain; net.door.floor = (.1, .4) if net.door.grain else (); return net
class Big5(big.Big):
    def __init__(s, **kw): super().__init__(**kw); mend(s)
if __name__ == '__main__':
    import wide; torch.set_num_threads(1); torch.manual_seed(0); g = torch.Generator().manual_seed(1); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True))
    # coarse unevenness shared by all layers, fine grain each layer's own: 'layers first, page after' can't tell the two apart, the full step can
    S = 48; bl = torch.exp(-.5 * (torch.arange(-12, 13) / 5.) ** 2); bl = (bl[:, None] * bl)[None, None]; bl /= bl.pow(2).sum().sqrt()
    mk = lambda n: (F.conv2d(torch.randn(n, 1, S + 24, S + 24, generator=g), bl).view(n, 1, S, S) * (1 + .1 * (torch.arange(17) - 8) / 8).view(1, 17, 1, 1) + F.conv2d(torch.randn(n * 17, 1, S + 2, S + 2, generator=g), torch.ones(1, 1, 3, 3) / 3).view(n, 17, S, S)).transpose(0, 1)[None]
    R, T = mk(8), mk(60); q = full_study(R, 12, 20, (.1,))[0]; sep = torch.zeros_like(q); kk = big4.Big4(**big.SIZES['B_small']).door.study(R.transpose(1, 2)); W = kk[1]; a, b = torch.meshgrid(torch.arange(S) - 23.5, torch.arange(S) - 23.5, indexing='ij'); u = (torch.sigmoid((5 - b.abs()) / .7) * torch.sigmoid((15 - a.abs()) / .7)); pr = torch.exp(-.5 * ((torch.arange(17) - 7) / 2.) ** 2); U = (pr[:, None, None] * u).view(1, 17, 1, S, S); dd = lambda f: float((U * f(U)).sum() / (T * f(U)).sum((0, 1, 3, 4)).std())
    fs = lambda t: torch.einsum('ij,jnyx->inyx', W[0] @ W[0], F.conv2d(F.pad(t[0].reshape(-1, 1, S, S), [3] * 4, mode='reflect'), kk[2][0][0][:, None]).view(17, -1, S, S))[None]; v = [dd(lambda t: t), dd(fs), dd(lambda t: full_filt(t, q))]; print('share of the simple description chosen', full_study.mix); print("known stroke on made-up papyrus whose layers lean: plain, big4's step, full step:", [round(z, 2) for z in v]); say('the full step finds what big4 misses', v[2] > 1.1 * v[1]); say('it is a true covariance: random patterns never answer below zero', min(float((n_ * full_filt(n_, q)).sum()) for n_ in torch.randn(20, 1, 17, 1, S, S, generator=g)) > 0)
    sys.stdout.flush(); x, m, R = wide.world(6, 2, 4, g, 'fibre'); n = Big5(**big.SIZES['B_small']); D = n.door(R[:, 2:], R[:, :2]); K = n.door.K; sp = [float(D[:, a:a + K].std()) for a in (0, K + 17, 2 * K + 17 + n.door.J * n.door.M)]; print('share of the simple description, 2 crops of 16 px', n.door.mix); print('spread of the read-outs on other bare crops (1 = right):', [round(z, 2) for z in sp]); say('spread right', all(.8 < z < 1.3 for z in sp)); z = n(x, R[:, :2]); z.sum().backward(); say('shape and gradients', z.shape == (6, 2, 16, 16)); print('ALL PASS' if all(ok) else 'FAILED')
