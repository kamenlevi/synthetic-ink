"""v2 (after diagnostic 0 / 0b: argus3 reads a depth-ordered 2-16 px pattern) = family.py + band 8-16 px, a depth-coherent generated field (film), and a rough surface rise.
TUNERS T_theta, 'statistical ink': transforms the TARGET's own papyrus inside a letter mask. No foreign pixels, no residual bank.
apply(x, tv, Th, seed, s0): x (N, L, S, S) uint8/float target (air at HIGH layer), tv (N, S, S) soft teacher field of the letter (0..255), Th dict name -> (N,) or scalar.
Order: taper w -> local surface h -> low part shifted by the rise dz -> per-band per-shell gains (coherence- and patch-modulated) -> cross-layer mixing
-> tail reshaping -> level -> own-texture resynthesis (target's own fine band, circularly displaced inside the same block) -> out = x + w (T(x) - x) -> dither (last).
strength = 0 (w = 0) or theta = neutral returns x byte for byte."""
import numpy as np, torch, torch.nn.functional as F
BSG = (.5, 1., 2., 4., 8., 16.); NB = 6
SPEC = [(f'g{b}{s}', -.7, .7, 0.) for b in range(6) for s in ('d', 's', 'a')] + [      # log gain, band b, shell d(eep) / s(urface) / a(ir)
    ('dz', -.5, 1.5, 0.), ('lvd', -6, 6, 0.), ('lvs', -6, 8, 0.), ('lva', -6, 8, 0.),   # surface rise (layers), level per shell (grey)
    ('tp', -.5, .8, 0.), ('tn', -.5, .8, 0.),                                            # stretch of the positive / negative detail tail
    ('rho', -.35, .35, 0.), ('coh', -.6, .6, 0.),                                        # cross-layer mixing (+ = smoother in depth), orientation-coherent gain
    ('rs', 0., .6, 0.),                                                                  # share of the fine bands (b0, b1) resynthesised from the target's own texture
    ('mj', 0., .5, 0.), ('ml', 2., 12., 6.),                                             # patchiness: log-gain sd, length px
    ('er', -3., 3., 0.), ('tw', .5, 5., 1.5), ('sc', 1.2, 4., 2.),
    ('fa', 0., 16., 0.), ('fb', -10., 10., 0.), ('fr', -5., 5., 0.), ('fw', .8, 5., 2.), ('fo', 0., 1.2, 0.), ('fl', 1.5, 10., 4.), ('fs', -1., 1., 0.),   # generated film: field sd + mean (grey), depth centre / width (layers), opposite lobe, length px, skew
    ('dr', 0., 2., 0.), ('dl', 1.5, 10., 4.), ('fc', 0., 1., 0.)]                        # rough rise sd (layers), its length px, share of the field tied to the target's own 2-8 px pattern                       # edge offset px, taper px, shell width (layers)
NAMES = [s[0] for s in SPEC]; LO = np.array([s[1] for s in SPEC]); HI = np.array([s[2] for s in SPEC]); NEUTRAL = np.array([s[3] for s in SPEC]); D = len(SPEC)
def _k(s, dev): r = max(1, int(np.ceil(3 * s))); x = torch.arange(-r, r + 1, dtype=torch.float32, device=dev); k = torch.exp(-x * x / (2 * s * s)); return k / k.sum()
def blur(x, s):
    if s > 8: y = F.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]), 4); return F.interpolate(blur(y, s / 4), scale_factor=4, mode='bilinear', align_corners=False).reshape(x.shape)
    sh = x.shape; f = x.reshape(-1, 1, *sh[-2:]); k = _k(s, x.device); r = len(k) // 2
    return F.conv2d(F.conv2d(F.pad(f, (r, r, r, r), mode='reflect'), k[None, None, None, :]), k[None, None, :, None]).reshape(sh)
def surface(x, s0=13.5):
    """local half-max papyrus -> air height from the sigma-3 px smoothed column; papyrus peak in [s0-7, s0+1], air minimum above; fallback s0."""
    p = blur(x, 3.); N, L, S, _ = p.shape; a, b = int(s0 - 7), int(s0 + 2); pk, kp = p[:, a:b].max(1); kp = kp + a
    z = torch.arange(L, device=x.device).view(1, L, 1, 1); far = torch.where((z > kp[:, None]) & (z <= kp[:, None] + 10), p, torch.full_like(p, 1e6)); mn, km = far.min(1); lv = (pk + mn) / 2
    ok = (p >= lv[:, None]) & (z >= kp[:, None]) & (z < km[:, None]); k = (z * ok).amax(1, keepdim=True).clamp(max=L - 2)
    v0, v1 = p.gather(1, k)[:, 0], p.gather(1, k + 1)[:, 0]; h = k[:, 0] + ((v0 - lv) / (v0 - v1).clamp(min=1e-3)).clamp(0, 1)
    h = torch.where(pk - mn < 6, torch.full_like(h, s0), h); return blur(h, 4.)
def prep(x, s0=13.5):
    """theta-independent part (cached during the search)."""
    x = x.float(); G = [x] + [blur(x, s) for s in BSG]; B = [G[i] - G[i + 1] for i in range(NB)]; g = G[2]
    gx = F.pad(g[..., 2:] - g[..., :-2], (1, 1)) / 2; gy = F.pad(g[..., 2:, :] - g[..., :-2, :], (0, 0, 1, 1)) / 2
    a, b, d = blur(gx * gx, 3.), blur(gy * gy, 3.), blur(gx * gy, 3.); coh = torch.sqrt((a - b) ** 2 + 4 * d * d) / (a + b + 1e-3)
    return dict(x=x, B=B, low=G[NB], h=surface(x, s0), coh=coh - coh.mean((1, 2, 3), keepdim=True), s0=s0)
def taper(tv, er, tw):
    m = (tv >= 128).float(); s = blur_var(m, tw); q = .5 - er / (2.5 * tw + 1e-6); return ((s - q.clamp(.05, .95)) * 2.5 + .5).clamp(0, 1)
def blur_var(m, tw):
    """per-sample taper width: linear blend over a small sigma grid."""
    gr = (.5, 1., 2., 3.5, 5.); Y = torch.stack([blur(m, s) for s in gr]); t = tw.view(-1).clamp(.5, 5.); o = torch.zeros_like(m)
    for i in range(4):
        f = ((t - gr[i]) / (gr[i + 1] - gr[i])); q = ((f >= 0) & (f <= 1) & ((f > 0) | (i == 0))).float() ; o = o + (q.view(-1, 1, 1) * ((1 - f.view(-1, 1, 1)) * Y[i] + f.view(-1, 1, 1) * Y[i + 1]))
    return o
def shift_z(v, dz):
    L = v.shape[1]; z = torch.arange(L, device=v.device).view(1, L, 1, 1) - dz; z = z.clamp(0, L - 1); k = z.floor().long().clamp(max=L - 2); f = z - k; k = k.expand(v.shape); return v.gather(1, k) * (1 - f) + v.gather(1, k + 1) * f
@torch.no_grad()
def apply(P, tv, Th, seed=0, strength=1., dither=True, weight=None):
    """P = prep(x); Th (N, D) tensor. Returns float32 integers in [0, 255]."""
    x = P['x']; N, L, S, _ = x.shape; dev = x.device; T = {n: Th[:, i].view(N, 1, 1, 1).float() for i, n in enumerate(NAMES)}; rg = torch.Generator().manual_seed(int(seed))
    w = (taper(tv.float(), T['er'].view(N, 1, 1), T['tw'].view(N, 1, 1)) if weight is None else weight) * strength; w = w[:, None]
    nz = torch.randn(N, S, S, generator=rg).to(dev); n1, n2 = blur(nz, 3.), blur(nz, 9.); a = ((T['ml'] - 2) / 10)[:, 0]; nf = n1 / n1.std((1, 2), keepdim=True) * (1 - a) + n2 / n2.std((1, 2), keepdim=True) * a
    pm = (T['mj'] * nf[:, None]).clamp(-1.2, 1.2); r = torch.arange(L, device=dev).view(1, L, 1, 1) - P['h'][:, None]
    wa = torch.sigmoid((r - .5) / (T['sc'] / 3)); wd = torch.sigmoid((-r - 2 * T['sc']) / (T['sc'] / 3)); ws = (1 - wa - wd).clamp(0, 1)
    env = torch.exp(-.5 * ((r + 1) / 5.5) ** 2)                                        # the effect fades away from the surface (layers ~3..22)
    def field(L_, lo, hi):                                                                # unit random field with per-sample length
        gr = (1.5, 3., 6., 10.); q = torch.randn(N, S, S, generator=rg).to(dev); Y = torch.stack([(lambda u: u / u.std((1, 2), keepdim=True))(blur(q, g_) if g_ <= 8 else blur(blur(q, 8.), 6.)) for g_ in gr]); l = L_.view(-1); o = torch.zeros(N, S, S, device=dev)
        for i in range(3): f = (l - gr[i]) / (gr[i + 1] - gr[i]); k = ((f >= 0) & (f <= 1) & ((f > 0) | (i == 0))).float(); o = o + (k * (1 - f)).view(-1, 1, 1) * Y[i] + (k * f).view(-1, 1, 1) * Y[i + 1]
        return o / o.std((1, 2), keepdim=True).clamp(min=1e-3)
    nd, nff = field(T['dl'], 0, 0), field(T['fl'], 0, 0); near = torch.exp(-.5 * (r / 2.5) ** 2); own = ((P['B'][3] + P['B'][4]) * near).sum(1) / near.sum(1); own = own / own.std((1, 2), keepdim=True).clamp(min=1e-3); fc = T['fc'][:, 0]
    nff = (1 - fc) * nff + fc * own; nff = nff / nff.std((1, 2), keepdim=True).clamp(min=1e-3); nff = nff + T['fs'][:, 0] * (nff ** 2 - 1) * .5
    dz = (T['dz'] + T['dr'] * nd[:, None]).clamp(-3, 4); cs = P['low'] + P['B'][5] + P['B'][4] + P['B'][3] + P['B'][2]; d0 = shift_z(cs, dz) - cs; out = torch.zeros_like(x)
    for b in range(NB):
        B = P['B'][b]
        if b < 2:
            q = torch.sqrt(T['rs']); s1, s2 = 17 + 4 * b, 23 - 6 * b; B = torch.sqrt(1 - T['rs']) * B + q * torch.roll(B, (s1, s2), (2, 3))
        g = torch.exp(env * (T[f'g{b}d'] * wd + T[f'g{b}s'] * ws + T[f'g{b}a'] * wa + pm + (T['coh'] * P['coh'] * 2 if b in (1, 2, 3, 4) else 0))); out = out + g * B
    up = torch.cat([out[:, 1:], out[:, -1:]], 1); dn = torch.cat([out[:, :1], out[:, :-1]], 1); out = out + env * T['rho'] * ((up + dn) / 2 - out)
    sd = out.std((2, 3), keepdim=True) + 1e-3; u = out / sd; ex = env * torch.where(u > 0, T['tp'], T['tn']) * (u.abs() - 1).clamp(min=0) * .5; out = out + torch.sign(u) * ex * sd
    u = (r - T['fr']) / T['fw']; pr = torch.exp(-.5 * u ** 2) - T['fo'] * torch.exp(-.5 * (u - 2.2) ** 2)
    y = P['low'] + out + d0 + pr * (T['fb'] + T['fa'] * nff[:, None]) + env * (T['lvd'] * wd + T['lvs'] * ws + T['lva'] * wa); y = x + w * (y - x)
    if not dither: return y
    ch = (y - x).abs() > 1e-4; return torch.where(ch, torch.floor(y + torch.rand(y.shape, generator=rg).to(dev)).clamp(0, 255), x)
