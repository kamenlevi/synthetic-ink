"""lab learned lst.py: the learned painter L1 (PLAN.md). Ink = shift + gain on the papyrus's own fine and coarse texture, learned from real letters against bare sites with the same outline.
  y = x + w(sd) [ d(sd, ctx) + (e^gf - 1) fine(x) + (e^gc - 1) (coarse(x) - base) + u ]      (x in units of the window's papyrus IQR)
base / spreads come from a small net (at half resolution: it only predicts what is coarser than the 2 px blur) that sees only the papyrus AROUND the letter (K + 11 px and all labelled px hidden). Ink part: a table over the edge distance ('const') + a linear read-out of the net's detached features ('ctx').
selftest: python -I lst.py fit | python -I lst.py mech (independent parts)"""
import os
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = os.environ.get('LST_T', '3')
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from prep import sdist
torch.set_num_threads(int(os.environ.get('LST_T', '3'))); NL, REACH, SIG = 17, 11, 2.0
KN = torch.tensor([-12., -8., -5., -3., -1., 1., 3., 5., 8., 11.])          # knots of the edge-distance table (px)
def blur(x, sig=SIG):
    r = int(3 * sig + .5); g = torch.exp(-.5 * (torch.arange(-r, r + 1.) / sig) ** 2); g = g / g.sum(); c = x.shape[1]; x = F.pad(x, (r,) * 4, mode='replicate')
    return F.conv2d(F.conv2d(x, g.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c), g.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
def taper(sd): return ((REACH - sd) / 6.).clamp(0, 1)          # 1 up to 5 px outside, 0 from 11 px on
def hats(sd):
    """(B,H,W) -> (B,10,H,W): linear hat functions on the knots"""
    s = sd.clamp(float(KN[0]), float(KN[-1])); o = []
    for i in range(len(KN)):
        l = (s - KN[i - 1]) / (KN[i] - KN[i - 1]) if i else torch.ones_like(s); r = (KN[i + 1] - s) / (KN[i + 1] - KN[i]) if i + 1 < len(KN) else torch.ones_like(s); o.append(torch.minimum(l, r).clamp(0, 1))
    return torch.stack(o, 1)
def blk(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(4, b), nn.SiLU())
class Painter(nn.Module):
    def __init__(s, c=(24, 32, 40)):
        super().__init__(); s.e1, s.e2, s.e3 = blk(NL + 2, c[0]), blk(c[0], c[1]), blk(c[1], c[2]); s.d2, s.d1 = blk(c[2] + c[1], c[1]), blk(c[1] + c[0], c[0]); s.base = nn.Conv2d(c[0], 3 * NL, 1); nn.init.zeros_(s.base.weight); nn.init.zeros_(s.base.bias)
        s.tab = nn.Parameter(torch.zeros(3, NL, len(KN))); s.ctx = nn.Conv2d(c[0], 3 * NL, 1); nn.init.zeros_(s.ctx.weight); nn.init.zeros_(s.ctx.bias)
    def forward(s, x, hide, sd):
        """x (B,17,H,W) IQR units, hide bool (B,H,W), sd px -> base (B,17), log spreads coarse / fine, ink part of 'const' and of 'ctx', each (B,3,17,H,W) = shift, log gain fine, log gain coarse"""
        h = (hide | (sd <= REACH)); xi = torch.cat([x.masked_fill(h[:, None], 0), h[:, None].float(), (sd[:, None] / 12).clamp(-1, 1)], 1); up = lambda a: F.interpolate(a, scale_factor=2., mode='bilinear', align_corners=False)
        xi = F.avg_pool2d(xi, 2); a = s.e1(xi); b = s.e2(F.avg_pool2d(a, 2)); c = s.e3(F.avg_pool2d(b, 2)); f = s.d1(torch.cat([up(s.d2(torch.cat([up(c), b], 1))), a], 1)); o = up(s.base(f)).unflatten(1, (3, NL))
        t = torch.einsum('qlk,bkhw->bqlhw', s.tab, hats(sd)); return o[:, 0], o[:, 1], o[:, 2], t, t + up(s.ctx(f.detach())).unflatten(1, (3, NL)).clamp(-2, 2)
def nll(x, sd, ok, o, ink, t):
    """Gaussian fit of the coarse and the fine part, each with its own likelihood; ink (B,) 0 / 1; -> per-crop mean over ok px"""
    c = blur(x); f = x - c; w = (taper(sd) * ink[:, None, None])[:, None]; m = ok[:, None].float(); lc, lf = o[1].clamp(-5, 3) + w * t[:, 2], o[2].clamp(-5, 3) + w * t[:, 1]
    q = .5 * ((c - o[0] - w * t[:, 0]) * torch.exp(-lc)) ** 2 + lc + .5 * (f * torch.exp(-lf)) ** 2 + lf; return (q * m).sum((1, 2, 3)) / (m.sum((1, 2, 3)) * NL).clamp(min=1)
@torch.no_grad()
def paint(net, x, hide, sd, kind, ink=True, u=None):
    """-> y in IQR units. ink False (blank partner): the same call with an empty ink mask, so w = 0 everywhere and y = x exactly"""
    o = net(x, hide, sd); t = o[4] if kind == 'ctx' else o[3]; c = blur(x); w = (taper(sd) * float(ink))[:, None]; d = t[:, 0] + (torch.exp(t[:, 1]) - 1) * (x - c) + (torch.exp(t[:, 2]) - 1) * (c - o[0])
    return x + w * (d if u is None else d + u[:, :, None, None])
def to8(y, x8, st, change):
    """grey levels; px whose change is exactly 0 keep the original byte"""
    g = torch.round(y * st[:, 1, None, None, None] + st[:, 0, None, None, None]).clamp(0, 255).to(torch.uint8); return torch.where(change, g, x8)
def made(g, n, S=48):
    yy, xx = np.mgrid[:S, :S]; K = np.stack([(abs(yy - 24) < 10) & (abs(xx - 24) < g.integers(3, 8)) for _ in range(n)]); return torch.tensor(np.stack([sdist(k) for k in K]), dtype=torch.float32), torch.zeros(n, S, S, dtype=torch.bool), lambda: blur(torch.randn(n, NL, S, S), 1.) * 3
def test_fit():
    torch.manual_seed(0); g = np.random.default_rng(0); n = 96; sd, hide, T = made(g, n); dep = torch.zeros(NL); dep[8:12] = torch.tensor([.3, .6, .6, .3]); bare, inkx = T(), T(); y = inkx + taper(sd)[:, None] * (dep[None, :, None, None] + .3 * (inkx - blur(inkx))); ok = sd <= REACH; net = Painter()
    opt = torch.optim.AdamW([dict(params=[p for k, p in net.named_parameters() if k != 'tab']), dict(params=[net.tab], lr=2e-2, weight_decay=0)], lr=2e-3); ik = torch.cat([torch.ones(12), torch.zeros(12)])
    for it in range(150):
        i = torch.tensor(g.integers(0, n, 12)); x = torch.cat([y[i], bare[i]]); s2, o2 = sd[i].repeat(2, 1, 1), ok[i].repeat(2, 1, 1); o = net(x, hide[:24], s2); l = nll(x, s2, o2, o, ik, o[3]).mean() + nll(x, s2, o2, tuple(q.detach() for q in o), ik, o[4]).mean(); opt.zero_grad(); l.backward(); opt.step()
    d = net.tab[0, :, :4].mean(1).detach(); gf = float(np.exp(net.tab[1, :, :4].mean().item())); print('shift found', [round(float(v), 2) for v in d], 'fine gain', round(gf, 2))
    return [('planted shift found (corr > .9, size within 35 %)', float(np.corrcoef(d, dep)[0, 1]) > .9 and abs(d[8:12].sum() / dep.sum() - 1) < .35), ('planted fine gain 1.3 found (1.15-1.45)', 1.15 < gf < 1.45)]
def test_mech():
    torch.manual_seed(1); g = np.random.default_rng(1); n = 8; sd, hide, T = made(g, n); net = Painter(); x0 = T(); r = [('untrained painter = no change', torch.equal(paint(net, x0, hide, sd, 'const'), x0))]
    with torch.no_grad(): net.tab.normal_(0, .3); net.ctx.weight.normal_(0, .1); net.base.weight.normal_(0, .1)          # any weights: the guards must hold by construction
    st = torch.tensor([[120., 30.]]).repeat(n, 1); x8 = (T() * 30 + 120).round().clamp(0, 255).to(torch.uint8); x = (x8.float() - 120) / 30; b = paint(net, x, hide, sd, 'ctx', ink=False); r.append(('blank partner byte-equal', torch.equal(to8(b, x8, st, b != x), x8)))
    p = paint(net, x, hide, sd, 'ctx', u=torch.randn(n, NL)); P8 = to8(p, x8, st, p != x); far = (sd > REACH)[:, None].expand_as(P8); r += [('nothing changes beyond 11 px', torch.equal(P8[far], x8[far])), ('something changes inside', not torch.equal(P8, x8))]
    x2 = x.masked_fill((sd <= REACH)[:, None], 9.); hid = torch.rand_like(sd) < .1; x3 = x.masked_fill(hid[:, None], 9.); r += [('the net never sees the letter area', torch.equal(net(x, hide, sd)[0], net(x2, hide, sd)[0])), ('nor other labelled px', torch.equal(net(x, hid, sd)[0], net(x3, hid, sd)[0])), ('hats sum to 1', bool((hats(sd).sum(1) - 1).abs().max() < 1e-5))]
    print('weights', sum(p.numel() for p in net.parameters()), 'of them ink part', net.tab.numel() + sum(p.numel() for p in net.ctx.parameters())); return r
if __name__ == '__main__': r = dict(fit=test_fit, mech=test_mech)[sys.argv[1]](); [print('PASS' if b else 'FAIL', a) for a, b in r]; sys.exit(0 if all(b for _, b in r) else 1)
