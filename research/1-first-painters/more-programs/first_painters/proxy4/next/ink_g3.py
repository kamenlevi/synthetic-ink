"""A3 DRAFT (copy of ink_g 29774c34 + amendment A3; ink_g.py itself is untouched). A3 = (i) STAGE0 'tex': A2's stage 0 plus a measured PATCHINESS tau (A x (1 + tau field), field = G's own sigma-3 px noise), tau from T by stage0_fit3; (ii) CRITIC 'judge': the round critic uses the judge's optimiser (AdamW, lr 2e-3, wd .01 = ink_critic.RECIPE) instead of Adam 2e-4, so G trains against a critic as strong as the one that judges it. Defaults (STAGE0 'p', CRITIC 'filed') are numerically ink_g 29774c34.
THE LEARNED INK GENERATOR G (PF0_LEARNED_INK, the test rulese). G edits a bare host crop inside the letter's mask M = K dilated 2 px, on layers s-1..s+8 only; byte-equal elsewhere.
  Delta = A + R, times M and the in-volume layer mask:
    A (brightness): p[l] (10 learned numbers, one per layer s-1..s+8) x the host's mean over M at that layer x e(d) (a learned MONOTONE edge function of the signed distance d to K's
      boundary, a table over d = -2..+8 px) x exp(sigma_k z1) (per-letter strength; z1 = the first latent).
    R (texture): gate (a learned scalar, starts at 0) x the host's layer mean x a 2-level U-Net(host v layers, K, d / 8, a spatial noise field (sigma 3 px), latents z2..z8).
  Render: clip(rint(host + Delta), 0, 255); rint by a straight-through estimator.
  Stage 0: p by moment matching on the half's own training letters (mean rise per layer of real over its NEAR 1, inside K); e starts as a step at K's edge; R starts at 0.
  Training: paired non-saturating GAN against the fixed critic network (ink_critic.Net, 10 layers, S = M, input zeroed outside M), critic RE-INITIALISED every `reinit` steps;
    G loss softplus(f(real) - f(fake)) + lam mean |R / mu| over M. Adam (.5, .999), lr 2e-4 both, batch 32. Seeds: the one whose last critic is closest to chance on the inner validation places.
  A letter record (dict): real (10, C, C) uint8, hosts [list of (10, C, C) uint8], cz_real (10,), cz_hosts [(10,)], lay_real / lay_hosts (10,) bool (layer inside the volume), K (C, C) bool,
    place, window; optional excl (C, C) bool: px removed from M (other labels within 4 px at the letter's own site, translated; px outside the window at any site)."""
import json, time, hashlib, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn
import ink_critic as IC
L, DMIN, DMAX = 10, -2, 8; STAGE0 = 'p'; CRITIC = 'filed'; LR_A = 2e-4      # A1: lr of p, the edge table q, sigma_k and the texture gate (the U-Net and the critics stay at 2e-4)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def maskM(K): return cv2.dilate(K.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
def sdist(K):
    """signed distance to K's boundary in px: > 0 inside K, < 0 outside"""
    k = K.astype(np.uint8); di = cv2.distanceTransform(k, cv2.DIST_L2, 5); do = cv2.distanceTransform(1 - k, cv2.DIST_L2, 5); return np.where(K, di, -do).astype(np.float32)
def noise_field(rng, n, C, sig=3.):
    f = rng.standard_normal((n, C, C)).astype(np.float32); f = np.stack([cv2.GaussianBlur(x, (0, 0), sig) for x in f]); return f / np.maximum(f.std((1, 2), keepdims=True), 1e-6)
class UNet(nn.Module):
    def __init__(s, cin, w=16, out=L):
        super().__init__(); c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU())
        s.e1 = nn.Sequential(c(cin, w), c(w, w)); s.e2 = nn.Sequential(c(w, 2 * w), c(2 * w, 2 * w)); s.d1 = nn.Sequential(c(3 * w, w)); s.o = nn.Conv2d(w, out, 1)
    def forward(s, x):
        a = s.e1(x); b = s.e2(Fn.avg_pool2d(a, 2)); return s.o(s.d1(torch.cat([a, Fn.interpolate(b, size=a.shape[-2:], mode='nearest')], 1)))
class G(nn.Module):
    def __init__(s, w=16, nz=8):
        super().__init__(); s.nz = nz; s.p = nn.Parameter(torch.zeros(L)); q = torch.full((DMAX - DMIN + 1,), -4.); q[-DMIN] = 3.; s.q = nn.Parameter(q)
        s.lsk = nn.Parameter(torch.tensor(np.log(.3), dtype=torch.float32)); s.gate = nn.Parameter(torch.zeros(())); s.tau = nn.Parameter(torch.zeros(()), requires_grad=False); s.u = UNet(L + 3 + nz - 1, w)
    def edge(s):
        e = torch.cumsum(Fn.softplus(s.q), 0); return e / e[-1]
    def e_of(s, d):
        e = s.edge(); x = d.clamp(DMIN, DMAX) - DMIN; i = x.floor().long().clamp(max=DMAX - DMIN - 1); f = x - i; return e[i] * (1 - f) + e[i + 1] * f
    def forward(s, host, cz, lay, K, M, d, z, field, parts=False):
        """host (b, L, C, C) raw float; cz (b, L); lay (b, L) 0/1; K, M, d (b, C, C); z (b, nz); field (b, C, C) -> Delta (b, L, C, C) raw units"""
        Mf = M[:, None]; mu = (host * Mf).sum((2, 3)) / Mf.sum((2, 3)).clamp(min=1.); v = ((torch.log1p(host) - cz[:, :, None, None]) / .2) * lay[:, :, None, None]
        A = s.p[None, :, None, None] * mu[:, :, None, None] * s.e_of(d)[:, None] * torch.exp(torch.exp(s.lsk) * z[:, :1])[:, :, None, None] * (1 + s.tau * field).clamp(min=0.)[:, None]      # A3: tau = 0 unless STAGE0 'tex' (exactly x 1); clamped at 0 so A never turns negative (the checker 14:33 (1); the share clamped is logged)
        zz = z[:, 1:, None, None].expand(-1, -1, *K.shape[-2:]); r = s.u(torch.cat([v, K[:, None], (d / 8).clamp(-1, 1)[:, None], field[:, None], zz], 1))
        R = s.gate * mu[:, :, None, None] * r; m = Mf * lay[:, :, None, None]; D = (A + R) * m
        return (D, A * m, R * m, r) if parts else D
def render(host, D):
    x = host + D; x = x + (torch.round(x) - x).detach(); return x.clamp(0, 255)
def vnorm(x, cz, lay): return ((torch.log1p(x) - cz[:, :, None, None]) / .2) * lay[:, :, None, None]
# ---------------------------------------------------------------- data to tensors
class Data:
    """stacks the letters of one set: real, its hosts (NEAR 1..3), K, M, d, cz, lay"""
    def __init__(s, letters, C=80):
        s.n = len(letters); s.place = np.array([e['place'] for e in letters]); s.window = np.array([e['window'] for e in letters])
        s.real = np.stack([e['real'] for e in letters]).astype(np.float32); s.czr = np.stack([e['cz_real'] for e in letters]).astype(np.float32); s.layr = np.stack([e['lay_real'] for e in letters]).astype(np.float32)
        s.nh = np.array([len(e['hosts']) for e in letters]); H = s.nh.max(); s.host = np.zeros((s.n, H, L, C, C), np.float32); s.czh = np.zeros((s.n, H, L), np.float32); s.layh = np.zeros((s.n, H, L), np.float32)
        for i, e in enumerate(letters):
            for j in range(len(e['hosts'])): s.host[i, j] = e['hosts'][j]; s.czh[i, j] = e['cz_hosts'][j]; s.layh[i, j] = e['lay_hosts'][j]
        s.K = np.stack([e['K'] for e in letters]).astype(bool); s.excl = np.stack([e.get('excl', np.zeros(e['K'].shape, bool)) for e in letters]).astype(bool)
        s.M = np.stack([maskM(k) & ~x for k, x in zip(s.K, s.excl)]); s.d = np.stack([sdist(k) for k in s.K])      # excl: other labels' 4 px zone at the letter's own site and px outside the window at any site
    def take(s, idx, hj, dev):
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().to(dev); ii = np.asarray(idx); hj = np.asarray(hj)
        return dict(real=t(s.real[ii]), czr=t(s.czr[ii]), layr=t(s.layr[ii]), host=t(s.host[ii, hj]), czh=t(s.czh[ii, hj]), layh=t(s.layh[ii, hj]), K=t(s.K[ii]), M=t(s.M[ii]), d=t(s.d[ii]))
def moment_p(D):
    """stage 0: the mean rise per layer of real over its NEAR 1 inside K (letters with the layer in the volume at both sites)"""
    Kf = D.K[:, None].astype(np.float32); mr = (D.real * Kf).sum((2, 3)) / Kf.sum((2, 3)); mh = (D.host[:, 0] * Kf).sum((2, 3)) / Kf.sum((2, 3)); ok = (D.layr > 0) & (D.layh[:, 0] > 0)
    rise = np.where(ok, mr / np.maximum(mh, 1e-6) - 1, np.nan); return np.nan_to_num(np.nanmean(rise, 0)).astype(np.float32)
def gen(g, D, idx, hj, seed, dev, parts=False, z1=None):
    b = D.take(idx, hj, dev); rng = np.random.default_rng(seed); z = torch.from_numpy(rng.standard_normal((len(idx), g.nz)).astype(np.float32)).to(dev)
    if z1 is not None: z[:, 0] = z1
    f = torch.from_numpy(noise_field(rng, len(idx), D.K.shape[-1])).to(dev); out = g(b['host'], b['czh'], b['layh'], b['K'], b['M'], b['d'], z, f, parts=parts); return b, out
def train(Dt, Dv, seed, steps, reinit, dev, lam=.1, log=print, crippled=False, batch=32):
    """one G on training letters Dt; the inner validation letters Dv only for the round critic's chance check. -> state, log rows, final inner-val accuracy of the last critic"""
    torch.manual_seed(seed); g = G().to(dev); p0 = moment_p(Dt); g.p.data = torch.from_numpy(p0.copy()).to(dev); rng = np.random.default_rng(seed)      # p0.copy(): p0 stays the stage-0 start
    if STAGE0 in ('full', 'tex') and not crippled:      # AMENDMENT A2 (proposed): the fuller stage 0 of stage0_fit.fit0 (p, the edge table and sigma_k from T's own moments); CRIPPLED keeps the filed start
        import stage0_fit3 as S0; f0 = S0.fit0(Dt); p0 = f0['p']; g.p.data = torch.from_numpy(p0.copy()).to(dev); g.q.data = torch.from_numpy(f0['q'].copy()).to(dev); g.lsk.data.fill_(float(np.log(max(f0['sigma_k'], .05)))); log(f"    A2 stage 0: sigma_k {f0['sigma_k']:.3f}, e {np.round(f0['e'], 3).tolist()}")
    if STAGE0 == 'tex' and not crippled: g.tau.data.fill_(float(f0['tau'])); g.tau.requires_grad_(True); log(f"    A3 stage 0: tau {f0['tau']:.3f}")
    if crippled: g.gate.requires_grad_(False); g.q.requires_grad_(False); g.lsk.data.fill_(-20.); g.lsk.requires_grad_(False)
    small = [q for q in (g.p, g.q, g.lsk, g.gate, g.tau) if q.requires_grad]; big = [q for q in g.u.parameters() if q.requires_grad]      # AMENDMENT A1 (made-up dry 1): the few A / gate knobs learn at LR_A
    optG = torch.optim.Adam([dict(params=small, lr=LR_A), dict(params=big, lr=2e-4)], 2e-4, betas=(.5, .999)); rows = []; t0 = time.time(); acc_run = []
    for st in range(steps):
        if st % reinit == 0:
            torch.manual_seed(seed * 1000 + st); c = IC.Net(L).to(dev); optC = torch.optim.Adam(c.parameters(), 2e-4, betas=(.5, .999)) if CRITIC == 'filed' else torch.optim.AdamW(c.parameters(), IC.RECIPE['lr'], weight_decay=IC.RECIPE['wd'])
        idx = rng.integers(0, Dt.n, batch); hj = np.array([rng.integers(0, Dt.nh[i]) for i in idx]); b, (D, A, R, r) = gen(g, Dt, idx, hj, rng.integers(1 << 30), dev, parts=True)
        fake = vnorm(render(b['host'], D), b['czh'], b['layh']); real = vnorm(b['real'], b['czr'], b['layr']); S = b['M']
        fr = lambda x: c(x, b['K'], S)
        dC = fr(real) - fr(fake.detach()); lc = Fn.softplus(-dC).mean(); optC.zero_grad(); lc.backward(); optC.step(); acc_run.append(float((dC > 0).float().mean()))
        dG = fr(real) - fr(fake); mu = (b['host'] * S[:, None]).sum((2, 3)) / S[:, None].sum((2, 3)).clamp(min=1.)
        lg = Fn.softplus(dG).mean() + lam * ((R.abs() / mu[:, :, None, None].clamp(min=1.)).sum() / (S.sum() * L)); optG.zero_grad(); lg.backward(); optG.step()
        if (st + 1) % reinit == 0 or st + 1 == steps:
            va = val_acc(g, c, Dv, dev, seed) if Dv is not None and Dv.n else float('nan'); clip = float(((b['host'] + D) > 255).float().mean() + ((b['host'] + D) < 0).float().mean())
            row = dict(step=st + 1, critic_train_acc=float(np.mean(acc_run[-200:])), critic_innerval_acc=va, p=[round(float(x), 4) for x in g.p], edge=[round(float(x), 3) for x in g.edge()],
                       gate=float(g.gate), tau=float(g.tau), tau_clamped_share=float(((1 + g.tau.detach() * torch.from_numpy(noise_field(np.random.default_rng(0), 8, 80)).to(dev)) < 0).float().mean()), sigma_k=float(torch.exp(g.lsk)), mean_abs_delta=[round(float(x), 3) for x in (D.abs().sum((0, 2, 3)) / (S.sum() + 1e-6))], clip=clip, sec=round(time.time() - t0))
            rows.append(row); log(f'    step {st + 1}: critic train acc {row["critic_train_acc"]:.3f}, inner-val acc {va:.3f}, gate {row["gate"]:+.4f}, sigma_k {row["sigma_k"]:.3f}, p {row["p"]}, {row["sec"]} s')
    return {k: v.detach().cpu() for k, v in g.state_dict().items()}, rows, rows[-1]['critic_innerval_acc'], p0
def val_acc(g, c, Dv, dev, seed):
    with torch.no_grad():
        idx = np.arange(Dv.n); b, D = gen(g, Dv, idx, np.zeros(Dv.n, int), seed + 7, dev); fake = vnorm(render(b['host'], D), b['czh'], b['layh']); real = vnorm(b['real'], b['czr'], b['layr'])
        d = c(real, b['K'], b['M']) - c(fake, b['K'], b['M']); return float(((d > 0).float() + .5 * (d == 0).float()).mean())
def load(state, dev='cpu'):
    g = G(); g.load_state_dict(state); return g.to(dev).eval()
