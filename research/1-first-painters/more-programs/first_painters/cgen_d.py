"""cgen Δ-form (the painter lab arm D, gen mode 'cgen_d'): a learned, texture-KEEPING ink operator  out = target + w * Δ.
Why: argus3's ink cue lives in the papyrus' fine texture (< ~sigma 12); an inpainting generator would paint public-like texture on 0211 in the
band that tracks the labels. Here the target's own 17 layers are kept; only a small, smooth, stroke-gated displacement is added.
Operator: input per voxel = target's REAL 17 layers (robust-normalised: median / IQR of all crop px), its smooth background B_t (per-layer
  normalised convolution, sigma 12; sigma 36 blend where support < .05), the stroke weight w (soft footprint), strength s, layer coordinate.
  Small 3-D CNN: kernels 3x3x3, 3x3x3, 1x3x3, 1x3x3 -> receptive field 9 x 9 in-plane, +-2 layers. NO noise input.
  Δ = Gaussian(sigma .7, in-plane) of the CNN output; out = x + w * Δ * 1[s > 0] (zero dose -> exactly the input, structurally).
Training pairs (public TRAIN windows of the SPLIT_CGEN train segments; held-out segments never seen): a real ink unit (closing-3 component of
  t >= 128) -> w = Gaussian(1.5) of clip((t - 64) / 96, 0, 1) on the unit's own t >= 64 px, s = median teacher / 255; the INPUT is a matched
  BLANK spot of the same window (dilate(footprint, 8) all t < 64 papyrus; mean of public layers 6..21 under the footprint within +-2 grey of
  the unit's own sigma-12 background there); the TARGET is the unit's in-place papyrus. Not pixel-aligned -> distribution-level losses only:
  per layer (depth shell) x in-plane shell (core w >= .5, rim .05 <= w < .5) sliced-Wasserstein on (value, |grad|, local sigma 5x5),
  + log radial power spectrum of w * (x - B) per layer, + lambda |w Δ|^2. No pixel L1, no critic, never argus3.

  rms over layers <= 8 grey (median 5.4); +-2 on every layer is not reachable within one window); stochastic operator (seeded smooth noise field + per-unit scalar, Δ domain only, zero at s = 0); + sliced W of
  the per-unit core residual profiles within each strength bin of the batch. v2 code (used for d2): data/cgen/d2/cgen_d_used_for_d2.py.
"""
import sys, os, json, argparse, time, threading, queue
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cgen
from cgen import NL, DATA, dil, md5f, strat
SD = 96; MIX = {'faint': .40, 'mid': .35, 'strong': .25}; BMAX = 8.0; NCAND = 3000; NZ = 2
def bgconv(x, ok, s=12.0):
    o = ok.astype(np.float32); w = cv2.GaussianBlur(o, (0, 0), s); w36 = cv2.GaussianBlur(o, (0, 0), 36); al = np.clip(w / .05, 0, 1); B = np.empty(x.shape, np.float32)
    for l in range(x.shape[0]):
        xo = x[l].astype(np.float32) * o
        B[l] = al * cv2.GaussianBlur(xo, (0, 0), s) / np.maximum(w, 1e-6) + (1 - al) * cv2.GaussianBlur(xo, (0, 0), 36) / np.maximum(w36, 1e-6)
    return B
def wfoot(tv, own):
    w0 = np.clip((tv.astype(np.float32) - 64) / 96, 0, 1) * own; return np.clip(cv2.GaussianBlur(w0, (0, 0), 1.5), 0, 1)
def robust(x):
    v = x[:, ::2, ::2].ravel(); q1, med, q3 = np.percentile(v, [25, 50, 75]); return float(med), float(max(q3 - q1, 1.0))
class PackD(cgen.Pack):
    def __init__(self, p):
        super().__init__(p); self.lm, self.Blm, self.okb, self.Bl4 = [], [], [], []
        for i in range(self.N):
            t = self.t[i]; near = cv2.dilate((t >= 64).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(bool)
            ok = (t < 64) & ~near & self.pap[i]; lm = self.sv[i, :16].mean(0, dtype=np.float32)
            self.okb.append(ok); self.lm.append(lm); self.Blm.append(bgconv(lm[None], ok)[0])
            # v3: per-layer sigma-12 background of blank px at 1/4 resolution (normalised convolution of area-downsampled x*ok and ok, sigma 3 / 9)
            o4 = cv2.resize(ok.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA); w3 = cv2.GaussianBlur(o4, (0, 0), 3); w9 = cv2.GaussianBlur(o4, (0, 0), 9)
            al = np.clip(w3 / .05, 0, 1); B4 = np.empty((NL, 256, 256), np.float32)
            for l in range(NL):
                xo = cv2.resize(self.sv[i, l].astype(np.float32) * ok, (256, 256), interpolation=cv2.INTER_AREA)
                B4[l] = al * cv2.GaussianBlur(xo, (0, 0), 3) / np.maximum(w3, 1e-6) + (1 - al) * cv2.GaussianBlur(xo, (0, 0), 9) / np.maximum(w9, 1e-6)
            self.Bl4.append(B4)
def sample_pair(P, rng, comp=None, augment=True):
    """-> dict(xb uint8 (17,SD,SD) blank input, xr uint8 real inked target, w, s, ...) or None"""
    for _ in range(50):
        if comp is None:
            st = rng.choice(list(MIX), p=list(MIX.values())); ci = int(rng.choice(P.by[st])) if len(P.by[st]) else int(rng.integers(len(P.comps)))
        else: ci = comp
        wi, cid, cy, cx, npx, tm, h, w_ = P.comps[ci]; wi, cid = int(wi), int(cid); H = P.H
        y0 = int(np.clip(round(cy) - SD // 2 + rng.integers(-12, 13), 0, H - SD)); x0 = int(np.clip(round(cx) - SD // 2 + rng.integers(-12, 13), 0, H - SD))
        sl = (slice(y0, y0 + SD), slice(x0, x0 + SD)); K = P.lab[wi][sl] == cid
        if K.sum() < 100: continue
        hl = P.hal[wi][sl]; own = hl == cid; w = wfoot(P.t[wi][sl], own); F = w > .02; Fd = dil(F, 4)
        lb = P.lab[wi][sl]; oth = ((hl != 0) & (hl != cid)) | ((lb != 0) & (lb != cid))
        if oth[Fd].mean() > .03 or P.pap[wi][sl][Fd].mean() < .98: continue
        okr = P.okb[wi][sl]
        if okr.sum() < 800: continue
        # v3: pairs matched on the FULL per-layer background profile under the footprint: the closest (rms over the 17 layers) of NCAND
        # random spots whose footprint (+8 px) is blank papyrus, accepted if rms <= BMAX grey. (+-2 on EVERY layer is not reachable inside one
        # window: best-of-400 max-layer deviation had median 12.8 grey.) v2 matched only the layer mean (per-layer mismatch sd ~38 grey).
        F8 = dil(F, 8); fy, fx = np.nonzero(F8); ffy, ffx = np.nonzero(F[::4, ::4]); ffy, ffx = 4 * ffy, 4 * ffx; B4 = P.Bl4[wi]
        bu = B4[:, (y0 + ffy) // 4, (x0 + ffx) // 4].mean(1); best = None
        cy_, cx_ = rng.integers(H - SD + 1, size=NCAND), rng.integers(H - SD + 1, size=NCAND)
        bc = B4[:, (cy_[:, None] + ffy[None]) // 4, (cx_[:, None] + ffx[None]) // 4].mean(2)            # (L, NCAND)
        dv = np.sqrt(((bc - bu[:, None]) ** 2).mean(0))                                                   # rms over layers
        for k in np.argsort(dv, kind='stable')[:300]:
            by, bx = int(cy_[k]), int(cx_[k])
            if not P.bad[wi][by + fy, bx + fx].any(): best = (float(dv[k]), by, bx); break
        if best is None or best[0] > BMAX:
            if comp is not None: return None
            continue
        if True:
            bmatch, by, bx = best
            xb = P.sv[wi, :, by:by + SD, bx:bx + SD]; xr = P.sv[wi][:, sl[0], sl[1]]
            if augment:
                k = int(rng.integers(4)); f = bool(rng.integers(2))
                def A(a):
                    a = np.rot90(a, k, axes=(-2, -1)); return np.ascontiguousarray(a[..., ::-1] if f else a)
                xb, xr, w, K, okr = A(xb), A(xr), A(w), A(K), A(okr)
            return dict(xb=np.ascontiguousarray(xb), xr=np.ascontiguousarray(xr), w=w, K=K, okr=okr, s=tm / 255.0,
                        meta=dict(win=wi, comp=ci, y0=y0, x0=x0, by=by, bx=bx, bmatch=bmatch, tmed=tm, strength=strat(tm), seg=P.meta['segs'][wi]))
    return None
def prep_in(x, w, s, seed=0, nz=NZ):
    """apply-time input construction (also used in training): x uint8 (17,H,W) -> inp (5 + nz,17,H,W) f32, med, iqr, Bt (uint8 units).
    v3 noise (seeded): a smooth in-plane field (Gaussian sigma 4, unit sd, same on all layers) + a per-unit scalar; they only enter Δ, which
    is band-limited (sigma .7) and multiplied by w and 1[s > 0], so s = 0 or w = 0 still returns the input byte for byte."""
    x = x.astype(np.float32); med, iqr = robust(x); Bt = bgconv(x, np.ones(x.shape[1:], bool)); L, H, W = x.shape
    z = np.broadcast_to(((np.arange(L, dtype=np.float32) - (L - 1) / 2) / ((L - 1) / 2))[:, None, None], (L, H, W))
    ch = [(x - med) / iqr, (Bt - med) / iqr, np.broadcast_to(w, (L, H, W)), np.full((L, H, W), s, np.float32), z]
    if nz:
        rng = np.random.default_rng(seed); n1 = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 4); n1 /= max(float(n1.std()), 1e-6)
        ch += [np.broadcast_to(n1, (L, H, W)), np.full((L, H, W), float(rng.standard_normal()), np.float32)]
    return np.stack(ch).astype(np.float32), med, iqr, Bt
def make_item(P, seed, comp=None, augment=True):
    rng = np.random.default_rng(seed); d = None
    while d is None: d = sample_pair(P, rng, comp, augment)
    inp, med, iqr, Bt = prep_in(d['xb'], d['w'], d['s'], seed=int(rng.integers(2 ** 31)))
    # the real target is expressed in the SAME frame as the input (the blank crop's median / IQR): raw backgrounds are matched (+-2 grey), so a
    # common frame keeps the comparison fair; separate per-crop frames made the operator learn the frame difference (v1 bug: |w Δ| ~ 28 grey).
    xr = d['xr'].astype(np.float32); Br = bgconv(xr, d['okr'])
    return inp, ((xr - med) / iqr).astype(np.float32), ((Br - med) / iqr).astype(np.float32), d
def make_batch(P, seed, step, B, pool):
    ss = np.random.SeedSequence([seed, step]).generate_state(B); R = list(pool.map(lambda i: make_item(P, int(ss[i])), range(B)))
    return np.stack([r[0] for r in R]), np.stack([r[1] for r in R]), np.stack([r[2] for r in R]), [r[3]['meta'] for r in R]
# ------------------------------------------------------------------ model
def dnet():
    import torch, torch.nn as nn, torch.nn.functional as Fn
    class C3(nn.Module):
        """3-D conv (kd x 3 x 3) implemented as a 2-D conv over depth-stacked channels (fast on MPS / CUDA); zero padding in depth."""
        def __init__(s, ci, co, kd):
            super().__init__(); s.kd = kd; s.c = nn.Conv2d(ci * kd, co, 3, padding=1)
        def forward(s, x):                       # x (B,C,L,H,W)
            B, Cc, L, H, W = x.shape; p = s.kd // 2
            if p: xp = Fn.pad(x, (0, 0, 0, 0, p, p)); x = torch.cat([xp[:, :, k:k + L] for k in range(s.kd)], 1)
            y = s.c(x.transpose(1, 2).reshape(B * L, -1, H, W)); return y.reshape(B, L, -1, H, W).transpose(1, 2)
    class DNet(nn.Module):
        def __init__(s, ch=24, cin=5 + NZ):
            super().__init__()
            s.f = nn.Sequential(C3(cin, ch, 3), nn.SiLU(), C3(ch, ch, 3), nn.SiLU(), C3(ch, ch, 1), nn.SiLU(), C3(ch, 1, 1))
            g = np.exp(-np.arange(-2, 3) ** 2 / (2 * .7 ** 2)); g = np.outer(g, g); g /= g.sum()
            s.register_buffer('gk', torch.tensor(g, dtype=torch.float32)[None, None])
        def forward(s, inp):
            """inp (B,5,L,H,W) -> out (B,L,H,W) normalised, delta (B,L,H,W) (band-limited, before w gating)"""
            B, _, L, H, W = inp.shape; d = s.f(inp)[:, 0]
            d = Fn.conv2d(Fn.pad(d.reshape(B * L, 1, H, W), (2, 2, 2, 2), mode='replicate'), s.gk).reshape(B, L, H, W)
            w = inp[:, 2]; gate = (inp[:, 3, 0, 0, 0] > 0).float()[:, None, None, None]
            return inp[:, 0] + w * d * gate, d
    return DNet
def feats(x):
    """x (B,L,H,W) -> (B,L,3,H,W): value, |grad|, local sd 5x5"""
    import torch, torch.nn.functional as Fn
    gy = torch.zeros_like(x); gx = torch.zeros_like(x); gy[..., 1:-1, :] = (x[..., 2:, :] - x[..., :-2, :]) / 2; gx[..., 1:-1] = (x[..., 2:] - x[..., :-2]) / 2
    B, L, H, W = x.shape; xf = x.reshape(B * L, 1, H, W); m = Fn.avg_pool2d(xf, 5, 1, 2, count_include_pad=False); m2 = Fn.avg_pool2d(xf * xf, 5, 1, 2, count_include_pad=False)
    sd = (m2 - m * m).clamp(min=1e-6).sqrt().reshape(B, L, H, W); return torch.stack([x, (gx ** 2 + gy ** 2 + 1e-8).sqrt(), sd], 2)
def radial(H, W, nb=12):
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None]; r = np.sqrt(fy ** 2 + fx ** 2) / .5
    return np.minimum((r * nb).astype(int), nb - 1), nb
def losses(out, xr, Br, Bt, w, gen, nproj=16, sbin=None):
    import torch
    # v3: every term on the residual over the crop's OWN per-layer background (gen: out - B_t of the blank input; real: x - B_r of its blank px)
    gres, rres = out - Bt, xr - Br; fg, fr = feats(gres), feats(rres); B, L = out.shape[:2]; dev = out.device
    dirs = torch.randn(3, nproj, generator=gen); dirs = (dirs / dirs.norm(dim=0, keepdim=True)).to(dev); dirs = torch.cat([torch.eye(3, device=dev), dirs], 1)
    # vectorised sliced Wasserstein: gen and real share the px set (same w); px outside the shell get the same large constant in both,
    # so after sorting they sit at the end and contribute 0.
    sh = torch.stack([w >= .5, (w >= .05) & (w < .5)], 1).reshape(B, 2, 1, 1, -1)              # (B,2,1,1,HW)
    n = sh.sum(-1).float().reshape(B, 2); val = (n >= 20).float()
    # v3b memory: gather only the shell px (K = largest shell in the batch) before projecting / sorting, instead of all H*W px
    # v3c: K = H*W, FIXED: no data-dependent tensor shapes anywhere in the step (MPS caches per-shape graphs / kernels in host memory;
    # d3a's boolean-indexed psw and d3b's per-batch K are the suspected cause of the 28 GB footprint, invisible to ps RSS)
    shf = sh.reshape(B, 2, -1); HW = shf.shape[-1]; K = HW
    idx = torch.sort((~shf).float(), dim=-1, stable=True)[1][..., :K]                                # (B,2,K) shell px first
    okk = torch.arange(K, device=dev)[None, None] < n[..., None]                                     # (B,2,K)
    def gp(f):   # f (B,L,3,H,W) -> projected (B,2,L,P,K)
        fl = f.flatten(3); g = torch.gather(fl[:, None].expand(B, 2, L, 3, HW), 4, idx[:, :, None, None, :].expand(B, 2, L, 3, K))
        return torch.einsum('bslfk,fp->bslpk', g, dirs)
    big = torch.tensor(1e4, device=dev); m5 = okk[:, :, None, None, :]
    a = torch.where(m5, gp(fg), big).sort(-1)[0]; c = torch.where(m5, gp(fr), big).sort(-1)[0]
    d = (a - c).abs().sum(-1).mean((2, 3)) / n.clamp(min=1)                                       # (B,2)
    swl = (d * val).sum() / val.sum().clamp(min=1)
    # batch-pooled first / second moments per strength bin x shell x layer (distribution-level, lower variance than per-crop SW)
    s = sbin if sbin is not None else torch.zeros(B, dtype=torch.long, device=dev); shf = sh.reshape(B, 2, 1, -1).float(); nn_ = shf.sum(-1).clamp(min=1)
    mg = (gres.flatten(2)[:, None] * shf).sum(-1) / nn_; mr = (rres.flatten(2)[:, None] * shf).sum(-1) / nn_          # (B,2,L)
    vg = ((fg[:, :, 2].flatten(2)[:, None]) * shf).sum(-1) / nn_; vr = ((fr[:, :, 2].flatten(2)[:, None]) * shf).sum(-1) / nn_   # mean local sd
    mom = out.sum() * 0
    for k in range(3):
        j = (s == k)[:, None] & (val > 0)
        jj = j[..., None].float(); nj = jj.sum(0).clamp(min=1)
        if j.any(): mom = mom + ((((mg - mr) * jj).sum(0) / nj) ** 2).mean() + ((((vg - vr) * jj).sum(0) / nj) ** 2).mean()
    rb, nb = radial(*out.shape[2:]); rb = torch.from_numpy(rb).to(dev).reshape(-1)
    def rps(z):
        P = torch.fft.fft2(z * w[:, None]).abs() ** 2; P = P.reshape(B, L, -1); o = torch.zeros(B, L, nb, device=dev)
        o.index_add_(2, rb, P); cnt = torch.bincount(rb, minlength=nb).float(); return torch.log(o / cnt + 1e-3)
    spec = (rps(out - Bt) - rps(xr - Br)).abs().mean()
    # sliced W over the per-unit core residual profiles (17-d) within each strength bin of the batch: rewards the right spread across units
    core = (w >= .5).float(); nc = core.sum((1, 2)); pg = (gres * core[:, None]).sum((2, 3)) / nc.clamp(min=1)[:, None]; pr = (rres * core[:, None]).sum((2, 3)) / nc.clamp(min=1)[:, None]
    d17 = torch.randn(L, 32, generator=gen); d17 = (d17 / d17.norm(dim=0, keepdim=True)).to(dev); psw = out.sum() * 0
    for k in range(3):
        j = (s == k) & (nc >= 20)
        # v3c: fixed shapes (no boolean indexing / host sync): non-members get the same large value in both sets, so they sort to the end
        jm = j[:, None].float(); nj = jm.sum(); a_ = torch.where(j[:, None], pg @ d17, big).sort(0)[0]; c_ = torch.where(j[:, None], pr @ d17, big).sort(0)[0]
        psw = psw + (a_ - c_).abs().sum() / (nj * d17.shape[1]).clamp(min=1) * (nj >= 2).float()
    return swl, spec, mom, psw
# ------------------------------------------------------------------ train
def footprint_gb():
    """physical footprint (what top's MEM and MEMCOP read: includes compressed memory and GPU/unified allocations), GB; macOS libproc."""
    try:
        import ctypes; buf = (ctypes.c_uint64 * 64)()
        if ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) == 0: return buf[9] / 1e9   # rusage_info_v2.ri_phys_footprint
    except Exception: pass
    return float('nan')
def mem_gb():
    """"""
    f = footprint_gb()
    if os.path.exists('/proc/self/status'):
        for l in open('/proc/self/status'):
            if l.startswith('VmRSS:'): return max(int(l.split()[1]) / 1e6, f if f == f else 0)
    return max(f if f == f else 0, rss_gb())
def rss_gb():
    import subprocess
    try: return int(subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout.strip()) / 1e6
    except Exception: return 0.0
def train(a):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    torch.manual_seed(a.seed); torch.set_num_threads(6); cv2.setNumThreads(1); dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)
    P = PackD(a.pack); V = PackD(a.val)
    assert P.meta['split'] == 'train' and V.meta['split'] == 'val' and not set(P.meta['segs']) & set(V.meta['segs']), 'split leak'
    net = dnet()().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0); step = 0
    if a.resume and os.path.exists(f'{a.out}/last.pt'):
        ck = torch.load(f'{a.out}/last.pt', map_location=dev); net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); step = ck['step']
    print('params', sum(p.numel() for p in net.parameters()), 'start', step, flush=True)
    pool = ThreadPoolExecutor(a.workers); q = queue.Queue(maxsize=3); stop = threading.Event()
    def producer(k):
        st = step + k
        while not stop.is_set():
            b = make_batch(P, a.seed, st, a.batch, pool)
            while not stop.is_set():
                try: q.put(b, timeout=1); break
                except queue.Full: pass
            st += 2
    for k in range(2): threading.Thread(target=producer, args=(k,), daemon=True).start()
    vpool = ThreadPoolExecutor(a.workers); VB = [make_batch(V, 777, i, 16, vpool) for i in range(8)]
    CUT = torch.tensor([c / 255.0 for c in cgen.CUTS], device=dev); sb = lambda inp_t: torch.bucketize(inp_t[:, 3, 0, 0, 0], CUT, right=True)
    to = lambda x: torch.from_numpy(x).to(dev); gen = torch.Generator().manual_seed(a.seed); t0 = time.time(); hist = []
    def save(name, extra=None):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=step, args=vars(a), **(extra or {})), f'{a.out}/{name}.tmp'); os.replace(f'{a.out}/{name}.tmp', f'{a.out}/{name}')
    def validate():
        net.eval(); r = dict(sw=[], spec=[], mom=[], psw=[], dnorm=[]); PG, PR = [], []
        with torch.no_grad():
            for inp, xr, Br, meta in VB:
                inp_t, xr_t, Br_t = to(inp), to(xr), to(Br); out, d = net(inp_t); w = inp_t[:, 2, 0]
                sw, sp, mo, ps = losses(out, xr_t, Br_t, inp_t[:, 1], w, torch.Generator().manual_seed(5), sbin=sb(inp_t)); r['sw'].append(float(sw)); r['spec'].append(float(sp)); r['mom'].append(float(mo)); r['psw'].append(float(ps))
                core = (w >= .5).float()[:, None]; n = core.sum((2, 3)).clamp(min=1)
                PG.append((((out - inp_t[:, 1]) * core).sum((2, 3)) / n).cpu().numpy()); PR.append((((xr_t - Br_t) * core).sum((2, 3)) / n).cpu().numpy()); r['dnorm'].append(float(((w[:, None] * d) ** 2).mean()))
        net.train(); o = {k: float(np.mean(v)) for k, v in r.items()}; pg, pr = np.concatenate(PG).mean(0), np.concatenate(PR).mean(0)
        o['amp'] = float(pg @ pr / (pr @ pr)); o['corr'] = float(np.corrcoef(pg, pr)[0, 1]); return o
    rec = dict(step=step, val0=validate()); print(json.dumps(rec), flush=True); open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps(rec) + '\n')
    while (time.time() - t0) / 60 < a.minutes and not (a.steps and step >= a.steps):
        inp, xr, Br, meta = q.get(); inp_t, xr_t, Br_t = to(inp), to(xr), to(Br); w = inp_t[:, 2, 0]
        opt.zero_grad(set_to_none=True); nmb = max(1, a.batch // a.micro); hh = np.zeros(5)
        for mb in range(nmb):          # v3b memory: micro-batches with gradient accumulation (same effective batch)
            sl_ = slice(mb * a.micro, (mb + 1) * a.micro); it_, xr_m, Br_m, w_m = inp_t[sl_], xr_t[sl_], Br_t[sl_], w[sl_]
            out, d = net(it_); sw, sp, mo, ps = losses(out, xr_m, Br_m, it_[:, 1], w_m, gen, sbin=sb(it_))
            ld = ((w_m[:, None] * d) ** 2).sum() / (w_m.sum() * NL).clamp(min=1); loss = sw + a.w_spec * sp + a.w_mom * mo + a.w_psw * ps + a.lam * ld
            (loss / nmb).backward(); hh += np.array([sw.item(), sp.item(), mo.item(), ps.item(), ld.item()]) / nmb
            del out, d, loss
        opt.step(); step += 1; hist.append(hh)
        if a.device == 'mps' and step % 25 == 0: torch.mps.empty_cache()      # v3b: MPS allocator cache grew to ~25 GB in d3 (MEMCOP kill)
        if step % 10 == 0:                                                       # v3c: hard guard on the PHYSICAL FOOTPRINT (MEMCOP's metric)
            mg = mem_gb()
            if mg > a.max_rss_gb:
                save('last.pt'); m_ = dict(step=step, ABORT=f'memory footprint {mg:.1f} GB > {a.max_rss_gb} GB'); print(json.dumps(m_), flush=True)
                open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps(m_) + '\n'); os._exit(3)
        if step % a.log_every == 0:
            h = np.mean(hist, 0); hist = []; rec = dict(step=step, min=round((time.time() - t0) / 60, 2), sw=h[0], spec=h[1], mom=h[2], psw=h[3], dnorm=h[4])
            rec['rss_gb'] = round(rss_gb(), 2); rec['footprint_gb'] = round(footprint_gb(), 2)
            if a.device == 'mps': rec['mps_drv_gb'] = round(torch.mps.driver_allocated_memory() / 1e9, 2); rec['mps_cur_gb'] = round(torch.mps.current_allocated_memory() / 1e9, 2)
            if step % a.val_every == 0: rec['val'] = validate(); save('last.pt')
            print(json.dumps(rec), flush=True); open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps(rec) + '\n')
    stop.set(); rec = dict(step=step, final=True, min=round((time.time() - t0) / 60, 2), val=validate()); print(json.dumps(rec), flush=True)
    open(f'{a.out}/train_log.jsonl', 'a').write(json.dumps(rec) + '\n'); save('last.pt')
    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, step=step, args=vars(a), cgen_d_md5=md5f(os.path.abspath(__file__))), f'{a.out}/D_final.pt')
    print('DONE', step, flush=True); os._exit(0)
# ------------------------------------------------------------------ generation (CPU, deterministic)
_N = {}
def load_net(ck):
    import torch
    if ck not in _N:
        torch.set_num_threads(6); torch.use_deterministic_algorithms(True); sd = torch.load(ck, map_location='cpu')['net']
        n = dnet()(cin=sd['f.0.c.weight'].shape[1] // 3); n.load_state_dict(sd); n.eval(); n.nz = n.f[0].c.weight.shape[1] // 3 - 5; _N[ck] = n
    return _N[ck]
def apply(net, x, w, s, seed):
    """x uint8 (17,H,W), w (H,W) in [0,1], s -> uint8 (17,H,W); px with w * Δ == 0 are returned byte-identical; seeded stochastic rounding."""
    import torch
    if s <= 0 or not (w > 0).any(): return x.copy()
    inp, med, iqr, Bt = prep_in(x, w, s, seed=seed, nz=getattr(net, 'nz', NZ))
    with torch.no_grad(): out, d = net(torch.from_numpy(inp[None]))
    add = (w[None] * d[0].numpy()) * iqr; ch = add != 0; o = x.copy(); v = x[ch].astype(np.float32) + add[ch]
    rng = np.random.default_rng(seed + 1); o[ch] = np.clip(np.floor(v + rng.random(v.shape, dtype=np.float32)), 0, 255).astype(np.uint8); return o
D_DEFAULT = dict(ckpt=f'{DATA}/d3/main/D_final.pt', dst_layers=[cgen.DST0, cgen.DST0 + NL], margin=24, zero_strength=False)
def plant(bg, allow, bank, cfg, rng, sig=None, zero_amp=False, n=None):
    """gen mode 'cgen_d'. Same signature / returns as gen.plant: bg (23,H,W) uint8 0211 render; geometry (gen.warp, positions, gap), truth
    (warped bank teacher field) exactly as gen.plant; pixels: out = bg + w * Δ on 0211 layers 3..19 (== public 6..22), w from the warped
    teacher field, s = bank component median teacher / 255. zero_amp / zero_strength -> output == bg byte for byte (truth / masks kept)."""
    import gen
    cd = dict(D_DEFAULT, **cfg.get('cgen_d', {})); cfg = gen.cfg_full(cfg); net = load_net(cd['ckpt'])
    L, H, W = bg.shape; out = bg.copy(); truth = np.zeros((H, W), np.uint8); used = np.zeros((H, W), bool); units, masks = [], []
    strengths = list(cfg['strength_mix']); p = np.array([cfg['strength_mix'][s] for s in strengths], float); p /= p.sum(); state = {}
    l0, l1 = cd['dst_layers']; mg = cd['margin']
    for _ in range(cfg['units_per_window'] if n is None else n):
        st = strengths[rng.choice(len(strengths), p=p)]
        if not bank.by[st]: continue
        u = bank.load(bank.by[st][int(rng.integers(len(bank.by[st])))])
        other3 = ndi.binary_dilation(u['other'], iterations=3); tv = np.where(other3, 0, u['tv']).astype(np.uint8)
        _, mw, geo = gen.warp(np.zeros((1,) + u['mask'].shape, np.float32), dict(mask=u['mask'], dil=u['dil'] & (u['weight'] > 0), tv=tv), cfg, rng)
        mk, dl, tvw = mw['mask'].astype(bool), mw['dil'].astype(bool), mw['tv']; h, w = mk.shape
        if h >= H or w >= W: continue
        for y0, x0 in gen.positions(H, W, h, w, cfg, rng, state):
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W: continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() >= cfg['min_allow'] and not used[y0:y0 + h, x0:x0 + w][dl].any():
                TV = np.zeros((H, W), np.uint8); TV[y0:y0 + h, x0:x0 + w] = np.where(dl, tvw, 0); wf = wfoot(TV, TV >= 64)
                ya, yb, xa, xb = max(0, y0 - mg), min(H, y0 + h + mg), max(0, x0 - mg), min(W, x0 + w + mg)
                s = 0.0 if (zero_amp or cd['zero_strength']) else u['tmed'] / 255.0; seed = int(rng.integers(2 ** 31))
                out[l0:l1, ya:yb, xa:xb] = apply(net, out[l0:l1, ya:yb, xa:xb], wf[ya:yb, xa:xb], s, seed)
                tr = truth[y0:y0 + h, x0:x0 + w]; np.maximum(tr, np.where(dl, tvw, 0).astype(np.uint8), out=tr)
                used[y0:y0 + h, x0:x0 + w] |= ndi.binary_dilation(dl, iterations=cfg['gap_px'])
                full = np.zeros((H, W), bool); full[y0:y0 + h, x0:x0 + w] = mk; masks.append(full)
                units.append(dict(y0=y0, x0=x0, h=h, w=w, strength=st, tmed=u['tmed'], width=u['width'], src=u['name'], seg=u['seg'], s_code=s, gen_seed=seed, mode='cgen_d', **geo)); break
    if zero_amp or cd['zero_strength']: assert np.array_equal(out, bg), 'zero dose must return the background unchanged'
    return out, truth, units, masks
def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('train'); p.add_argument('--pack', default=f'{DATA}/pack_train.npz'); p.add_argument('--val', default=f'{DATA}/pack_val.npz'); p.add_argument('--out', required=True)
    p.add_argument('--device', default='mps'); p.add_argument('--minutes', type=float, default=55); p.add_argument('--steps', type=int, default=0)
    p.add_argument('--batch', type=int, default=16); p.add_argument('--max_rss_gb', type=float, default=20.0); p.add_argument('--micro', type=int, default=8); p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--w_spec', type=float, default=0.5); p.add_argument('--lam', type=float, default=0.05); p.add_argument('--w_mom', type=float, default=3.0); p.add_argument('--w_psw', type=float, default=1.0)
    p.add_argument('--workers', type=int, default=5); p.add_argument('--log_every', type=int, default=25); p.add_argument('--val_every', type=int, default=250); p.add_argument('--resume', action='store_true')
    p = sp.add_parser('check'); p.add_argument('--ckpt', required=True); p.add_argument('--pack', default=f'{DATA}/pack_train.npz'); p.add_argument('--val', default=f'{DATA}/pack_val.npz'); p.add_argument('--out', required=True)
    p = sp.add_parser('dry0211'); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'train': train(a)
    else:
        import cgen_d_check; getattr(cgen_d_check, a.cmd)(a)
if __name__ == '__main__': main()
