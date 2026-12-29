"""cgen: learned CONDITIONAL generator blank papyrus -> inked papyrus (the painter lab arm D, gen mode 'cgen'). Ink is generated as a transformation of
the TARGET papyrus texture (mask-conditioned inpainting), not added as a residual layer (argus3 diagnostics: an additive residual moved to
other papyrus loses most of the reader's response).
Data: public D1 TRAIN windows only (sv (28,1024,1024) surface 13.5; 17 layers = public 6..22 == 0211 render layers 3..19, same pitch).
Split: ~20 % of SEGMENTS held out (fixed seed) -> data/cgen/SPLIT_CGEN.json; the generator never trains on them.
Sample (128 x 128 x 17): K = an ink component (closing-3 components of t >= 128, as cbank / unitscore) inside the crop, M = K dilated r px
  (r ~ U{4..8} in training, 6 at apply); strength s = component median teacher / 255. NEGATIVE (50 % of each batch): K = a real letter
  mask from another window placed on BLANK papyrus (t < 64 and papyrus over dilate(K, r + 8)), s = 0.
Input: per crop robust normalisation (median / IQR of all outside-M px over the 17 layers); inside M the px are replaced by a low-pass fill
  (per-layer normalised convolution, sigma 6, of outside-M px; sigma 24 blended where the sigma-6 support < .05); + M, K, s-plane, 1 noise plane.
Model: 2-D U-Net (layers as channels) predicting a residual over the fill, used only inside M (composite = target outside M).
Loss: L1 inside M + texture term (log std of 2 high-pass bands inside M, per layer) + PatchGAN hinge (spectrally normalised, conditioned on
  M, K, s; patch losses restricted to patches touching M). argus3 is NOT used anywhere (it is the judge).
Output: de-normalised, seeded stochastic rounding to uint8; deterministic given the seed (CPU, fixed threads).
Subcommands: pack | train | check | dry0211. Reserve md5 asserted; reserved / DEV segments refused.

       cgen.py check --ckpt C --pack P --val V --out DIR ; cgen.py dry0211 --ckpt C --out DIR"""
import sys, os, json, argparse, hashlib, glob, time, threading, queue, math
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__))
A8 = 'LABS/READERWORK/ds'
D1ROOT = 'DISK/prizes_renders/READERWORK8/pod_out/a8-d1_salvage/out/d1data/D1'
DATA = 'LABS/first_painters/data/cgen'
L0, L1 = 6, 23; NL = L1 - L0; DST0 = 3          # public layers 6..22 == 0211 render layers 3..19
S = 128; SPLIT_SEED = 20261214; NVAL_SEG = 6
DEVSEGS = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE',
           'PLACE', 'PLACE', 'PLACE'}
def guards():
    if os.path.exists(f'{A8}/LIST_b0c.json'):
        rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'reserve md5'
        res = {s for v in json.loads(rb)['reserved'].values() for s in v}
        spl = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
        cuts = json.load(open(f'{A8}/P5_RESULT.json'))['stratum_cuts_teacher']
        return res, spl, cuts
    return None, None, [208, 226]                  #
RES, SPL, CUTS = guards()
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()

# ------------------------------------------------------------------ split + pack
def split():
    p = f'{DATA}/SPLIT_CGEN.json'
    wins = sorted(glob.glob(f'{D1ROOT}/a8_*/win.json')); W = []
    for w in wins:
        j = json.load(open(w)); seg = j['seg']; wd = os.path.dirname(w)
        assert j['role'] == 'D1' and SPL[seg] == 'TRAIN' and seg not in DEVSEGS and seg not in RES, wd
        assert not any(x in wd for x in ('0841', '0211', 'TEST', 'LIST_9f7')), wd
        W.append((os.path.basename(wd), seg))
    segs = sorted({s for _, s in W}); perm = np.random.default_rng(SPLIT_SEED).permutation(len(segs))
    val = sorted(segs[i] for i in perm[:NVAL_SEG])
    J = dict(seed=SPLIT_SEED, n_seg=len(segs), val_segments=val, train_segments=[s for s in segs if s not in val],
             val_windows=[w for w, s in W if s in val], train_windows=[w for w, s in W if s not in val])
    if os.path.exists(p): assert json.load(open(p)) == J, 'split changed'
    else: os.makedirs(DATA, exist_ok=True); json.dump(J, open(p, 'w'), indent=1)
    return J
def pack(a):
    J = split(); wins = J['train_windows'] if a.split == 'train' else J['val_windows']
    SV, T, PAP, LAB, HAL, comps, lm, lmeta = [], [], [], [], [], [], [], []
    for wi, wn in enumerate(wins):
        wd = f'{D1ROOT}/{wn}'; seg = json.load(open(f'{wd}/win.json'))['seg']
        assert seg in (J['train_segments'] if a.split == 'train' else J['val_segments']) and seg not in RES
        sv = np.load(f'{wd}/sv.npy', mmap_mode='r')[L0:L1]; t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy').astype(bool)
        ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); assert n < 65535
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True); hal = np.where(t >= 64, lab[iy, ix], 0)
        for ci, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None: continue
            m = lab[sl] == ci; npx = int(m.sum())
            if npx < 100: continue
            tm = float(np.median(t[sl][m])); cy, cx = ndi.center_of_mass(m)
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            comps.append([wi, ci, sl[0].start + cy, sl[1].start + cx, npx, tm, h, w])
            if npx >= 150 and h <= 100 and w <= 100:      # letter-mask bank for negatives (whole components that fit a crop)
                mm = np.zeros((S, S), bool); mm[:h, :w] = m; lm.append(mm); lmeta.append([wi, ci, tm, h, w])
        SV.append(np.ascontiguousarray(sv)); T.append(t); PAP.append(pap); LAB.append(lab.astype(np.uint16)); HAL.append(hal.astype(np.uint16))
        print('pack', a.split, wn, seg, 'comps', len(comps), 'letters', len(lm), flush=True)
    meta = dict(split=a.split, windows=wins, segs=[json.load(open(f'{D1ROOT}/{w}/win.json'))['seg'] for w in wins], split_json_md5=md5f(f'{DATA}/SPLIT_CGEN.json'),
                layers=[L0, L1], cuts=CUTS, cgen_md5=md5f(os.path.abspath(__file__)))
    np.savez(a.out, sv=np.stack(SV), t=np.stack(T), pap=np.stack(PAP), lab=np.stack(LAB), hal=np.stack(HAL), comps=np.array(comps, np.float64),
             lmask=np.stack(lm), lmeta=np.array(lmeta, np.float64), meta=json.dumps(meta))
    from collections import Counter
    print('DONE', a.out, 'windows', len(wins), 'comps', len(comps), Counter(strat(c[5]) for c in comps), 'letters', len(lm),
          f'{os.path.getsize(a.out) / 1e9:.2f} GB', flush=True)
class Pack:
    def __init__(self, p):
        #
        d = p[:-4] + '_npy'
        if not os.path.exists(f'{d}/DONE'):
            os.makedirs(d, exist_ok=True); zz = np.load(p)
            for k in zz.files: np.save(f'{d}/{k}.npy', zz[k])
            open(f'{d}/DONE', 'w').write(md5f(p))
        z = {k: np.load(f'{d}/{k}.npy', mmap_mode='r') for k in ('sv', 't', 'pap', 'lab', 'hal', 'comps', 'lmask', 'lmeta')}; z['meta'] = np.load(f'{d}/meta.npy')
        self.sv = z['sv']; self.t = z['t']; self.pap = z['pap']; self.lab = z['lab']; self.hal = z['hal']
        self.comps = z['comps']; self.lmask = z['lmask']; self.lmeta = z['lmeta']; self.meta = json.loads(str(z['meta']))
        self.bad = (self.t >= 64) | ~self.pap
        st = np.array([strat(c) for c in self.comps[:, 5]]); self.by = {s: np.nonzero(st == s)[0] for s in ('faint', 'mid', 'strong')}
        self.N = len(self.sv); self.H = self.sv.shape[2]

# ------------------------------------------------------------------ input construction (shared by train / gen / apply)
_DK = {}
def disk(r):
    if r not in _DK: _DK[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return _DK[r]
def dil(m, r): return cv2.dilate(m.astype(np.uint8), disk(r)).astype(bool)
def norm_stats(x, M):
    o = ~M
    v = x[:, o] if o.sum() < 4000 else x[:, o][:, ::max(1, int(o.sum()) // 4000)]
    q1, med, q3 = np.percentile(v, [25, 50, 75]); return float(med), float(max(q3 - q1, 1.0))
def lowpass_fill(xn, M):
    """per-layer normalised convolution of outside-M px (sigma 6; sigma 24 where the sigma-6 support < .05)."""
    o = (~M).astype(np.float32); w6 = cv2.GaussianBlur(o, (0, 0), 6); w24 = cv2.GaussianBlur(o, (0, 0), 24)
    al = np.clip(w6 / .05, 0, 1); F = np.empty_like(xn)
    for l in range(xn.shape[0]):
        xo = xn[l] * o
        F[l] = al * cv2.GaussianBlur(xo, (0, 0), 6) / np.maximum(w6, 1e-6) + (1 - al) * cv2.GaussianBlur(xo, (0, 0), 24) / np.maximum(w24, 1e-6)
    return F
def prep(x, M, K, s):
    """x (17,H,W) uint8/float, M/K (H,W) bool, s float -> inp (20,H,W) f32 [filled 17, M, K, s], xn (17,H,W), fill, med, iqr"""
    x = x.astype(np.float32); med, iqr = norm_stats(x, M); xn = (x - med) / iqr; F = lowpass_fill(xn, M)
    xin = np.where(M[None], F, xn)
    inp = np.concatenate([xin, M[None].astype(np.float32), K[None].astype(np.float32), np.full((1,) + M.shape, s, np.float32)])
    return inp, xn, F, med, iqr

# ------------------------------------------------------------------ sampler
MIX = {'faint': .40, 'mid': .35, 'strong': .25}
def aug(arrs, rng):
    k = int(rng.integers(4)); f = bool(rng.integers(2)); out = []
    for a in arrs:
        a = np.rot90(a, k, axes=(-2, -1))
        if f: a = a[..., ::-1]
        out.append(np.ascontiguousarray(a))
    return out
def sample_pos(P, rng, r=None, comp=None, augment=True):
    for _ in range(200):
        if comp is None:
            st = rng.choice(list(MIX), p=list(MIX.values())); ci = int(rng.choice(P.by[st])) if len(P.by[st]) else int(rng.integers(len(P.comps)))
        else: ci = comp
        wi, cid, cy, cx, npx, tm, h, w = P.comps[ci]; wi, cid = int(wi), int(cid)
        y0 = int(np.clip(round(cy) - S // 2 + rng.integers(-16, 17), 0, P.H - S)); x0 = int(np.clip(round(cx) - S // 2 + rng.integers(-16, 17), 0, P.H - S))
        K = P.lab[wi, y0:y0 + S, x0:x0 + S] == cid
        if K.sum() < 100: continue
        rr = int(rng.integers(4, 9)) if r is None else r; M = dil(K, rr)
        if P.pap[wi, y0:y0 + S, x0:x0 + S][M].mean() < .98: continue
        hl = P.hal[wi, y0:y0 + S, x0:x0 + S]; lb = P.lab[wi, y0:y0 + S, x0:x0 + S]
        oth = ((hl != 0) & (hl != cid)) | ((lb != 0) & (lb != cid))
        if oth[M].mean() > .03: continue
        x = P.sv[wi, :, y0:y0 + S, x0:x0 + S]
        if augment: x, K, M = aug([x, K, M], rng)
        return x, K, M, tm / 255.0, dict(kind='pos', win=wi, comp=ci, y0=y0, x0=x0, tmed=tm, strength=strat(tm), r=rr)
        if comp is not None: break
    return None
def sample_neg(P, rng, r=None, augment=True):
    for _ in range(400):
        wi = int(rng.integers(P.N)); y0 = int(rng.integers(P.H - S + 1)); x0 = int(rng.integers(P.H - S + 1))
        bad = P.bad[wi, y0:y0 + S, x0:x0 + S]
        if bad.mean() > .5: continue
        li = int(rng.integers(len(P.lmask))); _, _, _, h, w = P.lmeta[li]; h, w = int(h), int(w)
        m = P.lmask[li, :h, :w]; m = aug([m], rng)[0]; h, w = m.shape
        rr = int(rng.integers(4, 9)) if r is None else r
        if h + 2 * rr >= S or w + 2 * rr >= S: continue
        oy = int(rng.integers(rr, S - h - rr)); ox = int(rng.integers(rr, S - w - rr))
        K = np.zeros((S, S), bool); K[oy:oy + h, ox:ox + w] = m; M = dil(K, rr)
        if bad[dil(K, rr + 8)].any(): continue
        x = P.sv[wi, :, y0:y0 + S, x0:x0 + S]
        if augment: x, K, M = aug([x, K, M], rng)
        return x, K, M, 0.0, dict(kind='neg', win=wi, letter=li, y0=y0, x0=x0, tmed=0.0, strength='none', r=rr)
    return None
def make_sample(P, seed, neg):
    rng = np.random.default_rng(seed)
    s = sample_neg(P, rng) if neg else sample_pos(P, rng)
    while s is None: s = sample_neg(P, rng) if neg else sample_pos(P, rng)
    x, K, M, st, meta = s; inp, xn, F, med, iqr = prep(x, M, K, st)
    return inp, xn, meta
def make_batch(P, seed, step, B, pool):
    ss = np.random.SeedSequence([seed, step]).generate_state(B)
    res = list(pool.map(lambda i: make_sample(P, int(ss[i]), i < B // 2), range(B)))
    return np.stack([r[0] for r in res]), np.stack([r[1] for r in res]), [r[2] for r in res]

# ------------------------------------------------------------------ models
def nets():
    import torch, torch.nn as nn, torch.nn.functional as Fn
    class Blk(nn.Module):
        def __init__(s, ci, co):
            super().__init__(); s.c1 = nn.Conv2d(ci, co, 3, padding=1); s.n1 = nn.GroupNorm(8, co); s.c2 = nn.Conv2d(co, co, 3, padding=1); s.n2 = nn.GroupNorm(8, co)
            s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
        def forward(s, x): h = Fn.silu(s.n1(s.c1(x))); h = s.n2(s.c2(h)); return Fn.silu(h + s.sk(x))
    class UNet(nn.Module):
        def __init__(s, cin=NL + 4, cout=NL, ch=(64, 128, 192, 256)):
            super().__init__(); s.inc = Blk(cin, ch[0]); s.down = nn.ModuleList(); s.up = nn.ModuleList(); s.dec = nn.ModuleList()
            for i in range(1, len(ch)): s.down.append(nn.Sequential(nn.Conv2d(ch[i - 1], ch[i], 3, stride=2, padding=1), Blk(ch[i], ch[i])))
            s.mid = Blk(ch[-1], ch[-1])
            for i in range(len(ch) - 1, 0, -1):
                s.up.append(nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2)); s.dec.append(Blk(2 * ch[i - 1], ch[i - 1]))
            s.out = nn.Conv2d(ch[0], cout, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        def forward(s, x):
            hs = [s.inc(x)]
            for d in s.down: hs.append(d(hs[-1]))
            h = s.mid(hs.pop())
            for u, d in zip(s.up, s.dec): h = d(torch.cat([u(h), hs.pop()], 1))
            return s.out(h)
    SN = nn.utils.spectral_norm
    class Disc(nn.Module):
        def __init__(s, cin=NL + 3):
            super().__init__()
            s.f = nn.Sequential(SN(nn.Conv2d(cin, 64, 4, 2, 1)), nn.LeakyReLU(.2), SN(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(.2),
                                SN(nn.Conv2d(128, 256, 3, 1, 1)), nn.LeakyReLU(.2), SN(nn.Conv2d(256, 1, 3, 1, 1)))
        def forward(s, x): return s.f(x)
    return UNet, Disc
def forward_g(G, inp, noise):
    """inp (B,20,H,W) torch, noise (B,1,H,W) -> composite normalised (B,17,H,W)"""
    import torch
    M = inp[:, NL:NL + 1]; F = inp[:, :NL]
    r = G(torch.cat([inp, noise], 1)); return F + r * M, r
def hp_bands(x):
    import torch.nn.functional as Fn
    p3 = Fn.avg_pool2d(x, 3, 1, 1, count_include_pad=False); p9 = Fn.avg_pool2d(x, 9, 1, 4, count_include_pad=False); return x - p3, p3 - p9
def masked_logstd(b, M):
    import torch
    n = M.sum((2, 3)).clamp(min=1); mu = (b * M).sum((2, 3)) / n; v = (((b - mu[..., None, None]) ** 2) * M).sum((2, 3)) / n
    return 0.5 * torch.log(v + 1e-4)

# ------------------------------------------------------------------ train
def train(a):
    import torch, torch.nn.functional as Fn
    from concurrent.futures import ThreadPoolExecutor
    torch.manual_seed(a.seed); torch.set_num_threads(6); cv2.setNumThreads(1)
    dev = torch.device(a.device); os.makedirs(a.out, exist_ok=True)
    P = Pack(a.pack); V = Pack(a.val)
    assert P.meta['split'] == 'train' and V.meta['split'] == 'val' and not set(P.meta['segs']) & set(V.meta['segs']), 'split leak'
    UNet, Disc = nets(); G = UNet().to(dev); D = Disc().to(dev)
    oG = torch.optim.AdamW(G.parameters(), lr=a.lr, betas=(.5, .999), weight_decay=1e-4); oD = torch.optim.AdamW(D.parameters(), lr=a.lr, betas=(.5, .999), weight_decay=0)
    step = 0; logp = f'{a.out}/train_log.jsonl'
    if a.resume and os.path.exists(f'{a.out}/last.pt'):
        ck = torch.load(f'{a.out}/last.pt', map_location=dev); G.load_state_dict(ck['G']); D.load_state_dict(ck['D']); oG.load_state_dict(ck['oG']); oD.load_state_dict(ck['oD']); step = ck['step']
    print('params G', sum(p.numel() for p in G.parameters()) / 1e6, 'D', sum(p.numel() for p in D.parameters()) / 1e6, 'start step', step, flush=True)
    pool = ThreadPoolExecutor(a.workers); q = queue.Queue(maxsize=6); stop = threading.Event()
    def producer(k):
        st = step + k
        while not stop.is_set():
            b = make_batch(P, a.seed, st, a.batch, pool)
            while not stop.is_set():
                try: q.put((st, b), timeout=1); break
                except queue.Full: pass
            st += 2
    ths = [threading.Thread(target=producer, args=(k,), daemon=True) for k in range(2)]; [t.start() for t in ths]
    vpool = ThreadPoolExecutor(a.workers); VB = [make_batch(V, 777, i, 32, vpool) for i in range(4)]   # fixed held-out monitor batches
    t0 = time.time(); pend = {}; gen_t = torch.Generator(device='cpu').manual_seed(a.seed)
    def to(x): return torch.from_numpy(x).to(dev)
    def save(name):
        torch.save(dict(G=G.state_dict(), D=D.state_dict(), oG=oG.state_dict(), oD=oD.state_dict(), step=step, args=vars(a)), f'{a.out}/{name}.tmp'); os.replace(f'{a.out}/{name}.tmp', f'{a.out}/{name}')
    def validate():
        G.eval(); out = dict(pos_l1=[], neg_l1=[], pos_fill_l1=[], neg_fill_l1=[], pos_tex=[], neg_tex=[])
        with torch.no_grad():
            for i, (inp, xn, meta) in enumerate(VB):
                inp_t, xn_t = to(inp), to(xn); M = inp_t[:, NL:NL + 1]
                nz = torch.randn((inp.shape[0], 1, S, S), generator=torch.Generator().manual_seed(1000 + i)).to(dev)
                comp, _ = forward_g(G, inp_t, nz)
                l1 = ((comp - xn_t).abs() * M).sum((1, 2, 3)) / (M.sum((1, 2, 3)) * NL); f1 = ((inp_t[:, :NL] - xn_t).abs() * M).sum((1, 2, 3)) / (M.sum((1, 2, 3)) * NL)
                Mi = 1 - Fn.max_pool2d(1 - M, 9, 1, 4); b1o, _ = hp_bands(comp); b1t, _ = hp_bands(xn_t); tr = (masked_logstd(b1o, Mi) - masked_logstd(b1t, Mi)).mean(1).exp()
                for j, m in enumerate(meta):
                    k = m['kind']; out[f'{k}_l1'].append(float(l1[j])); out[f'{k}_fill_l1'].append(float(f1[j])); out[f'{k}_tex'].append(float(tr[j]))
        G.train(); return {k: float(np.mean(v)) for k, v in out.items()}
    hist = []
    while True:
        el = (time.time() - t0) / 60
        if el > a.minutes or (a.steps and step >= a.steps): break
        st, (inp, xn, meta) = q.get()
        inp_t, xn_t = to(inp), to(xn); M = inp_t[:, NL:NL + 1]; cond = inp_t[:, NL:]
        nz = torch.randn((inp.shape[0], 1, S, S), generator=gen_t).to(dev)
        comp, r = forward_g(G, inp_t, nz)
        Mp = Fn.max_pool2d(M, 4, 4)   # disc output stride 4: patches that touch M
        adv_on = step >= a.gan_start
        if adv_on:
            dr = D(torch.cat([xn_t, cond], 1)); df = D(torch.cat([comp.detach(), cond], 1))
            lD = ((Fn.relu(1 - dr) * Mp).sum() + (Fn.relu(1 + df) * Mp).sum()) / Mp.sum().clamp(min=1)
            oD.zero_grad(set_to_none=True); lD.backward(); oD.step()
        n = M.sum() * NL; l1 = ((comp - xn_t).abs() * M).sum() / n
        b1o, b2o = hp_bands(comp); b1t, b2t = hp_bands(xn_t)
        Mi = 1 - Fn.max_pool2d(1 - M, 9, 1, 4)   # M eroded 4 px: texture statistics away from the mask edge
        ltex = (masked_logstd(b1o, Mi) - masked_logstd(b1t, Mi)).abs().mean() + (masked_logstd(b2o, Mi) - masked_logstd(b2t, Mi)).abs().mean()
        loss = l1 + a.w_tex * ltex
        if adv_on:
            lG = -(D(torch.cat([comp, cond], 1)) * Mp).sum() / Mp.sum().clamp(min=1); ramp = min(1.0, (step - a.gan_start) / 1000); loss = loss + a.w_adv * ramp * lG
        oG.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0); oG.step(); step += 1
        hist.append([l1.item(), ltex.item(), lD.item() if adv_on else 0, lG.item() if adv_on else 0])
        if step % a.log_every == 0:
            h = np.mean(hist, 0); hist = []; rec = dict(step=step, min=round(el, 2), l1=h[0], tex=h[1], lD=h[2], lG=h[3], qsize=q.qsize())
            if step % a.val_every == 0: rec['val'] = validate(); save('last.pt')
            print(json.dumps(rec), flush=True); open(logp, 'a').write(json.dumps(rec) + '\n')
    stop.set(); rec = dict(step=step, min=round((time.time() - t0) / 60, 2), final=True, val=validate()); print(json.dumps(rec), flush=True)
    open(logp, 'a').write(json.dumps(rec) + '\n'); save('last.pt')
    torch.save(dict(G=G.state_dict(), step=step, args=vars(a), cgen_md5=md5f(os.path.abspath(__file__)) if os.path.exists(os.path.abspath(__file__)) else None), f'{a.out}/G_final.pt')
    print('DONE', step, flush=True); os._exit(0)

# ------------------------------------------------------------------ generation (CPU, deterministic)
_G = {}
def load_G(ck):
    import torch
    if ck not in _G:
        torch.set_num_threads(6); torch.use_deterministic_algorithms(True)
        UNet, _ = nets(); G = UNet(); G.load_state_dict(torch.load(ck, map_location='cpu')['G']); G.eval(); _G[ck] = G
    return _G[ck]
def generate(G, x, M, K, s, seed):
    """x (17,H,W) uint8 target papyrus (H, W multiples of 8), M, K bool, s strength code. -> uint8 (17,H,W) (= x outside M), fill (uint8 units)"""
    import torch
    inp, xn, F, med, iqr = prep(x, M, K, s); rng = np.random.default_rng(seed)
    nz = torch.from_numpy(rng.standard_normal((1, 1) + M.shape).astype(np.float32))
    with torch.no_grad(): comp, _ = forward_g(G, torch.from_numpy(inp[None]), nz)
    c = comp[0].numpy() * iqr + med; out = x.copy(); v = c[:, M]
    q = np.floor(v + rng.random(v.shape, dtype=np.float32)); out[:, M] = np.clip(q, 0, 255).astype(np.uint8)
    return out, F * iqr + med

# ------------------------------------------------------------------ gen mode 'cgen' for the factory: same signature / outputs as gen.plant
CGEN_DEFAULT = dict(ckpt=f'{DATA}/run1/G_final.pt', dil_px=6, dst_layers=[DST0, DST0 + NL], strength='bank', margin=40, zero_strength=False)
def plant(bg, allow, bank, cfg, rng, sig=None, zero_amp=False, n=None):
    """bg (23,H,W) uint8 0211 render (surface 11); allow (H,W) bool. Letter shapes / teacher fields / geometry exactly as gen.plant (gen.warp of
    the bank component, positions, gap); ink pixels GENERATED by cgen on the target papyrus inside M = dilate(warped mask, dil_px), strength
    code = the bank component's median teacher / 255 (0 if zero_strength / zero_amp: blank inpainting = the built-in control).
    Only dst_layers (0211 render 3..19 == public 6..22) are changed. Returns out uint8, truth uint8, units, masks."""
    sys.path.insert(0, HERE); import gen
    cg = dict(CGEN_DEFAULT, **cfg.get('cgen', {})); cfg = gen.cfg_full(cfg); G = load_G(cg['ckpt'])
    L, H, W = bg.shape; out = bg.copy(); truth = np.zeros((H, W), np.uint8); used = np.zeros((H, W), bool); units, masks = [], []
    strengths = list(cfg['strength_mix']); p = np.array([cfg['strength_mix'][s] for s in strengths], float); p /= p.sum(); state = {}
    l0, l1 = cg['dst_layers']; r = cg['dil_px']; mg = cg['margin']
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
                K = np.zeros((H, W), bool); K[y0:y0 + h, x0:x0 + w] = mk; M = dil(K, r)
                ya, yb = max(0, y0 - mg), min(H, y0 + h + mg); xa, xb = max(0, x0 - mg), min(W, x0 + w + mg)
                ya, yb = (ya, ya + (yb - ya) // 8 * 8); xa, xb = (xa, xa + (xb - xa) // 8 * 8)   # U-Net needs multiples of 8
                s = 0.0 if (zero_amp or cg['zero_strength']) else u['tmed'] / 255.0
                seed = int(rng.integers(2 ** 31))
                o17, _ = generate(G, out[l0:l1, ya:yb, xa:xb], M[ya:yb, xa:xb], K[ya:yb, xa:xb], s, seed)
                out[l0:l1, ya:yb, xa:xb] = o17
                tr = truth[y0:y0 + h, x0:x0 + w]; np.maximum(tr, np.where(dl, tvw, 0).astype(np.uint8), out=tr)
                used[y0:y0 + h, x0:x0 + w] |= ndi.binary_dilation(dl, iterations=cfg['gap_px'])
                masks.append(K); units.append(dict(y0=y0, x0=x0, h=h, w=w, strength=st, tmed=u['tmed'], width=u['width'], src=u['name'], seg=u['seg'],
                                                   s_code=s, dil_px=r, gen_seed=seed, mode='cgen', **geo)); break
    return out, truth, units, masks   # zero_amp: truth / masks kept (as gen.plant), pixels = blank inpainting (s = 0)

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('pack'); p.add_argument('--split', required=True, choices=['train', 'val']); p.add_argument('--out', required=True)
    p = sp.add_parser('train'); p.add_argument('--pack', required=True); p.add_argument('--val', required=True); p.add_argument('--out', required=True)
    p.add_argument('--device', default='mps'); p.add_argument('--minutes', type=float, default=55); p.add_argument('--steps', type=int, default=0)
    p.add_argument('--batch', type=int, default=32); p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--w_tex', type=float, default=0.5); p.add_argument('--w_adv', type=float, default=0.03); p.add_argument('--gan_start', type=int, default=1500)
    p.add_argument('--workers', type=int, default=5); p.add_argument('--log_every', type=int, default=50); p.add_argument('--val_every', type=int, default=500)
    p.add_argument('--resume', action='store_true')
    p = sp.add_parser('check'); p.add_argument('--ckpt', required=True); p.add_argument('--pack', required=True); p.add_argument('--val', required=True); p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=300)
    p = sp.add_parser('dry0211'); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
    a = ap.parse_args(); sys.path.insert(0, HERE)
    if a.cmd == 'pack': pack(a)
    elif a.cmd == 'train': train(a)
    elif a.cmd == 'check': import cgen_check; cgen_check.check(a)
    elif a.cmd == 'dry0211': import cgen_check; cgen_check.dry0211(a)
if __name__ == '__main__': main()
