"""cgen v5 core (DESIGN_V5.md). Against v4.1: wide hidden halo (r 5-24 in training, 20 in use), windows read through MANIFEST_V5.json (two datasets), 15 % warped training pairs with an input flag, guidance w, ink-strength measure.

check.py and (later) the adapter. No file here reads READERWORK8 / T9 paths: the only data input is the pack made by pack.py.
Frame: 17 layers (public 6..22 == 0211 render 3..19) as channels of a 2-D U-Net.
Conditioning: M (H,W) bool = hidden voxels; T (H,W) uint8 = teacher field with t < 64 set to 0 (visible ink keeps its T, so the model knows which
  context is ink; zero inside M = "paint blank papyrus"). The ink mask is T >= 128; it is not a separate channel (a K plane on s = 0 negatives
  would be a second, redundant ink code).
Normalisation: median / IQR of the VISIBLE papyrus px; F = per-layer normalised convolution (sigma 6, blending into sigma 24) of visible px only.
  The flow lives in r = (xn - F) / RS inside M, so level and depth shading come from the target, the net paints texture + ink.
uint8: training adds U[0,1) (dequantisation), generation takes floor: exact inverse, no extra rounding noise."""
import json, math, hashlib, os
import numpy as np, cv2
from scipy import ndimage as ndi
CFG_PATH = os.environ.get('CGEN5_CFG') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CFG5.json'); CFG = json.load(open(CFG_PATH)); CFG_MD5 = hashlib.md5(open(CFG_PATH, 'rb').read()).hexdigest()      # every setting a later round may change; the md5 goes into each checkpoint
L0, L1 = 6, 23; NL = L1 - L0; DST0 = 3; S = 160; RS = 0.6; R_APPLY = CFG['r_apply']; R_MIN, R_MAX, M_MAX, P_WARP = CFG['r_min'], CFG['r_max'], CFG['hidden_max'], CFG['p_warp']; CUTS = (208.0, 226.0); VERSION = CFG['name']
BINS = ('faint', 'mid', 'strong'); MIX = {'faint': .45, 'mid': .35, 'strong': .20}; P_NEG = .5; P_HALO = .6; RING = 3; W_SEAM = 2.0
WARP = CFG['warp']; MODES = ('own', 'all', 'plus', 'cut'); P_MODE = [CFG['modes'][q] for q in MODES]
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
_DK = {}
def dil(m, r):
    if r not in _DK: _DK[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(np.ascontiguousarray(m).astype(np.uint8), _DK[r]).astype(bool)

# ---------------------------------------------------------------- conditioning
def clean_t(t): return np.where(t >= 64, t, 0).astype(np.uint8)
def fill(xn, vis):
    o = vis.astype(np.float32); w6 = cv2.GaussianBlur(o, (0, 0), 6); w24 = cv2.GaussianBlur(o, (0, 0), 24); al = np.clip(w6 / .05, 0, 1)
    X = np.moveaxis(xn * o, 0, -1).astype(np.float32)                                  # cv2 blurs all 17 channels in one call
    b6 = cv2.GaussianBlur(X, (0, 0), 6); b24 = cv2.GaussianBlur(X, (0, 0), 24)
    F = al[..., None] * b6 / np.maximum(w6, 1e-6)[..., None] + (1 - al[..., None]) * b24 / np.maximum(w24, 1e-6)[..., None]
    return np.ascontiguousarray(np.moveaxis(F, -1, 0)).astype(np.float32)
def prep(x, M, T, pap=None, flag=0):
    """x (17,H,W) float or uint8 -> cond (37,H,W) [visible residual 17, F 17, M, T, flag = 1 for resampled training crops], med, iqr, F (normalised). Never looks at x inside M."""
    x = x.astype(np.float32); vis = ~M if pap is None else (~M & pap)
    if vis.sum() < 500: vis = ~M
    v = x[:, vis]; v = v[:, ::max(1, v.shape[1] // 4000)]; q1, med, q3 = np.percentile(v, [25, 50, 75]); iqr = float(max(q3 - q1, 1.0)); med = float(med)
    xn = (np.where(M[None], med, x) - med) / iqr; F = fill(xn, ~M)
    c = np.concatenate([np.where(M[None], 0, (xn - F) / RS), F, M[None], (T.astype(np.float32) / 255.0)[None], np.full((1,) + M.shape, flag, np.float32)]).astype(np.float32)
    return c, med, iqr, F

def blob(rng):
    """a hidden region that has nothing to do with ink: thresholded smooth noise (60 %), or 1-3 random ellipses / rotated rectangles"""
    if rng.random() < .6:
        g = cv2.GaussianBlur(rng.standard_normal((S, S)).astype(np.float32), (0, 0), float(rng.uniform(5, 16))); return g > np.quantile(g, 1 - rng.uniform(.08, .45))
    m = np.zeros((S, S), np.uint8)
    for _ in range(int(rng.integers(1, 4))):
        c = (float(rng.uniform(20, S - 20)), float(rng.uniform(20, S - 20))); a = (float(rng.uniform(12, 80)), float(rng.uniform(12, 80))); th = float(rng.uniform(0, 180))
        if rng.random() < .5: cv2.ellipse(m, (int(c[0]), int(c[1])), (int(a[0] / 2), int(a[1] / 2)), th, 0, 360, 1, -1)
        else: cv2.fillPoly(m, [np.int32(cv2.boxPoints((c, a, th)))], 1)
    return m.astype(bool)
def border(M, r=RING): return dil(M, r) & dil(~M, r)                                   # r px on each side of the halo border

# ---------------------------------------------------------------- data
class Pack:
    """one FOLD and one PART only: 'train', 'inner' (never trained on) or 'eval' (= the fold without its inner windows; same list as 'train' here, opened under the other model). Windows come from MANIFEST_V5.json, their place from STORES.json (file tag, index).
    Only the listed windows are read. Each one's voxel md5 is checked when verify=True. Strips within 128 px of the sides in 'mask' count as not papyrus and are never hidden or painted."""
    def __init__(self, d, fold, part='train', nwin=None, verify=False):
        assert part in ('train', 'inner', 'eval'); self.d, self.fold, self.part = d, fold, part; J = json.load(open(f'{d}/MANIFEST_V5.json')); st = json.load(open(f'{d}/STORES.json'))['stores']; w = [dict(q, store=st[q['win']][0], index=st[q['win']][1]) for q in J['windows'] if q['fold'] == fold and q['part'] == ('inner' if part == 'inner' else 'train')]; assert w
        if part == 'inner': w = [q for q in w if q['win'] not in set(CFG['inner_skip'])]; assert len(w) >= 10         # inner windows that touch a reserve segment are not used for anything ((17) 2c; the checker 15:08)
        if nwin: w = [w[i] for i in np.linspace(0, len(w) - 1, nwin).astype(int)]                 # smoke only
        self.w = w; self.names = [q['win'] for q in w]; self.segs = [q['seg'] for q in w]; self.unit = [q['comp'] for q in w]; self.src = [q['src'] for q in w]; self._open()
        if verify: assert all(hashlib.md5(v.tobytes()).hexdigest() == q['md5_sv17'] for v, q in zip(self.sv, w)), 'window voxels differ from the manifest'
        tt = {s: np.load(f'{d}/t_{s}.npy', mmap_mode='r') for s in {q['store'] for q in w}}; pp = {s: np.load(f'{d}/pap_{s}.npy', mmap_mode='r') for s in tt}
        self.t = np.stack([tt[q['store']][q['index']] for q in w]); self.strip = np.zeros(self.t.shape, bool); self.pap = np.stack([np.unpackbits(pp[q['store']][q['index']], axis=-1).astype(bool) for q in w])
        for i, q in enumerate(w):
            for s in q['mask']: self.strip[i][slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
        self.pap &= ~self.strip
        self.N = len(self.names); self.H = self.t.shape[1]; self.lab = []; self.hal = []; self.bad = []; C = []
        for i in range(self.N):
            t = self.t[i]; ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); assert n < 65535
            dist, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True); self.hal.append(np.where((t >= 64) & (dist <= 12), lab[iy, ix], 0).astype(np.uint16))
            self.lab.append(lab.astype(np.uint16)); self.bad.append((t >= 64) | ~self.pap[i]); cnt = np.bincount(lab.ravel(), minlength=n + 1)
            for c, sl in enumerate(ndi.find_objects(lab), 1):
                if cnt[c] >= 100: C.append((i, c, sl[0].start, sl[0].stop, sl[1].start, sl[1].stop, cnt[c], float(np.median(t[sl][lab[sl] == c]))))
        self.comps = np.array(C, float); st = np.array([strat(c) for c in self.comps[:, 7]]); self.st = st; self.by = {b: np.nonzero(st == b)[0] for b in BINS}
        fr = np.array([1 - b[::4, ::4].mean() for b in self.bad]) ** 2; self.pw = fr / fr.sum()      # blank spots: windows by blank area
        self.pb = {b: (lambda q: q / q.sum())(np.sqrt(np.minimum(self.comps[j, 6], 5000))) if len(j) else None for b, j in self.by.items()}
    def _open(self):
        if os.path.isdir(f'{self.d}/win'): self.sv = [np.load(f"{self.d}/win/{q['win']}.npy", mmap_mode='r') for q in self.w]; return      #
        m = {s: np.load(f'{self.d}/sv_{s}.npy', mmap_mode='r') for s in {q['store'] for q in self.w}}; self.sv = [m[q['store']][q['index']] for q in self.w]
    def __getstate__(self): return {k: v for k, v in self.__dict__.items() if k != 'sv'}              # worker processes reopen the memory maps instead of copying them
    def __setstate__(self, s): self.__dict__.update(s); self._open()
    def pos(self, rng, comp=None, r=None, mode=None):
        """inked spot: crop around a random ink px of a component; M by mode: 'own' (.25) = dilate(own t >= 64 footprint, r);
        'all' (.45) = the halo of ALL ink in the crop, so the visible context is ink-free as when planting; 'plus' (.15) = own halo + a random blob (hidden
        blank next to hidden ink); 'cut' (.15) = a random blob that cuts through the ink (part of the stroke stays visible)."""
        for _ in range(100):
            if comp is None:
                bs = [b for b in BINS if len(self.by[b])]; p = np.array([MIX[b] for b in bs]); b = bs[rng.choice(len(bs), p=p / p.sum())]; ci = int(rng.choice(self.by[b], p=self.pb[b]))
            else: ci = comp
            i, c, ya, yb, xa, xb = map(int, self.comps[ci, :6]); ys, xs = np.nonzero(self.lab[i][ya:yb, xa:xb] == c); k = int(rng.integers(len(ys)))
            small = max(yb - ya, xb - xa) <= S - 40; cy, cx = ((ya + yb) // 2, (xa + xb) // 2) if small else (ya + ys[k], xa + xs[k])
            y0 = int(np.clip(cy - S // 2 + rng.integers(-16, 17), 0, self.H - S)); x0 = int(np.clip(cx - S // 2 + rng.integers(-16, 17), 0, self.H - S)); sl = (slice(y0, y0 + S), slice(x0, x0 + S))
            T = clean_t(self.t[i][sl]); K = self.lab[i][sl] == c; rr = int(rng.integers(R_MIN, R_MAX + 1)) if r is None else r
            md = ('own', 'all', 'plus', 'cut')[rng.choice(4, p=P_MODE)] if mode is None else mode
            pp = self.pap[i][sl]
            M = dil(T > 0, rr) if md == 'all' else dil((self.hal[i][sl] == c) | K, rr)
            if md in ('plus', 'cut'):
                b_ = blob(rng); M = (M | b_) if md == 'plus' else b_
                if (K & M).sum() < 60: continue
            if K.sum() < 60 or M.mean() > M_MAX or pp[M].mean() < .98 or (self.strip[i][sl] & M).any() or (pp & ~M).sum() < 4000: continue
            return dict(x=self.sv[i][(slice(None),) + sl], M=M, T=T, K=K, pap=pp, kind='pos', win=self.names[i], seg=self.segs[i], wi=i, comp=ci, y0=y0, x0=x0, tmed=float(self.comps[ci, 7]), st=strat(self.comps[ci, 7]))
        return None
    def blank_for(self, M, rng, tries=400, win=None):
        """a random crop where dilate(M, 8) is entirely teacher-blank papyrus"""
        M8y, M8x = np.nonzero(dil(M, 8)); sub = np.arange(0, len(M8y), 37)
        for _ in range(tries):
            i = int(rng.choice(self.N, p=self.pw)) if win is None else win; y0 = int(rng.integers(self.H - S + 1)); x0 = int(rng.integers(self.H - S + 1)); B = self.bad[i]
            if B[y0 + M8y[sub], x0 + M8x[sub]].any() or B[y0 + M8y, x0 + M8x].any(): continue
            return i, y0, x0
        return None
    def neg(self, rng, d=None, r=None):
        """hidden region on teacher-blank papyrus, T = 0 inside M -> reproduce blank papyrus. P_HALO: the halo shape of a random inked spot (same shape and
        size law as the ink samples); otherwise a random blob."""
        for _ in range(100):
            q = d if d is not None else (self.pos(rng, r=r, mode=('own', 'all')[int(rng.random() < CFG['modes']['all'] / (CFG['modes']['own'] + CFG['modes']['all']))]) if rng.random() < P_HALO else dict(M=blob(rng), K=np.zeros((S, S), bool), T=np.zeros((S, S), np.uint8)))
            if q is None: return None
            b = self.blank_for(q['M'], rng, 800 if d is None else 4000)
            if b is None:
                if d is not None: return None
                continue
            i, y0, x0 = b; sl = (slice(y0, y0 + S), slice(x0, x0 + S)); T = clean_t(self.t[i][sl]); assert not T[q['M']].any()
            return dict(x=self.sv[i][(slice(None),) + sl], M=q['M'], T=T, K=q['K'], pap=self.pap[i][sl], kind='neg', win=self.names[i], seg=self.segs[i], wi=i, comp=-1, y0=y0, x0=x0, tmed=0.0, st='blank', Tsrc=np.where(q['M'], q['T'], 0).astype(np.uint8))
        return None
    def warp(self, d, rng):
        """one rotation / shear / scale / elastic warp (the ranges of v5-warp) for crop, T, papyrus and M together, read from the window so that nothing is padded; None if the source leaves the window or touches a masked strip. Voxels cubic, T linear, masks nearest."""
        a, sh, sc = np.radians(rng.uniform(-WARP['rot'], WARP['rot'])), np.tan(np.radians(rng.uniform(-WARP['shear'], WARP['shear']))), float(np.exp(rng.uniform(*np.log(WARP['scale'])))); A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.array([[1, 0], [sh, 1]]) / sc
        e = [cv2.GaussianBlur(rng.standard_normal((S + 96, S + 96)).astype(np.float32), (0, 0), WARP['el_sigma'])[48:-48, 48:-48] * 2 * np.sqrt(np.pi) * WARP['el_sigma'] * WARP['el_sd'] for _ in range(2)]; g = np.mgrid[:S, :S].astype(np.float32) - (S - 1) / 2
        my, mx = (A[k, 0] * g[0] + A[k, 1] * g[1] + e[k] + (S - 1) / 2 for k in (0, 1)); i = d['wi']; y, x = (int(np.floor(q.min())) - 3 for q in (my, mx)); h, w = int(np.ceil(my.max())) + 5 - y, int(np.ceil(mx.max())) + 5 - x; Y, X = d['y0'] + y, d['x0'] + x
        if min(Y, X) < 0 or max(Y + h, X + w) > self.H or self.strip[i][Y:Y + h, X:X + w].any(): return None
        mx, my = (mx - x).astype(np.float32), (my - y).astype(np.float32); v = np.asarray(self.sv[i][:, Y:Y + h, X:X + w]).astype(np.float32) + rng.random((NL, h, w), dtype=np.float32); z = np.stack([cv2.remap(q, mx, my, cv2.INTER_CUBIC) for q in v]); near = lambda q: cv2.remap(np.ascontiguousarray(q).astype(np.uint8), mx, my, cv2.INTER_NEAREST).astype(bool)
        m = np.zeros((h, w), bool); y0, y1, x0, x1 = max(y, 0), min(y + h, S), max(x, 0), min(x + w, S); m[y0 - y:y1 - y, x0 - x:x1 - x] = d['M'][y0:y1, x0:x1]
        M = near(m); T = clean_t(cv2.remap(self.t[i][Y:Y + h, X:X + w], mx, my, cv2.INTER_LINEAR)); pp = near(self.pap[i][Y:Y + h, X:X + w])
        if M.sum() < 60 or M.mean() > M_MAX or (pp & ~M).sum() < 4000: return None
        if d['kind'] == 'neg': T = np.where(M, 0, T).astype(np.uint8)
        return dict(d, xf=z, M=M, T=T, pap=pp)
    def item(self, seed):
        """training sample (pure function of the seed): cond (37,S,S), target residual (17,S,S), M. Augment: D4; mild gain / offset / depth tilt / contrast
        of the WHOLE crop after normalisation (context and target alike); 20 %: slight in-plane blur (0211 renders are resampled)."""
        rng = np.random.default_rng(seed); neg = rng.random() < P_NEG; d = None
        while d is None: d = self.neg(rng) if neg else self.pos(rng)
        w = self.warp(d, rng) if rng.random() < P_WARP else None; flag = int(w is not None); d = w or d
        k = int(rng.integers(4)); f = bool(rng.integers(2))
        def A(a): a = np.rot90(a, k, axes=(-2, -1)); return np.ascontiguousarray(a[..., ::-1] if f else a)
        x, M, T, pp = (A(d[q]) for q in ('xf' if flag else 'x', 'M', 'T', 'pap')); x = x if flag else x.astype(np.float32) + rng.random(x.shape, dtype=np.float32)
        if rng.random() < .2:
            s = float(rng.uniform(.3, .7)); x = np.moveaxis(cv2.GaussianBlur(np.ascontiguousarray(np.moveaxis(x, 0, -1)), (0, 0), s), -1, 0)
        c, med, iqr, F = prep(x, M, T, pp, flag); z = np.linspace(-1, 1, NL, dtype=np.float32)[:, None, None]
        g = float(np.exp(rng.normal(0, .1))); o = float(rng.normal(0, .1)); tilt = float(rng.normal(0, .1)); gz = float(rng.normal(0, .05))
        G = g * (1 + gz * z); y = np.where(M[None], ((x - med) / iqr - F) / RS * G, 0).astype(np.float32)
        c[:NL] *= G; c[NL:2 * NL] = c[NL:2 * NL] * G + o + tilt * z
        w = M * (1 + (W_SEAM - 1) * border(M))                                                   # seam px count double in the loss
        return c, y, w[None].astype(np.float32), (d['kind'] == 'neg', BINS.index(d['st']) if d['st'] in BINS else -1, flag)

# ---------------------------------------------------------------- noise prior with the papyrus' own spectrum
# Papyrus has ~25 x less power than white noise at .5-1 px. From a white prior every bit of unremoved noise is excess fine texture (= what the judge reads as ink).
# So z ~ N(0, Sigma), Sigma = the mean 17 x 17 cross-layer spectrum of the training fold's blank papyrus per radial frequency bin.
NB = 32
def rbin(H, W): r = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None]) / np.sqrt(.5); return np.minimum((np.sqrt(r) * NB).astype(int), NB - 1)
def prior_fit(P, n=400, c=96):
    """-> dict L (NB,17,17) colouring, W (NB,17,17) capped whitening (ridge .005 of the mean variance). Own fold only, deterministic."""
    rng = np.random.default_rng(99); h = np.outer(np.hanning(c), np.hanning(c)).astype(np.float32); ix = rbin(c, c); Sg = np.zeros((NB, NL, NL)); cnt = np.bincount(ix.ravel(), minlength=NB).astype(float); k = tr = 0; sd = []
    while k < n and tr < 200 * n:
        tr += 1; i = int(rng.choice(P.N, p=P.pw)); y, x = rng.integers(P.H - c + 1, size=2)
        if P.bad[i][y:y + c, x:x + c].mean() > .01: continue
        v = P.sv[i][:, y:y + c, x:x + c].astype(np.float32) + rng.random((NL, c, c), dtype=np.float32); q = np.percentile(v, [25, 75]); v /= max(q[1] - q[0], 1) * RS; v -= np.moveaxis(cv2.GaussianBlur(np.moveaxis(v, 0, -1), (0, 0), 16), -1, 0)
        X = np.fft.fft2(v * h).reshape(NL, -1); o = np.argsort(ix.ravel(), kind='stable'); b = np.r_[0, np.cumsum(cnt).astype(int)]; X = X[:, o]
        for j in range(NB):
            if cnt[j]: A = X[:, b[j]:b[j + 1]]; Sg[j] += (A @ A.conj().T).real / cnt[j]
        k += 1
    assert k >= min(n, 50), 'too few blank crops for the prior'; Sg /= k * float((h ** 2).sum())
    for j in range(NB):                                                                       # empty low bins take the next filled one
        if not cnt[j]: Sg[j] = Sg[min((m for m in range(NB) if cnt[m]), key=lambda m: abs(m - j))]
    ys = [];                                                                                  # total variance from the real training targets on blank
    while len(ys) < 60:
        d = P.neg(rng)
        if d is None: continue
        _, med, iqr, F = prep(d['x'], d['M'], d['T'], d['pap']); ys.append(float((((d['x'] - med) / iqr - F) / RS)[:, d['M']].var()))
    f = rbin(S, S); v = np.bincount(f.ravel(), minlength=NB) / f.size; Sg *= np.mean(ys) / float(np.einsum('b,bll->', v, Sg) / NL); ev = .005 * np.mean(ys)
    L = np.stack([np.linalg.cholesky(a + 1e-6 * np.eye(NL)) for a in Sg]); U = [np.linalg.eigh(a) for a in Sg]; W = np.stack([(q / np.sqrt(np.maximum(e, 0) + ev)) @ q.T for e, q in U])
    return dict(L=L.astype(np.float32), W=W.astype(np.float32), var=float(np.mean(ys)), n=k)
def color(x, A, cache={}):
    """x (B,17,H,W) float32 torch, A (NB,17,17) torch -> filtered x (fp32 always)"""
    import torch
    B, _, H, W = x.shape; key = (H, W, str(x.device)); ix = cache.setdefault(key, torch.from_numpy(rbin(H, W)).to(x.device)); X = torch.fft.fft2(x.float()).permute(0, 2, 3, 1)[..., None]      # (B,H,W,17,1)
    Af = A[ix][None]; Y = torch.complex((Af @ X.real), (Af @ X.imag))[..., 0].permute(0, 3, 1, 2); return torch.fft.ifft2(Y).real
# ---------------------------------------------------------------- model
def build(ch=(64, 128, 192, 256), nres=2, emb=256):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    class Res(nn.Module):
        def __init__(s, ci, co):
            super().__init__(); s.n1 = nn.GroupNorm(16, ci); s.c1 = nn.Conv2d(ci, co, 3, padding=1); s.e = nn.Linear(emb, 2 * co); s.n2 = nn.GroupNorm(16, co); s.c2 = nn.Conv2d(co, co, 3, padding=1)
            nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias); s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
        def forward(s, x, e):
            h = s.c1(Fn.silu(s.n1(x))); a, b = s.e(e)[..., None, None].chunk(2, 1); return s.sk(x) + s.c2(Fn.silu(s.n2(h) * (1 + a) + b))
    class Att(nn.Module):
        def __init__(s, c): super().__init__(); s.n = nn.GroupNorm(16, c); s.q = nn.Conv2d(c, 3 * c, 1); s.o = nn.Conv2d(c, c, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
        def forward(s, x):
            B, C, H, W = x.shape; q, k, v = s.q(s.n(x)).reshape(B, 3, 4, C // 4, H * W).transpose(-1, -2).unbind(1)
            return x + s.o(Fn.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H, W))
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.te = nn.Sequential(nn.Linear(64, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU()); s.inc = nn.Conv2d(3 * NL + 3, ch[0], 3, padding=1)
            s.dn = nn.ModuleList(); s.ds = nn.ModuleList(); s.up = nn.ModuleList(); s.us = nn.ModuleList(); sk = [ch[0]]; c = ch[0]
            for i, w in enumerate(ch):
                b = nn.ModuleList()
                for _ in range(nres): b.append(Res(c, w)); c = w; sk.append(c)
                s.dn.append(b)
                if i < len(ch) - 1: s.ds.append(nn.Conv2d(c, c, 3, stride=2, padding=1)); sk.append(c)
            s.m1 = Res(c, c); s.ma = Att(c); s.m2 = Res(c, c)
            for i in reversed(range(len(ch))):
                b = nn.ModuleList()
                for _ in range(nres + 1): b.append(Res(c + sk.pop(), ch[i])); c = ch[i]
                s.up.append(b)
                if i: s.us.append(nn.Conv2d(c, c, 3, padding=1))
            s.no = nn.GroupNorm(16, c); s.out = nn.Conv2d(c, NL, 3, padding=1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
            s.register_buffer('fr', torch.exp(torch.linspace(0, math.log(1000.0), 32)))
        def forward(s, xt, t, c):
            """xt (B,17,H,W) noisy residual (0 outside M), t (B,), c (B,37,H,W) -> velocity (B,17,H,W). H, W multiples of 8."""
            a = t[:, None] * s.fr[None]; e = s.te(torch.cat([a.sin(), a.cos()], 1)); h = s.inc(torch.cat([xt, c], 1)); hs = [h]
            for i, b in enumerate(s.dn):
                for r in b: h = r(h, e); hs.append(h)
                if i < len(s.ds): h = s.ds[i](h); hs.append(h)
            h = s.m2(s.ma(s.m1(h, e)), e)
            for i, b in enumerate(s.up):
                for r in b: h = r(torch.cat([h, hs.pop()], 1), e)
                if i < len(s.us): h = s.us[i](Fn.interpolate(h, scale_factor=2.0, mode='nearest'))
            return s.out(Fn.silu(s.no(h)))
    return Net()
def load(ckpt, device='cpu'):
    """EMA weights only"""
    import torch
    k = torch.load(ckpt, map_location='cpu', weights_only=False); n = build(tuple(k['cfg']['ch'])); n.load_state_dict(k['ema']); n.prior = torch.from_numpy(k['prior']['L']).to(device); n.w = float(k.get('w', 1.0)); return n.eval().to(device), k

# ---------------------------------------------------------------- generation
def generate(net, xs, Ms, Ts, seeds, steps=16, paps=None, device='cpu', taper=0, solver='midpoint', w=None):
    """batched: lists of x (17,H,W) uint8, M bool, T uint8 (same H, W, multiples of 8). Each item's noise comes from its OWN numpy seed and the batch is
    computed with batch-independent ops, from t = 0 (noise) to 1; solver 'midpoint' = 2 network calls per step, 'euler' = 1.
    w = guidance (None: the value frozen in the checkpoint): v = v(no ink) + w (v(ink) - v(no ink)), 'no ink' = T set to 0 inside M; items without ink inside M are never changed by w; w = 1 makes no extra call. Returns uint8 volumes == x outside M. x inside M is never read,
    except with taper > 0 (an ALTERNATIVE, default off, only meaningful on blank targets): in the outer `taper` px of M where T = 0 the target's own residual r_o is
    mixed back, sqrt(1 - a) r_o + sqrt(a) r_gen. A linear mix of two textures would lose high-band power, i.e. draw a ring."""
    import torch
    assert solver in ('midpoint', 'euler'); w = float(net.w if w is None else w)
    P = [prep(x, M, T, None if paps is None else paps[i]) for i, (x, M, T) in enumerate(zip(xs, Ms, Ts))]; c = torch.from_numpy(np.stack([p[0] for p in P])).to(device); m = c[:, 2 * NL:2 * NL + 1]
    z = torch.from_numpy(np.stack([np.random.default_rng(int(s)).standard_normal(x.shape, dtype=np.float32) for s, x in zip(seeds, xs)])).to(device); z = color(z, net.prior) * m
    hot = [i for i, (M, T) in enumerate(zip(Ms, Ts)) if (np.asarray(T)[M] > 0).any()] if w != 1 else []; c0 = c[hot].clone() if hot else None
    if hot: c0[:, 2 * NL + 1:2 * NL + 2] *= 1 - m[hot]
    def vel(z, t):
        with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): v = net(z, torch.full((len(z),), t, device=device), c).float()
        if hot:
            with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): u = net(z[hot], torch.full((len(hot),), t, device=device), c0).float()
            v = v.clone(); v[hot] = u + w * (v[hot] - u)
        return v
    with torch.no_grad():
        for k in range(steps):
            v = vel(z, k / steps)
            if solver == 'midpoint': v = vel(z + v * m / (2 * steps), (k + .5) / steps)
            z = z + v * m / steps
    out = []
    for x, M, T, sd, (_, med, iqr, F), r in zip(xs, Ms, Ts, seeds, P, z.cpu().numpy()):
        if taper:
            a = np.clip(cv2.distanceTransform(np.ascontiguousarray(M).astype(np.uint8), cv2.DIST_L2, 5) / (taper + 1), 0, 1); a = np.where(T > 0, 1, a).astype(np.float32)
            ro = ((x.astype(np.float32) + np.random.default_rng([int(sd), 1]).random(x.shape, dtype=np.float32) - med) / iqr - F) / RS; r = np.sqrt(1 - a) * ro + np.sqrt(a) * r
        v = np.floor((r * RS + F) * iqr + med); o = np.array(x, dtype=np.uint8, copy=True); o[:, M] = np.clip(v, 0, 255).astype(np.uint8)[:, M]; out.append(o)
    return out

# ---------------------------------------------------------------- ink strength (painted minus no-ink at the same spot, as a share of real ink's effect)
def ink_items(P, n, seed=21, bins=('mid', 'strong')):
    """(letter, blank spot) pairs, round-robin over surface components and bins, r = R_APPLY; a pure function of the window list"""
    rng = np.random.default_rng(seed); by = {}
    for b in bins:
        for c in rng.permutation(P.by[b]): by.setdefault((b, P.unit[int(P.comps[c, 0])]), []).append(int(c))
    out = []; ks = [k for _, k in sorted((rng.random(), k) for k in by)]
    while len(out) < n and any(by.values()):
        for b in bins:
            for k in [q for q in ks if q[0] == b]:
                while by[k] and len(out) < n:
                    c = by[k].pop(); r = np.random.default_rng([seed, c]); d = P.pos(r, comp=c, r=R_APPLY, mode='own'); s = d and P.neg(r, d=d)
                    if s: out.append((c, d, s)); break
    return out
def ink_jobs(I, tag): return {'gen': [(d['x'], d['M'], d['T'], d['pap'], tag + 100000 + c) for c, d, b in I], 'gen0': [(d['x'], d['M'], np.where(d['M'], 0, d['T']).astype(np.uint8), d['pap'], tag + 200000 + c) for c, d, b in I],
    'blank0': [(b['x'], b['M'], b['T'], b['pap'], tag + 300000 + c) for c, d, b in I], 'tp': [(b['x'], b['M'], np.maximum(b['T'], b['Tsrc']), b['pap'], tag + 400000 + c) for c, d, b in I]}
def paint(net, J, device, bs=8, **k): return [v for s in range(0, len(J), bs) for v in generate(net, *[[q[i] for q in J[s:s + bs]] for i in (0, 1, 2, 4)], paps=[q[3] for q in J[s:s + bs]], device=device, **k)]
def prof(x, K): return x[:, K].mean(1).astype(float)
def ink_effect(R, G, G0, B0, TP, g=None, nb=0):
    """rows = letters, columns = layers: real, gen, gen0, blank0, tp -> in place, new spot: [point, lo, hi]; CI = bootstrap over surface components g"""
    def e(i): r = (R[i] - G0[i]).mean(0); q = r @ r; return (G[i] - G0[i]).mean(0) @ r / q, (TP[i] - B0[i]).mean(0) @ r / q
    v = e(np.arange(len(R))); c = [[None, None]] * 2; us = [] if g is None else np.unique(g)
    if nb and len(us) > 1: by = [np.flatnonzero(np.asarray(g) == u) for u in us]; rg = np.random.default_rng(3); c = np.percentile([e(np.concatenate([by[k] for k in rg.integers(0, len(us), len(us))])) for _ in range(nb)], [2.5, 97.5], 0).T.tolist()
    return {n: [float(v[i]), *c[i]] for i, n in enumerate(('in place', 'new spot'))}
def ink_strength(net, I, device, w, bs=8, **k):
    """used in the training log: one value each, inner windows only"""
    J = ink_jobs(I, 0); G = {n: paint(net, j, device, bs, w=w, **k) for n, j in J.items()}; st = np.array([d['st'] for _, d, _ in I]); A = [np.array([prof(x, d['K']) for x, (_, d, _) in zip(q, I)]) for q in ([d['x'] for _, d, _ in I], G['gen'], G['gen0'], G['blank0'], G['tp'])]; o = {}
    for b in ('mid', 'strong', 'both'):
        j = np.arange(len(st)) if b == 'both' else np.flatnonzero(st == b)
        if len(j) > 1: o[b] = dict(n=len(j), **{a: round(v[0], 3) for a, v in ink_effect(*[a[j] for a in A]).items()})
    return o
