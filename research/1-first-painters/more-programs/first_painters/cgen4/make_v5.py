""""""
import hashlib, difflib, os
C = 'LABS/first_painters/code/cgen4/'; DD = 'LABS/first_painters/data/cgen5/diffs/'; os.makedirs(DD, exist_ok=True); m5 = lambda s: hashlib.md5(s.encode()).hexdigest()
def build(src, md5, dst, reps, tail=''):
    s = t = open(C + src).read(); assert m5(s) == md5, src
    for a, b in reps: assert t.count(a) == 1, (src, t.count(a), a[:100]); t = t.replace(a, b)
    t += tail; compile(t, dst, 'exec'); open(C + dst, 'w').write(t); d = ''.join(difflib.unified_diff(s.splitlines(1), t.splitlines(1), src, dst, n=0)); open(f'{DD}{dst}.diff', 'w').write(d); print(dst, m5(t), 'diff lines', sum(q[0] in '+-' and q[:3] not in ('+++', '---') for q in d.splitlines()))
def cutout(src, a, b): s = open(C + src).read(); i = s.index(a); return s[i:s.index(b, i)]
PACK_INIT = cutout('cg4_v41.py', '    """one FOLD only: sv_<f>.npy', "        self.N = len(self.names);")
build('cg4_v41.py', '13aa4659ad7d72e0c1246d9571ec6df0', 'cg5.py', [
    ('"""cgen v4 core:', '"""cgen v5 core (DESIGN_V5.md). Against v4.1: wide hidden halo (r 5-24 in training, 20 in use), windows read through MANIFEST_V5.json (two datasets), 15 % warped training pairs with an input flag, guidance w, ink-strength measure.\ncgen v4 core:'),
    ("import json, math, hashlib\n", "import json, math, hashlib, os\n"), ("L0, L1 = 6, 23;", "CFG_PATH = os.environ.get('CGEN5_CFG') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CFG5.json'); CFG = json.load(open(CFG_PATH)); CFG_MD5 = hashlib.md5(open(CFG_PATH, 'rb').read()).hexdigest()      # every setting a later round may change; the md5 goes into each checkpoint\nL0, L1 = 6, 23;"),
    ("R_APPLY = 8;", "R_APPLY = CFG['r_apply']; R_MIN, R_MAX, M_MAX, P_WARP = CFG['r_min'], CFG['r_max'], CFG['hidden_max'], CFG['p_warp'];"), ("VERSION = 'cgen4-3'", "VERSION = CFG['name']"),
    ("def prep(x, M, T, pap=None):\n    \"\"\"x (17,H,W) float or uint8 -> cond (36,H,W) [visible residual 17, F 17, M, T]", "def prep(x, M, T, pap=None, flag=0):\n    \"\"\"x (17,H,W) float or uint8 -> cond (37,H,W) [visible residual 17, F 17, M, T, flag = 1 for resampled training crops]"),
    ("(T.astype(np.float32) / 255.0)[None]]).astype(np.float32)\n", "(T.astype(np.float32) / 255.0)[None], np.full((1,) + M.shape, flag, np.float32)]).astype(np.float32)\n"),
    (PACK_INIT, '''    """one FOLD and one PART only: 'train', 'inner' (never trained on) or 'eval' (= the fold without its inner windows; same list as 'train' here, opened under the other model). Windows come from MANIFEST_V5.json, their place from STORES.json (file tag, index).
    Only the listed windows are read. Each one's voxel md5 is checked when verify=True. Strips within 128 px of the sides in 'mask' count as not papyrus and are never hidden or painted."""
    def __init__(self, d, fold, part='train', nwin=None, verify=False):
        assert part in ('train', 'inner', 'eval'); self.d, self.fold, self.part = d, fold, part; J = json.load(open(f'{d}/MANIFEST_V5.json')); st = json.load(open(f'{d}/STORES.json'))['stores']; w = [dict(q, store=st[q['win']][0], index=st[q['win']][1]) for q in J['windows'] if q['fold'] == fold and q['part'] == ('inner' if part == 'inner' else 'train')]; assert w
        if nwin: w = [w[i] for i in np.linspace(0, len(w) - 1, nwin).astype(int)]                 # smoke only
        self.w = w; self.names = [q['win'] for q in w]; self.segs = [q['seg'] for q in w]; self.unit = [q['comp'] for q in w]; self.src = [q['src'] for q in w]; self._open()
        if verify: assert all(hashlib.md5(v.tobytes()).hexdigest() == q['md5_sv17'] for v, q in zip(self.sv, w)), 'window voxels differ from the manifest'
        tt = {s: np.load(f'{d}/t_{s}.npy', mmap_mode='r') for s in {q['store'] for q in w}}; pp = {s: np.load(f'{d}/pap_{s}.npy', mmap_mode='r') for s in tt}
        self.t = np.stack([tt[q['store']][q['index']] for q in w]); self.strip = np.zeros(self.t.shape, bool); self.pap = np.stack([np.unpackbits(pp[q['store']][q['index']], axis=-1).astype(bool) for q in w])
        for i, q in enumerate(w):
            for s in q['mask']: self.strip[i][slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
        self.pap &= ~self.strip
'''), ("        self.w = {b: (lambda q", "        self.pb = {b: (lambda q"), ("p=self.w[b]))", "p=self.pb[b]))"),
    ("    def pos(self, rng, comp=None", '''    def _open(self):
        
        m = {s: np.load(f'{self.d}/sv_{s}.npy', mmap_mode='r') for s in {q['store'] for q in self.w}}; self.sv = [m[q['store']][q['index']] for q in self.w]
    def __getstate__(self): return {k: v for k, v in self.__dict__.items() if k != 'sv'}              # worker processes reopen the memory maps instead of copying them
    def __setstate__(self, s): self.__dict__.update(s); self._open()
    def pos(self, rng, comp=None'''),
    ("M by mode: 'own' (.4)", "M by mode: 'own' (.25)"), ("'all' (.3) = the halo", "'all' (.45) = the halo"),
    ("rr = int(rng.integers(5, 11)) if r is None else r", "rr = int(rng.integers(R_MIN, R_MAX + 1)) if r is None else r"), ("p=[.4, .3, .15, .15])]", "p=P_MODE)]"),
    ("if K.sum() < 60 or M.mean() > .55 or pp[M].mean() < .98", "if K.sum() < 60 or M.mean() > M_MAX or pp[M].mean() < .98 or (self.strip[i][sl] & M).any()"),
    ("mode=('own', 'all')[int(rng.random() < .4)])", "mode=('own', 'all')[int(rng.random() < CFG['modes']['all'] / (CFG['modes']['own'] + CFG['modes']['all']))])"),
    ("    def item(self, seed):\n        \"\"\"training sample (pure function of the seed): cond (36,S,S)", '''    def warp(self, d, rng):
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
        """training sample (pure function of the seed): cond (37,S,S)'''),
    ("        k = int(rng.integers(4)); f = bool(rng.integers(2))\n", "        w = self.warp(d, rng) if rng.random() < P_WARP else None; flag = int(w is not None); d = w or d\n        k = int(rng.integers(4)); f = bool(rng.integers(2))\n"),
    ("x, M, T, pp = (A(d[q]) for q in ('x', 'M', 'T', 'pap')); x = x.astype(np.float32) + rng.random(x.shape, dtype=np.float32)", "x, M, T, pp = (A(d[q]) for q in ('xf' if flag else 'x', 'M', 'T', 'pap')); x = x if flag else x.astype(np.float32) + rng.random(x.shape, dtype=np.float32)"),
    ("c, med, iqr, F = prep(x, M, T, pp); z = np.linspace", "c, med, iqr, F = prep(x, M, T, pp, flag); z = np.linspace"),
    ("BINS.index(d['st']) if d['st'] in BINS else -1)", "BINS.index(d['st']) if d['st'] in BINS else -1, flag)"),
    ("strat = lambda t:", "WARP = CFG['warp']; MODES = ('own', 'all', 'plus', 'cut'); P_MODE = [CFG['modes'][q] for q in MODES]\nstrat = lambda t:"),
    ("nn.Conv2d(3 * NL + 2, ch[0], 3, padding=1)", "nn.Conv2d(3 * NL + 3, ch[0], 3, padding=1)"), ("c (B,36,H,W) -> velocity", "c (B,37,H,W) -> velocity"),
    ("n.prior = torch.from_numpy(k['prior']['L']).to(device); return", "n.prior = torch.from_numpy(k['prior']['L']).to(device); n.w = float(k.get('w', 1.0)); return"),
    ("device='cpu', taper=0, solver='midpoint'):", "device='cpu', taper=0, solver='midpoint', w=None):"),
    ("solver 'midpoint' = 2 network calls per step, 'euler' = 1 (v4: euler, 32 steps).", "solver 'midpoint' = 2 network calls per step, 'euler' = 1.\n    w = guidance (None: the value frozen in the checkpoint): v = v(no ink) + w (v(ink) - v(no ink)), 'no ink' = T set to 0 inside M; items without ink inside M are never changed by w; w = 1 makes no extra call."),
    ("    assert solver in ('midpoint', 'euler')\n", "    assert solver in ('midpoint', 'euler'); w = float(net.w if w is None else w)\n"),
    ("z = color(z, net.prior) * m\n", '''z = color(z, net.prior) * m
    hot = [i for i, (M, T) in enumerate(zip(Ms, Ts)) if (np.asarray(T)[M] > 0).any()] if w != 1 else []; c0 = c[hot].clone() if hot else None
    if hot: c0[:, 2 * NL + 1:2 * NL + 2] *= 1 - m[hot]
    def vel(z, t):
        with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): v = net(z, torch.full((len(z),), t, device=device), c).float()
        if hot:
            with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): u = net(z[hot], torch.full((len(hot),), t, device=device), c0).float()
            v = v.clone(); v[hot] = u + w * (v[hot] - u)
        return v
'''),
    ('''            with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): v = net(z, torch.full((len(xs),), k / steps, device=device), c)
            if solver == 'midpoint':
                with torch.autocast('cuda', dtype=torch.float16, enabled=device == 'cuda'): v = net(z + v.float() * m / (2 * steps), torch.full((len(xs),), (k + .5) / steps, device=device), c)
            z = z + v.float() * m / steps
''', '''            v = vel(z, k / steps)
            if solver == 'midpoint': v = vel(z + v * m / (2 * steps), (k + .5) / steps)
            z = z + v * m / steps
''')], '''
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
''')
build('train.py', '67bc3ea0d52c1caca049f23f09782deb', 'train5.py', [
    ('"""cgen v4 trainer: ONE fold, ONE device.', '"""cgen v5 trainer (DESIGN_V5.md). Against v4: 15,000 steps, low-pass loss term, ink strength on the INNER windows in the log every 2,500 steps (never used to choose anything), noise drawn on the CPU (same numbers on every target), mps, resume.\ncgen v4 trainer: ONE fold, ONE device.'),
    ("import cg4\nimport torch", "import cg5 as cg4\nimport torch\nimport concurrent.futures as cf\nCF = cg4.CFG; LP, LP_SIGMA = CF['low_pass_weight'], CF['low_pass_sigma']"), ("A('--steps', type=int, default=10000)", "A('--steps', type=int, default=CF['steps'])"), ("A('--bs', type=int, default=16)", "A('--bs', type=int, default=CF['bs'])"), ("A('--lr', type=float, default=2e-4); A('--warm', type=int, default=500); A('--ema', type=float, default=.999)", "A('--lr', type=float, default=CF['lr']); A('--warm', type=int, default=CF['warm']); A('--ema', type=float, default=CF['ema'])"), ("A('--seed', type=int, default=20261215)", "A('--seed', type=int, default=CF['seed'])"), ("A('--last_every', type=int, default=250)", "A('--last_every', type=int, default=CF['resume_every'])"), ("[--steps 10000] [--bs 16] [--device cuda] [--max_min 290]", "[--steps 15000] [--bs 16] [--device cuda|mps|cpu] [--max_min 345]"), ("default=290)", "default=345)"),
    ("A('--ckpt_every', type=int, default=2000)", "A('--ckpt_every', type=int, default=CF['ema_every']); A('--ink_every', type=int, default=CF['ink_log_every']); A('--ink_n', type=int, default=CF['ink_log_letters']); A('--ink_steps', type=int, default=CF['sampler_steps']); A('--fp16', type=int, default=-1, help='-1: on for cuda, off elsewhere')"),
    ("cuda = a.device == 'cuda'\n", "cuda = a.device == 'cuda'; mps = a.device == 'mps'; amp = cuda if a.fp16 < 0 else bool(a.fp16)\n"),
    ("    else: torch.set_num_threads(6)\n", "    else:\n        torch.set_num_threads(6)\n        if mps and not torch.backends.mps.is_available(): print('NO MPS'); sys.exit(3)\n"),
    ("P = cg4.Pack(a.data, a.fold, a.nwin or None);", "P = cg4.Pack(a.data, a.fold, 'train', a.nwin or None, verify=not a.nwin); Q = cg4.Pack(a.data, a.fold, 'inner', min(a.nwin, 4) or None, verify=not a.nwin); assert not set(P.names) & set(Q.names); ink = cg4.ink_items(Q, a.ink_n); del Q;"),
    ("sc = torch.amp.GradScaler('cuda', enabled=cuda)", "sc = torch.amp.GradScaler(a.device, enabled=amp and not a.device == 'cpu')"), ("segs=sorted(set(P.segs)),", "segs=sorted(set(P.segs)), wins=sorted(P.names), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'), cfg5=CF, cfg5_md5=cg4.CFG_MD5, bs=a.bs, device=a.device, fp16=amp,"),
    ("for q in ('ch', 'fold', 'steps', 'seed', 'segs')} == {q: cfg[q] for q in ('ch', 'fold', 'steps', 'seed', 'segs')}, 'resume config'", "for q in SAME} == {q: cfg[q] for q in SAME}, 'resume config'"),
    ("def lr_at(a, s):", "SAME = ('ch', 'fold', 'steps', 'seed', 'segs', 'wins', 'manifest_md5', 'cg4_md5', 'train_md5', 'cfg5_md5', 'bs')              # a resumed run must match these; the device may change\ndef lr_at(a, s):"),
    ("    def save(n, full):", "    gk = torch.exp(-.5 * (torch.arange(-18, 19, device=a.device, dtype=torch.float32) / LP_SIGMA) ** 2); gk = (gk / gk.sum()); lo = lambda x: torch.nn.functional.conv2d(torch.nn.functional.conv2d(x.flatten(0, 1)[:, None], gk[None, None, None], padding=(0, 18)), gk[None, None, :, None], padding=(18, 0)).view_as(x)\n    def save(n, full):"),
    ("persistent_workers=False,", "persistent_workers=False, multiprocessing_context='spawn' if a.workers and sys.platform == 'darwin' else None,"),
    ("c, y, m, (neg, st) = next(dl); c, y, m = (q.to(a.device, non_blocking=True) for q in (c, y, m)); r = np.random.default_rng([a.seed, a.fold, 1, step]); B = len(c)\n        t = np.where(r.random(B) < .2, r.random(B), 1 / (1 + np.exp(-r.standard_normal(B)))).astype(np.float32);",
     "tw = time.time(); c, y, m, (neg, st, _) = next(dl); wait += time.time() - tw; c, y, m = (q.to(a.device, non_blocking=True) for q in (c, y, m)); B = len(c); NZ[step + 1] = NZ.get(step + 1) or pool.submit(draw, a, step + 1); t, zn = (NZ.pop(step, None) or pool.submit(draw, a, step)).result();"),
    (" g = torch.Generator(device=a.device).manual_seed(int(r.integers(2 ** 62)))", ""),
    ("class DS(torch", "def draw(a, step):\n    \"\"\"time and noise of one step, on the CPU: the same numbers on every target; drawn one step ahead in a thread\"\"\"\n    r = np.random.default_rng([a.seed, a.fold, 1, step]); t = np.where(r.random(a.bs) < .2, r.random(a.bs), 1 / (1 + np.exp(-r.standard_normal(a.bs)))).astype(np.float32); return t, torch.randn((a.bs, cg4.NL, cg4.S, cg4.S), generator=torch.Generator().manual_seed(int(r.integers(2 ** 62))))\nclass DS(torch"),
    ("H = []; tl = time.time(); bad = 0\n", "H = []; tl = time.time(); bad = 0; wait = 0.; NZ = {}; pool = cf.ThreadPoolExecutor(2)\n"),
    ("cg4.color(torch.randn(y.shape, generator=g, device=a.device), LQ)", "cg4.color(zn.to(a.device, non_blocking=True), LQ)"),
    ("with torch.autocast(a.device, dtype=torch.float16, enabled=cuda): v = net(xt, tt, c)", "with torch.autocast(a.device, dtype=torch.float16, enabled=amp): v = net(xt, tt, c)"),
    ("+ .5 * (cg4.color(er, WQ) ** 2).sum((1, 2, 3)); loss", "+ .5 * (cg4.color(er, WQ) ** 2).sum((1, 2, 3)); el_ = (lo(er) ** 2).sum((1, 2, 3)); e = e + LP * el_; loss"),
    ("float(gn)])", "float(gn), float((LP * el_.detach()).sum() / e.detach().sum())])"), ("gn=h[5], lr=", "gn=h[5], low_share=h[6], wait_share=round(wait / max(time.time() - tl, 1e-6), 3), lr="), ("            tl = time.time(); print(json.dumps({k:", "            tl = time.time(); wait = 0.; print(json.dumps({k:"),
    ("gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None)", "gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else round(torch.mps.driver_allocated_memory() / 1e9, 2) if mps else None)"),
    ("        if step % a.last_every == 0: save('last.pt', True)", '''        if a.ink_n and (step % a.ink_every == 0 or step == a.steps):                              # EMA weights, inner windows, w = 1; own noise seeds, so the training stream is untouched
            t1 = time.time(); E = cg4.build(ch).to(a.device); E.load_state_dict(ema); E.eval(); E.prior, E.w = LQ, 1.0; s_ = dict(step=step, ink_strength_inner=cg4.ink_strength(E, ink, a.device, 1.0, steps=a.ink_steps)); del E; s_['s'] = round(time.time() - t1); print(json.dumps(s_), flush=True); open(f'{a.out}/ink_log.jsonl', 'a').write(json.dumps(s_) + '\\n'); tl = time.time()
        if step % a.last_every == 0: save('last.pt', True)''')])

build('check_v41.py', '9f5aba69cc38a9b384d7a3d606ad64b6', 'check5.py', [
    ('"""v4.1: cg4_v41 (midpoint, 16 steps) and, per item,', '''"""cgen v5 checks (DESIGN_V5.md; the judge the test rules). Against v4.1: halo r = 20; items only from the held-out fold WITHOUT its inner windows; bootstrap and CNN halves by surface component (>= 1 %, chained); the frozen detector (detector5.py) with its real controls;
C texture, C null and the ink-strength ratios pooled here; B and C also by label resolution (report-only). New commands: real (no generator: items, real-vs-real and control rows), pickw (guidance w on the inner windows, frozen into final_w.pt). rows refuses a checkpoint without w.
v4.1: cg4_v41 (midpoint, 16 steps) and, per item,'''),
    ("import cg4_v41 as cg4\nfrom cg4_v41 import NL, BINS", "import cg5 as cg4, detector5 as det\nfrom cg5 import NL, BINS"),
    ("'blank0t', 'paste', 'tp'); PAIRS", "'blank0t', 'paste', 'tp', 'other', 'ptaper'); PAIRS"),
    ("def rows(a):\n    import torch\n", '''def items(V, f, n):
    """the check's items for model f on the held-out windows V: letter d, blank spot b with paste, ptaper and the other spot; no generator"""
    I = []
    for j, ci in enumerate(pick(V, n, np.random.default_rng([7, f]))):
        rng = np.random.default_rng([11, f, ci]); d = V.pos(rng, comp=ci, r=cg4.R_APPLY, mode='own')
        if d is None: continue
        b = V.neg(rng, d=d)
        if b is None: continue
        o = V.blank_for(d['M'], rng, 4000, win=b['wi'])
        if o is None: continue
        i, y, x = o; sl = (slice(y, y + cg4.S), slice(x, x + cg4.S)); b['x'] = np.array(b['x']); b['other'] = np.array(V.sv[i][(slice(None),) + sl]); b['other_T'], b['other_pap'] = cg4.clean_t(V.t[i][sl]), V.pap[i][sl]; b['paste'], b['ptaper'] = det.controls(b['x'], b['other'], d['M']); I.append((ci, d, b))
    return I
def FF(q, x=None, T=None, pap=None, M=None): p = cg4.prep(q['x'] if x is None else x, q['M'] if M is None else M, q['T'] if T is None else T, q['pap'] if pap is None else pap); return p[3] * p[2] + p[1]
def meta_of(V, I): return [(d['st'], V.unit[d['wi']], V.unit[b['wi']], d['win'], ci, d['tmed'], int(d['K'].sum()), int(d['M'].sum()), b['win'], V.src[d['wi']], V.src[b['wi']]) for ci, d, b in I]
def held_out(a, f):
    V = cg4.Pack(a.data, 1 - f, 'eval', a.nwin or None, verify=not a.nwin); J = json.load(open(f'{a.data}/MANIFEST_V5.json')); no = {w for q in J['inner'].values() for w in q['windows']} | {q['win'] for q in J['windows'] if q['fold'] == f}; assert not set(V.names) & no, 'an inner or training window is among the held-out windows'; return V, J
def real(a):
    """real papyrus only: can run, and be filed, before v5 exists"""
    os.makedirs(a.out, exist_ok=True); cv2.setNumThreads(1); Z = {}
    for f in (0, 1):
        V, J = held_out(a, f); I = items(V, f, a.n); sc = []
        for ci, d, b in I: Fb, Fo = FF(b), FF(b, b['other'], np.where(d['M'], 0, b['other_T']).astype(np.uint8), b['other_pap']); sc.append([measure(x, d['M'], d['K'], F)[1] for x, F in ((b['x'], Fb), (b['other'], Fo), (b['paste'], Fb), (b['ptaper'], Fb))])
        m = meta_of(V, I); Z[f] = dict(sc=np.array(sc), st=np.array([q[0] for q in m]), bseg=np.array([q[2] for q in m]), meta=json.dumps(m)); np.savez(f'{a.out}/REAL_{f}.npz', **Z[f], manifest=cg4.md5f(f'{a.data}/MANIFEST_V5.json')); print('model', f, 'items', len(I), flush=True)
    R = {}; U = dict(blank=0, other=1, paste=2, ptaper=3)
    for nm, fs in (('model 0', (0,)), ('model 1', (1,)), ('pooled', (0, 1))):
        R[nm] = det.table(*(np.concatenate([Z[f]['sc'] for f in fs]), U, *(np.concatenate([Z[f][k] for f in fs]) for k in ('st', 'bseg'))), BINS, painted=False)
        for b, q in R[nm].items(): print(f"{nm:8s}{b:7s} n {q['n']:3d} G {q['G']:2d} | " + ' | '.join(f'{v} {q[v][0]:.3f} [{q[v][1]:.3f},{q[v][2]:.3f}]' for v in ('other', 'paste', 'ptaper')) + f" | controls {'ok' if all(q[v][1] > det.BAR[v] for v in det.BAR) else 'MISSED'} | real vs real {'meets' if q['other'][1] <= .5 and q['other'][0] <= .55 else 'misses'} the veto bar", flush=True)
    json.dump(dict(rows=R, detector_md5=cg4.md5f(det.__file__), check_md5=cg4.md5f(os.path.abspath(__file__)), cg5_md5=cg4.md5f(cg4.__file__), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'), n=a.n, dry=bool(a.nwin)), open(f'{a.out}/REAL_ROWS.json', 'w'), indent=1)
GRID = tuple(cg4.CFG['w_grid']); BAR_W = cg4.CFG['w_bar']
def choose(E):
    """E: w -> [new-spot effect mid + strong, lo, hi]. w = 1 if its CI already lies inside the ink bar [.7, 1.3]; else the w whose point is nearest 1, ties to the smaller w"""
    v = E[1]
    if v[1] is not None and v[1] >= BAR_W[0] and v[2] <= BAR_W[1]: return 1, 'w = 1 is within the bar'
    w = min(GRID, key=lambda w: (round(abs(E[w][0] - 1), 3), w)); return w, 'nearest to 1' + (' (at the grid edge)' if w == max(GRID) else '')
def pickw(a):
    """CT statistics only, inner windows of the model's own fold only; the held-out fold is not opened"""
    import torch
    torch.set_num_threads(6 if a.device == 'cpu' else 2); cv2.setNumThreads(1); net, ck = cg4.load(a.ckpt, a.device); f = ck['cfg']['fold']; t0 = time.time(); J = json.load(open(f'{a.data}/MANIFEST_V5.json')); assert a.dry or ck['step'] == ck['cfg']['steps']; P = cg4.Pack(a.data, f, 'inner', a.nwin or None, verify=not a.nwin); assert set(P.names) <= set(J['inner'][str(f)]['windows']) and not set(P.names) & set(ck['cfg']['wins'])
    I = cg4.ink_items(P, a.n, seed=22); st = np.array([d['st'] for _, d, _ in I]); g = np.array([P.unit[d['wi']] for _, d, _ in I]); j = cg4.ink_jobs(I, 0); pr = lambda X: np.array([cg4.prof(x, d['K']) for x, (_, d, _) in zip(X, I)]); k = dict(steps=a.steps); R = pr([d['x'] for _, d, _ in I]); G0, B0 = (pr(cg4.paint(net, j[n], a.device, a.bs, w=1, **k)) for n in ('gen0', 'blank0')); C = {}
    for w in GRID:
        G, T = (pr(cg4.paint(net, j[n], a.device, a.bs, w=w, **k)) for n in ('gen', 'tp')); C[w] = {b: dict(n=len(q), G=len(set(g[q])), **cg4.ink_effect(*[x[q] for x in (R, G, G0, B0, T)], g[q], 1000)) for b, q in (('mid', np.flatnonzero(st == 'mid')), ('strong', np.flatnonzero(st == 'strong')), ('both', np.arange(len(st)))) if len(q) > 1}; print('w', w, json.dumps(C[w]), f'{time.time() - t0:.0f}s', flush=True)
    w, why = choose({q: C[q]['both']['new spot'] for q in GRID}); ck.update(w=float(w), w_record=dict(w=w, why=why, curve=C, grid=GRID, items=len(I), inner_list_md5=J['inner'][str(f)]['list_md5'], windows=sorted(set(d['win'] for _, d, _ in I)), source_ckpt_md5=cg4.md5f(a.ckpt), steps=a.steps, dry=a.dry)); torch.save(ck, a.out); json.dump(ck['w_record'], open(a.out.replace('.pt', '.json'), 'w'), indent=1); print('CHOSEN w', w, why, a.out, cg4.md5f(a.out), flush=True)
def rows(a):
    import torch
'''),
    ("    V = cg4.Pack(a.data, 1 - f, a.nwin or None); assert not set(V.segs) & set(ck['cfg']['segs']), 'LEAK: held-out segment in the training fold'\n", "    assert 'w' in ck and ck['w_record']['w'] == net.w and (a.dry or not ck['w_record']['dry']), 'w is not frozen in this checkpoint: run pickw first'; V, J = held_out(a, f); assert not set(V.names) & set(ck['cfg']['wins']), 'LEAK: held-out window in the training set'; assert ck['cfg']['manifest_md5'] == cg4.md5f(f'{a.data}/MANIFEST_V5.json') and ck['cfg']['cfg5_md5'] == cg4.CFG_MD5\n"),
    (cutout('check_v41.py', "    I = []\n    for j, ci in enumerate(pick(V", "    print('items', len(I)"), "    I = items(V, f, a.n); rp = f'{a.data}/REAL_{f}.npz'; PT = {k: [] for k in ('gen', 'gen0', 'blank0', 'tp')}; MM = []\n    same_items = os.path.exists(rp) and json.loads(str(np.load(rp)['meta'])) == json.loads(json.dumps(meta_of(V, I))); print('items are those of the filed real rows:', same_items, flush=True)\n"),
    ("            CM.append(crop96(", "            [PT[n].append(x[:, d['M']]) for n, x in zip(PT, G)]; MM.append(np.packbits(d['M']))\n            CM.append(crop96("),
    ("    np.savez_compressed(f'{a.out}/EX_{f}.npz', ex=np.array(ex));", "    np.savez_compressed(f'{a.out}/PAINT_{f}.npz', M=np.array(MM), n=np.array([x.shape[1] for x in PT['gen']]), **{k: np.concatenate(v, 1) for k, v in PT.items()}); np.savez_compressed(f'{a.out}/EX_{f}.npz', ex=np.array(ex));"),
    ("Fd, Fb = [(lambda p: p[3] * p[2] + p[1])(cg4.prep(q['x'], q['M'], q['T'], q['pap'])) for q in (d, b)]", "Fd, Fb = FF(d), FF(b); Fo = FF(b, b['other'], np.where(d['M'], 0, b['other_T']).astype(np.uint8), b['other_pap'])"),
    ("(b['paste'], Fb), (G[3], Fb))]", "(b['paste'], Fb), (G[3], Fb), (b['other'], Fo), (b['ptaper'], Fb))]"),
    ("meta.append((d['st'], d['seg'], b['seg'], d['win'], ci, d['tmed'], int(d['K'].sum()), int(d['M'].sum())));", "meta += meta_of(V, [(ci, d, b)]);"),
    ("Tn = cg4.Pack(a.data, f, a.nwin or None); assert set(Tn.segs) <= set(ck['cfg']['segs'])", "Tn = cg4.Pack(a.data, f, 'train', a.nwin or None); assert set(Tn.names) <= set(ck['cfg']['wins']) or a.dry"),
    ("spot_yx=np.array([q[4:] for q in wn]),", "spot_yx=np.array([q[4:] for q in wn]), labels=np.array([m[9] for m in meta]), same_items_as_filed_real_rows=same_items, w=net.w, detector_md5=cg4.md5f(det.__file__), manifest_md5=cg4.md5f(f'{a.data}/MANIFEST_V5.json'),"),
    ("    if all('mem_idx' in z.files for z in Z):", '''    D = det.table(sc, V, st, bseg, BINS, nb=a.nb); R['A_detector'] = D; R['w'] = [float(z['w']) for z in Z]; R['detector_md5'] = sorted({str(z['detector_md5']) for z in Z}); lb = cat('labels'); R['by_label_resolution_report_only'] = {}
    def extra(j):
        p, q, g = prof[j], sc[j], seg[j]; T = {}
        if len(j) < 2: return None
        for s in SC:
            if 'band' in s or s == 'ring_grad': T[s + '_ratio'] = boot(g, lambda i: float(np.exp(np.mean(np.log(q[i, V['tp'], S[s]] + 1e-6) - np.log(q[i, V['real'], S[s]] + 1e-6)))), a.nb)
        T['corr_tp_minus_blank0'] = boot(g, lambda i: corr(p[i, V['tp']].mean(0), p[i, V['real']].mean(0)) - corr(p[i, V['blank0']].mean(0), p[i, V['real']].mean(0)), a.nb); return T, cg4.ink_effect(*[p[:, V[v]] for v in ('real', 'gen', 'gen0', 'blank0', 'tp')], g, 2 * a.nb)
    for b in BINS + ('all',):
        j = np.nonzero(st == b)[0] if b != 'all' else np.arange(len(st)); e = extra(j)
        if e: R['bins'][b]['C_planted_vs_real'], R['bins'][b]['ink_effect'] = e
        for l in ('D1', 'fresh'):
            k = j[lb[j] == l]; amp = lambda v: boot(seg[k], lambda i: float(prof[k][i, V[v]].mean(0) @ prof[k][i, V['real']].mean(0) / max(prof[k][i, V['real']].mean(0) @ prof[k][i, V['real']].mean(0), 1e-9)), a.nb); R['by_label_resolution_report_only'][f'{b}|{l}'] = dict(n=int(len(k)), G=len(set(seg[k])), **(dict(amp_in_place=amp('gen'), amp_new_spot=amp('tp'), band1_2_in_place=boot(seg[k], lambda i: float(np.exp(np.mean(np.log(sc[k][i, V['gen'], S['band1-2']] + 1e-6) - np.log(sc[k][i, V['real'], S['band1-2']] + 1e-6)))), a.nb)) if len(k) > 1 else {}))
    if all('mem_idx' in z.files for z in Z):'''),
    ("    p = sp.add_parser('pool');", "    p = sp.add_parser('real'); p.add_argument('--data', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=150); p.add_argument('--nwin', type=int, default=0)\n    p = sp.add_parser('pickw'); p.add_argument('--data', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=cg4.CFG['w_letters']); p.add_argument('--steps', type=int, default=cg4.CFG['sampler_steps']); p.add_argument('--device', default='cpu'); p.add_argument('--bs', type=int, default=8); p.add_argument('--dry', action='store_true'); p.add_argument('--nwin', type=int, default=0)\n    p = sp.add_parser('pool');"),
    ("(rows if a.cmd == 'rows' else pool)(a)", "dict(rows=rows, pool=pool, real=real, pickw=pickw, selftest=selftest)[a.cmd](a)"),
    ("# ---------------------------------------------------------------- pooled statistics\n", '''def spots(d, f):
    """places of the inner letters and their blank spots: random numbers, masks and the spot search must agree with the Mac"""
    return [[c, d_['win'], d_['y0'], d_['x0'], int(d_['M'].sum()), b['win'], b['y0'], b['x0']] for c, d_, b in cg4.ink_items(cg4.Pack(d, f, 'inner'), 24)]
def selftest(a):
    """on the target device, before training: random weights (moved off zero), inner windows only. Repeats are byte-identical; nothing outside the hidden region changes; w leaves spots without ink alone and changes spots with ink; one training step runs and the loss falls"""
    import torch
    cuda = a.device == 'cuda'; torch.manual_seed(0); net = cg4.build().to(a.device)
    with torch.no_grad(): [p.add_(torch.randn_like(p) * .02) for p in net.parameters()]
    P = cg4.Pack(a.data, a.fold, 'inner', 3); pr = cg4.prior_fit(P, n=50); net.prior = torch.from_numpy(pr['L']).to(a.device); net.w = 1.0; net.eval(); I = cg4.ink_items(P, 2, bins=BINS); j = cg4.ink_jobs(I, 0); J = j['gen'] + j['blank0']; g = lambda w: cg4.paint(net, J, a.device, 4, w=w, steps=2); A, B, C = g(1), g(1), g(2); eq = lambda x, y: [bool(np.array_equal(p, q)) for p, q in zip(x, y)]; n = len(I)
    R = dict(repeat=all(eq(A, B)), outside_unchanged=all(np.array_equal(x[:, ~q[1]], q[0][:, ~q[1]]) for x, q in zip(A + C, J + J)), w_leaves_blank=all(eq(A[n:], C[n:])), w_changes_ink=not any(eq(A[:n], C[:n])), device=torch.cuda.get_device_name(0) if cuda else a.device)
    rf = f'{a.data}/REF5.json'; R['same_spots_as_on_the_mac'] = json.load(open(rf))[str(a.fold)] == spots(a.data, a.fold) if os.path.exists(rf) else None
    net.train(); opt = torch.optim.AdamW(net.parameters(), 1e-3); c, y, m, _ = (torch.utils.data.default_collate([P.item([1, 2, i]) for i in range(2)])); c, y, m = (q.to(a.device) for q in (c, y, m)); L = []
    for _ in range(6): v = net(y * 0, torch.full((2,), .5, device=a.device), c); l = (((v - y) ** 2) * (m > 0)).mean(); opt.zero_grad(); l.backward(); opt.step(); L.append(l.item())
    R.update(loss=[round(q, 3) for q in L], loss_falls=L[-1] < L[0]); ok = all(R[k] for k in ('repeat', 'outside_unchanged', 'w_leaves_blank', 'w_changes_ink', 'loss_falls')) and R['same_spots_as_on_the_mac'] is not False; print('SELFTEST', 'PASS' if ok else 'FAIL', json.dumps(R), flush=True); sys.exit(0 if ok else 5)
# ---------------------------------------------------------------- pooled statistics
'''),
    ("p = sp.add_parser('rows')\n", "p = sp.add_parser('selftest'); p.add_argument('--data', required=True); p.add_argument('--fold', type=int, required=True); p.add_argument('--device', default='cpu')\n    p = sp.add_parser('rows')\n")])
