"""Builds gen_cgen4_v2.py from gen_cgen4.py 7ac4c094 by exact replacements. New config key 'lazy' (default false, NOT in cfg_md5, because it changes no pixel): plant() plans all units at once
and returns an array-like that paints a unit only when a region touching its hidden area is read. Each block still sees exactly what it saw before (the earlier units, not the later ones)."""
import hashlib
H = 'LABS/first_painters/code/cgen4/'; m5 = lambda s: hashlib.md5(s.encode()).hexdigest(); t = open(H + 'gen_cgen4.py').read(); assert m5(t) == '7ac4c094eb50986e0c6a10833672a9b8'
def rep(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)
rep("GEN_VERSION = 'cgen4-a1'", "GEN_VERSION = 'cgen4-a2'"); rep("dry_ckpt=False, cache_dir=None)", "dry_ckpt=False, cache_dir=None, lazy=False)")
rep("if k != 'cache_dir'}, sort_keys=True).encode()).hexdigest()   # where the cache lives is not an input", "if k not in ('cache_dir', 'lazy')}, sort_keys=True).encode()).hexdigest()   # where the cache lives and when a block is painted are not inputs")
rep("def plant(bg, allow,", '''class _Unit(dict):
    """unit record; the two voxel counts need the painted pixels, so reading one of them paints the window"""
    def __getitem__(self, k):
        if k in ('vox_at_0_or_255', 'clipped_vox_window') and dict.__getitem__(self, k) is None: self.vol.full()
        return dict.__getitem__(self, k)
    def get(self, k, d=None): return self[k] if k in self else d
class Lazy(np.lib.mixins.NDArrayOperatorsMixin):
    """bg with planned units; reads paint what they touch. Anything but shape / dtype / indexing works on the fully painted array."""
    def __init__(s, bg, l0, jobs, units, pap, net_, cfg, f):
        s.bg, s.l0, s.jobs, s.units, s.a, s.v, s._full = bg, l0, jobs, units, (pap, net_, cfg, f), {}, None; s.shape, s.dtype, s.ndim, s.size = bg.shape, bg.dtype, bg.ndim, bg.size
        s.box = [(int(y[0]), int(y[-1]) + 1, int(x[0]), int(x[-1]) + 1) for y, x in ((np.nonzero(M.any(1))[0], np.nonzero(M.any(0))[0]) for M, _, _ in jobs)]
        for u in units: u.vol = s
    def _hit(s, sl, n): return [i for i in range(n) if s.box[i][0] < sl[0].stop and s.box[i][1] > sl[0].start and s.box[i][2] < sl[1].stop and s.box[i][3] > sl[1].start and s.jobs[i][0][sl].any()]
    def _ink(s, i):
        if i not in s.v:
            M, T, tag = s.jobs[i]; a, b, c, d = s.box[i]; pap, n_, cfg, f = s.a; o = s.bg.copy()
            for j in s._hit((_span(a, b, M.shape[0]), _span(c, d, M.shape[1])), i): o[s.l0:s.l0 + cg4.NL, s.jobs[j][0]] = s._ink(j)
            s.v[i] = _paint(o, s.l0, M, T, pap, n_, cfg, tag, f); s.units[i].update(vox_at_0_or_255=int(((s.v[i] == 0) | (s.v[i] == 255)).sum()))
        return s.v[i]
    def full(s):
        if s._full is None:
            o = s.bg.copy()
            for i in range(len(s.jobs)): o[s.l0:s.l0 + cg4.NL, s.jobs[i][0]] = s._ink(i)
            for u in s.units: dict.update(u, clipped_vox_window=sum(dict.__getitem__(q, 'vox_at_0_or_255') for q in s.units))
            s._full = o
        return s._full
    def __getitem__(s, ix):
        if s._full is not None or not (isinstance(ix, tuple) and len(ix) == 3 and all(isinstance(q, slice) for q in ix)): return s.full()[ix]
        z, y, x = (slice(*q.indices(N)) for q, N in zip(ix, s.shape))
        if y.step != 1 or x.step != 1 or z.step != 1: return s.full()[ix]
        o = s.bg[:, y, x].copy()
        for i in s._hit((y, x), len(s.jobs)): m = s.jobs[i][0]; w = np.full(m.shape, -1, np.int64); w[m] = np.arange(int(m.sum())); w = w[y, x]; q = w >= 0; o[s.l0:s.l0 + cg4.NL, q] = s._ink(i)[:, w[q]]
        return o[z]
    def __array__(s, dtype=None, copy=None): return np.array(s.full(), dtype=dtype, copy=True) if copy or dtype not in (None, s.dtype) else s.full()
    def __array_ufunc__(s, uf, method, *a, **k): return getattr(uf, method)(*(np.asarray(q) if isinstance(q, Lazy) else q for q in a), **k)
    def __len__(s): return s.shape[0]
    def __getattr__(s, k):
        if k.startswith('__') or k in ('bg', '_full', 'jobs', 'units', 'v', 'a'): raise AttributeError(k)
        return getattr(s.full(), k)
def plant(bg, allow,''')
rep("done = np.zeros((H, W), bool); truth", "jobs = []; done = np.zeros((H, W), bool); truth")
rep("out = bg.copy(); T = tg['T'].copy()", "T = tg['T'].copy()")
rep("v = _paint(out, l0, M, T, tg['pap'], nt, cfg, (tg['md5'][:12], u['name'], y0, x0, seed), f) if not zero_amp else np.zeros((1, 0), np.uint8)\n", "jobs.append((M, T.copy(), (tg['md5'][:12], u['name'], y0, x0, seed)))\n")
rep("units.append(dict(y0=y0,", "units.append(_Unit(y0=y0,"); rep("vox_at_0_or_255=int(((v == 0) | (v == 255)).sum()))); break", "vox_at_0_or_255=None, clipped_vox_window=None)); break")
rep("    for u_ in units: u_['clipped_vox_window'] = sum(q['vox_at_0_or_255'] for q in units)\n    if zero_amp: assert np.array_equal(out, bg)\n    return out, truth, units, masks", '''    if zero_amp:
        for u_ in units: dict.update(u_, vox_at_0_or_255=0, clipped_vox_window=0)
        return bg.copy(), truth, units, masks
    out = Lazy(bg, l0, jobs, units, tg['pap'], nt, cfg, f); return (out if cfg['lazy'] else out.full()), truth, units, masks''')
compile(t, 'g', 'exec'); open(H + 'gen_cgen4_v2.py', 'w').write(t); print('gen_cgen4_v2.py', m5(t))
