"""mk_copyw.py (lab copy): copyw.py = trainw.py 69e72d4a with the replacements below and nothing else. Every change is a switch of the run's line; with none given it must teach bit for bit as trainw.py does (test_copyw.py same)"""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/trainw_69e7.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '69e72d4a0a5fa32487bfae09d0c42368'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
r('"""trainw.py (lab grow, 23 Dec 2026): lets', '''"""copyw.py (lab copy, 23 Dec 2026) = lab grow's trainw.py 69e72d4a with six switches, built by mk_copyw.py. Without them it is trainw.py.
  norm=crop | fixed   fixed: every norm's middle and spread are the numbers of the list's file "stat" (public papyrus), not the window's own; over=N: they slide from the window's to the fixed ones over the first N updates
  hold=N              the stem and the encoder's first N stages stay as they are; nothing goes back through them
  depth=one | px      px: which layers count is asked at every px (one more filter of 1 x 1, zero at the start: the same answers), not once for the whole net
  dice=.5             the overlap's share of the loss (0: cross-entropy alone)
  fall=cos | root     root: after the warm-up the rate falls as one over the root of the step and has no end
trainw.py's own words from here on:
trainw.py (lab grow, 23 Dec 2026): lets''')
r("floor=.02, clip=1.,", "floor=.02, norm='crop', over=0, hold=0, depth='one', dice=.5, fall='cos', clip=1.,")
r("KIND = dict(updates=int, bits=str,", "KIND = dict(norm=str, over=int, hold=int, depth=str, fall=str, updates=int, bits=str,")
r("def shapes(c=FULL):\n    w, S = c['w'], {}", "def shapes(c=FULL, depth='one'):\n    w, S = c['w'], {}")
r("S['head.2.bias'] = (1, w[0], 1, 1, 1), (1,); return S", "S['head.2.bias'] = (1, w[0], 1, 1, 1), (1,)\n    if depth == 'px': S['depthpx.weight'] = (1, w[0], 1, 1, 1)\n    return S")
r('def gn(x, a, b):\n    """group norm over layers and px together, gcd(32, C) groups; all in 32 bit (or 64)"""\n    B, D, C, H, W = x.shape; g = math.gcd(32, C); y = x.reshape(B, D, g, -1); m = y.mean((1, 3), keepdim=True); v = (y * y).mean((1, 3), keepdim=True) - m * m; return',
  'def gn(x, a, b, f=None):\n    """group norm over layers and px together, gcd(32, C) groups; all in 32 bit (or 64). f = (share, middles, spreads): that share of the fixed numbers"""\n    B, D, C, H, W = x.shape; g = math.gcd(32, C); y = x.reshape(B, D, g, -1); m = y.mean((1, 3), keepdim=True); v = (y * y).mean((1, 3), keepdim=True) - m * m\n    if f is not None: q, fm, fv = f; m = m * (1 - q) + q * fm.view(1, 1, g, 1); v = torch.exp((1 - q) * torch.log(v.clamp(min=0) + 1e-5) + q * torch.log(fv.view(1, 1, g, 1) + 1e-5)) - 1e-5\n    return')
r("def feed(x, a, b, k, s):", "def feed(x, a, b, k, s, f=None):")
r("    if a is not None: up = x if", "    if f is not None and f[0] >= 1: n = len(a) // len(f[1]); p = a * torch.rsqrt(f[2].repeat_interleave(n) + 1e-5); q = b - p * f[1].repeat_interleave(n); x = F.silu(torch.addcmul(q.to(k.dtype).view(1, 1, -1, 1, 1), x, p.to(k.dtype).view(1, 1, -1, 1, 1)))          # fixed numbers alone: no sum over the window\n    elif a is not None: up = x if")
r("x = F.silu(gn(up, a, b)).to(k.dtype)", "x = F.silu(gn(up, a, b, f)).to(k.dtype)")
r("def forward(c, x, a, b, k, o, s, st): c.save_for_backward(x, a, b, k, o); c.s, c.st = s, st; y = F.conv2d(feed(x, a, b, k, s), k", "def forward(c, x, a, b, k, o, s, st, f=None): c.save_for_backward(x, a, b, k, o); c.s, c.st, c.f = s, st, f; y = F.conv2d(feed(x, a, b, k, s, f), k")
r("q = feed(*(L if a is not None else (L[0], None, None)), k, c.s)", "q = feed(*(L if a is not None else (L[0], None, None)), k, c.s, c.f)")
r("gk, go, None, None)", "gk, go, None, None, None)")
r("def net(x, K, c=FULL):", "def net(x, K, c=FULL, fix=None):")
r("K[f + '.weight'], o, s, st); r = lambda", "K[f + '.weight'], o, s, st, fix and (fix[0], *fix[1][n])); r = lambda")
r("    x = u(x, 'head.0', 'head.2', o=K['head.2.bias'].to(K['head.2.weight'].dtype))[:, :, 0]; l = K['depth_logits']; return", "    e = u(x, 'head.0', 'depthpx')[:, :, 0] if 'depthpx.weight' in K else None; x = u(x, 'head.0', 'head.2', o=K['head.2.bias'].to(K['head.2.weight'].dtype))[:, :, 0]; l = K['depth_logits']\n    if e is not None: return (x.to(l.dtype) * (l.view(1, 16, 1, 1) + e.to(l.dtype)).softmax(1)).sum(1)\n    return")
r("def kernels(S, dt, dev, grad=True):", "def kernels(S, dt, dev, grad=True, off=()):")
r(".detach().requires_grad_(grad) for k, v in S.items()}", ".detach().requires_grad_(grad and k not in off) for k, v in S.items()}")
r("def loss(z, y, w):", "def loss(z, y, w, part=.5):")
r("return .5 * ce + .5 * dice * (n > 0)", "return (1 - part) * ce + part * dice * (n > 0)")
r("    def __init__(s, S, how, devs, c=FULL):\n        assert {k: tuple(S[k].shape) for k in S.keys()} == shapes(c), 'the weights have other names or shapes'; s.c,", """    def __init__(s, S, how, devs, c=FULL, stat=None):
        assert {k: tuple(S[k].shape) for k in S.keys()} in (shapes(c), shapes(c, how['depth'])), 'the weights have other names or shapes'; has, old = set(S.keys()), S; want = shapes(c, how['depth']); S = {k: old[k] if k in has else torch.zeros(q) for k, q in want.items()} if has != set(want) else S; h = how['hold']; s.off = {k for k in want if h and k.startswith(('stem.', *(f'{q}.{i}.' for i in range(h) for q in ('enc', 'down'))))}; s.fix = None
        if how['norm'] == 'fixed': assert stat is not None, 'fixed norms and no numbers for them'; s.fix = {k: tuple(torch.from_numpy(np.asarray(stat[k][j], np.float32)).to(devs[0]) for j in (0, 1)) for k in (q[:-7] for q, z in want.items() if len(z) == 1 and q.endswith('.weight'))}
        s.c,""")
r("for k in shapes(c)}; s.E", "for k in want}; s.E")
r("wide = [v for v in s.S.values() if v.dim() == 5]; rest = [v for v in s.S.values() if v.dim() < 5]", "wide = [v for k, v in s.S.items() if v.dim() == 5 and k not in s.off]; rest = [v for k, v in s.S.items() if v.dim() < 5 and k not in s.off]")
r("    def rate(s, k):\n        h = s.how; n = h['updates']; return", "    def share(s, k, dev):\n        \"\"\"the norms' fixed numbers and how much of them counts in update k\"\"\"\n        n = s.how['over']; return s.fix and (min(1., k / n) if n else 1., s.fix if dev == s.devs[0] else {a: tuple(q.to(dev) for q in b) for a, b in s.fix.items()})\n    def rate(s, k):\n        h = s.how; n = h['updates']\n        if h['fall'] == 'root': return h['peak'] * min((k + 1) / h['warm'], (h['warm'] / (k + 1)) ** .5)\n        return")
r("        K = kernels(s.S, s.dt, dev)\n", "        K = kernels(s.S, s.dt, dev, off=s.off); fix = s.share(s.k, dev)\n")
r("l = loss(net(x, K, s.c)[:, RIM:-RIM, RIM:-RIM], y, w); (l", "l = loss(net(x, K, s.c, fix)[:, RIM:-RIM, RIM:-RIM], y, w, s.how['dice']); (l")
r("            for k, v in K.items(): G[k].add_(", "            for k, v in K.items():\n                if k in s.off: continue\n                G[k].add_(")
r("K, R = kernels(s.E, s.dt, s.devs[0], grad=False), {}", "K, R, fix = kernels(s.E, s.dt, s.devs[0], grad=False), {}, s.share(s.k, s.devs[0])")
r("q = [loss(net(x, K, s.c)[:, RIM:-RIM", "q = [loss(net(x, K, s.c, fix)[:, RIM:-RIM")
r("len(O) in (0, len(s.S));", "len(O) in (0, len(s.S) - len(s.off));")
r("'settings out of range'; return h", "'settings out of range'; assert h['norm'] in ('crop', 'fixed') and h['over'] >= 0 and 0 <= h['hold'] <= 4 and h['depth'] in ('one', 'px') and 0 <= h['dice'] < 1 and h['fall'] in ('cos', 'root'), 'settings out of range'; return h")
r("if p} | {J['plan']} |", "if p} | {J['plan']} | ({J['stat']} if 'stat' in J else set()) |")
r("how, devs or devices(), c); log = []", "how, devs or devices(), c, np.load(at(J['stat'])) if 'stat' in J else None); log = []")
r("shutil.copy(ME, f'{out}/record/code/trainw.py')", "shutil.copy(ME, f'{out}/record/code/copyw.py')")
open(f'{H}/copyw.py', 'w').write(s); print('copyw.py', hashlib.md5(s.encode()).hexdigest())
