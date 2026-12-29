"""mk_copyw.py (lab copy): copyw.py = trainw.py 69e72d4a with the replacements below and nothing else. Every change is a switch of the run's line; with none given it must teach bit for bit as trainw.py does (test_copyw.py same)"""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/trainw_69e7.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '69e72d4a0a5fa32487bfae09d0c42368'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
r('"""trainw.py (lab grow, 23 Dec 2026): lets', '''"""copyw.py (lab copy, 23 Dec 2026) = lab grow's trainw.py 69e72d4a with six switches, built by mk_copyw.py. Without them it is trainw.py.
  norm=crop | fixed   fixed: every norm's middle and spread are the numbers of the list's file "stat" (public papyrus), not the window's own; over=N: they slide from the window's to the fixed ones over the first N updates
  hold=N              the stem and the encoder's first N stages stay as they are; nothing goes back through them. A time saver, not a safer lesson
  front=N             only the stem, the encoder's first N stages, every norm's scale and shift and the layers' weights learn; all other filters stay as they are
  depth=one | px      px: which layers count is asked at every px (one more filter of 1 x 1, zero at the start: the same answers), not once for the whole net
  dice=.5             the overlap's share of the loss (0: cross-entropy alone)
  fall=cos | root     root: after the warm-up the rate falls as one over the root of the step and has no end
trainw.py's own words from here on:
trainw.py (lab grow, 23 Dec 2026): lets''')
r("floor=.02, clip=1.,", "floor=.02, norm='crop', over=0, hold=0, front=0, depth='one', dice=.5, fall='cos', clip=1.,")
r("KIND = dict(updates=int, bits=str,", "KIND = dict(norm=str, over=int, hold=int, front=int, depth=str, fall=str, updates=int, bits=str,")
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
        assert {k: tuple(S[k].shape) for k in S.keys()} in (shapes(c), shapes(c, how['depth'])), 'the weights have other names or shapes'; has, old = set(S.keys()), S; want = shapes(c, how['depth']); S = {k: old[k] if k in has else torch.zeros(q) for k, q in want.items()} if has != set(want) else S; h = how['hold']; s.off = {k for k in want if h and k.startswith(('stem.', *(f'{q}.{i}.' for i in range(h) for q in ('enc', 'down'))))}; h = how['front']; s.off |= {k for k, q in want.items() if h and len(q) == 5 and k != 'depthpx.weight' and not k.startswith(('stem.', *(f'{q}.{i}.' for i in range(h) for q in ('enc', 'down'))))}; s.fix = None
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
r("'settings out of range'; return h", "'settings out of range'; assert h['norm'] in ('crop', 'fixed') and h['over'] >= 0 and 0 <= h['hold'] <= 4 and 0 <= h['front'] <= 5 and not (h['hold'] and h['front']) and h['depth'] in ('one', 'px') and 0 <= h['dice'] < 1 and h['fall'] in ('cos', 'root'), 'settings out of range'; return h")
r("if p} | {J['plan']} |", "if p} | {J['plan']} | ({J['stat']} if 'stat' in J else set()) |")
r("how, devs or devices(), c); log = []", "how, devs or devices(), c, np.load(at(J['stat'])) if 'stat' in J else None); log = []")
r("shutil.copy(ME, f'{out}/record/code/trainw.py')", "shutil.copy(ME, f'{out}/record/code/copyw.py')")

# ---- the picture changes of the winner's maker, and the rank beside the loss (lab recipe, 23 Dec 17:0x)
r("  fall=cos | root     root:", "  aug=0 | 1           1: every crop goes through the winner's maker's own kinds of picture changes (class Change), drawn from the run's seed and the crop's row, so a restart gives the same\n  LOOKS also say how often an ink px stands above a bare one (rank); it guards nothing\n  fall=cos | root     root:")
r("dice=.5, fall='cos', clip=1.,", "dice=.5, fall='cos', aug=0, clip=1.,")
r("fall=str, updates=int,", "fall=str, aug=int, updates=int,")
r("def cut(s, i, y, x, m=NEAR[1]):", "def cut(s, i, y, x, m=NEAR[1], rim=RIM):")
r("a, e, l, r = max(y + RIM - m, 0), min(y + RIM + IN + m, s.h), max(x + RIM - m, 0), min(x + RIM + IN + m, s.w);", "n = T - 2 * rim; a, e, l, r = max(y + rim - m, 0), min(y + rim + n + m, s.h), max(x + rim - m, 0), min(x + rim + n + m, s.w);")
r("p, q = y + RIM - a, x + RIM - l; L, d = L[p:p + IN, q:q + IN], d[p:p + IN, q:q + IN]; blank = (v[:, RIM:-RIM, RIM:-RIM] == 0).all(0)", "p, q = y + rim - a, x + rim - l; L, d = L[p:p + n, q:q + n], d[p:p + n, q:q + n]; blank = (v[:, rim:T - rim, rim:T - rim] == 0).all(0)")
r("def turned(a, turn, mirror):", """class Change:
    \"\"\"one crop, changed as the winner's maker changed his (his scroll_augment.py v2 and sparse_data.py, written anew; ranges his). v (16, T, T) grey, l (T, T) label, n (T, T) near -> the same three. The taught field's source stays inside the crop; closed px stay 0\"\"\"
    @staticmethod
    def go(v, l, n, seed):
        g = np.random.default_rng(seed); u, on = g.uniform, lambda p: g.random() < p; smooth = lambda a, d=T: cv2.resize(np.asarray(a, np.float32), (d, d), interpolation=cv2.INTER_LINEAR); D = len(v); x = v.astype(np.float32); y, z = (np.arange(T, dtype=np.float32) - (T - 1) / 2 for _ in 'ab')
        Y, X = np.meshgrid(y, z, indexing='ij'); open_ = (v != 0).any(0).astype(np.uint8)
        if on(.2): x[int(g.integers(D))] = x.mean(0)
        x = np.maximum(x * u(.8, 1.2) + u(-15, 15), 0)
        if on(.5):
            a, sy, sx, h = math.radians(u(-8, 8)), u(.9, 1.1), u(.9, 1.1), u(-.05, .05); e = [smooth(u(-.8, .8, (3, 3))) for _ in 'xy']; mx = np.float32(math.cos(a) * sx * X + (h - math.sin(a) * sy) * Y + e[0] + (T - 1) / 2); my = np.float32(math.sin(a) * sx * X + math.cos(a) * sy * Y + e[1] + (T - 1) / 2)
            x = np.stack([cv2.remap(q, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for q in x]); near = lambda q, o: cv2.remap(q, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=o); l, n, open_ = near(l, 255), near(n.astype(np.uint8), 0).astype(bool), near(open_, 0)
        t, c = on(.5), on(.35)
        if t or c:
            f = np.zeros((T, T), np.float32); k = 0.
            if t: f += u(-1, 1) + u(-.4, .4) * X / (T / 2) + u(-.4, .4) * Y / (T / 2); k = u(-.1, .1)
            if c: f += smooth(u(-.6, .6, (3, 3)))
            i = np.arange(D, dtype=np.float32)[:, None, None]; w = np.clip(i + np.sin(np.pi * i / (D - 1)) * (f[None] + k * (i - (D - 1) / 2)), 0, D - 1); b = np.minimum(w.astype(np.int64), D - 2); w = w - b; x = np.take_along_axis(x, b, 0) * (1 - w) + np.take_along_axis(x, b + 1, 0) * w
        if on(.35): x = (x / 255) ** np.float32(u(.85, 1.18)) * 255
        if on(.3): x = x * np.exp(smooth(g.normal(0, .05, (3, 3))))
        if on(.25): s = u(.4, .9); x = np.stack([cv2.GaussianBlur(q, (5, 5), s, borderType=cv2.BORDER_REPLICATE) for q in x])
        if on(.2): s = max(2, round(T * u(.8, 1.))); x = np.stack([smooth(cv2.resize(q, (s, s), interpolation=cv2.INTER_AREA)) for q in x])
        if on(.35): q = np.stack([cv2.blur(p, (9, 9), borderType=cv2.BORDER_REPLICATE) for p in x]); x = x + (x - q) * (smooth(u(.8, 1.2, (3, 3))) - 1)
        if on(.25):
            for b, how in ((.06, 0), (3., 1)): r = np.interp(np.linspace(0, 3, D), np.arange(4), u(-b, b, 4)); r = np.float32(r - r.mean())[:, None, None]; x = x + (r if how else x * r)
        if on(.35): x = x + np.float32(u(0, 3) * .5 ** .5) * (g.standard_normal(x.shape, np.float32) + g.standard_normal((1, T, T), np.float32))
        return np.clip(np.rint(x), 0, 255).astype(np.uint8) * open_[None], np.where(open_ == 0, np.uint8(255), l), n
def turned(a, turn, mirror):""")
r("def crops(s, rows, near):", "def crops(s, rows, near, change=None):")
r("for j, (p, i, y, x, _, _, t, m) in enumerate(rows): v, l, n = s.pools[p].cut(int(i), int(y), int(x)); X[j]", "for j, (p, i, y, x, _, _, t, m) in enumerate(rows):\n            v, l, n = s.pools[p].cut(int(i), int(y), int(x), rim=RIM if change is None else 0)\n            if change is not None: v, l, n = Change.go(v, l, n, (*change, j)); l, n = l[RIM:-RIM, RIM:-RIM], n[RIM:-RIM, RIM:-RIM] & (l[RIM:-RIM, RIM:-RIM] == 0)\n            X[j]")
r("def __init__(s, food, k, end, near): s.q", "def __init__(s, food, k, end, near, seed=None): s.q")
r("args=(food, k, end, near), daemon", "args=(food, k, end, near, seed), daemon")
r("def go(s, food, k, end, near):", "def go(s, food, k, end, near, seed):")
r("food.crops(food.plan[16 * j:16 * j + 16], near)", "food.crops(food.plan[16 * j:16 * j + 16], near, None if seed is None else (seed, j))")
r("A = Ahead(food, N.k, K, how['near'])", "A = Ahead(food, N.k, K, how['near'], int(J.get('seed', 0)) if how['aug'] else None)")
r("        for name, _, rows in food.looks: q = [loss(", "        s.rank = {}\n        for name, _, rows in food.looks:\n            q, Z = [], [[], []]\n            for i in range(0, len(rows), 4): x, y, w = s.dressed(food.crops(rows[i:i + 4], s.how['near']), s.devs[0]); z = net(x, K, s.c, fix)[:, RIM:-RIM, RIM:-RIM]; q.append(loss(z, y, w, s.how['dice'])); [Z[j].append(z[y == j].cpu()) for j in (0, 1)]\n            R[name] = float(torch.stack(q).mean()); s.rank[name] = rank(*(torch.cat(j).numpy() for j in Z))\n        return R\nOLDLINE")
r("class Grower:", 'def rank(bare, ink):\n    """how often an ink px stands above a bare one (ties half)"""\n    if not len(bare) or not len(ink): return float("nan")\n    b = np.sort(bare); return float((np.searchsorted(b, ink, "left").mean() + np.searchsorted(b, ink, "right").mean()) / 2 / len(b))\nclass Grower:')
r("R.R['looks'].append(dict(time=now(), step=N.k, loss=N.look(food))); R.write(); say(f'look at {N.k}:', {k: round(v, 4) for k, v in R.R['looks'][-1]['loss'].items()})", "R.R['looks'].append(dict(time=now(), step=N.k, loss=N.look(food), rank=N.rank)); R.write(); say(f'look at {N.k}: loss', {k: round(v, 4) for k, v in R.R['looks'][-1]['loss'].items()}, 'ink above bare', {k: round(v, 4) for k, v in N.rank.items()})")
import re; s, n_ = re.subn(r'OLDLINE.*\n        return R\n', '', s); assert n_ == 1
open(f'{H}/copyw_v3.py', 'w').write(s); print('copyw_v3.py', hashlib.md5(s.encode()).hexdigest())
