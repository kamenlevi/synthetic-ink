"""kill2.py (lab scale128): the test page 6cf1e541. Do ever-new letters keep teaching, and does a bigger reader learn more from them, on REAL ink?
Seven readers side by side from one finished PUB reader: today's (.5 M weights), + 10 M, + 106 M; each on 1x, 8x or never-repeating painted letters. Trained on bare papyrus of half P4A (kit_P4B, the painter lab's own host windows) on a rented 4090; scored on this Mac on half P4B's clear letters.
the painter lab's stream, pins, loss and learning rate come from ftr.py / probe.py, md5 pinned, unchanged. The front door is lab scale-NET's (door_k2.py = a frozen copy of its door_addon.py), the blocks kill.py's, learning rates by width lab scale-BIG's.
  prep                       -> the letter bank as one file, and each start's first two batches' sums (to compare machines). Mac only
  test, testloop             self-checks: feed, look, readers, loss against ftr.py's, words on made-up numbers; the loop, its files, the lock. No letter of half P4B is opened
  train START K OUT [ARM ..] -> OUT/<ARM>_p<START>.pt / .json. No scored letter, no score. KILL_MINUTES = time allowed for the steps
  score OUT GO               all readers on half P4B's clear letters and on fresh painted ones -> OUT/SCORES.npz; refuses without the judge's line in GO. Mac only
  read OUT                   the words"""
import sys, os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
LB = 'LABS/'; ME = f'{LB}/scale128'; sys.path[:0] = [f'{ME}/code', f'{LB}/redteam/gpu']
import wallreal as W, ftr as T, door_k2 as DA; Q = T.Q                                  # wallreal sets one CPU thread; ftr brings the painter lab's stream (probe.py)
import json, math, re, time, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
N, G2 = 128, 32; stop = W.stop; MY = os.path.abspath(__file__); P4 = Q.P4D; KIT = dict(A=f'{P4}/kits/kit_P4A', B=f'{P4}/kits/kit_P4B'); HOSTS = f'{P4}/g2/HOSTS_P4v3.npz'; BANKF, FIRST = f'{ME}/out/KILL_BANK.npy', f'{ME}/out/KILL_FIRST.json'          # side A = letters of half P4B, side B = half P4A
PINS = {W.__file__: '8dd8ee53d0cd163c0413d6831227500a', T.__file__: 'fe7c4dc66c02c12fba63fbd082613093', DA.__file__: '965ef2d59625037767eef631569f12b9', BANKF: '6731aca094d80fe3979dbaeb72ac3fe0'}
STARTS = (511, 512, 513); POOLS = (997, 7976, 0)                                            # letters in each set; 0 = never repeating. The smaller sets lie inside the larger ones
ARMS = dict(BASE=(None, None), S1=(0, None), S132=(2, None), D1=(0, 'D'), D8=(1, 'D'), D132=(2, 'D'), H132=(2, 'H')); LEAVE = ['S1', 'D1', 'H132']; LAY = dict(base=32, pub=8, NL=22, NT=4)          # a batch: the painter lab's 32 crops, then 22 painted letters + 4 of their spots without paint for each set
INKPX = 8 * 2670.                                                                           # painted ink px in today's batch (DVA4's own mean): all my painted ink together weighs no more
rng = lambda *q: np.random.default_rng(list(q)); KEPT = 700          # outlines of the bank that no arm ever trains on: the painted control uses them
shuffled = lambda n: rng(893950).permutation(n)
# ---------------------------------------------------------------- THE MEASURED LOOK: lab fine's clear ink, SIDE B's column only (READ_CLEAR.txt, FINE_SPEC.md 2), layers 0-16. Brightness in grey, zero where its interval holds zero below layer 6
BRIGHT = (0, 0, 0, 0, 0, 0, .22, 1.69, 3.23, 3.81, 3.30, 1.96, .79, 0, 0, 0, 0)
FINE = (0, .008, .023, .028, .029, .043, .060, .088, .121, .161, .165, .168, .165, .138, .114, .095, .078)          # log of the amplitude of what a 2 px blur removes, letter over bare papyrus
MIDB = (0, 0, .013, .018, .018, .024, .023, .031, .055, .080, .082, .085, .111, .101, .090, .089, .078)              # the same for 2 to 4 px
ONE = dict(bright=1., gain=1., dz=0., spread=1., half=13.5, soft=4., edge=1., rim=.3, shoulder=6., new=.25, fade=0.)
# ---------------------------------------------------------------- FAMILY: every letter draws its own look
def family(r):
    """bright, gain: brightness and fine detail, times the measured ones | dz, spread: layers moved, depth stretched | half, soft: how far inside the stroke the fine detail reaches half, how sharply
    edge: border blur, px | rim, shoulder: brightness at the border against the middle, and how far inside it is full | new: share of new grain instead of the papyrus' own | fade: unevenness along the stroke
    three in four letters spread around Paris 4's look; one in four has 0139's kind (scanned like 0211): brighter, shallower, hardly any fine detail"""
    kind = r.random() < .25; b, g, z = float(np.exp(r.normal(0, .7))), float(np.exp(r.normal(0, .55))), float(r.uniform(-3, 3)); none = r.random() < .15
    if kind: b, g, z = float(np.clip(2.2 * np.exp(r.normal(0, .45)), .8, 6)), float(r.uniform(0, .3)), float(r.uniform(-4.5, -1.5))
    else: b, g = float(np.clip(b, .25, 4)), 0. if none else float(np.clip(g, .3, 3))
    return dict(bright=b, gain=g, dz=z, spread=float(np.clip(np.exp(r.normal(0, .3)), .5, 2)), half=float(r.uniform(0, 22)), soft=float(r.uniform(1, 6)), edge=float(r.uniform(.5, 3)), rim=float(r.uniform(.1, 1.3)), shoulder=float(r.uniform(2, 18)), new=float(r.uniform(0, .6)), fade=float(r.uniform(0, .6)))
def parts(B):
    """(17,128,128) -> grey, fine and middle detail, layers last"""
    a = np.ascontiguousarray(np.moveaxis(B, 0, -1)).astype(np.float32); g = cv2.GaussianBlur(a, (0, 0), 2.); return a, a - g, g - cv2.GaussianBlur(a, (0, 0), 4.)
def paint(a, f, m, sd, L, r):
    """ink of look L under the signed distance sd (<= 0 inside), on the bare piece a -> (17,128,128) uint8. Empty CT (0) stays empty"""
    d = -sd; lay = np.arange(17); z = 9.5 + (lay - 9.5 - L['dz']) / L['spread']; bz, fz, mz = (np.interp(z, lay, t).astype(np.float32) for t in (BRIGHT, FINE, MIDB)); sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -40, 40)))
    n = r.standard_normal((N, N, 17), dtype=np.float32); u = r.standard_normal((N, N), dtype=np.float32); shade = sg(d / L['edge']) * (L['rim'] + (1 - L['rim']) * sg((d - L['shoulder']) / 1.5)); deep = 1.6 * sg((d - L['half']) / L['soft']) * (d > 0)          # 1.6 = its value deep inside over its mean on clear letters
    if L['fade']: u = cv2.GaussianBlur(u, (0, 0), 14.); u = np.exp(L['fade'] * u / u.std()); shade, deep = shade * u, deep * u
    gf = np.exp(deep[..., None].astype(np.float32) * fz * L['gain']) - 1; gm = np.exp(deep[..., None].astype(np.float32) * mz * L['gain']) - 1; own = gf * (1 - L['new']); out = a + shade[..., None].astype(np.float32) * bz * L['bright'] + own * f + gm * m
    if L['new'] and L['gain']: n = cv2.GaussianBlur(n, (0, 0), .6); n -= cv2.GaussianBlur(n, (0, 0), 2.); out += np.sqrt(np.maximum((1 + gf) ** 2 - (1 + own) ** 2, 0)) * n * (f.std((0, 1)) / n.std((0, 1)))
    return np.moveaxis(np.where(a == 0, 0, W.u8(out)).astype(np.uint8), -1, 0)
def outline(lab, r, S=208):
    """a bank letter at real size: 1.3 to 2.2 x, turned up to 12 degrees, widened by 8 to 20 px (fitted to side B's own depth curve, largest gap .033) -> signed distance (128,128)"""
    ys, xs = np.nonzero(lab)
    for _ in range(12):
        i = r.integers(len(ys)); A = cv2.getRotationMatrix2D((float(xs[i]), float(ys[i])), float(r.uniform(-12, 12)), float(r.uniform(1.3, 2.2))); A[:, 2] += (S / 2 - xs[i] + r.uniform(-30, 30), S / 2 - ys[i] + r.uniform(-30, 30))
        sd = W.sdist(W.sdist(cv2.warpAffine(lab.astype(np.float32), A, (S, S)) > .5) <= r.uniform(8, 20))[40:-40, 40:-40]
        if .08 < (sd[W.MID] <= 0).mean() < .92: break
    return sd
bits = lambda b: np.unpackbits(b, axis=-1).astype(bool)
def stats(side, wins):
    """median and IQR of every 8th papyrus px of the untouched window, as px.norm_stats"""
    f = f'{ME}/out/KILL_STATS_{side}.json'; J = json.load(open(f)) if os.path.exists(f) else {}; todo = sorted(set(wins) - set(J))
    if todo:
        st = json.load(open(f'{KIT[side]}/STORES.json'))['stores']; sv, pb = (np.load(f'{KIT[side]}/{x}_0.npy', mmap_mode='r') for x in ('sv', 'pap'))
        for w in todo: i = st[w][1]; q = np.asarray(sv[i][:, ::8, ::8])[:, bits(np.asarray(pb[i][::8]))[:, ::8]]; a, m, b = np.percentile(q, [25, 50, 75]); J[w] = (float(m), float(max(b - a, 1)))
        json.dump(J, open(f, 'w'))
    return np.array([J[w] for w in wins], np.float32)
# ---------------------------------------------------------------- feed
class Feed:
    """at(k) -> for each of the three sets NL painted letters, then the first NT of their spots without paint. Letter j of a start has its own outline cut, size, turn, width, spot and look; batch k depends on the start and k only"""
    def __init__(s, start):
        s.start = start; H = sorted(set(np.load(HOSTS)['host'].astype(str))); st = json.load(open(f"{KIT['B']}/STORES.json"))['stores']; s.wins = H; s.row = [st[w][1] for w in H]; s.st = stats('B', H); s.sv = np.load(f"{KIT['B']}/sv_0.npy", mmap_mode='r'); t_, p_ = (np.load(f"{KIT['B']}/{x}_0.npy", mmap_mode='r') for x in ('t', 'pap')); s.ok, s.pos = [], []
        for i in s.row:
            t = np.asarray(t_[i]); ok = (t <= 64) & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & bits(np.asarray(p_[i])); I = cv2.integral(ok.astype(np.uint8)); s.ok.append(np.packbits(ok, axis=-1)); s.pos.append(np.argwhere(((I[N:, N:] - I[:-N, N:] - I[N:, :-N] + I[:-N, :-N]) >= .97 * N * N)[::4, ::4]) * 4)          # px.allow_of's own rule
        s.use = [i for i in range(len(H)) if len(s.pos[i])]; s.bank = np.load(BANKF, mmap_mode='r'); s.order = rng(893900, start).permutation(shuffled(len(s.bank))[KEPT:]); s.ep = {}
    def spot(s, r): i = s.use[r.integers(len(s.use))]; y, x = s.pos[i][r.integers(len(s.pos[i]))]; return i, int(y), int(x)
    def ids(s, p, k):
        """letters of set p at step k: the small sets go round in a new order each time"""
        n, a = POOLS[p], LAY['NL'] * k + np.arange(LAY['NL'])
        if not n: return a.tolist()
        o = []
        for q in a.tolist():
            e, i = divmod(q, n)
            if s.ep.get(p, (None,))[0] != e: s.ep[p] = (e, rng(893910, s.start, p, e).permutation(n))
            o.append(int(s.ep[p][1][i]))
        return o
    def letter(s, j, look=None):
        r = rng(893901, s.start, j); sd = outline(bits(s.bank[s.order[j % len(s.order)]]), r); i, y, x = s.spot(r); B = np.array(s.sv[s.row[i], :, y:y + N, x:x + N]); ok = bits(s.ok[i][y:y + N])[:, x:x + N]; return paint(*parts(B), sd, look or family(rng(893902, s.start, j)), rng(893903, s.start, j)), B, sd, ok, i
    def at(s, k):
        nl, nt = LAY['NL'], LAY['NT']; X, Y = np.empty((len(POOLS) * (nl + nt), 17, N, N), np.float32), np.empty((len(POOLS) * (nl + nt), N, N), np.uint8); z = np.linspace(-1, 1, 17, dtype=np.float32)[:, None, None]
        for p in range(len(POOLS)):
            for c, j in enumerate(s.ids(p, k)):
                v, B, sd, ok, i = s.letter(j); r = rng(893904, s.start, k, c); g, o, tl = r.standard_normal(3) * .1; q, fl = int(r.integers(4)), r.random() < .5; lab = np.full((N, N), 255, np.uint8); lab[ok & (sd >= 8)] = 0; lab[ok & (sd <= 0)] = 1
                for m, v, l in ((c, v, lab), (nl + c, B, np.where(ok, 0, 255).astype(np.uint8)))[:2 if c < nt else 1]:
                    v = np.rot90((v.astype(np.float32) - s.st[i][0]) / s.st[i][1] * np.float32(np.exp(g)) + np.float32(o) + np.float32(tl) * z, q, axes=(1, 2)); l = np.rot90(l, q); m += p * (nl + nt); X[m] = v[..., ::-1] if fl else v; Y[m] = l[..., ::-1] if fl else l          # px.batch's own augmentation, one draw for a letter and its bare twin
        return X, Y
class Plus:
    """the painter lab's stream (slots 0-31), then mine"""
    def __init__(s, z, feed): s.z, s.f = z, feed
    def at(s, k): X, Y = s.z.at(k); x, y = s.f.at(k); return np.concatenate([X, x]), np.concatenate([Y, y])
def slots(a, k):
    """crops of arm a at step k. the painter lab's public crops: first half ink, second half bare; my arms take LAY['pub'] of them in turns, so all are used equally"""
    p, b = ARMS[a][0], LAY['base']
    if p is None: return list(range(b))
    n, h = b // 4, LAY['pub'] // 2; o = (k * h) % n; m = LAY['NL'] + LAY['NT']; return list(range(o, o + h)) + list(range(n + o, n + o + h)) + list(range(b + p * m, b + (p + 1) * m))
# ---------------------------------------------------------------- the bigger readers: today's plus an add-on that starts at exactly zero
class Block(nn.Module):
    """7 x 7 depthwise, channel norm, 4 x wide, response set against the whole crop's, residual (kill.py's; the norms in full precision)"""
    def __init__(s, w): super().__init__(); s.w = w; s.d = nn.Conv2d(w, w, 7, padding=3, groups=w); s.g = nn.Parameter(torch.ones(1, w, 1, 1)); s.a = nn.Conv2d(w, 4 * w, 1); s.c = nn.Parameter(torch.zeros(1, 4 * w, 1, 1)); s.b = nn.Conv2d(4 * w, w, 1)
    def forward(s, x):
        h = s.d(x).float(); h = (h - h.mean(1, keepdim=True)) * s.g / torch.sqrt(h.var(1, keepdim=True) + 1e-5); h = F.gelu(s.a(h)).float(); e = torch.sqrt((h * h).mean((2, 3), keepdim=True) + 1e-6); return x + s.b(h * (1 + s.c * e / (e.mean(1, keepdim=True) + 1e-6)))          # one product, so the big tensor is kept once
class Reader(nn.Module):
    """door (+ own learned filters: mean and log energy) -> d1 blocks of width w1 at 32 x 32 [-> d2 blocks of width w2 at 16 x 16 and back] -> one number a px, exactly zero at the start. Doors in full precision, bodies in half on a rented card"""
    def __init__(s, w1, d1, w2=0, d2=0, own=0):
        super().__init__(); s.door = DA.DoorAddon(w=8, depth=0); m = s.door.wide; del s.door.p, s.door.o, s.door.t; s.w1, s.w2 = w1, w2; s.f = nn.Conv2d(17, own, 5, padding=2, bias=False) if own else None; s.p = nn.Conv2d(m + 2 * own, w1, 1); s.t = nn.ModuleList([Block(w1) for _ in range(d1)]); s.o = nn.Conv2d(w1, 16, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
        if w2: s.dn = nn.Conv2d(w1, w2, 2, stride=2); s.m = nn.ModuleList([Block(w2) for _ in range(d2)]); s.up = nn.Conv2d(w2, 4 * w1, 1); s.e = Block(w1)
    def forward(s, x):
        ty = x.device.type
        with torch.autocast(ty, enabled=False):
            h = s.door.front(x)
            if s.f is not None: g = s.f(x); h = torch.cat([h, F.avg_pool2d(g, 4), .5 * torch.log(F.avg_pool2d(g * g, 4) + 1e-3)], 1)
        with torch.autocast(ty, torch.bfloat16, enabled=ty == 'cuda'):
            h = s.p(h)
            for b in s.t: h = b(h)
            if s.w2:
                g = s.dn(h)
                for b in s.m: g = b(g)
                h = s.e(h + F.pixel_shuffle(s.up(g), 2))
            h = s.o(h)
        return F.pixel_shuffle(h.float(), 4)[:, 0]
NET = dict(D=lambda: Reader(416, 7), H=lambda: Reader(512, 3, 1280, 7, 96))
def grow(n, kind, seed):
    if kind: torch.manual_seed(seed); n.addon = NET[kind]()
    return n
def out(n, x, h=None): u = n.body(n.stem(x[:, None]) if h is None else h); return u + n.addon(x) if hasattr(n, 'addon') else u
size = lambda n: sum(p.numel() for p in n.parameters())
def optim(n, px):
    """today's part: today's rate, warm-up and decay. Add-on (lab scale-BIG): 1 x 1 layers .192 / width, the rest 1e-3, warm-up 500, decay .02 on the 1 x 1 layers only"""
    g = [dict(params=list(n.body.parameters()), lr0=px.LR, warm=px.WARM, weight_decay=px.WD)]
    if hasattr(n, 'addon'):
        A, wide = n.addon, {}; [wide.setdefault(b.w, []).extend([b.a.weight, b.b.weight]) for b in A.modules() if isinstance(b, Block)]; wide[A.w1] += [A.p.weight, A.o.weight]
        if A.w2: wide[A.w2] += [A.dn.weight, A.up.weight]
        have = {id(p) for q in wide.values() for p in q}; g += [dict(params=q, lr0=.192 / w, warm=500, weight_decay=.02, betas=(.9, .98)) for w, q in wide.items()] + [dict(params=[p for p in A.parameters() if id(p) not in have], lr0=1e-3, warm=500, weight_decay=0., betas=(.9, .98))]
    return torch.optim.AdamW(g, lr=px.LR)
# ---------------------------------------------------------------- training: ftr.py's loop and loss, with my slots and weights
def weights(a, y):
    """px weights of the two halves of the loss. My arms: a public crop counts for the ones it stands for, and each painted crop's ink px weigh at most their share of today's painted ink"""
    ink, bl = (y == 1).float(), (y == 0).float()
    if ARMS[a][0] is not None: p, q = LAY['pub'], LAY['pub'] + LAY['NL']; f = LAY['base'] / 2 / p; c = INKPX * LAY['base'] / 32 / LAY['NL']; ink = torch.cat([f * ink[:p], ink[p:q] * c / ink[p:q].sum((1, 2), keepdim=True).clamp(min=c), ink[q:]]); bl = torch.cat([f * bl[:p], bl[p:]])
    return ink, bl
def loss_of(u, y, a, px, more=False):
    ink, bl = weights(a, y); hit = (y == 1).float(); l = F.binary_cross_entropy_with_logits(u, hit * (1 - px.SMOOTH) + (1 - hit) * px.SMOOTH, reduction='none'); t = .5 * (l * ink).sum() / ink.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1)
    if not more: return t
    p = LAY['base'] // 2 if ARMS[a][0] is None else LAY['pub']; l = l.detach(); m = lambda l, w: float((l * w).sum() / w.sum().clamp(min=1)); return t, dict(public_ink=m(l[:p], hit[:p]), painted_ink=m(l[p:], hit[p:]), bare=m(l, bl))
def fit(z, start, K, outd, arms, px, reader, DEV, logs=None, minutes=None, cs=8, look=40):
    """z.batch(None) -> all crops of a step; reader() -> a fresh copy of the start. Arms leave in LEAVE's order when the time won't do"""
    N_, O, tail, curve, same, diff, gone = {}, {}, {a: [] for a in arms}, {a: [] for a in arms}, [0, 0, 0], [], {}; t0 = time.time(); mark = (0, t0); arms = list(arms); sync = lambda: DEV == 'cuda' and torch.cuda.synchronize()
    for a in arms: n = grow(reader(), ARMS[a][1], start).to(DEV); [p.requires_grad_(False) for p in n.stem.parameters()]; N_[a] = n; O[a] = optim(n, px)
    ref = reader().to(DEV).eval(); stem = ref.stem; print({a: size(N_[a]) for a in arms}, flush=True)
    for k in range(K):
        X, Y = z.batch(None)
        if logs and k < min(T.LOGN, len(logs)): b = LAY['base']; c, d = T.against(logs[k], X[:b], Y[:b]); same[c] += 1; c == 2 and diff.append(dict(k=k, **d)); same[2] <= T.ALLOW or stop(f"BASE is not today's recipe: {same[2]} batches differ from the pod's log")
        x, y = (torch.from_numpy(q).pin_memory().to(DEV, non_blocking=True) if DEV == 'cuda' else torch.from_numpy(q).to(DEV) for q in (X, Y))
        if k == 0:                                                                                          # control 1: every arm is the untouched PUB reader before its first step
            with torch.no_grad(): r0 = out(ref, x[:2]); [torch.equal(r0, out(N_[a].eval(), x[:2])) or stop(f'{a} does not start as PUB') for a in arms]; print('every arm starts exactly as the untouched reader', flush=True)
            [N_[a].train() for a in arms]
        with torch.no_grad(): H = torch.cat([stem(x[j:j + cs, None]) for j in range(0, len(x), cs)])
        cos = .5 * (1 + math.cos(math.pi * k / K)); note = k % 50 == 49 or k == K - 1
        for a in list(arms):
            j = slots(a, k)
            for g in O[a].param_groups: g['lr'] = g['lr0'] * (min(1, (k + 1) / g['warm']) * cos + .01)
            try: l = loss_of(out(N_[a], x[j], H[j]), y[j], a, px, note); l, more = l if note else (l, None); O[a].zero_grad(set_to_none=True); l.backward(); ARMS[a][1] and torch.nn.utils.clip_grad_norm_(N_[a].addon.parameters(), 1.); O[a].step()
            except torch.OutOfMemoryError:
                l = more = None; a in LEAVE or stop(f'{a} does not fit this card'); gone[a] = f'too big for this card at step {k + 1}'; arms.remove(a); del N_[a], O[a]; torch.cuda.empty_cache(); print('ARM LEAVES:', a, gone[a], flush=True); continue
            if k >= int(.9 * K): tail[a].append(l.detach())
            if note: curve[a].append(dict(k=k + 1, loss=float(l.detach()), **more))
        for a in [a for a in arms if note and not math.isfinite(curve[a][-1]['loss'])]: gone[a] = f'loss not finite at step {k + 1}'; arms.remove(a); print('ARM LOST:', a, gone[a], flush=True)
        if note or (k < 6 * look and k % look == look - 1):
            sync(); t = time.time(); sec = (t - mark[1]) / (k + 1 - mark[0]); mark = (k + 1, t); need, left = sec * (K - k - 1) / 60, (minutes or 1e9) - (t - t0) / 60; go = [a for a in LEAVE if a in arms]
            if k == 2 * look - 1 and need > 1.6 * left and os.environ.get('KILL_STRICT'): print(f'SLOW HOST: {sec:.2f} s a step, {need:.0f} minutes needed, {left:.0f} left', flush=True); sys.exit(19)
            if need > left and go and k >= 2 * look - 1: gone[go[0]] = f'too slow at step {k + 1}: {need:.1f} minutes needed, {left:.1f} left'; arms.remove(go[0]); print('ARM LEAVES:', go[0], gone[go[0]], flush=True)
            if k < 6 * look or k % 500 == 499 or k == K - 1: print(f'start {start} step {k + 1}: {sec:.3f} s a step, {need:.0f} min to go; BASE against the pod log (equal, near, OTHER) {same}', {a: round(curve[a][-1]['loss'], 3) for a in arms if curve[a]}, f'{torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if DEV == 'cuda' else '', flush=True)
    for a in arms:
        f = f'{outd}/{a}_p{start}'; sd = {q: v.cpu().half() if ARMS[a][1] == 'H' and q.startswith('addon.') else v.cpu() for q, v in N_[a].state_dict().items()}; torch.save(sd, f + '.pt')
        json.dump(dict(arm=a, start=start, K=K, device=DEV, size=size(N_[a]), loss=float(torch.stack(tail[a]).mean()), curve=curve[a], match=same, differing=diff, letters=None if a == 'BASE' else dict(shown=LAY['NL'] * K, different=POOLS[ARMS[a][0]] or LAY['NL'] * K), left_out=gone, weights=W.md5f(f + '.pt'), code=W.md5f(MY), torch=torch.__version__, sec=time.time() - t0), open(f + '.json.tmp', 'w'), indent=1); os.replace(f + '.json.tmp', f + '.json')
    print('TRAIN DONE', start, f'{time.time() - t0:.0f} s', {a: round(float(torch.stack(tail[a]).mean()), 4) for a in arms}, 'left out', gone, flush=True); return N_
def pins(): [W.md5f(f) == m or stop(f'{os.path.basename(f)} is not {m[:8]}') for f, m in PINS.items()]; Q.pins()
sums = lambda X, Y: [float(X.astype(np.float64).sum()), float(np.abs(X).astype(np.float64).sum()), int((Y == 1).sum()), int((Y == 0).sum())]
def cmd_prep():
    W.md5f(W.BANK) == 'be916f654a262a4170886c9ea559813e' or stop('the bank'); o = []; W.pages(W.BANK, 'lab', 30000, lambda i, a: (o.append(np.packbits(a, axis=-1)), np.zeros(1))[1]); np.save(BANKF, np.concatenate(o)); print('KILL_BANK.npy', W.md5f(BANKF), np.load(BANKF, mmap_mode='r').shape)
    J = {}
    for s in STARTS: f = Feed(s); J[str(s)] = [sums(*f.at(k)) for k in (0, 1)]; del f
    json.dump(J, open(FIRST, 'w')); print('KILL_FIRST.json', W.md5f(FIRST), J)
def cmd_train(start, K, outd, *only):
    start, K = int(start), int(K); DEV = os.environ.get('DEV', 'cuda'); arms = [a for a in ARMS if not only or a in only]; os.makedirs(outd, exist_ok=True); start in STARTS or stop('start'); pins(); t0 = time.time()
    if any(os.path.exists(f'{outd}/{a}_p{start}.pt') for a in arms): stop('there already')
    feed = Feed(start); w = json.load(open(FIRST))[str(start)]
    for k in (0, 1): g = sums(*feed.at(k)); abs(g[0] - w[k][0]) <= 1e-3 * w[k][1] and all(abs(p - q) <= .002 * q for p, q in zip(g[2:], w[k][2:])) or stop(f"my letters are not the Mac's: batch {k}, {g} against {w[k]}")
    R2, px, a2, _ = Q.frozen(); z = Q.build('DVB4', start, px, a2, R2); print(f'built: {len(feed.use)} windows with bare spots, {sum(map(len, feed.pos))} spots on a 4 px grid, {len(feed.order)} outlines, each used {LAY["NL"] * K / len(feed.order):.1f} times where letters never repeat; {time.time() - t0:.0f} s', flush=True)
    z = R2.C.Ahead(Plus(z, feed), int(os.environ.get('HELP', '8')), K); log = Q.LOG('r3-dvb4', 'DVB4').replace('SEED', str(start)); m = os.environ.get('KILL_MINUTES'); os.path.exists(log) or stop("the DVB4 pod's log is missing")
    fit(z, start, K, outd, arms, px, lambda: Q.reader(start, px, a2, torch), DEV, json.load(open(log))['batches'], float(m) - (time.time() - t0) / 60 if m else None)
# ---------------------------------------------------------------- scores on half P4B: clear letters, and fresh painted ones on its far bare spots
def clear(side): Z = np.load(f'{LB}/fine/big/FM_clear{side}.npz'); w = Z['win'].astype(str); return dict(sd=Z['sd'], bad=Z['bad'], win=w, place=Z['place'].astype(str), seg=np.array([x.split('_')[1] for x in w]), i=np.arange(len(w)))
def readers(outd):
    R = f'{Q.F}/data/pod_out'; o = {(a, s): f'{outd}/{a}_p{s}.pt' for a in ARMS for s in STARTS if os.path.exists(f'{outd}/{a}_p{s}.pt')}; o |= {('PUB', s): f'{R}/{Q.PUB[s][0]}/out/T3__MB__0B__s{s}.pt' for s in STARTS} | {('DVB4 full', s): f'{R}/r3-dvb4-{s}/out/T3__DVB4__0B__s{s}.pt' for s in STARTS}
    for s in STARTS: d = f'{R}/p4-pubr-{s}/out'; q = [f'{d}/{x}' for x in (os.listdir(d) if os.path.isdir(d) else []) if x.endswith('.pt')]; len(q) == 1 and o.update({('PUBR full', s): q[0]})
    return o
def load(f, kind, px, a2, DEV): n = grow(px.build_net(a2.NETS['HS']), kind, 0); n.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); return n.to(DEV).eval()
STEP, LIM = .005, 20.; NB = int(round(2 * LIM / STEP)) + 1          # these three lines: lab redteam's two.py 670c620d, unchanged
def hist(p): p = np.clip(np.asarray(p, np.float64), 1e-12, 1 - 1e-12); return np.bincount(np.clip(np.rint((np.log(p) - np.log1p(-p) + LIM) / STEP), 0, NB - 1).astype(int), minlength=NB)
def share_(I, B): c = np.cumsum(I, -1); k = (c >= c[..., -1:] / 2).argmax(-1); b = np.cumsum(B, -1); up = np.take_along_axis(b, k[..., None], -1)[..., 0]; at = np.take_along_axis(B, k[..., None], -1)[..., 0]; return 1 - (up - at / 2) / b[..., -1]          # share of px in B above the value that halves the px in I
def measure(n, X, st, masks, DEV, bs=16, tally=()):
    """mean blurred chance of ink under each piece's mask, one pass a piece; and for each mask set in `tally` the px counts by map value"""
    o = np.full(len(X), np.nan); T_ = np.zeros((len(tally), NB), np.int64)
    for a in range(0, len(X), bs):
        with torch.no_grad(): u = out(n, torch.from_numpy((X[a:a + bs].astype(np.float32) - st[a:a + bs, 0, None, None, None]) / st[a:a + bs, 1, None, None, None]).to(DEV)).cpu().numpy()
        for j in range(len(u)):
            q = W.blur(W.sig(u[j])); o[a + j] = q[masks[a + j]].mean() if masks[a + j].any() else np.nan
            for z, m in zip(T_, tally): z += hist(q[m[a + j]])
    return (o, *T_) if tally else o
def planted(E, far):
    """fresh letters of my family on the far bare spots: outlines, cuts and looks no arm trained on, spots of the scored half"""
    b = np.load(BANKF, mmap_mode='r'); k = shuffled(len(b))[:KEPT][:len(E['i'])]; len(k) == len(E['i']) or stop('too few outlines kept back'); SD = []; X = np.empty_like(far)
    for i in range(len(far)): r = rng(893951, i); sd = outline(bits(b[k[i]]), r); SD.append(sd); X[i] = paint(*parts(far[i]), sd, family(r), r)
    return np.stack(SD), X
def complete(outd):
    """every arm at every start, unless its own start's record says it left; one K, one code, one kind of card; each weight file is the one its record names"""
    J = {(a, s): json.load(open(f'{outd}/{a}_p{s}.json')) for a in ARMS for s in STARTS if os.path.exists(f'{outd}/{a}_p{s}.json')}; J or stop('no trained reader here'); one = {k: {j[k] for j in J.values()} for k in ('K', 'code', 'device', 'torch')}; all(len(v) == 1 for v in one.values()) or stop(f'mixed trainings: {one}')
    for s in STARTS:
        mine = [J[a, s] for a in ARMS if (a, s) in J] or stop(f'start {s} is missing'); left = mine[0]['left_out']; miss = [a for a in ARMS if (a, s) not in J and a not in left]; miss and stop(f'start {s}: {miss} missing without a reason')
    for (a, s), j in J.items(): W.md5f(f'{outd}/{a}_p{s}.pt') == j['weights'] or stop(f'{a} {s}: other weights than its record names')
    K = one['K'].pop(); K == 6000 or os.environ.get('KILL_TESTING') or stop(f'K = {K}, not 6,000'); return dict(K=K, code=one['code'].pop(), left={s: J['D132', s]['left_out'] if ('D132', s) in J else None for s in STARTS})
def cmd_score(outd, go):
    J = complete(outd); need = ['KILL TEST MAY BE READ', W.md5f(f'{ME}/FILED_KILL_V2.md'), W.md5f(f'{ME}/FILED_KILL_V2_A1.md'), W.md5f(f'{ME}/FILED_KILL_V2_A2.md'), W.md5f(f'{ME}/FILED_KILL_V2_A3.md'), W.md5f(MY), J['code']]; any(re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', l) and all(x in l for x in need) for l in open(go)) or stop(f"no single line of the judge's holds {need}"); pins(); os.path.exists(f'{outd}/SCORES.npz') and stop('scored already'); DEV = os.environ.get('DEV', 'mps'); R2, px, a2, _ = Q.frozen(); E = clear('A'); st = stats('A', E['win']); A = np.load(f'{LB}/fine/big/F_clearA.npy', mmap_mode='r'); host = set(np.load(HOSTS)['host'].astype(str)); set(E['win']) & host and stop('a scored window is one that an arm paints on')
    set(E['win']) & set(json.load(open(f"{KIT['B']}/STORES.json"))['stores']) and stop('a scored window is in the training kit'); all(Q.even(p) for p in E['place']) or stop('an odd place'); let, near, far = (np.array(A[:, j]) for j in (0, 1, 2)); SD, fp = planted(E, far); M = [(q <= 0) & W.MID & ~b for q, b in zip(E['sd'], E['bad'])]; RIM = [(q > 0) & (q <= 3) & W.MID & ~b for q, b in zip(E['sd'], E['bad'])]; MF = [(q <= 0) & W.MID for q in SD]; R = readers(outd); S = {}
    for (a, s), f in R.items():
        m = load(f, ARMS[a][1] if a in ARMS else None, px, a2, DEV)
        c = f'{a}|{s}|'; S[c + 'letter'], S[c + 'h_ink'], S[c + 'h_rim'] = measure(m, let, st, M, DEV, tally=(M, RIM)); S[c + 'near'], S[c + 'h_near'] = measure(m, near, st, M, DEV, tally=(M,)); S[c + 'paint'], S[c + 'far'] = (measure(m, x, st, MF, DEV) for x in (fp, far))
        print('scored', a, s, W.clock(), flush=True); del m
    np.savez(f'{outd}/SCORES.tmp.npz', **S, place=E['place'], seg=E['seg'], win=E['win'], px=np.array([m.sum() for m in M]), pxf=np.array([m.sum() for m in MF])); os.replace(f'{outd}/SCORES.tmp.npz', f'{outd}/SCORES.npz')
# ---------------------------------------------------------------- words
RUNGS = (('S132', 'BASE', 'the new feed'), ('D132', 'S132', 'door and 10 M weights'), ('H132', 'D132', '100+ M weights'), ('D8', 'D1', '8x more letters, new reader'), ('S132', 'S1', "132x more letters, today's reader"))
def table(Z, ink, bare, px_, title, arms, say=print, seed=893960, B=2000):
    """AUC per arm and start, and the redraws of places and of whole segments"""
    f = Z[px_] >= 50; w = W.even(Z['place'], f); D = W.draws(Z['place'], Z['seg'], B=B, seed=seed, f=f); V, R = {}, {}; say(f'\n{title}: {int(f.sum())} pieces, {len(set(Z["place"][f]))} places, {len(set(Z["seg"][f]))} segments; how often ink beats bare papyrus (chance .500)')
    for a in arms: x = [(Z[f'{a}|{s}|{ink}'], Z[f'{a}|{s}|{bare}']) for s in STARTS]; V[a] = np.array([W.auc(p, q, w, w, Z['win']) for p, q in x]); R[a] = [np.mean([W.boot_auc(p, q, d, Z['win']) for p, q in x], 0) for d in D]; say(f'   {a:10s} {V[a].mean():.4f}   starts {np.round(V[a], 4).tolist()}')
    return V, R, (len(set(Z['place'][f])), len(set(Z['seg'][f])))
def pooled(V, arms): M = np.array([V[a] for a in arms]); e = M - M.mean(1, keepdims=True) - M.mean(0) + M.mean(); return 2 * float((e ** 2).sum() / ((len(arms) - 1) * (M.shape[1] - 1)))          # variance of a difference of two arms from start to start
def gap(V, R, a, b, s2, arms, units, share=1):
    """a minus b, mean of the starts, and its half width: the larger error of places and whole segments, the starts' own added, degrees of freedom by Welch-Satterthwaite (lab redteam's ROUND5_INTERVAL.md); 95 % shared by `share` gaps. units = (places, segments)"""
    from scipy.stats import t; d = V[a] - V[b]; e = [float(np.var(x - y, ddof=1)) * k for x, y, k in zip(R[a], R[b], (1, units[1] / (units[1] - 1)))]; E, dE = (e[1], units[1] - 1) if e[1] > e[0] else (e[0], units[0] - 1); v = max(s2, float(d.var(ddof=1))) / len(d); df = (E + v) ** 2 / (E ** 2 / dE + v ** 2 / ((len(arms) - 1) * (len(d) - 1))); return float(d.mean()), float(t.ppf(1 - .025 / share, df)) * float(np.sqrt(E + v))
rung = lambda q: 'HELPS' if q[0] - q[1] > 0 else 'HURTS' if q[0] + q[1] < 0 else 'NOT SHOWN'
def two_starts(Z, say=print, B=2000):
    """Amendment 3, point 5b: H132 trained at exactly two starts -> H132 - D132 with only those two starts for every reader: same table, pooled spread, interval and share of five"""
    global STARTS
    ss = tuple(s for s in STARTS if f'H132|{s}|letter' in Z)
    if len(ss) != 2: return None
    keep = STARTS
    try:
        STARTS = ss; arms = [a for a in ARMS if all(f'{a}|{s}|letter' in Z for s in ss)]
        if 'D132' not in arms: return None
        V, R, U = table(Z, 'letter', 'near', 'px', f'the same letters, starts {ss[0]} and {ss[1]} only', arms, say, B=B); return gap(V, R, 'H132', 'D132', pooled(V, arms), arms, U, len(RUNGS)), ss
    finally: STARTS = keep
def words(Z, say=print, B=2000):
    have = lambda a: all(f'{a}|{s}|letter' in Z for s in STARTS); arms = [a for a in ARMS if have(a)]; len(set(Z['place'])) >= 8 or stop('TOO FEW places'); out_ = {}
    if not {'BASE', 'D132'} <= set(arms): say('NOT TESTED: BASE or D132 is missing at a start'); return dict(A=(None, 'NOT TESTED'), B=(None, 'NOT TESTED'))
    VP, RP, UP = table(Z, 'paint', 'far', 'pxf', 'CONTROLS, fresh letters painted from my family on half P4B', arms, say, B=B); sp = pooled(VP, arms); c = {}
    for nm, a, b in (('A', 'S132', 'BASE'), ('B', 'D132', 'D1' if 'D1' in arms else 'D8')):
        if a in arms and b in arms: e = gap(VP, RP, a, b, sp, arms, UP); c[nm] = e[0] - e[1] > 0; say('   control ' + W.ln(f'for word {nm}: {a} - {b}', e) + ('   PASS' if c[nm] else '   FAIL'))
    V, R, U = table(Z, 'letter', 'near', 'px', 'REAL clear letters of half P4B', arms + [a for a in ('PUB', 'DVB4 full', 'PUBR full') if have(a)], say, B=B); s2 = pooled(V, arms)
    for nm, a, b, hi, lo in (('A', 'D132', 'BASE', "THE NEW SYSTEM BEATS TODAY'S ON REAL INK", 'KILLED AT THIS LENGTH'), ('B', 'D132', 'D8', 'MORE NEW LETTERS STILL HELP BEYOND 8x ON REAL INK', 'FLAT BEYOND 8x AT THIS LENGTH')):
        if b not in arms: out_[nm] = (None, 'NOT TESTED'); continue
        e = gap(V, R, a, b, s2, arms, U, 2); w = 'NOT TESTED (its control failed)' if not c.get(nm) else hi if e[0] - e[1] > 0 else lo if e[0] + e[1] < .01 else 'NOT SETTLED, leaning up' if e[0] >= .02 else 'NOT SETTLED'; out_[nm] = (e, w); say('\n   ' + W.ln(f'{a} minus {b}, 97.5 % (A and B share 95 %)', e)); say(f'WORD {nm}: {w}')
        for t_, k in (('bare papyrus called ink', 'near'), ('ink called in the 3 px outside the outlines', 'rim')):
            if f'{a}|{STARTS[0]}|h_{k}' in Z: x, y = ([share_(Z[f'{c}|{s}|h_ink'], Z[f'{c}|{s}|h_{k}']) for s in STARTS] for c in (a, b)); say(f'      beside, at the cut that keeps half of the letters\' ink px, {t_}: {a} {np.mean(x):.3f} {np.round(x, 3).tolist()}, {b} {np.mean(y):.3f} {np.round(y, 3).tolist()}')
    say(f'\n   {len(RUNGS)} rungs share 95 %, trained or not (Amendment 3):'); two = two_starts(Z, say, B)
    for a, b, nm in RUNGS:
        if a in arms and b in arms: q = gap(V, R, a, b, s2, arms, U, len(RUNGS)); v = rung(q); say('   ' + W.ln(f'{a} - {b}', q) + f'   {nm}: {v}'); out_[a, b] = (q, v)
        elif (a, b) == ('H132', 'D132') and two: q, ss = two; v = rung(q) + f', TWO STARTS ({ss[0]} and {ss[1]})'; say('   ' + W.ln(f'{a} - {b}', q) + f'   {nm}: {v}'); out_[a, b] = (q, v)
        else: say(f'   {a} - {b}: {nm}: NOT TRAINED'); out_[a, b] = (None, 'NOT TRAINED')
    if {'D1', 'S1', 'S132'} <= set(arms): say(f"   beside, no word: the new reader's climb minus today's {float((V['D132'] - V['D1'] - V['S132'] + V['S1']).mean()):+.4f}")
    if 'PUBR full' in V and 'DVB4 full' in V: say(f"   yardstick, full trainings: real letters minus today's paint {(V['PUBR full'].mean() - V['DVB4 full'].mean()):+.4f}")
    return out_
def cmd_read(outd): words(dict(np.load(f'{outd}/SCORES.npz'))); print('\nReport-only. Limits: the test page, section 6.', W.md5f(f'{outd}/SCORES.npz')[:8], W.md5f(MY)[:8])
# ---------------------------------------------------------------- self-checks. Small batches: one core, footprint under 1 GB, or it ends itself
def foot():
    """this process' largest memory footprint so far in MB, the memory gate's own measure on a Mac (mapped file pages that can be dropped do not count)"""
    import ctypes; b = (ctypes.c_uint64 * 40)(); ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, b); return b[2 + 28] / 1e6
def checks():
    ok, t0 = [], time.time()
    def say(t, c): ok.append(bool(c)); print('PASS' if c else 'FAIL', t, flush=True); foot() < 1000 or stop(f'over 1 GB: {foot():.0f} MB')
    def end(): print(f'{sum(ok)} of {len(ok)} PASS, {time.time() - t0:.0f} s, largest footprint {foot():.0f} MB, with mapped scan pages {W.mb():.0f} MB'); sys.exit(0 if all(ok) else 1)
    return say, end
def cmd_test_loop():
    """the loop, the files, the lock: tiny batches and a tiny big reader"""
    global LAY; full = dict(LAY); say, end = checks(); pins(); f = Feed(511); R2, px, a2, _ = Q.frozen(); rd = lambda: Q.reader(511, px, a2, torch); n = rd().eval(); LAY = dict(base=4, pub=2, NL=1, NT=1); x = torch.from_numpy(f.at(1)[0][:1, :, 32:96, 32:96].copy())
    keep = dict(NET); NET.update(D=lambda: Reader(16, 1), H=lambda: Reader(16, 1, 32, 1, 8)); fd = 'TMP'; os.makedirs(fd, exist_ok=True)
    class Fake:                                                                                              # the painter lab's four crops from my own, so the loop runs without its 12 GB stream
        k = 0
        def batch(s, _): A, C = (q[..., 40:88, 40:88] for q in f.at(100 + s.k)); s.k += 1; return np.concatenate([A[[0, 1, 2, 3]], A]), np.concatenate([C[[0, 1, 2, 3]], C])          # 48 px crops: a seventh of the memory
    M = fit(Fake(), 511, 2, fd, list(ARMS), px, rd, 'cpu', cs=1); say('the loop runs, saves and moves every arm', all(os.path.exists(f'{fd}/{a}_p511.pt') for a in ARMS) and all(not torch.equal(p, q) for a in ARMS for p, q in zip(M[a].body.parameters(), n.body.parameters()) if p.dim() == 4)); say('the 3D front part stays frozen', all(torch.equal(p, q) for a in ARMS for p, q in zip(M[a].stem.state_dict().values(), n.stem.state_dict().values())))
    with torch.no_grad(): m2, m1 = load(f'{fd}/D132_p511.pt', 'D', px, a2, 'cpu'), load(f'{fd}/H132_p511.pt', 'H', px, a2, 'cpu'); say('saved readers read the same (the biggest within .001)', torch.equal(out(m2, x), out(M['D132'].eval(), x)) and float((out(m1, x) - out(M['H132'].eval(), x)).abs().max()) < 1e-3)
    os.environ['KILL_TESTING'] = '1'
    for s in (512, 513):
        for a in ARMS: j = json.load(open(f'{fd}/{a}_p511.json')); j['start'] = s; json.dump(j, open(f'{fd}/{a}_p{s}.json', 'w')); os.path.exists(f'{fd}/{a}_p{s}.pt') or os.link(f'{fd}/{a}_p511.pt', f'{fd}/{a}_p{s}.pt')
    def refused(fn):
        try: fn(); return False
        except SystemExit: return True
    whole = complete(fd)['code'] == W.md5f(MY); g = f'{fd}/GO.txt'; need = ' '.join(['KILL TEST MAY BE READ', W.md5f(f'{ME}/FILED_KILL_V2.md'), W.md5f(f'{ME}/FILED_KILL_V2_A1.md'), W.md5f(f'{ME}/FILED_KILL_V2_A2.md'), W.md5f(MY)]); open(g, 'w').write('2026-12-22 03:00:00 [lab scale128] -> the judge: ' + need + '\n2026-12-22 03:00:01 [the judge] -> all: something else\n'); say("the lock wants ONE line of the judge's own with every md5", refused(lambda: cmd_score(fd, g)))
    j = json.load(open(f'{fd}/D8_p512.json')); json.dump(dict(j, K=9), open(f'{fd}/D8_p512.json', 'w')); a_ = refused(lambda: complete(fd)); json.dump(j, open(f'{fd}/D8_p512.json', 'w')); os.rename(f'{fd}/D8_p512.json', f'{fd}/x'); b_ = refused(lambda: complete(fd)); os.rename(f'{fd}/x', f'{fd}/D8_p512.json'); json.dump(dict(j, weights='0'), open(f'{fd}/D8_p512.json', 'w')); c_ = refused(lambda: complete(fd)); say('a whole set is accepted; another length, a missing arm or other weights are refused', whole and a_ and b_ and c_); [os.remove(f'{fd}/{x}') for x in os.listdir(fd)]
    say('the control\'s outlines are never trained on', not set(shuffled(30000)[:KEPT].tolist()) & set(f.order.tolist()) and len(f.order) == 29300)
    V = dict(a=np.array([.1, .2, .3]), b=np.zeros(3)); r = np.random.default_rng(1); R = dict(a=[r.normal(0, 1e-9, 999), r.normal(0, 1e-9, 999)], b=[np.zeros(999)] * 2); from scipy.stats import t as T_; g = gap(V, R, 'a', 'b', 0., range(2), (50, 8)); say("the interval is Student's own when only the starts vary, and round 5's when only segments do", abs(g[1] - T_.ppf(.975, 2) * .1 / 3 ** .5) < 1e-6 and abs(gap(dict(a=np.ones(3), b=np.zeros(3)), dict(a=[np.zeros(9), np.arange(9.)], b=[np.zeros(9)] * 2), 'a', 'b', 0., range(7), (50, 8), 2)[1] - T_.ppf(.9875, 7) * (7.5 * 8 / 7) ** .5) < 1e-6)
    del M, m1, m2; q = fit(Fake(), 511, 3, fd, ['BASE', 'S1'], px, rd, 'cpu', minutes=1e-6, cs=1, look=1); say('a slow machine loses S1, not BASE', os.path.exists(f'{fd}/BASE_p511.pt') and not os.path.exists(f'{fd}/S1_p511.pt') and 'S1' in json.load(open(f'{fd}/BASE_p511.json'))['left_out']); NET.update(keep); LAY = full; [os.remove(f'{fd}/{x}') for x in os.listdir(fd)]; end()
def cmd_test():
    global LAY; full = dict(LAY); t0 = time.time(); say, end = checks()
    pins(); f = Feed(511); print(f'     feed: {len(f.wins)} windows, {sum(map(len, f.pos))} bare spots on a 4 px grid, {time.time() - t0:.0f} s, footprint {foot():.0f} MB'); LAY = dict(base=32, pub=8, NL=6, NT=3); t = time.time(); X, Y = f.at(3); dt = (time.time() - t) / 18; X2, Y2 = f.at(3); say('a batch depends on the start and the step only', (X == X2).all() and (Y == Y2).all()); say('shapes and labels', X.shape == (27, 17, N, N) and set(np.unique(Y)) <= {0, 1, 255} and not (Y[6:9] == 1).any() and np.isfinite(X).all()); print(f'     {dt * 1000:.0f} ms of one core a letter, so {dt * 66:.2f} s a step'); e = np.abs(X[18:21] - X[24:27]).max(1); say('far from the ink the painted piece is its bare twin', all(e[j][Y[18 + j] == 0].max() < .15 for j in range(3))); LAY = full
    I = [[f.ids(p, k) for k in range(6000)] for p in range(3)]; u = [np.unique(np.array(i).ravel(), return_counts=True) for i in I]; say('997, 7,976 and 132,000 letters, each set used evenly, the small inside the large', [len(q[0]) for q in u] == [997, 7976, 132000] and all(q[1].max() - q[1].min() <= 1 for q in u) and u[1][0].max() == 7975); say('all 16 public crops are used equally', sorted(slots('D8', 0)[:8] + slots('D8', 1)[:8]) == list(range(16))); say('arms on different sets never share a painted crop', not set(slots('D1', 5)[8:]) & set(slots('D8', 5)[8:]) and slots('S132', 5) == slots('H132', 5) and max(slots('H132', 0)) == 32 + 3 * 26 - 1)
    # the measured look, by lab fine's own quantity: log amplitude of what a 2 px blur removes, painted over bare, by layer and by depth inside the stroke
    num = np.zeros((17, 2)); dep = np.zeros((5, 2)); br = np.zeros(17); npx = 0; depth = []; edges = (0, 2, 6, 13, 18, 99); r = rng(5)
    for q in range(240):
        P_, B, sd, _, _ = f.letter(20000 + q, ONE); a, fi, m = parts(B); P = parts(P_); core = sd <= -2; br += (P[0] - a)[core].sum(0); npx += core.sum(); num[:, 0] += (P[1][core] ** 2).sum(0); num[:, 1] += (fi[core] ** 2).sum(0); depth.append([((-sd > d) & (sd <= 0)).sum() for d in (0, 9, 18, 30)])
        for b in range(5): z = (-sd >= edges[b]) & (-sd < edges[b + 1]); dep[b] += (P[1][z][:, 8:13] ** 2).sum(), (fi[z][:, 8:13] ** 2).sum()
    lr = .5 * np.log(num[:, 0] / num[:, 1]); dl = .5 * np.log(dep[:, 0] / dep[:, 1]); br /= npx; d = np.array(depth).sum(0); print('     fine detail, layers 8-12, painted', np.round(lr[8:13], 3).tolist(), 'real', FINE[8:13], '\n     by depth 0-2, 2-6, 6-13, 13-18, 18+ px', np.round(dl, 3).tolist(), 'real .009 .024 .076 .141 .230\n     brightness, layers 6-12', np.round(br[6:13], 2).tolist(), 'real', BRIGHT[6:13], '\n     share of ink deeper than 9, 18, 30 px', np.round(d[1:] / d[0], 2).tolist(), 'real .72 .46 .18')
    say("the measured look has real ink's fine detail (.03), inward growth (.04), brightness (.7 grey) and stroke width (.06)", abs(lr[8:13].mean() - np.mean(FINE[8:13])) < .03 and np.abs(dl - (.009, .024, .076, .141, .230)).max() < .04 and np.abs(br - np.array(BRIGHT)).max() < .7 and np.abs(d[1:] / d[0] - (.72, .46, .18)).max() < .06)
    L = [family(rng(893902, 511, k)) for k in range(4000)]; print('     FAMILY, 5 / 50 / 95 %:', {k: np.round(np.percentile([q[k] for q in L], [5, 50, 95]), 2).tolist() for k in L[0]}); say('no two letters share a look', len({tuple(q.values()) for q in L}) == 4000); B0 = f.letter(1)[1].copy(); B0[:, :20] = 0; say('empty CT stays empty', not paint(*parts(B0), np.full((N, N), -30.), L[0], rng(1))[:, :20].any())
    # readers
    R2, px, a2, _ = Q.frozen(); rd = lambda: Q.reader(511, px, a2, torch); x = torch.from_numpy(X[:1]); n = rd().eval(); cnt = {}
    for kind in 'DH':
        b = rd().eval()
        with torch.device('meta'): b.addon = NET[kind]()                                                      # counted without being filled in: the full size starts as today's too, that is control 1 on the rented card
        cnt[kind] = size(b); g = optim(b, px).param_groups; say(f'{kind}, {cnt[kind]:,} weights: every weight sits in one learning-rate group {[(round(q["lr0"], 6), sum(p.numel() for p in q["params"])) for q in g]}', sum(len(q['params']) for q in g) == len(list(b.body.parameters())) + len(list(b.addon.parameters()))); del g
        b.addon = Reader(32, 1, 48, 1, 8) if kind == 'H' else Reader(32, 1)          # the same parts, small
        with torch.no_grad(): say(f"reader {kind} starts as today's, bit for bit", torch.equal(out(n, x), out(b, x)))
        nn.init.normal_(b.addon.o.weight, 0, .01); [p.requires_grad_(False) for p in b.body.parameters()]; [p.requires_grad_(False) for p in b.stem.parameters()]; b.addon(x).pow(2).mean().backward(); bad = [q for q, p in b.addon.named_parameters() if p.grad is None or not float(p.grad.abs().sum()) > 0]; say(f'every part of {kind} learns {bad}', not bad); del b
    say('10 M and 100+ M', 9e6 < cnt['D'] < 12e6 and cnt['H'] > 1e8)
    # loss
    y = torch.from_numpy(np.concatenate([Y[:6], Y[18:24], Y[6:9], Y[24:27], Y[:14]])[:32]); u = torch.randn(32, N, N, generator=torch.Generator().manual_seed(1)); ink, bl = T.weigh('DVB4', (y == 1).float(), (y == 0).float()); l = F.binary_cross_entropy_with_logits(u, ink * (1 - px.SMOOTH) + (1 - ink) * px.SMOOTH, reduction='none'); say("BASE's loss is ftr.py's", abs(float(.5 * (l * ink).sum() / ink.sum() + .5 * (l * bl).sum() / bl.sum()) - float(loss_of(u, y, 'BASE', px))) < 1e-6)
    y = torch.zeros(34, N, N, dtype=torch.uint8); y[:4, :60] = 1; y[8:30, :70] = 1; i, b = weights('D8', y); say('my painted ink together weighs what today\'s does, a public crop counts double', abs(float(i[8:30].sum()) - INKPX) < 1 and float(i[:4].sum()) == 2 * 4 * 60 * N and float(b[:8].sum()) == 2 * float((y[:8] == 0).sum()))
    # words on made-up scores, 80 places in 9 segments, spreads as on clear letters
    r = rng(9); pl = np.repeat(np.arange(80), 6).astype(str); sg = np.array([str(int(p) % 9) for p in pl]); wn = np.array([f'w{int(p) // 2}' for p in pl]); nobody = lambda *_: None
    def made(g, gp, sn=.03):
        Z = dict(place=pl, seg=sg, win=wn, px=np.full(480, 900), pxf=np.full(480, 900)); pe = r.normal(0, .5, 80)[pl.astype(int)]; e = {x: r.normal(size=480) + (pe if x in ('letter', 'near') else 0) for x in ('letter', 'near', 'paint', 'far')}
        for a in ARMS:
            for s in STARTS: q = r.normal(0, sn, 2); [Z.update({f'{a}|{s}|{x}': e[x] + .3 * r.normal(size=480) + ((.8 + g[a] + q[0]) if x == 'letter' else (.8 + gp[a] + q[1]) if x == 'paint' else 0)}) for x in e]
        return Z
    def tally(nm, g, gp, n=60):
        c = {}, {}
        for _ in range(n): w = words(made(g, gp), nobody, 300); [c[i].update({w[z][1]: c[i].get(w[z][1], 0) + 1}) for i, z in enumerate('AB')]
        print(f'     {nm}: word A', c[0], '| word B', c[1], flush=True); return c
    z0 = dict.fromkeys(ARMS, 0.); lad = dict(BASE=0, S1=.1, S132=.3, D1=.2, D8=.5, D132=.8, H132=.9); flat = dict(lad, D8=.5, D132=.5, H132=.5); A, B = "THE NEW SYSTEM BEATS TODAY'S ON REAL INK", 'MORE NEW LETTERS STILL HELP BEYOND 8x ON REAL INK'; a, b, c, d = tally('nothing helps real ink', z0, lad), tally('the climb stops at 8x', flat, lad), tally('everything helps', lad, lad), tally('nothing was learned', z0, z0)
    say('false BEATS at most 4 of 60, false CLIMB at most 4 of 60', a[0].get(A, 0) <= 4 and a[1].get(B, 0) <= 4 and b[1].get(B, 0) <= 4); say('a real gain and a real climb are seen (54 of 60)', c[0].get(A, 0) >= 54 and c[1].get(B, 0) >= 54); say('without its control there is no word', sum(v for q in d for k, v in q.items() if 'NOT TESTED' not in k) <= 6)
    I = np.zeros(NB, int); I[100:200] = 1; B_ = np.zeros(NB, int); B_[:300] = 1; say('the prints: share of bare px above the cut that halves the ink', abs(share_(I, B_) - 1 + 149.5 / 300) < 1e-9 and hist([.5]).argmax() == NB // 2); end()
if __name__ == '__main__': c, a = sys.argv[1], sys.argv[2:]; dict(prep=cmd_prep, test=cmd_test, testloop=cmd_test_loop, train=cmd_train, score=cmd_score, read=cmd_read)[c](*a)
