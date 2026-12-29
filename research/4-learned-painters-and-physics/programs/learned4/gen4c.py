"""lab learned4 gen4c.py = gen4b.py 54bf931f changed by code/mk4c.py only: the outline carries the switch's sign, and the painter starts from the exactly solved linear painter (lin.py). gen4b.py was (lab learned3's gen4.py 27dbc190, changed by code/mk.py only: saves every SAVE seconds and goes on by itself, crops read into memory once, TEACH=AB1 adds side A's letters, mode card, the wall clock in the speed test): L4, a painter that FILLS a stroke with new inked papyrus (a small diffusion model), learned from clear training letters and their bare spots only.
  It is shown a patch whose stroke (plus 6 px around) is replaced by noise, the papyrus around it untouched, the outline, and one switch: ink or bare. It learns to put back what was there. To paint: any bare spot, any outline, switch on ink, new noise = new ink that runs on from the fibres around it.
  THE TWIN: the same call with the switch on bare gives bare papyrus with the same seams, so 'filled or not' can't give the ink away.

Halves as in eye.py: HALF is the half that gets painted, the model learns from the other. EYE_DEV=mps only inside the GPU queue"""
import sys, os, time, math; av = sys.argv[1:]; sys.argv = ['x']; H3 = 'LABS/learned4'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, lin as LI; torch.set_num_threads(1); DEV = os.environ.get('EYE_DEV', 'cpu'); c = slice(16, 112); MU, SD, RIM = 110., 25., 6; W0 = tuple(int(v) for v in os.environ.get('L4W', '48,96,144').split(',')); BS, CROP = int(os.environ.get('L4BS', 16)), int(os.environ.get('L4CROP', 0))          # the rehearsal on the CPU sets these smaller
class Block(nn.Module):
    def __init__(s, a, b, t): super().__init__(); s.n1, s.c1, s.n2, s.c2 = nn.GroupNorm(8, a), nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.Conv2d(b, b, 3, padding=1); s.t = nn.Linear(t, 2 * b); s.k = nn.Conv2d(a, b, 1) if a != b else nn.Identity(); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, x, t): h = s.c1(F.silu(s.n1(x))); a, b = s.t(t)[:, :, None, None].chunk(2, 1); return s.k(x) + s.c2(F.silu(s.n2(h) * (1 + a) + b))
class Core(nn.Module):
    def __init__(s, w=W0, L=17, t=128):
        super().__init__(); s.te = nn.Sequential(nn.Linear(33, t), nn.SiLU(), nn.Linear(t, t), nn.SiLU()); s.i = nn.Conv2d(L + 2, w[0], 3, padding=1); s.a1, s.a2, s.d1 = Block(w[0], w[0], t), Block(w[0], w[0], t), nn.Conv2d(w[0], w[1], 2, 2); s.b1, s.b2, s.d2 = Block(w[1], w[1], t), Block(w[1], w[1], t), nn.Conv2d(w[1], w[2], 2, 2); s.m1, s.m2 = Block(w[2], w[2], t), Block(w[2], w[2], t); s.u2, s.b3 = nn.Conv2d(w[2], w[1], 1), Block(2 * w[1], w[1], t); s.u1, s.a3 = nn.Conv2d(w[1], w[0], 1), Block(2 * w[0], w[0], t); s.a4 = Block(w[0], w[0], t); s.o = nn.Sequential(nn.GroupNorm(8, w[0]), nn.SiLU(), nn.Conv2d(w[0], L, 3, padding=1)); nn.init.zeros_(s.o[-1].weight); nn.init.zeros_(s.o[-1].bias)
    def forward(s, x, R, K, ink, lam):
        """x noisy inside R, true outside; R region, K outline (n, H, W); ink (n,) 1 or 0; lam (n,) log signal-to-noise"""
        f = torch.exp(-math.log(1000.) * torch.arange(16, device=x.device) / 15) * 6; e = lam[:, None] / 4 * f; t = s.te(torch.cat([e.sin(), e.cos(), ink[:, None]], 1)); a = s.a2(s.a1(s.i(torch.cat([x, R[:, None], K[:, None]], 1)), t), t); b = s.b2(s.b1(s.d1(a), t), t); m = s.m2(s.m1(s.d2(b), t), t); up = lambda q: F.interpolate(q, scale_factor=2, mode='nearest'); h = s.b3(torch.cat([up(s.u2(m)), b], 1), t); h = s.a4(s.a3(torch.cat([up(s.u1(h)), a], 1), t), t); return s.o(h)
class Net(nn.Module):
    """Core plus the linear start. xin as before; the linear part wants its (5 x 5) surroundings noisy too, so px outside the region get a fixed noise Z of the right strength for it alone. W, b, Z, on are kept with the weights, so a painter's file holds all it needs; on = 0: no linear part"""
    def __init__(s, w=W0, L=17, t=128):
        super().__init__(); s.core = Core(w, L, t); s.register_buffer('Z', torch.randn((1, L, 96, 96), generator=torch.Generator().manual_seed(972213))); s.register_buffer('W', torch.zeros(2, 29, L, L, 5, 5)); s.register_buffer('b', torch.zeros(2, 29, L)); s.register_buffer('on', torch.zeros(1))
    def set(s, T): s.W.copy_(T['W']); s.b.copy_(T['b']); s.on.fill_(1.)
    def forward(s, x, R, K, ink, lam):
        a, q = (v[:, None, None, None] for v in al(lam)); xt = torch.where(R[:, None] > 0, x, a * x + q * s.Z[..., :x.shape[-2], :x.shape[-1]]); return s.core(x, R, K * (2 * ink[:, None, None] - 1), ink, lam) + s.on * LI.v(dict(W=s.W, b=s.b), xt, K, ink, lam)
al = lambda lam: (torch.sigmoid(lam).sqrt(), torch.sigmoid(-lam).sqrt()); LMAX, LMIN = 6., -8.
def region(sd): return (sd <= RIM).astype(np.float32), (sd <= 0).astype(np.float32)
def loss(M, x0, R, K, ink, g):
    n = len(x0); u = ((torch.arange(n, device=x0.device) + torch.rand(1, device=x0.device)) / n)[torch.randperm(n, device=x0.device)]; lam = LMAX + (LMIN - LMAX) * u; a, s = (v[:, None, None, None] for v in al(lam)); e = torch.randn_like(x0); xt = a * x0 + s * e; xin = torch.where(R[:, None] > 0, xt, x0); v = a * e - s * x0; p = M(xin, R, K, ink, lam); w = R[:, None]; return (((p - v) ** 2) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)) / x0.shape[1]
@torch.no_grad()
def fill(M, x, R, K, ink, seed, steps=30, guide=1.):
    """x (n, L, H, W) normal units, true papyrus. guide > 1 pushes further from bare towards ink"""
    dv = next(M.parameters()).device; x, R, K, ink = (v.to(dv) for v in (x, R, K, ink)); g = torch.Generator().manual_seed(int(seed)); z = torch.randn(x.shape, generator=g).to(x.device); lam = torch.linspace(LMAX, LMIN, steps + 1, device=x.device).flip(0); y = z
    for i in range(steps):
        l0, l1 = lam[i], lam[i + 1]; (a, s), (a1, s1) = al(l0), al(l1); xin = torch.where(R[:, None] > 0, y, x); L = l0.expand(len(x)); v = M(xin, R, K, ink, L)
        if guide != 1.: v0 = M(xin, R, K, 0 * ink, L); v = v0 + guide * (v - v0)
        x0 = a * y - s * v; e = s * y + a * v; y = a1 * x0 + s1 * e
    return torch.where(R[:, None] > 0, x0, x).cpu()
def train(get, n, steps, seed, bs=16, lr=1e-3, width=W0, hold=None, log=0, L=17, ck=None, piece=0, tab=None):
    """get(i, arm) -> (x normal units (L, H, W), sd (H, W)); arm 0 real letter, 1.. bare. hold = indices kept for the held-out loss. ck = file for a stopped training, piece = seconds (or, negative, steps) after which it saves itself and returns None; the next call goes on exactly there"""
    torch.manual_seed(seed); g = np.random.default_rng([919800, seed]); M = Net(width, L=L); tab and M.set(tab); M = M.to(DEV); E = {k: v.detach().clone() for k, v in M.state_dict().items()}; opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=.01); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1); H = []; t1 = 0; tr = np.setdiff1d(np.arange(n), hold if hold is not None else []); t0 = time.time()
    def batch(J, A, g):
        q = [get(i, a) for i, a in zip(J, A)]; x = np.stack([v[0] for v in q]); sd = np.stack([v[1] for v in q])
        if g is not None:
            if CROP and CROP < x.shape[-1]:          # rehearsal only: a smaller window round a px of the stroke
                w = []
                for q_ in sd: yy, xx = np.nonzero(q_ <= 0); k = int(g.integers(len(yy))); w.append([int(np.clip(v - g.integers(CROP), 0, sd.shape[-1] - CROP)) for v in (yy[k], xx[k])])
                x = np.stack([a[:, y0:y0 + CROP, x0:x0 + CROP] for a, (y0, x0) in zip(x, w)]); sd = np.stack([a[y0:y0 + CROP, x0:x0 + CROP] for a, (y0, x0) in zip(sd, w)])
            if g.random() < .5: x, sd = x[..., ::-1], sd[..., ::-1]
            if g.random() < .5: x, sd = x[..., ::-1, :], sd[..., ::-1, :]
        R, K = region(sd); f = lambda v: torch.from_numpy(np.ascontiguousarray(v)).float().to(DEV); return f(x), f(R), f(K), torch.tensor([1. if a == 0 else 0. for a in A], device=DEV)
    mps = DEV == 'mps'; save = float(os.environ.get('SAVE', 0)); ts = time.time()
    if ck and os.path.exists(ck):
        q = torch.load(ck, map_location='cpu', weights_only=False); assert (q['steps'], q['seed'], q['tr']) == (steps, seed, len(tr)), 'another training'; M.load_state_dict(q['M']); [E[k].copy_(v.to(DEV)) for k, v in q['E'].items()]; opt.load_state_dict(q['opt']); sch.load_state_dict(q['sch']); g.bit_generator.state = q['g']; torch.set_rng_state(q['rng']); mps and torch.mps.set_rng_state(q['mrng']); H = [v.to(DEV) for v in q['H']]; t1 = q['t']; print(f'   goes on at step {t1}', flush=True)
    EL, ML = [E[k] for k in E], [v for v in M.state_dict().values()]; assert all(v.is_floating_point() for v in ML)
    for t in range(t1, steps):
        # bare = the two FAR spots only: near spots hold some ink at their edges (the checker 04:49)
        J = g.choice(tr, bs, len(tr) < bs); A = [0 if k % 2 else int(g.integers(2, 4)) for k in range(bs)]; l = loss(M, *batch(J, A, g), g).mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); H.append(l.detach()); d = min(.999, (1 + t) / (10 + t))
        with torch.no_grad(): torch._foreach_mul_(EL, d); torch._foreach_add_(EL, ML, alpha=1 - d)
        if t + 1 == t1 + 100 and t1 == 0 and os.environ.get('MAXMIN'):          # too slow for its GPU turn: stop at once instead of being cut off
            float(H[-1]); q = (time.time() - t0) / 100 * steps / 60; print(f'   speed: {q:.1f} minutes for all {steps} steps', flush=True); q > float(os.environ['MAXMIN']) and sys.exit(5)
        if log and (t + 1) % log == 0:
            o = ''
            if hold is not None:
                m = {k: v.clone() for k, v in M.state_dict().items()}; M.load_state_dict(E); M.eval()
                with torch.no_grad(): r = [torch.manual_seed(5) and torch.stack([loss(M, *batch(hold[k:k + 16], [a] * len(hold[k:k + 16]), None)[:3], torch.full((len(hold[k:k + 16]),), s_, device=DEV), None).mean() for k in range(0, min(len(hold), 96), 16)]).mean().item() for a, s_ in ((0, 1.), (0, 0.), (2, 0.), (2, 1.))]
                M.load_state_dict(m); M.train(); ck and torch.save(dict(E={k: v.cpu() for k, v in E.items()}, held=r, t=t + 1), f'{ck[:-3]}_s{t + 1}.pt'); o = f' | held-out: real letters, switch ink {r[0]:.4f}, switch bare {r[1]:.4f}; bare spots, switch bare {r[2]:.4f}, switch ink {r[3]:.4f}'; torch.manual_seed(seed + t + 1)
            print(f'   step {t + 1}: loss {float(torch.stack(H[-log:]).mean()):.4f}{o} | {time.time() - t0:.0f} s', flush=True)
        if ck and t + 1 < steps and ((piece and (time.time() - t0 > piece if piece > 0 else t + 1 - t1 >= -piece)) or (save and ((t + 1) % 25 == 0) and time.time() - ts > save)):
            float(H[-1]); torch.save(dict(steps=steps, seed=seed, tr=len(tr), M=M.state_dict(), E=E, opt=opt.state_dict(), sch=sch.state_dict(), g=g.bit_generator.state, rng=torch.get_rng_state(), mrng=torch.mps.get_rng_state() if mps else None, H=[v.cpu() for v in H[-max(log, 1):]], t=t + 1), ck + '.new'); os.replace(ck + '.new', ck); print(f'   saved at step {t + 1}, {time.time() - t0:.0f} s', flush=True); ts = time.time()
            if piece and (time.time() - t0 > piece if piece > 0 else t + 1 - t1 >= -piece): return None
    M.load_state_dict(E); return M.eval()
def data(side, half):
    from base import Side; S = Side(side); A = np.load(S.fn, mmap_mode='r'); tr = np.arange(S.n) if half == 'all' else np.flatnonzero(~S.fit if half == '0' else S.fit); return S, A, tr, lambda i, a: ((A[tr[i], a][:, c, c].astype(np.float32) - MU) / SD, S.sd[tr[i]][c, c].astype(np.float32))
def store(side, half):
    """the teaching crops in memory (letter and the two far spots): half 'half' of side's places as in data(); TEACH=AB1 adds all of side A. -> places, get"""
    from base import Side; P = [(side, half)] + ([('A', 'all')] if os.environ.get('TEACH') == 'AB1' else []); Q = [data(q, h)[:3] for q, h in P]; X = np.empty((sum(len(t) for _, _, t in Q), 3, 17, 96, 96), np.uint8); D = np.empty((len(X), 96, 96), np.float32); pl, k = [], 0
    for (q, h), (S, A, tr) in zip(P, Q):
        for i in tr: X[k] = A[i][[0, 2, 3]][:, :, c, c]; D[k] = S.sd[i][c, c]; pl.append(f'{q}{S.place[i]}' if q != side else str(S.place[i])); k += 1
    return np.array(pl), X, D, lambda i, a: ((X[i, max(a - 1, 0)].astype(np.float32) - MU) / SD, D[i])
def fit(side, half, seed, steps):
    pl, X_, D_, get = store(side, half); own = np.array([not (p[0] == 'A' and os.environ.get('TEACH') == 'AB1') for p in pl]); tr = np.arange(len(pl)); u = np.unique(pl[own]); hp = set(np.random.default_rng([919900, ord(side)]).permutation(u)[:max(len(u) // 8, 2)]); hold = np.flatnonzero([p in hp for p in pl]); T = np.setdiff1d(tr, hold); tab = LI.tables([get(i, 0) for i in T], [get(i, 2 + int(i) % 2) for i in T], 2, 4); print(len(T), 'letters in the linear start', flush=True); M = train(get, len(tr), int(steps), int(seed), bs=BS, hold=hold, log=max(int(steps) // 10, 1), ck=f'{H3}/big/G4C_{side}_{half}_{seed}.ck', piece=float(os.environ.get('PIECE', 0)), tab=tab)
    if M is None: sys.exit(7)
    choose(side, half, seed); print(side, half, seed, len(tr), 'letters,', len(hold), 'held out', flush=True)
def paint(side, half, seed, n, guide=1.):
    """held-out letters' near bare spots, filled with ink and, with the same noise, with bare papyrus"""
    from base import Side; S = Side(side); A = np.load(S.fn, mmap_mode='r'); te = np.flatnonzero(S.fit if half == '0' else ~S.fit)[:int(n)]; M = Net().to(DEV); M.load_state_dict(torch.load(f'{H3}/big/G4C_{side}_{half}_{seed}.pt')); M.eval(); O = {1.: [], 0.: []}; f = lambda v: torch.from_numpy(np.stack(v)).float().to(DEV)
    for k in range(0, len(te), 16):
        J = te[k:k + 16]; x = f([(A[i, 1][:, c, c].astype(np.float32) - MU) / SD for i in J]); q = [region(S.sd[i][c, c]) for i in J]; R, K = f([v[0] for v in q]), f([v[1] for v in q])
        for s in O: y = fill(M, x, R, K, torch.full((len(J),), s, device=DEV), 920000 + k, guide=float(guide)); O[s].append(np.clip(np.rint(y.cpu().numpy() * SD + MU), 1, 255).astype(np.uint8))
    np.savez(f'{H3}/big/G4PC_{side}_{half}_{seed}.npz', idx=te, ink=np.concatenate(O[1.]), bare=np.concatenate(O[0.])); print('painted', len(te))
def test(steps=160):
    """made-up world, 5 layers, 32 px: papyrus = blurred grain; planted ink = the grain's NEGATIVE skew (dark specks), invisible to strength and averages. Does the filled ink carry it, and does the bare twin not?"""
    import cv2; g = np.random.default_rng(1); m = np.full((32, 32), 9., np.float32); m[8:24, 8:24] = -3; D = {}
    def spot(sg): x = np.stack([cv2.GaussianBlur(g.standard_normal((32, 32)).astype(np.float32), (0, 0), 1.2) for _ in range(5)]); x /= x.std(); return x + sg * .35 * (x * x - 1)
    def get(i, a):
        if (i, a) not in D: x = spot(1.); D[i, a] = np.where(m <= 0, spot(-1.), x) if a == 0 else x
        return D[i, a], m
    M = train(get, 200, steps, 0, bs=16, lr=2e-3, width=(24, 32, 32), log=steps // 2, L=5); B = torch.from_numpy(np.stack([spot(1.) for _ in range(48)])).float(); R, K = (torch.from_numpy(np.broadcast_to(v, (48, 32, 32)).copy()) for v in region(m)); Y = {s: fill(M, B, R, K, torch.full((48,), s), 7, steps=20) for s in (1., 0.)}; k = lambda y: [float(((v[:, 9:23, 9:23] - v[:, 9:23, 9:23].mean()) ** 3).mean() / v[:, 9:23, 9:23].var() ** 1.5) for v in y]; a, b = np.array(k(Y[1.])), np.array(k(Y[0.])); out = (R[:, None] == 0).expand_as(B); r = [(f'skew: ink fill {a.mean():+.2f}, bare fill {b.mean():+.2f}; true ink about -1, true bare about +1; told apart in {(a[:, None] < b[None]).mean():.2f} of pairs (bar .90)', (a[:, None] < b[None]).mean() > .9), ('papyrus outside the region is untouched', torch.equal(Y[1.][out], B[out])), ('another number, another ink', not torch.equal(fill(M, B[:2], R[:2], K[:2], torch.ones(2), 8, steps=4), fill(M, B[:2], R[:2], K[:2], torch.ones(2), 9, steps=4)))]
    f = f'{H3}/big/G4C_test.ck'; os.path.exists(f) and os.remove(f); kw = dict(bs=8, width=(16, 16, 16), hold=np.arange(16), log=4, L=5); a = train(get, 60, 12, 3, **kw); b = train(get, 60, 12, 3, ck=f, piece=-5, **kw); n = 1
    while b is None: b = train(get, 60, 12, 3, ck=f, piece=-5, **kw); n += 1
    d = max(float((x - y).abs().max()) for x, y in zip(a.state_dict().values(), b.state_dict().values())); r.append((f'a training stopped and taken up again ({n} pieces) ends with the same weights: largest difference {d:.1e} (bar 0 on the CPU, 1e-4 on the card)', d <= (1e-4 if DEV == 'mps' else 0) and n == 3))
    for n, q in r: print('PASS' if q else 'FAIL', n, flush=True)
def speed(n=60):
    """the real network on the real crops: seconds a step after 20 steps of warming up, nothing kept"""
    pl, X_, D_, get = store('B', '0'); n = int(n); t = []; os.environ.pop('MAXMIN', None)
    for k in (20, 20 + n): a = time.time(); train(get, len(pl), k, 0); t.append(time.time() - a)
    print(f'SPEED {len(pl)} letters in memory; {(t[1] - t[0]) / n:.3f} s a step; 8000 steps = {(t[1] - t[0]) / n * 8000 / 60:.0f} minutes', flush=True)
def choose(side, half, seed):
    """the test page amendment, point 2: the kept state with the lowest held-out loss (real letters switch ink + bare spots switch bare) becomes the painter; the last one lies beside it as _last"""
    import glob; f = f'{H3}/big/G4C_{side}_{half}_{seed}'; L = sorted((torch.load(p, weights_only=False) for p in glob.glob(f + '_s*.pt')), key=lambda q: q['t']); len(L) >= 5 or sys.exit('too few states'); v = [q['held'][0] + q['held'][2] for q in L]; k = int(np.argmin(v)); [print(f"   step {q['t']}: real, switch ink {q['held'][0]:.4f}, switch bare {q['held'][1]:.4f}; bare, switch bare {q['held'][2]:.4f}, switch ink {q['held'][3]:.4f}; sum {x:.4f}{' <- used' if j == k else ''}") for j, (q, x) in enumerate(zip(L, v))]; torch.save(L[-1]['E'], f + '_last.pt'); torch.save(L[k]['E'], f + '.pt')
def card():
    """the one short turn on the card: the self-test, then the speed"""
    a = time.time(); test(int(os.environ.get('TSTEPS', 1200))); print(f'self-test {time.time() - a:.0f} s', flush=True); speed(); print(f'card turn {time.time() - a:.0f} s', flush=True)
def clock():
    M = Net().to(DEV); print(f'{sum(p.numel() for p in M.parameters()) / 1e6:.2f} M numbers'); x = torch.randn(4, 17, 96, 96, device=DEV); R = torch.ones(4, 96, 96, device=DEV); t = time.process_time(); l = loss(M, x, R, R, torch.ones(4, device=DEV), None).mean(); l.backward(); a = time.process_time() - t; t = time.process_time(); fill(M, x[:1], R[:1], R[:1], torch.ones(1, device=DEV), 1, steps=3); print(f'CPU: {a / 4:.2f} s a patch to learn, {(time.process_time() - t) * 10:.1f} s a patch to paint in 30 steps')
if __name__ == '__main__': dict(test=lambda: test(*map(int, av[1:2])), fit=lambda: fit(*av[1:5]), paint=lambda: paint(*av[1:6]), time=clock, card=card, speed=lambda: speed(*av[1:2]))[av[0]]()
