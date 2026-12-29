"""lab learned4 diff.py: A PAINTER THAT IS PAID ONLY FOR THE DIFFERENCE between ink and bare papyrus. MINIATURE, one core, no reader. Asked by the lead 22 Dec 12:00:29. RULE FILED BEFORE ITS FIRST NUMBER, 22 Dec 12:0x.
WHY L4 DOESN'T LEARN INK: 'put back what was there' pays for papyrus in every px; one letter differs from the next about eighty times more than the common ink mark is strong (skeptic, 10:38).
Papyrus is FROZEN here: the exactly solved linear painter with its bare table. Difference D(x_t) = what has to be added to its answer where the stroke is ink. Three ways to D:
  LIN    the linear tables' own difference (what L4 has now)
  REG    the lead's way: a small network learns what is left, real stroke minus frozen papyrus minus LIN, in the stroke, all 17 layers together
  RATIO  a small network learns only to TELL ink from bare on noisy patches, seeing nothing but the px inside the outline; D is then its slope: v_ink = v_bare - (s / a) grad log(p_ink / p_bare). In theory this is exactly the difference sought (Bayes), and nothing in its goal pays for papyrus
  REG0, RATIO0  controls: the same with far bare spot 1 CALLED ink; must bring nothing
Letters: Paris 4, trial.p4(): 930 clear letters, 127 places; the 322 at a third of the places are only looked at (NEW). Of the 608 others, 100 at places of their own (VAL) set one number k per way (how strongly to add D, least squares); the rest teaches. None of the 276 letters of L4's reading takes part.
NUMBERS on NEW, mean of five noise levels, places redrawn: FIT = by how much D brings the frozen papyrus nearer to a real stroke, % of its loss, minus the same on bare spots. SIZE = spread of D as a share of the spread of v (L4 today: .032 at middle noise). AUC of RATIO = how often a new letter gets a higher mark than a bare spot of its window.
WORDS: a way 'LEARNS INK' if its FIT minus LIN's (both with their k) has its lower end above 0 AND its control's FIT holds 0; 'NO BETTER THAN LINEAR' if the upper end is below a quarter of LIN's FIT; else 'UNCLEAR'. SIZE alone never counts: a big difference that doesn't fit is noise.
"""
import sys, os, time, resource; AV = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
for v_ in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v_] = '1'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, trial as TR, lin as LI, gen4b as G; torch.set_num_threads(1); BIG = 'DISK/LAB_LEARNED4'; Q = 64; LEV = TR.LEV; MU, SD = G.MU, G.SD
def split():
    D = TR.p4(); pl = np.array([d[2] for d in D]); new = np.array([d[3] for d in D]); u = np.random.default_rng(972260).permutation(np.unique(pl[~new])); val, n = [], 0
    for p in u:
        if n >= 100: break
        val.append(p); n += int((pl == p).sum())
    v = np.isin(pl, val); return D, pl, np.flatnonzero(~new & ~v), np.flatnonzero(v), np.flatnonzero(new)
nz = lambda x: (np.asarray(x, np.float32) - MU) / SD
def tables():
    D, pl, tr, va, ne = split(); c = lambda A: ((nz(D[i][0][a]), D[i][1]) for i in tr for a in A); t = time.time()
    def mom(A): S = None; P = 425; S = np.zeros((P + 1, P + 1)); [S.__iadd__((lambda z: z.T @ z / len(z))(px(x, sd))) for x, sd in c(A)]; S /= S[-1, -1]; M = S[-1, :-1]; return M, S[:-1, :-1] - np.outer(M, M)
    def px(x, sd): k = np.argwhere(sd[2:-2, 2:-2] <= 0)[::4] + 2; return np.concatenate([x[:, k[:, 0] + y, k[:, 1] + u].T for y in range(-2, 3) for u in range(-2, 3)] + [np.ones((len(k), 1), np.float32)], 1).astype(np.float32)
    T = [LI.table(*mom(A), 2) for A in ((1, 2), (0,), (1,))]; np.savez(f'{BIG}/DIFF_T.npz', W=np.stack([q[0] for q in T]), b=np.stack([q[1] for q in T])); print('tables: bare, ink, far1 called ink;', len(tr), 'teach,', len(va), 'set k,', len(ne), f'only looked at; {time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
def T_(j): z = np.load(f'{BIG}/DIFF_T.npz'); return dict(W=torch.from_numpy(z['W'][[0, j]]), b=torch.from_numpy(z['b'][[0, j]]))
asz = lambda lam: (torch.sigmoid(lam).sqrt()[:, None, None, None], torch.sigmoid(-lam).sqrt()[:, None, None, None])
def lam_in(lam): f = torch.exp(-np.log(1000.) * torch.arange(8) / 7) * 6; e = lam[:, None] / 4 * f; return torch.cat([e.sin(), e.cos()], 1)
class Reg(nn.Module):
    """D beyond LIN; last layer starts at 0"""
    def __init__(s, w=40): super().__init__(); s.c = nn.ModuleList([nn.Conv2d(18, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.Conv2d(w, w, 3, padding=4, dilation=4)]); s.l = nn.Linear(16, 2 * w); s.o = nn.Conv2d(w, 17, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, x, K, lam): h = F.silu(s.c[0](torch.cat([x, K[:, None]], 1))); m, b = s.l(lam_in(lam))[:, :, None, None].chunk(2, 1); h = F.silu(s.c[1](h * (1 + m) + b)); return s.o(F.silu(s.c[2](h) + h))
class Ratio(nn.Module):
    """log(p_ink / p_bare) of a noisy patch from the px inside the outline only: summed marks and summed squares of learned filters, so the sum grows with the stroke's size as a likelihood does"""
    def __init__(s, w=32): super().__init__(); s.a, s.b, s.d = nn.Conv2d(18, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=2, dilation=2); s.q = nn.Conv2d(18, w, 5, padding=2); s.l = nn.Linear(16, 4 * w); s.o = nn.Conv2d(2 * w, 1, 1); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)
    def forward(s, x, K, lam): x = x * K[:, None]; z = torch.cat([x, K[:, None]], 1); m = s.l(lam_in(lam))[:, :, None, None]; m1, m2 = m.chunk(2, 1); h = F.silu(s.a(z)); h = F.silu(s.b(h) + h); h = torch.cat([F.silu(s.d(h) + h), s.q(z) ** 2 * .1], 1); return (s.o(h * (1 + m1) + m2 * .1)[:, 0] * K).sum((1, 2)) / 300.
def batch(D, J, g, n, arms):
    """n crops: arms = which stored crop plays (0 ink, 1 far1, 2 far2), one each"""
    X, K = [], []
    for j, a in zip(g.choice(J, n), arms):
        x, sd = D[j][0][a], D[j][1]; y, u = g.integers(0, 96 - Q + 1, 2); x, k = nz(x[:, y:y + Q, u:u + Q]), (sd[y:y + Q, u:u + Q] <= 0).astype(np.float32); f = g.integers(0, 8)
        if f & 1: x, k = x[:, ::-1], k[::-1]
        if f & 2: x, k = x[:, :, ::-1], k[:, ::-1]
        if f & 4: x, k = x.swapaxes(1, 2), k.T
        X.append(x.copy()); K.append(k.copy())
    return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(K))
def train(arm, steps=700):
    f = f'{BIG}/DIFF_{arm}.pt'; steps = int(steps); D, pl, tr, va, ne = split(); g = np.random.default_rng([972261, len(arm)]); torch.manual_seed(5); null = arm.endswith('0'); ink = 1 if null else 0; reg = arm.startswith('REG'); M = Reg() if reg else Ratio(); T = T_(1); opt = torch.optim.AdamW(M.parameters(), lr=2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=.15); s0 = 0; t = time.time(); H = []; ck = f + '.ck'; E = {k: v.detach().clone() for k, v in M.state_dict().items()}
    if os.path.exists(ck): z = torch.load(ck, weights_only=False); M.load_state_dict(z['M']); E = z['E']; opt.load_state_dict(z['o']); sch.load_state_dict(z['s']); s0 = z['i']; g.bit_generator.state = z['g']; torch.set_rng_state(z['r'])
    for i in range(s0, steps):
        n = 16 if reg else 24; lam = torch.rand(n) * 9 - 4.; a, s = asz(lam)
        if reg:
            x, K = batch(D, tr, g, n, [ink] * n); e = torch.randn_like(x); xt = a * x + s * e
            with torch.no_grad(): v0 = LI.v(T, xt, K, torch.zeros(n), lam); d0 = LI.v(T, xt, K, torch.ones(n), lam) - v0 if not null else 0.
            r = a * e - s * x - v0 - d0; w = K[:, None]; l = (((M(xt, K, lam) - r) ** 2 * w).sum((1, 2, 3)) / (w.sum((1, 2, 3)) * 17 + 1)).mean()
        else: y = torch.tensor([1., 0.] * (n // 2)); x, K = batch(D, tr, g, n, [ink if q else (2 if null else int(g.integers(1, 3))) for q in y]); l = F.binary_cross_entropy_with_logits(M(a * x + s * torch.randn_like(x), K, lam), y)
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); H.append(float(l)); q = min(.99, (i + 1) / (i + 10))
        with torch.no_grad(): [E[k].lerp_(v, 1 - q) for k, v in M.state_dict().items()]
        if (i + 1) % 100 == 0: print(f'{arm} step {i + 1}: goal {np.mean(H[-100:]):.4f} | {time.time() - t:.0f} s', flush=True); torch.save(dict(M=M.state_dict(), E=E, o=opt.state_dict(), s=sch.state_dict(), i=i + 1, g=g.bit_generator.state, r=torch.get_rng_state()), ck)
    torch.save(E, f); print(arm, 'done', f'{time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
WAYS = ['LIN', 'REG', 'RATIO', 'REG0', 'RATIO0']
def look(part=0, of=1):
    D, pl, tr, va, ne = split(); J = np.concatenate([va, ne[::2]])[int(part)::int(of)]; T, N = T_(1), {}; t = time.time()
    for w in WAYS[1:]: M = Reg() if w.startswith('REG') else Ratio(); M.load_state_dict(torch.load(f'{BIG}/DIFF_{w}.pt')); N[w] = M.eval()
    S, A = [], []          # products of (rest, D of each way) over the stroke's px; marks of the two RATIO nets
    for i in J:
        K = torch.from_numpy((D[i][1] <= 0).astype(np.float32))[None]; o, q = [], []
        for a_ in (0, 1, 2):
            x = torch.from_numpy(nz(D[i][0][a_]))[None]
            for k, l in enumerate(LEV):
                lam = torch.tensor([float(l)]); a, s = asz(lam); e = torch.randn(x.shape, generator=torch.Generator().manual_seed(972270 + 10 * int(i) + k)); xt = a * x + s * e
                with torch.no_grad(): v0 = LI.v(T, xt, K, torch.zeros(1), lam); d = LI.v(T, xt, K, torch.ones(1), lam) - v0; Z = [a * e - s * x - v0, d]
                for w in WAYS[1:]:
                    if w.startswith('REG'):
                        with torch.no_grad(): r = N[w](xt, K, lam); Z.append(r + d if w == 'REG' else r)
                    else: y = xt.clone().requires_grad_(True); m = N[w](y, K, lam); Z.append(-(s / a) * torch.autograd.grad(m.sum(), y)[0]); q.append(float(m))
                z = torch.cat([v.reshape(17, -1)[:, K[0].reshape(-1) > 0].reshape(1, -1) for v in Z] + [(a * e - s * x).reshape(17, -1)[:, K[0].reshape(-1) > 0].reshape(1, -1)]); o.append(((z @ z.T) / z.shape[1]).numpy())
        S.append(np.array(o).reshape(3, len(LEV), 7, 7)); A.append(np.array(q).reshape(3, len(LEV), 2))
    np.savez(f'{L4}/out/DIFF_{part}.npz', S=np.array(S), A=np.array(A), idx=J, place=pl[J], val=np.isin(J, va)); print('looked at', len(J), f'letters, {time.time() - t:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
def page():
    import glob; Z = [np.load(f) for f in sorted(glob.glob(f'{L4}/out/DIFF_[0-9].npz'))]; S, A, pl, val = (np.concatenate([z[k] for z in Z]) for k in ('S', 'A', 'place', 'val')); V = S[val]; S, A, pl = S[~val], A[~val], pl[~val]; u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(910800); I = [np.flatnonzero(ix == k) for k in range(len(u))]; R = [np.concatenate([I[k] for k in g.integers(0, len(u), len(u))]) for _ in range(2000)]; ci = lambda v: '%+.3f [%+.3f, %+.3f]' % (v.mean(), *np.quantile([v[w].mean() for w in R], (.025, .975))); hi = lambda v: np.quantile([v[w].mean() for w in R], (.025, .975)); P = S[:, 0, :, 0, 0].mean(); G_ = {}
    print(f'{len(S)} new letters on {len(u)} places; k set on {len(V)} letters at other places; loss of the frozen papyrus on ink {P:.3f}')
    fit = lambda Y, j, k: (2 * k * Y[..., 0, j] - k * k * Y[..., j, j])
    for j, w in enumerate(WAYS, 1):
        k = max(0., V[:, 0, :, 0, j].mean() / V[:, 0, :, j, j].mean()); f = fit(S, j, k); L, B = f[:, 0].mean(1) / P * 100, f[:, 1:].mean((1, 2)) / P * 100; G_[w] = L - B; sz = np.sqrt(S[:, 0, :, j, j].mean(0) / S[:, 0, :, 6, 6].mean(0)); f1 = fit(S, j, 1.)[:, 0].mean(1) / P * 100; print(f'{w:7s} k {k:.2f} | FIT on letters {ci(L)}, on bare spots {ci(B)}, LETTERS MINUS BARE {ci(L - B)} | as made (k = 1) on letters {ci(f1)} | SIZE by noise level {LEV}: ' + ' '.join(f'{v:.3f}' for v in sz))
    au = lambda a, b: float((a[:, None] > b[None]).mean()); [print(f'{n}: AUC new letter over bare spot by noise level ' + ' '.join(f'{au(A[:, 0, l, q], A[:, 1:, l, q].ravel()):.3f}' for l in range(len(LEV)))) for q, n in enumerate(('RATIO', 'RATIO0'))]
    for w in ('REG', 'RATIO'): d = G_[w] - G_['LIN']; lo, up = hi(d); l0, u0 = hi(G_[w + '0']); print('WORD', w, ':', 'LEARNS INK' if lo > 0 and l0 <= 0 <= u0 else 'NO BETTER THAN LINEAR' if up < G_['LIN'].mean() / 4 else 'UNCLEAR', '| minus LIN', ci(d), '| control', ci(G_[w + '0']))
def test():
    """a made-up world whose answer is known: bare = white noise, ink = white noise with 1.3 times the spread in layers 8-13. The slope of the TRUE log ratio must give the exact difference"""
    x = torch.randn(4, 17, 24, 24, generator=torch.Generator().manual_seed(1)); sc = torch.ones(17); sc[8:14] = 1.3; bad = 0
    for l in (3., 0., -2.):
        lam = torch.full((4,), l); a, s = asz(lam); e = torch.randn(x.shape, generator=torch.Generator().manual_seed(2)); xt = (a * x * sc[None, :, None, None] + s * e).requires_grad_(True); vb, vi = a ** 2 + s ** 2, a ** 2 * sc[None, :, None, None] ** 2 + s ** 2; lr = (.5 * xt ** 2 / vb - .5 * xt ** 2 / vi).sum(); D = -(s / a) * torch.autograd.grad(lr, xt)[0]; x_b, x_i = a * xt / vb, a * sc[None, :, None, None] ** 2 * xt / vi; true = ((a * xt - x_i) / s - (a * xt - x_b) / s); q = float((D - true).abs().max() / true.std()); bad += q > 1e-3; print('PASS' if q <= 1e-3 else 'FAIL', f'noise level {l:+.0f}: slope of the true log ratio = exact difference, largest gap {q:.1e}')
    for M in (Reg(), Ratio()): y = M(torch.randn(2, 17, 64, 64), torch.ones(2, 64, 64), torch.zeros(2)); print('PASS' if float(y.abs().max()) == 0 else 'FAIL', type(M).__name__, 'starts at 0', sum(p.numel() for p in M.parameters()), 'numbers'); bad += float(y.abs().max()) != 0
    sys.exit(bool(bad))
if __name__ == '__main__': dict(tables=tables, train=lambda: train(*AV[1:]), look=lambda: look(*AV[1:]), page=page, test=test)[AV[0]]()
