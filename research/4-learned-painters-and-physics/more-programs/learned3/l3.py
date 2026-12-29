"""lab learned3 l3.py: the learned painter L3. painted = host + base change (lab match's paint, given) + learned change, the learned change made ONLY from the host's own pattern:
  change[l] = wf(px from the edge) * wear(px) * sum over 5 bands b, 7 steps k of (C[b, l, k] + net) * X_b[l + k],  then a tail curve per layer: c + (t[l] + spread * z) * (|c| - mean|c|) * sign-free part
C starts at 0, so L3 starts as the base paint. net (GPU version only) = a small network that turns C up or down by the host's local strength; it starts at 0 too.
LEARNING: the painter never sees a letter beside a painted patch. It gets two sets of measures (means, and spreads over patches) of real letters and of its own painted spots and lowers their distance, plus a penalty on C. measures(): strength of 5 bands, links 1 to 3 layers apart (FINE, MID), correlation at 1, 3, 4 px, brightness, tails, per layer group, inside the stroke.
python -I l3.py test planted | null | rules  (made-up papyrus with a planted pattern; CPU, one thread)"""
import sys, os, time
if __name__ == '__main__':
    for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SIG = (.7, 1., 1.4, 2., 4.); NB, NK = 5, 7
def gk(s, dev): r = int(np.ceil(3 * s)); t = torch.arange(-r, r + 1, dtype=torch.float32, device=dev); k = torch.exp(-.5 * (t / s) ** 2); return k / k.sum()
def G(x, s):
    """x (n, L, H, W)"""
    k = gk(s, x.device); r = len(k) // 2; n, L, H, W = x.shape; y = x.reshape(n * L, 1, H, W); y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='reflect'), k[None, None, None]); y = F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), k[None, None, :, None]); return y.reshape(n, L, H, W)
def Gs(x, s, k=16): return torch.cat([G(x[i:i + k], s) for i in range(0, len(x), k)])          # in small groups, to save memory
def bands(x): g = [x] + [G(x, s) for s in SIG]; return [g[i] - g[i + 1] for i in range(NB)]
class L3(nn.Module):
    def __init__(s, L=17, net=0):
        super().__init__(); s.L = L; s.C = nn.Parameter(torch.zeros(NB, L, NK)); s.t = nn.Parameter(torch.zeros(L)); s.lsF = nn.Parameter(torch.tensor(-3.)); s.lsT = nn.Parameter(torch.tensor(-3.)); s.lsW = nn.Parameter(torch.tensor(-3.)); s.net = None
        if net: s.net = nn.Sequential(nn.Conv2d(2 * L, net, 1), nn.SiLU(), nn.Conv2d(net, net, 3, padding=1, groups=net), nn.SiLU(), nn.Conv2d(net, NB * L, 1)); nn.init.zeros_(s.net[-1].weight); nn.init.zeros_(s.net[-1].bias)
    def change(s, x, wf, z, field):
        """x host (n, L, H, W); wf (n, H, W) edge curve; z (n, 2) a letter's strength and tail draw; field (n, H, W) smooth unit noise for wear"""
        X = bands(x); c = 0.
        if s.net is not None: e = torch.stack([torch.sqrt(G(b * b, 4.) + 1e-2) for b in (X[0] + X[1] + X[2] + X[3], X[4])], 1); e = torch.log(e / e.mean((3, 4), keepdim=True)); m = torch.tanh(s.net(e.reshape(len(x), -1, *x.shape[2:]))).reshape(len(x), NB, s.L, *x.shape[2:])
        for b in range(NB):
            P = F.pad(X[b], (0, 0, 0, 0, 3, 3)); y = sum(s.C[b, :, k][None, :, None, None] * P[:, k:k + s.L] for k in range(NK)); c = c + (y if s.net is None else y + .5 * m[:, b] * X[b])
        n1 = c.abs().mean((2, 3), keepdim=True); c = c + (s.t[None, :, None, None] + torch.exp(s.lsT) * z[:, 1, None, None, None]) * (X[0] + X[1] + X[2] + X[3]).abs().sub(n1 * 0).clamp(max=60) * .1 * (n1 > 0)
        w = torch.exp(torch.exp(s.lsW) * field - .5 * torch.exp(2 * s.lsW)); g = torch.exp(torch.exp(s.lsF) * z[:, 0] - .5 * torch.exp(2 * s.lsF)); return (wf * w * g[:, None, None])[:, None] * c
class Cheap(L3):
    """the rival: no free filter. One link number a layer for 1, 2, 3 layers apart (both directions, all fine bands alike), plus L3's tails and spreads: 71 numbers"""
    def __init__(s, L=17):
        super().__init__(L); del s.C; s.q = nn.Parameter(torch.zeros(L, 3))
    @property
    def C(s): i = [2, 1, 0, 0, 0, 1, 2]; c = s.q[:, i] * torch.tensor([1., 1, 1, 0, 1, 1, 1], device=s.q.device); return torch.stack([c, c, c, c, 0 * c])
def measures(y, m):
    """y (n, L, H, W), m (n, H, W) stroke core 0/1 -> (n, p)"""
    n, L = y.shape[:2]; M = m[:, None]; N = M.sum((2, 3)); av = lambda a: (a * M).sum((2, 3)) / N; X = bands(y); f = X[0] + X[1] + X[2] + X[3]; f = f - av(f)[..., None, None]; g = X[4] - av(X[4])[..., None, None]; v, vg = av(f * f) + 1e-3, av(g * g) + 1e-3; O = [av(y) / 10.] + [.5 * torch.log(av(b * b) + 1e-3) for b in X] + [.5 * torch.log(v)]
    for k in (1, 2, 3): O += [av(f[:, k:] * f[:, :-k]) .div(torch.sqrt(v[:, k:] * v[:, :-k])) if 0 else ((f[:, k:] * f[:, :-k] * M).sum((2, 3)) / N) / torch.sqrt(v[:, k:] * v[:, :-k]), ((g[:, k:] * g[:, :-k] * M).sum((2, 3)) / N) / torch.sqrt(vg[:, k:] * vg[:, :-k])]
    for d in (1, 3, 4):
        for ax in (2, 3): a = f.narrow(ax, d, f.shape[ax] - d); b = f.narrow(ax, 0, f.shape[ax] - d); mm = M.narrow(ax, d, M.shape[ax] - d) * M.narrow(ax, 0, M.shape[ax] - d); O.append((a * b * mm).sum((2, 3)) / mm.sum((2, 3)).clamp(min=1) / v)
    u = f / torch.sqrt(v)[..., None, None]; O += [av(torch.tanh(u / 2) ** 2), av(torch.relu(u - 1.5)), av(torch.relu(-u - 1.5))]; return torch.cat([o.reshape(n, -1) for o in O], 1)
def loss(p, r, sd, wsp=.3):
    """p painted, r real measures (n, p); sd = scale from bare spots. distance of the means and of the log spreads; the mean's own sampling noise is taken off, so 'no difference' is 0"""
    a, b = p / sd, r / sd; d = a.mean(0) - b.mean(0); noise = a.var(0).detach() / len(a) + b.var(0) / len(b); s = .5 * torch.log((a.var(0) + .02) / (b.var(0) + .02)); return (d * d - noise).mean() + wsp * (s * s).mean()
def fields(g, n, H, W): x = torch.from_numpy(g.standard_normal((n, 1, H, W)).astype(np.float32)); x = G(x, 6.)[:, 0]; return x / x.std()
def fit(model, hosts, base, wf, core, real, rcore, steps=200, bs=24, lr=.02, pen=.02, seed=0, dev='cpu', log=None, piece=4):
    """hosts, base (what the base paint adds), wf, core for the spots; real letters with their own cores; torch float32 on the CPU, moved in batches"""
    model.to(dev); g = np.random.default_rng([914000, seed]); opt = torch.optim.Adam(model.parameters(), lr=lr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.2)
    with torch.no_grad(): R = torch.cat([measures(real[i:i + 8].to(dev).float(), rcore[i:i + 8].to(dev).float()) for i in range(0, len(real), 8)]); B = torch.cat([measures(hosts[i:i + 8].to(dev).float(), core[i:i + 8].to(dev).float()) for i in range(0, len(hosts), 8)]); sd = B.std(0) + .02
    H = []
    for t in range(steps):
        j = torch.from_numpy(g.choice(len(hosts), min(bs, len(hosts)), False)); x = hosts[j].to(dev).float(); z = torch.from_numpy(g.standard_normal((len(j), 2)).astype(np.float32)).to(dev); fl = fields(g, len(j), *x.shape[2:]).to(dev); bj, wj, cj = (a[j].to(dev).float() for a in (base, wf, core)); P = [slice(i, i + piece) for i in range(0, len(j), piece)]; paint = lambda p: measures(x[p] + bj[p] + model.change(x[p], wj[p], z[p], fl[p]), cj[p])
        with torch.no_grad(): V = torch.cat([paint(p) for p in P])          # in pieces: first the measures of the whole batch, then each piece again with its share of the gradient. The same gradient as in one go, a quarter of the memory
        V.requires_grad_(True); q = loss(V, R, sd); dV, = torch.autograd.grad(q, V); l = pen * (model.C ** 2).sum() + pen * (model.t ** 2).sum() + .001 * (torch.exp(model.lsF) + torch.exp(model.lsT) + torch.exp(model.lsW))
        opt.zero_grad(); l.backward(); [paint(p).backward(dV[p]) for p in P]; nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sch.step(); H.append(float(q.detach()))
        if log and (t + 1) % log == 0: print(f'   step {t + 1}: distance {np.mean(H[-log:]):.4f}', flush=True)
    return H
# ---- made-up world
def world(g, n, L=9, S=64):
    """papyrus with blurred grain and links between layers; strokes; -> hosts, edge curve, core"""
    a = torch.from_numpy(g.standard_normal((n, L + 2, S, S)).astype(np.float32)); a = Gs(a, .8) * 3; a = a[:, 1:-1] + .5 * (a[:, 2:] + a[:, :-2]); b = torch.from_numpy(g.standard_normal((n, L, S, S)).astype(np.float32)); x = 110 + 9 * a * torch.from_numpy(np.exp(.2 * g.standard_normal((n, 1, 1, 1))).astype(np.float32)) + 60 * Gs(b, 5.); yy, xx = np.mgrid[:S, :S] - (S - 1) / 2; m = []
    for _ in range(n): t = g.uniform(0, np.pi); d = np.abs(xx * np.sin(t) - yy * np.cos(t) + g.uniform(-4, 4)); m.append(g.uniform(9, 16) - d)
    sd = torch.from_numpy(np.stack(m).astype(np.float32)); return x, (sd / 4 + .5).clamp(0, 1), (sd > 2).float()
def truth(L=9):
    T = L3(L); T.C.data[0, 3:7, 3] = .45; T.C.data[1, 3:7, 3] = .3; T.C.data[1, 3:7, [1, 5]] = -.15; [getattr(T, k).data.fill_(-9.) for k in ('lsF', 'lsT', 'lsW')]; return T
def test(part, draw=0):
    """parts, each about half a minute or less: planted DRAW (run 0, 1, 2; all three must pass) | null | rules. The first form of 'planted' (one draw, 64 letters) read .84 against the bar of .85 on 22 Dec 00:56; the bar is unchanged"""
    torch.set_num_threads(1); t0 = time.time(); g = np.random.default_rng([914100, len(part), draw]); r = []; L, S, n = 9, 48, 240 if part == 'planted' else 64; T = truth(L); z0 = lambda k: (torch.zeros(k, 2), torch.zeros(k, S, S)); H, wf, co = world(g, n, L, S); Q, wq, cq = world(g, n, L, S); V, wv, cv = world(g, 24, L, S)          # hosts to paint | OTHER spots that become 'real letters' | new spots to test on
    with torch.no_grad(): real = torch.cat([Q[i:i + 16] + T.change(Q[i:i + 16], wq[i:i + 16], *z0(len(Q[i:i + 16]))) for i in range(0, n, 16)]) if part != 'null' else Q
    def got(M):
        with torch.no_grad(): a, b = M.change(V, wv, *z0(24)), T.change(V, wv, *z0(24)); k = (cv > 0)[:, None].expand_as(a); return float(np.corrcoef(a[k], b[k])[0, 1]), float(a[k].std() / b[k].std())
    torch.manual_seed(0)
    if part in ('planted', 'null'):
        M = L3(L); h = fit(M, H, 0 * H, wf, co, real, cq, steps=70, bs=16, lr=.03, log=35); c, s = got(M)
        if part == 'planted': r += [(f'planted pattern found on new spots without ever seeing pairs: correlation of the change {c:.2f}, strength {s:.2f} of the planted one', c > .85 and .75 < s < 1.25), (f'distance falls {np.mean(h[:5]):.3f} -> {np.mean(h[-15:]):.3f}', np.mean(h[-15:]) < .35 * np.mean(h[:5]))]
        else: r.append((f'nothing planted, almost nothing learned: change {s:.2f} of the planted size', s < .3))
    else:
        M = truth(L); [getattr(M, k).data.fill_(-1.) for k in ('lsF', 'lsT', 'lsW')]; x, w = V[:4], wv[:4]; q = lambda k, M=M: M.change(x, w, torch.from_numpy(np.random.default_rng(k).standard_normal((4, 2)).astype(np.float32)), fields(np.random.default_rng(k), 4, S, S)).detach()
        r += [('same number, same paint', torch.equal(q(1), q(1))), ('another number, another paint', not torch.equal(q(1), q(2))), ('nothing changes where the edge curve is 0', bool((w == 0).any()) and not bool(q(1)[(w == 0)[:, None].expand(4, L, S, S)].any())), ('an untrained painter adds nothing', not bool(q(1, L3(L)).any()))]
        def step(piece): torch.manual_seed(3); k = L3(L, net=8); torch.nn.init.normal_(k.net[-1].weight, std=.02); fit(k, H[:16], 0 * H[:16], wf[:16], co[:16], real[:16], cq[:16], steps=3, bs=8, piece=piece); return torch.cat([p.detach().reshape(-1) for p in k.parameters()])
        d = (step(8) - step(3)).abs().max().item(); r.append((f'training in pieces equals training in one go: largest difference after 3 steps {d:.1e}', d < 1e-4)); K = L3(L, net=8); h = fit(K, H[:16], 0 * H[:16], wf[:16], co[:16], real[:16], cq[:16], steps=4, bs=8); r += [('the network version runs and its network learns', bool(np.isfinite(h).all()) and float(K.net[-1].weight.detach().abs().sum()) > 0), (f'numbers: plain {sum(p.numel() for p in L3(17).parameters())}, network version {sum(p.numel() for p in L3(17, net=32).parameters())}', True)]
    for t, k in r: print('PASS' if k else 'FAIL', t)
    import resource; print(f'{part}: {sum(k for _, k in r)} of {len(r)} | {time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'); return all(k for _, k in r)
if __name__ == '__main__' and sys.argv[1:2] == ['test']: sys.exit(0 if test(sys.argv[2], int((sys.argv + ['0'])[3])) else 1)
