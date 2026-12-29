"""lab learned4 trial8.py: the trainings of trial.py, all at once. WHY: a tiny network keeps the processor busy giving orders and the card idle (one run took over 5 minutes); stacked, eight painters need the same number of orders as one. Same network, loss, teaching letters, learning rate, averaging as in trial.py's main(); only the random draws differ, and the number of steps is ONE number for all, set by the measured speed before the training starts (at most 2,500). The looks stay trial.py's own.
"""
import sys, os, time; AV = sys.argv[1:]; sys.argv = ['x']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
import trial as TR, gen4b as G, numpy as np, torch; from torch.func import functional_call, vmap; torch.set_num_threads(1); Q, W = TR.Q, TR.W
SET = [('P4', 0, 0, ''), ('S139', 0, 0, ''), ('S139', 0, 1, ''), ('P4', 120, 0, ''), ('P4', 60, 0, ''), ('P4', 240, 0, ''), ('S139', 0, 0, 'mixed'), ('P4', 0, 0, 'mixed')]
class One:
    """the teaching letters of one run, chosen exactly as in trial.main; .batch() -> 16 windows"""
    D = {}
    def __init__(s, name, N, seed, how):
        s.id = (name, N, seed, how); D = s.D.setdefault(name, (TR.p4 if name == 'P4' else TR.s139)()); te = {d[2] for d in D if d[3]}; tr = [d for d in D if not d[3]]; s.g = np.random.default_rng([972201, seed]); u = s.g.permutation(sorted({d[2] for d in tr})); s.tr = [d for p in u for d in tr if d[2] == p][:N] if N else tr; assert not {d[2] for d in s.tr} & te
        s.MU, s.SD = (G.MU, G.SD) if name == 'P4' else (lambda z: (float(z.mean()), float(z.std())))(np.stack([d[0][1:] for d in s.tr]).astype(np.float32)); s.pts = [np.argwhere(d[1] <= 0) for d in s.tr]; s.X = [np.asarray(d[0]) for d in s.tr]
    def batch(s):
        X, S, I = np.empty((16, 17, Q, Q), np.float32), np.empty((16, Q, Q), np.float32), []; g = s.g
        for k in range(16):
            j = int(g.integers(len(s.tr))); a = 0 if k % 2 else int(g.integers(1, 3)); y, x = (int(np.clip(v - Q // 2, 0, 96 - Q)) for v in s.pts[j][g.integers(len(s.pts[j]))]); q, r = s.X[j][a][:, y:y + Q, x:x + Q], s.tr[j][1][y:y + Q, x:x + Q]; f = g.random(2) < .5
            if f[0]: q, r = q[..., ::-1], r[..., ::-1]
            if f[1]: q, r = q[:, ::-1], r[::-1]
            X[k], S[k] = (q.astype(np.float32) - s.MU) / s.SD, r; I.append(float(g.random() < .5) if s.id[3] == 'mixed' else float(a == 0))
        return X, S, I
class Stack:
    def __init__(s, nets, dev, steps, lr):
        s.names = list(nets[0].state_dict()); s.P = {k: torch.stack([n.state_dict()[k] for n in nets]).to(dev).requires_grad_() for k in s.names}; s.base = [G.Net(w=W).to(dev)]; s.opt = torch.optim.AdamW(list(s.P.values()), lr=lr, weight_decay=.01); s.sch = torch.optim.lr_scheduler.OneCycleLR(s.opt, lr, total_steps=steps, pct_start=.1); s.E = [v.detach().clone() for v in s.P.values()]; s.t = 0; s.n = len(nets); s.dev = dev
        s.f = vmap(lambda p, *a: functional_call(s.base[0], p, a))
    def losses(s, x0, R, K, ink, lam, e):
        """all (m, 16, ...); one loss for each painter, as in gen4b.loss"""
        a, q = (v[:, :, None, None, None] for v in G.al(lam)); xin = torch.where(R[:, :, None] > 0, a * x0 + q * e, x0); v = a * e - q * x0; p = s.f(s.P, xin, R, K, ink, lam); w = R[:, :, None]; return ((((p - v) ** 2) * w).sum((2, 3, 4)) / w.sum((2, 3, 4)) / x0.shape[2]).mean(1)
    def step(s, l):
        s.opt.zero_grad(); l.sum().backward(); g = [p.grad for p in s.P.values()]; n = torch.stack([(v.flatten(1) ** 2).sum(1) for v in g]).sum(0).sqrt(); k = (1. / (n + 1e-6)).clamp(max=1.); [v.mul_(k.view(-1, *[1] * (v.dim() - 1))) for v in g]; s.opt.step(); s.sch.step(); d = min(.995, (1 + s.t) / (10 + s.t)); s.t += 1
        with torch.no_grad(): torch._foreach_mul_(s.E, d); torch._foreach_add_(s.E, list(s.P.values()), alpha=1 - d)
    def state(s, i): return {k: v[i].detach().cpu().clone() for k, v in zip(s.names, s.E)}
def draw(m, dev): n = 16; u = torch.stack([((torch.arange(n) + torch.rand(1)) / n)[torch.randperm(n)] for _ in range(m)]).to(dev); return G.LMAX + (G.LMIN - G.LMAX) * u, torch.randn((m, n, 17, Q, Q), device=dev)
def feed(runs, dev): z = [r.batch() for r in runs]; X, S = np.stack([v[0] for v in z]), np.stack([v[1] for v in z]); R, K = G.region(S); return (*(torch.from_numpy(v).to(dev) for v in (X, R, K)), torch.tensor([v[2] for v in z], device=dev))
def fit(runs, nets, minutes, top, lr, tag, dev):
    t0 = time.time(); probe = Stack([G.Net(w=W) for _ in runs], dev, 100, lr); a = 0.
    for t in range(40):
        if t == 10: float(l.sum().detach()); a = time.time()          # the first 10 build the card's programs
        l = probe.losses(*feed(runs, dev), *draw(len(runs), dev)); probe.step(l)
    float(l.sum().detach()); v = (time.time() - a) / 30; steps = min(top, int((minutes * 60 - (time.time() - t0) - 10) / v / 1.08) // 100 * 100); print(f'{len(runs)} painters at once, {v:.3f} s a step -> {steps} steps for all', flush=True); del probe
    if steps < 600: print('too slow, nothing trained'); sys.exit(5)
    for r in runs: r.g = np.random.default_rng([972206, *r.id[1:3]])
    torch.manual_seed(972207); S = Stack(nets, dev, steps, lr); H = []
    for t in range(steps):
        l = S.losses(*feed(runs, dev), *draw(len(runs), dev)); S.step(l); H.append(l.detach())
        if (t + 1) % (steps // 5) == 0: print(f'   step {t + 1}:', ' '.join(f'{x:.4f}' for x in torch.stack(H[-(steps // 5):]).mean(0).tolist()), f'| {time.time() - t0:.0f} s', flush=True)
    for i, r in enumerate(runs): n, N, seed, how = r.id; f = f"{L4}/big/TR_{n}_{N}_{seed}_{steps}{'_mixed' if how == 'mixed' else ''}{tag}.pt"; torch.save(S.state(i), f); print('kept', os.path.basename(f), len(r.tr), 'letters', flush=True)
def fresh(runs):
    o = []
    for r in runs: torch.manual_seed(r.id[2]); o.append(G.Net(w=W))
    return o
def test():
    """made-up windows: loss, gradient and one full step of the stack against each painter alone through gen4b's own network, torch's own clipping and optimiser"""
    g = np.random.default_rng(3); m = 3; nets = []
    for i in range(m): torch.manual_seed(i); n = G.Net(w=W); [p.data.add_(.02 * torch.randn_like(p)) for p in n.parameters()]; nets.append(n)
    x = torch.from_numpy(g.standard_normal((m, 16, 17, Q, Q)).astype(np.float32)); sd = np.stack([[np.hypot(*(np.mgrid[:Q, :Q] - g.integers(12, 36, 2)[:, None, None])) - 7 for _ in range(16)] for _ in range(m)]).astype(np.float32); R, K = (torch.from_numpy(v) for v in G.region(sd)); ink = torch.from_numpy((g.random((m, 16)) < .5).astype(np.float32)); lam, e = draw(m, 'cpu'); S = Stack(nets, 'cpu', 50, 2e-3); l = S.losses(x, R, K, ink, lam, e); S.step(l); wl = wg = 0.
    for i, n in enumerate(nets):
        o = torch.optim.AdamW(n.parameters(), lr=2e-3, weight_decay=.01); c = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=50, pct_start=.1); a, q = (v[:, None, None, None] for v in G.al(lam[i])); X, r = x[i], R[i][:, None]; p = n(torch.where(r > 0, a * X + q * e[i], X), R[i], K[i], ink[i], lam[i]); li = ((((p - (a * e[i] - q * X)) ** 2) * r).sum((1, 2, 3)) / r.sum((1, 2, 3)) / 17).mean(); li.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); o.step(); wl = max(wl, abs(float(li) - float(l[i]))); wg = max(wg, max(float((S.P[k][i] - v).abs().max()) for k, v in n.state_dict().items()))
    print('PASS' if wl < 1e-5 and wg < 2e-5 else 'FAIL', f'stacked = alone: loss differs by {wl:.1e}, weights after one step by {wg:.1e} (one step moves them by about {2e-3 / 25:.0e})')
    r = [One(*q) for q in SET]; b = [q.batch() for q in r]; print('PASS' if all(np.isfinite(v[0]).all() and .4 < v[0].std() < 2.5 and sum(v[2]) == 8 for v, q in zip(b, r) if q.id[3] != 'mixed') else 'FAIL', 'windows of all eight runs:', [(q.id, len(q.tr), len({d[2] for d in q.tr})) for q in r])
if __name__ == '__main__':
    if AV[0] == 'test': test()
    elif AV[0] == 'card': R = [One(*q) for q in SET]; fit(R, fresh(R), float(AV[1]), 2500, 2e-3, '', G.DEV)
    elif AV[0] == 'ft':
        import glob; f = max((p for p in glob.glob(f'{L4}/big/TR_P4_0_0_*.pt') if 'mixed' not in p and '_ft' not in p), key=lambda p: int(p[:-3].split('_')[-1])); print('starts from', os.path.basename(f)); R = [One('S139', 0, 0, ''), One('S139', 0, 1, ''), One('P4', 120, 0, '')]; n = [G.Net(w=W) for _ in R]; [q.load_state_dict(torch.load(f, map_location='cpu')) for q in n]; fit(R, n, float(AV[1]), 1200, 1e-3, '_ft', G.DEV)
