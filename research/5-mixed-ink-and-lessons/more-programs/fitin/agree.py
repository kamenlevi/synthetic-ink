"""agree.py (lab fitin): a finished reader adjusts itself to a scroll from papyrus WITHOUT labels. Only the scale and shift numbers inside its norm layers learn; every other weight stays bit for bit. Works for the small reader (HS) and for net V (Atra v9): any net (B, 17, H, W) -> (B, H, W) log-odds.
THE LESSON: one crop, looked at in several ways (turned, mirrored, its layers slid by up to 1.5, stretched, brightness curve over depth, fine noise). The slow copy of the reader answers two mild looks; their mean, turned back, is the goal for the reader's answer to a stronger look.
AGAINST COLLAPSE ('no ink anywhere' agrees with itself perfectly): (1) the mean chance of ink of a batch is held at the untouched reader's; (2) every EVERY steps, on fixed crops it doesn't learn from: the share of px above the untouched reader's 5 % cut, as stored and with the layers reversed, how well two looks agree, and the ranking agreement with the untouched reader. Share outside half to twice of the start, or agreement with the untouched reader under .5: it STOPS and says COLLAPSE; nothing is saved.
  adapt(net, crops, held, torch, steps, ..) -> log          crops(rng, n) -> (x normalised (n, 17, H, W), papyrus (n, H, W) bool)
  python agree.py test       made-up papyrus"""
import copy, sys, time, numpy as np
def norms(net, torch):
    """batch, instance, group and layer norms with numbers of their own, and any home-made layer whose class name holds 'Norm' with a weight and a bias of one axis (Lector's norm over the channels of one cell)"""
    nn = torch.nn; own = (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm, nn.GroupNorm, nn.LayerNorm); g = lambda m, k: getattr(m, k, None)
    return [m for m in net.modules() if (isinstance(m, own) or 'Norm' in type(m).__name__) and isinstance(g(m, 'weight'), nn.Parameter) and isinstance(g(m, 'bias'), nn.Parameter) and g(m, 'weight').squeeze().dim() <= 1]
def turn(x, k, torch, back=False):
    """one of the eight turns and mirrors of the last two axes"""
    if back: x = torch.rot90(x, -(k % 4), (-2, -1)); return x.flip(-1) if k >= 4 else x
    if k >= 4: x = x.flip(-1)
    return torch.rot90(x, k % 4, (-2, -1))
def look(x, rg, torch, strong):
    """(B, 17, H, W) -> the same crops at another depth, with another curve of brightness over depth and fine noise; the px stay where they are"""
    B, L = x.shape[:2]; a = 1. if strong else .33; t = lambda v: torch.from_numpy(np.asarray(v, np.float32)).to(x.device); c = (L - 1) / 2; z = torch.arange(L, device=x.device, dtype=torch.float32)[None]
    src = ((z - c) * (1 + t(rg.uniform(-.1, .1, (B, 1)) * a)) + c + t(rg.uniform(-1.5, 1.5, (B, 1)) * a)).clamp(0, L - 1); i = src.floor().clamp(max=L - 2).long(); f = (src - i)[..., None, None]; ix = lambda q: q[..., None, None].expand(-1, -1, *x.shape[2:]); y = x.gather(1, ix(i)) * (1 - f) + x.gather(1, ix(i + 1)) * f
    g = torch.exp(t(rg.normal(0, .1, (B, 1)) * a) * (z - c) / c); return y * g[..., None, None] + t(rg.normal(0, .08 * a, y.shape))
def share(net, held, cut, torch, base=None):
    """held-out crops -> share of px above cut, the same with the layers reversed, disagreement of two looks (mean gap of the chance of ink), correlation with the untouched reader's answers"""
    x, p = held; net.eval(); rg = np.random.default_rng(870011)
    with torch.no_grad(): f = lambda v: torch.cat([net(v[j:j + 4]) for j in range(0, len(v), 4)]); u = f(x); r = f(x.flip(1)); w = turn(f(turn(look(x, rg, torch, False), 3, torch)), 3, torch, True)
    s = lambda q: float((q[p] > cut).float().mean()); return dict(marks=s(u), reversed=s(r), two_looks_apart=float((torch.sigmoid(u) - torch.sigmoid(w)).abs()[p].mean()), like_untouched=1. if base is None else float(np.corrcoef(u[p].cpu().numpy(), base[p].cpu().numpy())[0, 1])), u
def adapt(net, crops, held, torch, steps=200, lr=1e-3, n=8, seed=0, slow=.98, hold=50., EVERY=25, say=print, stop_at=(.5, 2., .5)):
    """changes net in place; -> dict(ok, why, log). Dropout or running averages never move: the net stays in reading mode"""
    F = torch.nn.functional; net.eval(); [q.requires_grad_(False) for q in net.parameters()]; P = [q for m in norms(net, torch) for q in (m.weight, m.bias)]; keep = {k: v.clone() for k, v in net.state_dict().items()}; ids = {id(q) for q in P}; fixed = [k for k, q in net.named_parameters() if id(q) not in ids]; first = copy.deepcopy(net); slowc = copy.deepcopy(net); PS = [q for m in norms(slowc, torch) for q in (m.weight, m.bias)]; [q.requires_grad_(True) for q in P]; o = torch.optim.Adam(P, lr); rg = np.random.default_rng([870010, seed])
    with torch.no_grad(): u = torch.cat([first(held[0][j:j + 4]) for j in range(0, len(held[0]), 4)])[held[1]]; cut = float(u.sort()[0][int(.95 * len(u))])
    s0, base = share(net, held, cut, torch); log = [dict(step=0, **s0)]; say(log[0]); why = ''
    for k in range(1, steps + 1):
        x, p = crops(rg, n); g = []; a = [int(v) for v in rg.integers(0, 8, 3)]
        with torch.no_grad():
            for t in a[:2]: g.append(torch.sigmoid(turn(slowc(turn(look(x, rg, torch, False), t, torch)), t, torch, True)))
            goal = (g[0] + g[1]) / 2; m0 = (torch.sigmoid(first(x)) * p).sum() / p.sum()
        z = turn(net(turn(look(x, rg, torch, True), a[2], torch)), a[2], torch, True); l = (F.binary_cross_entropy_with_logits(z, goal, reduction='none') * p).sum() / p.sum(); m = (torch.sigmoid(z) * p).sum() / p.sum(); (l + hold * (m - m0) ** 2).backward(); torch.nn.utils.clip_grad_norm_(P, 1.); o.step(); o.zero_grad(set_to_none=True)
        with torch.no_grad(): [b.mul_(slow).add_(q, alpha=1 - slow) for b, q in zip(PS, P)]
        if k % EVERY == 0 or k == steps:
            s, _ = share(net, held, cut, torch, base); log.append(dict(step=k, loss=float(l.detach()), **s)); say(log[-1]); r = s['marks'] / max(s0['marks'], 1e-6)
            if not np.isfinite(log[-1]['loss']) or not stop_at[0] <= r <= stop_at[1] or not s['like_untouched'] >= stop_at[2]: why = f'COLLAPSE at step {k}: marks {r:.2f} of the start, like the untouched reader {s["like_untouched"]:.2f}'; break
    [q.requires_grad_(False) for q in P]; now = net.state_dict(); bad = [k for k in keep if k in fixed or 'running' in k or 'num_batches' in k if not torch.equal(now[k], keep[k])]
    if bad: why = f'other weights moved: {bad[:3]}'
    if why: net.load_state_dict(keep); say(why)
    return dict(ok=not why, why=why, cut=cut, log=log, learned=sum(q.numel() for q in P), of=sum(q.numel() for q in net.parameters()))
def cmd_test():
    import os, resource, torch; torch.set_num_threads(1); torch.manual_seed(3); T0 = time.time(); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); nn = torch.nn; hush = lambda *a: None
    x = torch.randn(2, 17, 32, 32); say('every turn turns back', all(torch.equal(turn(turn(x, k, torch), k, torch, True), x) for k in range(8)) and len({float(turn(x, k, torch)[0, 0, 0, 1]) for k in range(8)}) == 8)
    y = torch.zeros(1, 17, 8, 8); y[:, 6] = 1.; w = look(y.repeat(64, 1, 1, 1), np.random.default_rng(1), torch, True).mean((2, 3)); c = (w * torch.arange(17)).sum(1) / w.sum(1); say(f'a strong look slides the sheet, by {float((c - 6).abs().max()):.1f} layers at most', .8 < float((c - 6).abs().max()) < 2.6)
    net = nn.Sequential(nn.Conv2d(17, 12, 3, padding=1), nn.InstanceNorm2d(12, affine=True), nn.ReLU(), nn.Conv2d(12, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(), nn.Conv2d(12, 1, 1), nn.Flatten(1, 2))
    def crops(rg, n, ink=True):
        q = torch.from_numpy(rg.normal(0, 1, (n, 17, 48, 48)).astype(np.float32)); t = torch.zeros(n, 48, 48)
        for i in range(n): a, b = rg.integers(4, 28, 2); t[i, a:a + 14, b:b + 14] = 1.
        return q + 1.2 * t[:, None] * (torch.arange(17)[None, :, None, None] < 8), torch.ones(n, 48, 48, dtype=torch.bool), t
    rg = np.random.default_rng(2); o = torch.optim.Adam(net.parameters(), 1e-2); net.train()
    for _ in range(150): q, _, t = crops(rg, 8); o.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(q), t).backward(); o.step()
    net.eval(); free = lambda rg, n: crops(rg, n)[:2]; h = crops(np.random.default_rng(9), 8); held = h[:2]; own = copy.deepcopy(net.state_dict()); r = adapt(net, free, held, torch, steps=40, EVERY=20, say=hush); now = net.state_dict(); K = {k for k in own if not torch.equal(own[k], now[k])}
    say(f"only norm scales and shifts moved ({r['learned']} of {r['of']} numbers: {sorted(K)})", r['ok'] and K == {'1.weight', '1.bias', '4.weight', '4.bias'}); a, b = r['log'][0], r['log'][-1]; say(f"two looks lie no further apart than before ({a['two_looks_apart']:.4f} -> {b['two_looks_apart']:.4f}), marks {a['marks']:.3f} -> {b['marks']:.3f}", b['two_looks_apart'] <= a['two_looks_apart'] * 1.02 and .5 < b['marks'] / a['marks'] < 2)
    for lr in (.3, 5.):
        net.load_state_dict(own); r = adapt(net, free, held, torch, steps=60, lr=lr, hold=0., EVERY=10, say=hush); e = r['log'][-1]; back = all(torch.equal(own[k], v) for k, v in net.state_dict().items()); print(f"   rate {lr}, no hold: marks {r['log'][0]['marks']:.3f} -> {e['marks']:.3f}, like the untouched reader {e['like_untouched']:.2f}, step {e['step']}: {r['why'] or 'went through'}")
    say('a wrecked run is stopped and the reader given back unchanged', not r['ok'] and back)
    class CellNorm(nn.Module):
        def __init__(s, c): super().__init__(); s.weight = nn.Parameter(torch.ones(1, c, 1, 1)); s.bias = nn.Parameter(torch.zeros(1, c, 1, 1))
        def forward(s, x): return (x - x.mean(1, keepdim=True)) / (x.var(1, keepdim=True) + 1e-5).sqrt() * s.weight + s.bias
    n2 = nn.Sequential(nn.Conv2d(17, 8, 3, padding=1), CellNorm(8), nn.ReLU(), nn.GroupNorm(2, 8), nn.Conv2d(8, 1, 1), nn.Flatten(1, 2)); own = copy.deepcopy(n2.state_dict()); r = adapt(n2, free, held, torch, steps=4, EVERY=4, say=hush, stop_at=(0, 1e9, -1)); K = {k for k, v in n2.state_dict().items() if not torch.equal(own[k], v)}; say(f"a norm over the channels of one cell and a group norm are found too ({sorted(K)})", K == {'1.weight', '1.bias', '3.weight', '3.bias'})
    print(f'{time.time() - T0:.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB; {sum(ok)} of {len(ok)} PASS'); sys.exit(not all(ok))
if __name__ == '__main__': dict(test=cmd_test)[sys.argv[1]]()
