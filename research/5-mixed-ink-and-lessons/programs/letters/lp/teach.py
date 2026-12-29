"""teach.py (lab letters, the test page + A1): the letter part. Made-up maps only.
 test                         own checks
 run NAME WIDTH STEPS SEED THREADS     goes on from out/lp/NAME.pt if it is there; stops by itself at STEPS or when out/lp/STOP_NAME exists; every 250 steps: checks on held-back bare maps and held-back writing, a save, one line in out/lp/NAME_RECORD.jsonl"""
import os, sys, json, time, hashlib, resource; TH = sys.argv[6] if len(sys.argv) > 6 else os.environ.get('OMP_NUM_THREADS', '1'); os.environ['OMP_NUM_THREADS'] = os.environ['VECLIB_MAXIMUM_THREADS'] = TH; sys.dont_write_bytecode = True
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(int(TH)); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import ground as G
OUT = f'{G.ME}/out/lp'; DEV = os.environ.get('LP_DEV', 'cpu'); md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
class Own(nn.Module):
    """each cell in units of its own channels: no mean over the window"""
    def forward(s, x): return x / (x.square().mean(1, keepdim=True) + 1e-4).sqrt()
class Block(nn.Module):
    def __init__(s, c, d=1): super().__init__(); s.f = nn.Sequential(Own(), nn.Conv2d(c, c, 3, 1, d, dilation=d), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s, x): return x + s.f(x)
class Net(nn.Module):
    """128 cells -> 64 -> 32 -> 16; sees over the whole window at 16; out: a map of 64 x 64 and one number"""
    def __init__(s, w=32):
        super().__init__(); a, b, c = w, 2 * w, 3 * w; s.i = nn.Conv2d(2, a, 4, 2, 1); s.a = nn.Sequential(Block(a), Block(a)); s.d1 = nn.Conv2d(a, b, 2, 2); s.b = nn.Sequential(Block(b), Block(b)); s.d2 = nn.Conv2d(b, c, 2, 2); s.c = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 1, 2, 4)]); s.u2 = nn.Conv2d(c, b, 1); s.e = nn.Sequential(Block(b), Block(b)); s.u1 = nn.Conv2d(b, a, 1); s.g = nn.Sequential(Block(a), Block(a), Own()); s.ink = nn.Conv2d(a, 1, 1); s.look = nn.Conv2d(c, 1, 1); s.val = nn.Conv2d(c, 1, 1); s.own = Own(); nn.init.zeros_(s.ink.weight); nn.init.constant_(s.ink.bias, -2.)
    def forward(s, x):
        a = s.a(s.i(x)); b = s.b(s.d1(a)); c = s.c(s.d2(b)); up = lambda q: F.interpolate(q, scale_factor=2, mode='nearest'); e = s.e(b + up(s.u2(c))); g = s.g(a + up(s.u1(e))); h = s.own(c); w = s.look(h).flatten(1).softmax(1); return s.ink(g)[:, 0], (w * s.val(h).flatten(1)).sum(1)
def batch(ink, bare, seed, n):
    r = np.random.default_rng(seed); q = [G.make(ink, bare, r) for _ in range(n)]; return [np.stack([v[j] for v in q]) for j in range(6)]
def tensor(z, ok): return torch.from_numpy(np.stack([z, ok.astype(np.float32)], 1))
def half(y):
    """64 x 64 targets: ink if half the four cells are ink, bare only if all four are"""
    a = torch.from_numpy(np.stack([y == 1, y == 0], 1).astype(np.float32)); a = F.avg_pool2d(a, 2); return (a[:, 0] >= .5).float(), ((a[:, 0] >= .5) | (a[:, 1] == 1)).float()
def sums(y): t, k = half(y); return float((t * k).sum().clamp(min=1)), float(((1 - t) * k).sum().clamp(min=1)), len(y)
def loss(m, one, y, lines, of=None):
    """of = sums() of the whole batch when only a piece of it is here: the pieces' losses add up to the whole one"""
    a, b, n = of or sums(y); t, k = (q.to(m.device) for q in half(y)); l = F.binary_cross_entropy_with_logits(m, t, reduction='none') * k; return .3 * (l * t).sum() / a + .7 * (l * (1 - t)).sum() / b + .2 * F.binary_cross_entropy_with_logits(one, torch.from_numpy(lines.astype(np.float32)).to(m.device), reduction='sum') / n
def learn(net, z, ok, y, lines, piece=8 if DEV == 'cpu' else 64):
    """slopes of one batch, in pieces that fit the processor's cache (a third to two fifths less time, same sums)"""
    of = sums(y); s = 0.
    for i in range(0, len(z), piece): p = slice(i, i + piece); m, one = net(tensor(z[p], ok[p]).to(next(net.parameters()).device)); l = loss(m, one, y[p], lines[p], of); l.backward(); s = s + l.detach()
    return s
def auc(a, b): s = np.sort(b); return float((np.searchsorted(s, a, 'left') + np.searchsorted(s, a, 'right')).mean() / 2 / len(s)) if len(a) and len(s) else float('nan')
def check(net, ink, bare, n=160):
    """held-back: how often a made ink cell stands above a bare one of the same window, net against the smoothed eye; lines against thrown letters and bare; by strength"""
    dev = next(net.parameters()).device; r = np.random.default_rng(77); q = [G.make(ink, bare, r, kind=(1, 1, 2, 0)[i % 4], strength=(.5, 1, 2)[i // 4 % 3]) for i in range(n)]; o = {'net': {}, 'eye': {}}
    with torch.no_grad(): m, one = (np.concatenate(v) for v in zip(*[[t.cpu().numpy() for t in net(tensor(np.stack([v[0] for v in q[i:i + 32]]), np.stack([v[1] for v in q[i:i + 32]])).to(dev))] for i in range(0, n, 32)]))
    for j, v in enumerate(q):
        if v[5] not in (1, 2): continue
        t, k = (a[0].numpy() > 0 for a in half(v[2][None])); b = k & ~t
        if t.sum() < 20 or b.sum() < 100: continue
        o['net'].setdefault(v[4], []).append(auc(m[j][t], m[j][b])); e = cv2.resize(cv2.GaussianBlur(v[0], (0, 0), 1.5), (64, 64), interpolation=cv2.INTER_AREA); o['eye'].setdefault(v[4], []).append(auc(e[t], e[b]))
    K = np.array([v[5] for v in q]); return dict(ink={s: [round(float(np.mean(o[w][s])), 3) for w in ('net', 'eye')] for s in sorted(o['net'])}, lines_over_thrown=round(auc(one[K == 1], one[K == 2]), 3), lines_over_bare=round(auc(one[K == 1], one[K == 0]), 3))
def run(name, width, steps, seed, bs=32, lr=1e-3):
    t0 = time.time(); ink, bare, ik, bk = G.Ink('teach'), G.Bare('teach'), G.Ink('check'), G.Bare('check'); torch.manual_seed(seed); net = Net(width).to(DEV); avg = Net(width).to(DEV); avg.load_state_dict(net.state_dict()); o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.02, betas=(.9, .98)); f = f'{OUT}/{name}.pt'; i0 = 0; L = []
    if os.path.exists(f): d = torch.load(f, weights_only=True, map_location=DEV); net.load_state_dict(d['now']); avg.load_state_dict(d['model']); o.load_state_dict(d['opt']); i0 = d['step']
    rec = lambda **k: open(f'{OUT}/{name}_RECORD.jsonl', 'a').write(json.dumps(k) + '\n'); rec(start=i0, seed=seed, width=width, steps=steps, bs=bs, lr=lr, device=DEV, weights=sum(p.numel() for p in net.parameters()), code=[md5(__file__), md5(G.__file__)], bare=[len(bare.W), len(bk.W)], pages=[len(ink.X), len(ik.X)], time=time.strftime('%F %T'))
    print(name, 'weights', sum(p.numel() for p in net.parameters()), 'bare windows', len(bare.W), 'held back', len(bk.W), 'from step', i0, flush=True)
    if i0 >= steps: print('PART DONE run', name, 'was finished at step', i0, 'md5', md5(f)); return
    import threading, queue; Q = queue.Queue(6); quit_ = threading.Event()
    def feed(k0, by):
        for i in range(k0, steps, by):
            v = batch(ink, bare, [seed, i], bs)
            while not quit_.is_set():
                try: P[(i - i0) % by].put(v, timeout=1); break
                except queue.Full: pass
            if quit_.is_set(): return
    by = 1 if DEV == 'cpu' else 3; P = [queue.Queue(4) for _ in range(by)]; [threading.Thread(target=feed, args=(i0 + j, by), daemon=True).start() for j in range(by)]; last = time.time()
    for i in range(i0, steps):
        for q in o.param_groups: q['lr'] = float(lr * min(1, (i + 1) / 200) * (.05 + .95 * .5 * (1 + np.cos(np.pi * i / steps))))
        z, ok, y, lines, *_ = P[(i - i0) % by].get(); o.zero_grad(); L.append(learn(net, z, ok, y, lines)); L[-1] = float(L[-1]) if i % 10 == 9 or DEV == 'cpu' else L[-1]; nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); k = min(.998, (i + 1) / (i + 10))
        with torch.no_grad(): [a.lerp_(b, 1 - k) for a, b in zip(avg.parameters(), net.parameters())]
        stop = os.path.exists(f'{OUT}/STOP_{name}')
        if (i + 1) % 250 == 0 or time.time() - last > 180 or i + 1 == steps or stop or i == i0 + 19:
            c = check(avg, ik, bk) if i != i0 + 19 or stop else {}; print('step', i + 1, 'loss', round(float(np.mean([float(q) for q in L[-250:]])), 4), c, 'clock', round(time.time() - t0), 'processor', round(time.process_time()), 'GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True); rec(step=i + 1, loss=float(np.mean([float(q) for q in L[-250:]])), check=c, clock=time.time() - t0)
            if c and not np.isfinite(float(L[-1])): sys.exit('REFUSED: the loss is no number; the last save stands')
            if c: last = time.time(); torch.save(dict(now=net.state_dict(), model=avg.state_dict(), opt=o.state_dict(), step=i + 1, width=width, seed=seed), f + '.tmp'); os.replace(f + '.tmp', f)
            if stop: break
    quit_.set()
    print('PART DONE run', name, 'step', i + 1, 'md5', md5(f))
def test():
    r = np.random.default_rng(1); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); torch.manual_seed(1); ink, bare = G.Ink('teach'), G.Bare('teach'); t = time.process_time(); z, p, y, lines, s, kind = batch(ink, bare, 5, 64); ms = (time.process_time() - t) / .064; say(f'made maps are finite, {ms:.0f} ms each', np.isfinite(z).all()); say('bare and creased maps hold no ink target', not (y[(kind == 0) | (kind == 4)] == 1).any()); say(f'lines and thrown letters do: share {np.mean(y[kind == 1] == 1):.3f}, {np.mean(y[kind == 2] == 1):.3f}; bare {np.mean(y == 0):.2f}, unknown {np.mean(y == 2):.2f}', (y[kind == 1] == 1).any((1, 2)).mean() > .9)
    q = [G.make(ink, bare, r, 1, 4.) for _ in range(30)]; d = [v[0][v[2] == 1].mean() - v[0][v[2] == 0].mean() for v in q if (v[2] == 1).any() and (v[2] == 0).any()]; say(f'strong strokes stand above bare cells ({np.mean(d):.2f} spreads)', np.mean(d) > 1); a, b = set(k for *_, k in G.Bare('check').W), set(k for *_, k in bare.W); say(f'held-back bare windows {len(a)}, taught {len(b)}, none in both', not a & b)
    n = Net(32); x = tensor(z[:8], p[:8]); m, one = n(x); say('shapes', m.shape == (8, 64, 64) and one.shape == (8,)); [nn.init.normal_(c.weight, 0, .02) for c in n.modules() if isinstance(c, nn.Conv2d)]; far = x.clone(); far[..., :8, :8] += 3; h = [None, None]
    def grab(w): return lambda mod, i, out: h.__setitem__(w, out.detach())
    k = n.a.register_forward_hook(grab(0)); n(x); k.remove(); k = n.a.register_forward_hook(grab(1)); n(far); k.remove(); say('a bright corner changes nothing far away in the first level', torch.allclose(h[0][..., 20:, 20:], h[1][..., 20:, 20:]))
    n = Net(16); o = torch.optim.AdamW(n.parameters(), 2e-3); l0 = None
    for _ in range(40): m, one = n(tensor(z, p)); l = loss(m, one, y, lines); l0 = l0 or float(l.detach()); o.zero_grad(); l.backward(); o.step()
    say(f'it learns 64 maps by heart a little: loss {l0:.3f} -> {float(l.detach()):.3f}', float(l.detach()) < .9 * l0)
    n = Net(16); [nn.init.normal_(c, 0, .03) for c in n.parameters()]; g = []
    for q in (64, 8): n.zero_grad(); learn(n, z, p, y, lines, q); g.append(torch.cat([c.grad.flatten() for c in n.parameters()]))
    say(f'in pieces the slopes are the same ({float((g[0] - g[1]).abs().max() / g[0].abs().max()):.1e})', torch.allclose(g[0], g[1], rtol=1e-3, atol=1e-5 * float(g[0].abs().max())))
    o = torch.optim.AdamW(n.parameters(), 1e-3); o.param_groups[0]['lr'] = float(np.cos(.1)); o.step(); torch.save(dict(opt=o.state_dict(), step=3), f'{OUT}/_try.pt'); say('a save can be opened again', torch.load(f'{OUT}/_try.pt', weights_only=True)['step'] == 3); os.remove(f'{OUT}/_try.pt')
    for w in (16, 32): n = Net(w); t = time.process_time(); learn(n, z[:32], p[:32], y[:32], lines[:32]); print(f'width {w}: {sum(v.numel() for v in n.parameters()):,} weights, {time.process_time() - t:.2f} s a step of 32', flush=True)
    print('SELFTEST', 'PASS' if all(ok) else 'FAIL', f'{sum(ok)} of {len(ok)}')
def card(name, seed, minutes):
    """on the card: the time a step by size, answers against the processor's, then the largest size that gets 2,500 steps or more into the minutes; a save every 3 minutes, STOP_NAME ends it at once with a save"""
    ink, bare = G.Ink('teach'), G.Bare('teach'); v = batch(ink, bare, [seed, 10 ** 6], 32); t = time.time(); batch(ink, bare, [seed, 10 ** 6 + 1], 32); made = time.time() - t; f = f'{OUT}/{name}.pt'; q = {}; torch.manual_seed(1); n = Net(32); [nn.init.normal_(c, 0, .03) for c in n.parameters()]
    with torch.no_grad(): a = n(tensor(v[0], v[1]))[0]; b = n.to('mps')(tensor(v[0], v[1]).to('mps'))[0].cpu(); gap = float((a - b).abs().max() / a.std()); print(f'card against processor: largest gap {gap:.1e} of the spread', flush=True); assert gap < 1e-2, 'REFUSED: the card answers otherwise'
    for w in (32, 64, 96, 128):
        n = Net(w).to('mps'); o = torch.optim.AdamW(n.parameters(), 1e-4)
        for i in range(12):
            if i == 4: torch.mps.synchronize(); t = time.time()
            o.zero_grad(); learn(n, *v[:4]); nn.utils.clip_grad_norm_(n.parameters(), 1.); o.step()
        torch.mps.synchronize(); q[w] = (time.time() - t) / 8; print(f'width {w}: {sum(c.numel() for c in n.parameters()):,} weights, {q[w]:.3f} s a step of 32, card {torch.mps.driver_allocated_memory() / 1e9:.1f} GB', flush=True); del n, o; torch.mps.empty_cache()
    print(f'made 32 maps in {made:.3f} s', flush=True); ok = [w for w in q if minutes * 60 / max(q[w], made / 2) >= 2500] or [32]; w = ok[-1]; steps = int(min(8000, minutes * 60 * .85 / max(q[w], made / 2)) // 250 * 250); print('taken: width', w, 'steps', steps, flush=True); run(name, w, steps, seed)
if __name__ == '__main__': test() if sys.argv[1] == 'test' else card(sys.argv[2], int(sys.argv[3]), float(sys.argv[4])) if sys.argv[1] == 'card' else run(sys.argv[2], *[int(v) for v in sys.argv[3:6]])
