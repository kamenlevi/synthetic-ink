"""teach2.py (lab letters, the test page): the letter part, second version: lessons from REAL maps with labels (0139's 128 clean windows read by PUB, whole pieces held back), a quarter of them with made strokes added. The net starts as the eye itself and learns only what to add: answer = k x eye + net.
 test | run NAME WIDTH STEPS SEED        every 100 steps: held-back pieces, the net against the best smoothed eye; the averaged weights of the best held-back step are kept (NAME.pt), the last ones in NAME_last.pt"""
import os, sys, json, time, glob, resource; sys.dont_write_bytecode = True; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, ground as G, teach as T
PT = 'DISK/Prizes/LAB_LETTERS/lp'; FL = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
class Net2(nn.Module):
    def __init__(s, w=16): super().__init__(); s.net = T.Net(w); s.k = nn.Parameter(torch.tensor(1.)); s.c = nn.Parameter(torch.tensor(0.)); nn.init.zeros_(s.net.ink.bias)
    def forward(s, x): m, one = s.net(x[:, :2]); return m + s.k * F.avg_pool2d(x[:, 2:], 2)[:, 0] + s.c, one
def tensor(z, ok): return torch.from_numpy(np.stack([np.stack([G.norm(a, k) for a, k in zip(z, ok)]), ok.astype(np.float32), cv2_all(z, ok)], 1))
def cv2_all(z, ok): return np.stack([np.where(k, cv2.GaussianBlur(a, (0, 0), .75), np.median(a[k])) for a, k in zip(z, ok)]).astype(np.float32)          # the eye, smoothed 6 px, in its own log-odds
P4H = ['PLACE', 'PLACE', 'PLACE']
class Real:
    """p4: Paris 4's half P4A too (REALP4_*.npz, its big patches stay ink); held back there: every third piece by name, from the second"""
    def __init__(s, part, p4=False):
        J = json.load(open(f'{T.OUT}/FAR213.json')); H = set(J['held']); s.W = []
        for f in sorted(glob.glob(f'{T.OUT}/REAL213_PUB51?.npz')):
            q = np.load(f)
            for k in J['use']:
                if (k in H) == (part == 'check'):
                    v = q[f'z{k}'].astype(np.float32)
                    if np.isfinite(v).mean() > .4: z, ok = G.fill(v); i, b = q[f'i{k}'] / 255., q[f'b{k}'] / 255.; y = np.full(z.shape, 2, np.uint8); y[b > .98] = 0; y[i > .5] = 1; y[~ok] = 2; s.W.append((z, ok, y, k))
        s.n = len(s.W)
        for f in sorted(glob.glob(f'{T.OUT}/REALP4_?_3.npz')) if p4 else ():
            q = np.load(f)
            for k in sorted(int(a[1:]) for a in q.files if a[0] == 'z'):
                if (str(q[f'n{k}']).split('_')[1] in P4H) == (part == 'check'):
                    v = q[f'z{k}'].astype(np.float32)
                    if np.isfinite(v).mean() > .4: z, ok = G.fill(v); i, b = q[f'i{k}'] / 255., q[f'b{k}'] / 255.; y = np.full(z.shape, 2, np.uint8); y[b > .98] = 0; y[i > .5] = 1; y[~ok] = 2; s.W.append((z, ok, y, 1000 + k))
        s.L = [j for j, w in enumerate(s.W) if (w[2] == 1).sum() > 60]
def warp(r, *A):
    z = np.exp(r.normal(0, .1)); a = np.radians(r.normal(0, 3)); c, n = 63.5, 128; R = np.array([[np.cos(a) * z, -np.sin(a) * z, 0], [np.sin(a) * z, np.cos(a) * z, 0]]); R[:, 2] = c - R[:, :2] @ (c + r.uniform(-24, 24, 2)); return [cv2.warpAffine(q, R, (n, n), flags=f, borderValue=v) for q, f, v in A]
def make(real, ink, r):
    g = [j for j in real.L if (j < real.n) == (r_ < .4)] if (r_ := r.random()) is not None and real.n < len(real.W) else real.L; w = real.W[g[r.integers(len(g))] if r.random() < .75 else r.integers(len(real.W))]; z, ok, y, _ = w; q = max(np.subtract(*np.percentile(z[ok], (75, 25))), .05); z, y = z.copy(), y.copy()
    if r.random() < .25: b, l = ink.draw(r); g = r.gamma(1.5, 1 / 1.5, int(l.max()) + 1).astype(np.float32); g[0] = 0; b, t = G.lay(b, g[l], r); z = z + q * np.exp(r.uniform(np.log(.5), np.log(3))) * cv2.GaussianBlur(b * t, (0, 0), r.uniform(1, 3)); e = y != 1; y[e & (b > .1)] = 2; y[e & ok & (b > .5) & (t > .2)] = 1
    z, y, o = warp(r, (z, cv2.INTER_LINEAR, 0), (y, cv2.INTER_NEAREST, 2), (ok.astype(np.uint8), cv2.INTER_NEAREST, 0)); ok = o > 0; z = np.where(ok, z, np.median(z[ok])) if ok.any() else z; y[~ok] = 2; z = z * np.exp(r.normal(0, .15)) + r.normal(0, .4)
    f = tuple(slice(None, None, v) for v in FL[r.integers(4)]); return z[f].astype(np.float32), ok[f], y[f]
def batch(real, ink, seed, n):
    r = np.random.default_rng(seed); o = []
    while len(o) < n:
        q = make(real, ink, r)
        if q[1].mean() > .3: o.append(q)
    return [np.stack([v[j] for v in o]) for j in range(3)]
def learn(net, z, ok, y, piece=8):
    a, b, n = T.sums(y); s = 0.; x = tensor(z, ok)
    for i in range(0, len(z), piece): t, k = T.half(y[i:i + piece]); m, _ = net(x[i:i + piece]); l = F.binary_cross_entropy_with_logits(m, t, reduction='none') * k; l = .5 * (l * t).sum() / a + .5 * (l * (1 - t)).sum() / b; l.backward(); s += float(l.detach())
    return s
def answers(net, W):
    with torch.inference_mode(): return np.concatenate([net(tensor(np.stack([w[0] for w in W[i:i + 4]]), np.stack([w[1] for w in W[i:i + 4]])))[0].numpy() for i in range(0, len(W), 4)])
def check(net, W):
    """held-back pieces: ink cells above bare ones of the same window, windows with ink alone"""
    W = [w for w in W if (w[2] == 1).sum() > 60 and (w[2] == 0).sum() > 400]; M = answers(net, W); o = []
    for m, (z, ok, y, _) in zip(M, W): t, k = (q[0].numpy() > 0 for q in T.half(y[None])); b = k & ~t; o.append([T.auc(e[t], e[b]) for e in [m] + [cv2.resize(cv2.GaussianBlur(z, (0, 0), s / 8), (64, 64), interpolation=cv2.INTER_AREA) for s in (6, 12, 24)]])
    return np.nanmean(o, 0).round(4).tolist(), len(W)
def run(name, w, steps, seed, bs=32, lr=1e-3):
    t0 = time.time(); p4 = name >= 'LP3'; real, ink, held = Real('teach', p4), G.Ink('teach'), Real('check', p4); assert not {v[3] for v in real.W} & {v[3] for v in held.W}; torch.manual_seed(seed); net, avg = Net2(w), Net2(w); avg.load_state_dict(net.state_dict()); o = torch.optim.AdamW(net.parameters(), lr, weight_decay=.05, betas=(.9, .98)); L, best = [], (0, -1); rec = lambda **k: open(f'{T.OUT}/{name}_RECORD.jsonl', 'a').write(json.dumps(k) + '\n'); os.makedirs(PT, exist_ok=True)
    chk = lambda n: (lambda A: (np.mean([a[0] for a in A], 0).round(4).tolist(), A))([check(n, [w for w in held.W if (w[3] >= 1000) == b]) for b in ((False, True) if p4 else (False,))])
    c = chk(avg); rec(start=0, seed=seed, width=w, steps=steps, bs=bs, lr=lr, code=[T.md5(os.path.abspath(__file__)), T.md5(T.__file__), T.md5(G.__file__)], maps=[len(real.W), len(held.W)], time=time.strftime('%F %T'), before=c[0]); print(name, 'weights', sum(p.numel() for p in net.parameters()), 'maps', len(real.W), 'with ink', len(real.L), 'held back', len(held.W), '| ink above bare on held-back pieces: net, eye 6/12/24 px', c, flush=True)
    for i in range(steps):
        for q in o.param_groups: q['lr'] = float(lr * min(1, (i + 1) / 100) * (.05 + .95 * .5 * (1 + np.cos(np.pi * i / steps))))
        o.zero_grad(); L.append(learn(net, *batch(real, ink, [seed, i], bs))); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); k = min(.99, (i + 1) / (i + 10))
        with torch.no_grad(): [a.lerp_(b, 1 - k) for a, b in zip(avg.parameters(), net.parameters())]
        if (i + 1) % 100 == 0 or i + 1 == steps or os.path.exists(f'{T.OUT}/STOP_{name}'):
            c = chk(avg); d = dict(model=avg.state_dict(), step=i + 1, width=w, seed=seed, steps=steps); torch.save(d, f'{PT}/{name}_last.pt')
            if c[0][0] > best[0]: best = (c[0][0], i + 1); torch.save(d, f'{PT}/{name}.pt')
            rec(step=i + 1, loss=float(np.mean(L[-100:])), held=c[0], by_scroll=c[1]); print('step', i + 1, 'loss', round(float(np.mean(L[-100:])), 4), c, 'k', round(float(avg.k.detach()), 2), 'clock', round(time.time() - t0), 'processor', round(time.process_time()), 'GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
            if os.path.exists(f'{T.OUT}/STOP_{name}'): break
    print('PART DONE run', name, 'best', best, 'md5', T.md5(f'{PT}/{name}.pt'))
def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); real, held, ink = Real('teach'), Real('check'), G.Ink('teach'); say(f'taught {len(real.W)} maps, held back {len(held.W)}, no window in both', not {v[3] for v in real.W} & {v[3] for v in held.W}); t = time.process_time(); z, k, y = batch(real, ink, 3, 64); say(f'lessons finite, {(time.process_time() - t) / .064:.0f} ms each; ink {np.mean(y == 1):.3f}, bare {np.mean(y == 0):.3f}', np.isfinite(z).all() and (y == 1).any()); n = Net2(16); a = answers(n, held.W[:4]); e = F.avg_pool2d(torch.from_numpy(cv2_all(np.stack([w[0] for w in held.W[:4]]), np.stack([w[1] for w in held.W[:4]])))[:, None], 2)[:, 0].numpy(); say('untaught it is the eye itself', np.allclose(a, e, atol=1e-5)); o = torch.optim.AdamW(n.parameters(), 1e-3); l = []
    for i in range(25): o.zero_grad(); l.append(learn(n, z[:32], k[:32], y[:32])); o.step()
    say(f'it learns: {l[0]:.3f} -> {l[-1]:.3f}', l[-1] < l[0]); w = [int((w[2] == 1).sum()) for w in real.W]; q = np.random.default_rng(1); say('four ways equally often', max(np.bincount(q.integers(4, size=4000))) < 1100); print('SELFTEST', 'PASS' if all(ok) else 'FAIL', f'{sum(ok)} of {len(ok)}')
if __name__ == '__main__': test() if sys.argv[1] == 'test' else run(sys.argv[2], *[int(v) for v in sys.argv[3:6]])
