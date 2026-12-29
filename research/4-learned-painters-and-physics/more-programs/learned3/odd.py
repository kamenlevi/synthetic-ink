"""
A small network sees a patch with 6 % of its columns hidden (all 17 layers of a hidden px are replaced by a neighbour's, 1 to 3 px away) and predicts the hidden values. It is taught ONLY on bare spots (near, far 1, far 2) of one half of the places, no letter ever; read on the other half, both ways.
MAIN NUMBER: log of the mean squared miss inside the stroke, layers 6-12, over the same layers' own variance under a 2 px blur; AUC real clear letter against its near bare spot, places redrawn. Second: the same in all 17 layers, as one classifier (place-held-out) with the miss a layer.
CONTROLS (no ink, both score as ink with readers 511-513): 'shuffled' 8 px blocks and 'swapped' fine detail must be told from near at .80 or more, else NO WORD; far 1 against near: its interval must reach into .45 to .55.
WORDS: INK IS ODD if the lower end is above .60; INK IS AS PLAIN AS PAPYRUS if the upper end is below .60; else UNCLEAR"""
import sys, time; av = sys.argv[1:]; s = av[0] if av[0] in 'AB' else 'B'; src = open('LABS/learned3/code/fibre.py').read(); sys.argv = ['x', s]; exec(src.split("P = wide.paper(s); ")[0] .replace("S = Side(s); ", "S = Side(s)\n")); c = slice(16, 112); B = lambda y, g: cv2.GaussianBlur(y, (0, 0), g); fine = lambda y: y - B(y, 1.); exec("def shuffled" + src.split("def shuffled")[1].split("O = []")[0])
import torch, torch.nn as nn, grain as Q; torch.set_num_threads(1); J1 = Q.mine('judge'); J2 = Q.mine('judge2'); ARMS = ('real', 'near', 'far1', 'shuffled', 'swapped')
net = lambda w=40: nn.Sequential(nn.Conv2d(18, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.SiLU(), nn.Conv2d(w, w, 3, padding=1), nn.SiLU(), nn.Conv2d(w, 17, 1))
def hide(x, g, share=.06):
    """x (n, 17, H, W) -> hidden picture with its mask as 18th channel"""
    n, _, H, W = x.shape; m = torch.rand(n, H, W, generator=g) < share; dy, dx = (torch.randint(-3, 4, (n, H, W), generator=g) for _ in range(2)); z = (dy == 0) & (dx == 0); dx = torch.where(z, torch.ones_like(dx), dx); yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij'); q = x[torch.arange(n)[:, None, None], :, (yy + dy).clamp(0, H - 1), (xx + dx).clamp(0, W - 1)].permute(0, 3, 1, 2); return torch.cat([torch.where(m[:, None], q, x), m[:, None].float()], 1), m
def teach(get, n, steps, seed, bs=8):
    torch.manual_seed(seed); G = torch.Generator().manual_seed(seed + 1); g = np.random.default_rng([922000, seed]); M = net(); opt = torch.optim.Adam(M.parameters(), 2e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.1); H = []
    for t in range(steps):
        x = np.stack([get(int(g.integers(n)), int(g.integers(1, 4))) for _ in range(bs)]); k = g.random(2) < .5; x = x[..., ::-1] if k[0] else x; x = x[..., ::-1, :] if k[1] else x; x = torch.from_numpy(np.ascontiguousarray(x)).float(); h, m = hide(x, G, .05 + .1 * float(g.random())); l = (((M(h) - x) ** 2) * m[:, None]).sum() / (m.sum() * 17); opt.zero_grad(); l.backward(); opt.step(); sch.step(); H.append(l.item())
    print(f'   taught: miss {np.mean(H[:50]):.3f} -> {np.mean(H[-100:]):.3f} (variance of the picture 1)', flush=True); return M.eval()
@torch.no_grad()
def miss(M, X, m, seed, reps=3, share=.12):
    """X (arms, 17, H, W), m stroke -> (arms, 17) log miss over local variance; the same hidden px for every arm"""
    X = torch.from_numpy(X).float(); num, k = 0, 0; mt = torch.from_numpy(m)
    for r in range(reps): g = torch.Generator().manual_seed(seed * 10 + r); h, q = hide(X[:1], g, share); H = [hide(x[None], torch.Generator().manual_seed(seed * 10 + r), share)[0] for x in X]; e = (M(torch.cat(H)) - X) ** 2; w = (q[0] & mt).float(); num = num + (e * w).sum((2, 3)); k = k + w.sum()
    v = np.stack([[fine2(l)[m].var() for l in x] for x in X.numpy()]); return np.log((num / k).numpy() + 1e-4) - np.log(v + 1e-4)
fine2 = lambda l: l - cv2.GaussianBlur(l, (0, 0), 2.)
norm = lambda a: (a.astype(np.float32) - 110.) / 25.
def main(steps):
    A = np.load(S.fn, mmap_mode='r'); R = np.zeros((S.n, 5, 17)); t0 = time.time()
    for h in (0, 1):
        tr, te = np.flatnonzero(S.fit == bool(h)), np.flatnonzero(S.fit != bool(h)); M = teach(lambda i, a: norm(A[tr[i], a][:, c, c]), len(tr), steps, h); t1 = time.time()
        for i in te: x = A[i][:4, :, c, c]; hw = [np.ascontiguousarray(np.moveaxis(v, 0, -1)).astype(np.float32) for v in x]; sh = shuffled(hw[1], np.random.default_rng([921000, i])); sw = B(hw[1], 1.) + fine(hw[2]); R[i] = miss(M, np.stack([norm(np.moveaxis(v, -1, 0)) for v in (hw[0], hw[1], hw[2], sh, sw)]), core(S.sd[i])[c, c], int(i))
    np.savez(f'{H3}/big/ODD_{s}.npz', R=R, place=S.place); print(f'side {s}: {S.n} letters never taught, {len(set(S.place))} places, {time.time() - t0:.0f} s'); show(R, S.place)
def show(R, pl):
    v = R[:, :, 6:13].mean(2); a = {}
    for j in (3, 4, 2, 0): a[j] = J1.boot(np.stack([v[:, 1], v[:, j]], 1), pl); print(f'   {ARMS[j]:9s} against near: how badly papyrus explains it, layers 6-12 %.3f [%.3f, %.3f]' % a[j], {3: '(control, bar .80)', 4: '(control, bar .80)', 2: '(control, .45 to .55)'}.get(j, '<- MAIN'))
    ok = a[3][0] >= .8 and a[4][0] >= .8 and a[2][1] < .55 and a[2][2] > .45; w = 'NO WORD (control)' if not ok else 'INK IS ODD' if a[0][1] > .6 else 'INK IS AS PLAIN AS PAPYRUS' if a[0][2] < .6 else 'UNCLEAR'; print('   WORD:', w); X = J2.prep(R); print('   all 17 layers, real against near %.3f [%.3f, %.3f]' % J1.boot(J2.judge(X[:, 1], X[:, 0], pl)[0], pl)); d = R[:, 0] - R[:, 1]; print('   real minus near, percent of the miss, layers 0-16', ' '.join(f'{100 * x:+.0f}' for x in d.mean(0))); return w
def test():
    g = np.random.default_rng(3); mk = lambda: np.stack([cv2.GaussianBlur(g.standard_normal((96, 96)).astype(np.float32), (0, 0), 1.3) * 4.6 for _ in range(17)]); D = [mk() for _ in range(40)]; M = teach(lambda i, a: D[i], 40, 150, 0); m = np.zeros((96, 96), bool); m[30:66, 30:66] = 1; r = []
    for i in range(12): x = mk(); y = x.copy(); y[:, 30:66, 30:66] += .5 * g.standard_normal((17, 36, 36)); r.append(miss(M, np.stack([y.astype(np.float32), x]), m, i)[:, 6:13].mean(1))
    r = np.array(r); print('PASS' if (r[:, 0] > r[:, 1]).all() else 'FAIL', f'planted new noise is odd: log miss {r[:, 0].mean():.2f} against {r[:, 1].mean():.2f}'); pl = g.integers(0, 40, 300); o = []
    for e in (.6, 0.): R = g.normal(0, .3, (300, 5, 17)); R += g.normal(0, .3, (300, 5, 1)); R[:, 3:] += 1.5; R[:, 0] += e; o.append(show(R, pl))
    print('PASS' if o == ['INK IS ODD', 'INK IS AS PLAIN AS PAPYRUS'] else 'FAIL', 'planted words come back')
test() if av[0] == 'test' else main(int(av[1]) if len(av) > 1 else 1500)
