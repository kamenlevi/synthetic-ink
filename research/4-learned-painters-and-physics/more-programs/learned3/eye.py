""""""
import sys, os, time; av = sys.argv[1:]; sys.argv = ['x']; H3 = 'LABS/learned3'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code')
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, l3, torch, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(1); c = slice(16, 112)
class Eye(nn.Module):
    def __init__(s, w=32, L=17):
        super().__init__(); s.a = nn.Conv2d(2 * L, w, 3, padding=1); s.b = nn.ModuleList([nn.Conv2d(w, w, 3, padding=d, dilation=d) for d in (1, 2, 4, 7)]); s.n = nn.ModuleList([nn.BatchNorm2d(w) for _ in range(5)]); s.o = nn.Conv2d(w, 1, 1)
    def forward(s, x):
        h = F.silu(s.n[0](s.a(x)))
        for b, n in zip(s.b, s.n[1:]): h = h + F.silu(n(b(h)))
        return s.o(h)[:, 0]
def norm(x): g = l3.G(x, 6.); return torch.cat([(x - g) / 10., (g - g.mean((1, 2, 3), keepdim=True)) / 30.], 1)
def aug(x, m, g):
    if g.random() < .5: x, m = x.flip(-1), m.flip(-1)
    if g.random() < .5: x, m = x.flip(-2), m.flip(-2)
    return x, m
DEV = os.environ.get('EYE_DEV', 'cpu')          # 'mps' only inside the GPU queue
def train(get, npos, narm, steps, seed, bs=12, lr=3e-3, log=0):
    """get(i, arm) -> (17, 96, 96) float, (96, 96) mask; arm 0 = real, 1.. = bare"""
    torch.manual_seed(seed); g = np.random.default_rng([919500, seed]); M = Eye().to(DEV); M = M.to(memory_format=torch.channels_last) if DEV == 'cpu' else M; opt = torch.optim.AdamW(M.parameters(), lr=lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.15); H = []
    for t in range(steps):
        J = g.choice(npos, bs // 2, False); a = [get(i, 0) for i in J] + [get(i, int(g.integers(1, narm))) for i in J]; y = torch.cat([torch.ones(bs // 2), torch.zeros(bs // 2)]); x = torch.from_numpy(np.stack([q[0] for q in a])); m = torch.from_numpy(np.stack([q[1] for q in a]).astype(np.float32)); x, m, y = x.to(DEV), m.to(DEV), y.to(DEV); x, m = aug(x, m, g); x = norm(x) * float(np.exp(.1 * g.standard_normal())); q = M(x.to(memory_format=torch.channels_last) if DEV == 'cpu' else x); l = F.binary_cross_entropy_with_logits((q * m).sum((1, 2)) / m.sum((1, 2)), y * .95 + .025); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step(); H.append(l.detach())
        if log and (t + 1) % log == 0: print(f'   step {t + 1}: loss {float(torch.stack(H[-log:]).mean()):.3f}', flush=True)
    return M.eval()
def score(M, X, m):
    with torch.no_grad(): q = M(norm(torch.from_numpy(X).to(DEV))).cpu(); m = torch.from_numpy(m.astype(np.float32)); return ((q * m).sum((1, 2)) / m.sum((1, 2))).numpy()
def fit(side, half, seed, steps, tag=''):
    from base import Side, core; import wide; S = Side(side); P = wide.paper(side); tr = np.flatnonzero(~S.fit if half == '0' else S.fit); te = np.flatnonzero(S.fit if half == '0' else ~S.fit); t0 = time.time(); A = np.load(S.fn, mmap_mode='r')          # paint on half 0 = letters S.fit, table '0', solved on the others: the same split
    get = lambda i, a: (A[tr[i], a][:, c, c].astype(np.float32), core(S.sd[tr[i]])[c, c]); M = train(get, len(tr), 4, steps, seed, log=max(steps // 6, 1)); O = []
    for i in te: O.append(score(M, np.concatenate([A[i][:4], P[i][None]])[:, :, c, c].astype(np.float32), np.broadcast_to(core(S.sd[i])[c, c], (5, 96, 96)).copy()))
    torch.save({k: v.cpu() for k, v in M.state_dict().items()}, f'{H3}/big/EYE{tag}_{side}_{half}_{seed}.pt'); np.savez(f'{H3}/big/EYE{tag}_{side}_{half}_{seed}.npz', idx=te, s=np.stack(O), place=S.place[te]); import resource; print(side, half, seed, f'{steps} steps, {time.time() - t0:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
def read(side, tag=''):
    import glob, grain as Q; boot = Q.mine('judge').boot; D = {}
    for h in '01':
        p = [np.load(f) for f in sorted(glob.glob(f'{H3}/big/EYE{tag}_{side}_{h}_*.npz'))]
        if p: s = np.mean([q['s'] / q['s'][:, 1:4].std() for q in p], 0); D[h] = (s, p[0]['place'], len(p))
    s = np.concatenate([v[0] for v in D.values()]); pl = np.concatenate([v[1] for v in D.values()])
    for a, b, t in ((1, 0, 'REAL against near bare'), (2, 0, 'REAL against far bare'), (1, 4, 'version 9 against near bare'), (4, 0, 'REAL against version 9'), (1, 2, 'control: far against near bare')): print(f'side {side} eye{tag} | {len(pl)} letters, starts {[v[2] for v in D.values()]} | {t:32s} %.3f [%.3f, %.3f]' % boot(s[:, [a, b]], pl), '| halves', ' '.join('%.3f' % boot(v[0][:, [a, b]], v[1])[0] for v in D.values()))
    print('   mean score, in sd of bare spots: real %.2f, near 0, version 9 %+.2f' % ((s[:, 0] - s[:, 1]).mean(), (s[:, 4] - s[:, 1]).mean()))
def test():
    """made-up papyrus: a thin bright sheet that follows a wandering surface, planted at the same MEAN brightness per layer in the 'paint' but not on the surface"""
    import cv2; g = np.random.default_rng(1); G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s); L = np.arange(17)[:, None, None]
    def spot(): x = np.stack([G(g.standard_normal((96, 96)).astype(np.float32), 1.) for _ in range(17)]) * 35; z = G(g.standard_normal((96, 96)).astype(np.float32), 14.) ; z = 9 + 2.5 * z / z.std(); return x + 20 / (1 + np.exp(-(L - z) * 1.2)).astype(np.float32), z
    m = np.zeros((96, 96), bool); m[24:72, 34:62] = True; D = {}
    def get(i, a):
        if (i, a) not in D: x, z = spot(); D[i, a] = (x + (14 * np.exp(-.5 * ((L - z) / .8) ** 2) * m if a == 0 else 0)).astype(np.float32)
        return D[i, a], m
    M = train(get, 40, 2, int(av[1]) if len(av) > 1 else 150, 0, log=50); T = [[spot() for _ in range(2)] for _ in range(40)]; ink = lambda z: 14 * np.exp(-.5 * ((L - z) / .8) ** 2) * m; prof = np.mean([ink(t[0][1])[:, m].mean(1) for t in T], 0)[:, None, None] * m; s = np.stack([score(M, np.stack([t[0][0] + ink(t[0][1]), t[1][0], t[1][0] + prof]).astype(np.float32), np.stack([m] * 3)) for t in T]); a = lambda i, j: (s[:, i][:, None] > s[:, j][None]).mean(); print('PASS' if a(0, 1) > .9 else 'FAIL', f'planted surface ink against bare {a(0, 1):.2f} (bar .90); the same ink smeared to its average depth curve against bare {a(2, 1):.2f}')
if __name__ == '__main__': dict(test=test, fit=lambda: fit(av[1], av[2], int(av[3]), int(av[4]), *av[5:6]), read=lambda: read(*av[1:3]))[av[0]]()
