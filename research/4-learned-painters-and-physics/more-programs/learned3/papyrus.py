"""lab learned3 papyrus.py: the test page. ways of making new bare papyrus, judged against real bare spots.
make SIDE WAY -> big/PP_<side>_<way>.npz (two measure sets, place) | read | test (made-up papyrus)"""
import sys, os, time; av = sys.argv[1:]; sys.argv = ['x']
for v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
H3 = 'LABS/learned3'; sys.path.insert(0, f'{H3}/code'); import numpy as np, cv2, torch, torch.nn.functional as F, l3; torch.set_num_threads(1); cv2.setNumThreads(1)
WAYS = ('real2', 'real1', 'blur', 'flip', 'turn90', 'colour', 'blend', 'feed', 'depth', 'rot', 'seam'); c = slice(16, 112)
gb = lambda a, s: np.stack([cv2.GaussianBlur(l, (0, 0), s, borderType=cv2.BORDER_REFLECT_101) for l in a])
def flip(a, g): a = a[:, :, ::-1] if g.random() < .5 else a; return a[:, ::-1] if g.random() < .5 else a
def colour(x, g): w = np.exp(.25 * g.standard_normal(3)); m = x.mean((1, 2), keepdims=True); x = x - m; b1 = gb(x, 1.); b4 = gb(b1, 3.5); return (x - b1) * w[0] + (b1 - b4) * w[1] + b4 * w[2] + m
def blend(a, b, g): t = g.random() * np.pi / 2; ma, mb = (v.mean((1, 2), keepdims=True) for v in (a, b)); return (a - ma) * np.cos(t) + (b - mb) * np.sin(t) + ma
def seam(a, b, g):
    """a on one side of a wavy line through the middle, b on the other, 6 px wide; weights keep the spread; b's layer means are moved to a's"""
    H, W = a.shape[1:]; yy, xx = np.mgrid[:H, :W].astype(np.float32); t = g.random() * 2 * np.pi; u = (xx - W / 2) * np.cos(t) + (yy - H / 2) * np.sin(t); v = -(xx - W / 2) * np.sin(t) + (yy - H / 2) * np.cos(t); u = u + 6 * np.sin(v / g.uniform(8, 20) + g.random() * 6) + g.uniform(-12, 12); s = np.clip(u / 6 + .5, 0, 1) * np.pi / 2; ma, mb = (q.mean((1, 2), keepdims=True) for q in (a, b)); return (a - ma) * np.cos(s) + (b - mb) * np.sin(s) + ma
def way(w, a, b, g):
    """a, b (17, 128, 128) uint8, two bare spots -> new bare spot, uint8"""
    x, y = a.astype(np.float32), b.astype(np.float32)
    if w in ('real1', 'real2'): return a
    if w == 'blur': o = gb(x, .5)
    elif w == 'flip': o = flip(x, g)
    elif w == 'turn90': o = np.rot90(x, 1 if g.random() < .5 else 3, (1, 2))
    elif w == 'colour': o = colour(x, g)
    elif w == 'blend': o = blend(x, y, g)
    elif w == 'feed': o = colour(blend(x, flip(y, g), g), g)
    elif w == 'depth': o = np.roll(x, 1 if g.random() < .5 else -1, 0); o[0 if o[0].tolist() == x[-1].tolist() else -1] = x[0 if o[0].tolist() == x[-1].tolist() else -1]
    elif w == 'rot': M = cv2.getRotationMatrix2D((63.5, 63.5), g.uniform(-10, 10), 1); o = np.stack([cv2.warpAffine(l, M, (128, 128), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for l in x])
    elif w == 'seam': o = seam(x, y, g)
    return np.clip(np.rint(o), 0, 255).astype(np.uint8)
_g = torch.Generator().manual_seed(917000); K1 = torch.randn(96, 17, 1, 1, generator=_g) * torch.exp(-.5 * ((torch.arange(17).view(1, 17, 1, 1) - 16 * torch.rand(96, 1, 1, 1, generator=_g)) / 2.) ** 2); K2 = torch.randn(96, 1, 5, 5, generator=_g); K2 = K2 - K2.mean((2, 3), keepdim=True); K1 = K1 / K1.norm(dim=1, keepdim=True); K2 = K2 / K2.flatten(1).norm(dim=1).view(-1, 1, 1, 1); T0 = torch.rand(96, generator=_g).view(1, 96, 1, 1) * 1.5
def sees(Y):
    """Y (n, 17, 96, 96) uint8 -> l3 measures of the whole patch (8 px border left out), random filters"""
    x = torch.from_numpy(Y.astype(np.float32)); m = torch.zeros(len(x), 96, 96); m[:, 8:88, 8:88] = 1
    with torch.no_grad(): a = l3.measures(x, m); f = x - x.mean((2, 3), keepdim=True); r = F.conv2d(F.conv2d(f / 10., K1), K2, groups=96)[:, :, 6:-6, 6:-6]; b = torch.cat([F.relu(r - T0).mean((2, 3)), F.relu(-r - T0).mean((2, 3))], 1)
    return a.numpy(), torch.log(b + 1e-3).numpy()
def make(s, w):
    sys.path.insert(0, 'LABS/match/code'); from base import Side; S = Side(s); t = time.time(); u = np.unique(S.place); pl = S.place; hid = np.random.default_rng([917100, ord(s)]).permutation(len(u)) % 5; grp = np.array([hid[np.searchsorted(u, p)] for p in pl]); A, B, buf = [], [], []; far = lambda i, a: S.x(i)[a]
    for i in range(S.n):
        g = np.random.default_rng([917200, ord(s), WAYS.index(w), i]); o = np.flatnonzero((grp == grp[i]) & (pl != pl[i])); j = int(g.choice(o)); buf.append(way(w, far(i, 3 if w == 'real2' else 2), far(j, 2), g)[:, c, c])
        if len(buf) == 8 or i == S.n - 1: a, b = sees(np.stack(buf)); A.append(a); B.append(b); buf = []
    np.savez(f'{H3}/big/PP_{s}_{w}.npz', a=np.concatenate(A), b=np.concatenate(B), place=pl, grp=grp); print(s, w, S.n, f'{time.time() - t:.0f} s', flush=True)
def mine(n):
    """my own judge.py / judge2.py by path: lab fine's folder has files of the same names"""
    import importlib.util as U
    for k in ('judge', n):
        if k not in sys.modules or not sys.modules[k].__file__.startswith(H3): sp = U.spec_from_file_location(k, f'{H3}/code/{k}.py'); m = U.module_from_spec(sp); sys.modules[k] = m; a, sys.argv = sys.argv, ['x', 'x']; sp.loader.exec_module(m); sys.argv = a
    return sys.modules[n]
def auc_cv(f0, f1, pl, grp, reps=5):
    """folds = whole groups of places split so that the two partners of a blend always sit in the same fold: 5 groups; 5 draws only change the inner fold"""
    J2 = mine('judge2'); solve, auc, LAM = J2.solve, J2.auc, J2.LAM
    n = len(pl); X = np.concatenate([f0, f1]); y = np.r_[np.zeros(n), np.ones(n)]; f = np.r_[grp, grp]; md, sd = np.median(f0, 0), f0.std(0) + 1e-6; X = np.clip((X - md) / sd, -4, 4).astype(np.float64); X = np.concatenate([X, X ** 2], 1); q = X - X.mean(0); e, U = np.linalg.eigh(q.T @ q / len(q)); X = X @ U[:, -200:]; out = np.zeros(2 * n)
    for r in range(4):
        for k in range(5): te = f == k; inn = f == (k + 1 + r) % 5; t2 = ~te & ~inn; W = solve(X[t2], y[t2], LAM); b = int(np.argmax([auc(X[inn] @ w, y[inn]) for w in W])); w = solve(X[~te], y[~te], [LAM[b]])[0]; out[te] += X[te] @ w / (X[~te] @ w).std()
    return out.reshape(2, n).T
def read(ways=WAYS):
    boot = mine('judge').boot; J = {}
    for s in 'AB':
        R = np.load(f'{H3}/big/PP_{s}_real2.npz')
        for w in ways[1:]:
            Z = np.load(f'{H3}/big/PP_{s}_{w}.npz'); J[s, w] = [boot(auc_cv(R[k], Z[k], R['place'], R['grp']), R['place']) for k in 'ab']; print(f'side {s} {w:7s}', ' | '.join(f'{n} {a:.3f} [{l:.3f}, {h:.3f}]' for n, (a, l, h) in zip(('measures', 'filters'), J[s, w])), flush=True)
    ok = {(s, k): J[s, 'real1'][k][1] <= .5 <= J[s, 'real1'][k][2] and J[s, 'blur'][k][0] >= .75 for s in 'AB' for k in (0, 1)}; print('controls hold:', {f'{s} {("measures", "filters")[k]}': v for (s, k), v in ok.items()})
    for w in ways[3:]: v = [J[s, w][k] for s in 'AB' for k in (0, 1) if ok[s, k]]; print(f'{w:7s}', 'NO WORD' if len(v) < 4 else 'LOOKS REAL' if max(a for a, _, _ in v) < .56 else 'SHOWS' if any(a >= .6 and l > .5 for a, l, _ in v) else 'UNCLEAR')
def test():
    g = np.random.default_rng(917900); a, b = (np.clip(110 + 10 * g.standard_normal((17, 128, 128)), 1, 255).astype(np.uint8) for _ in 'ab'); r = []
    for w in WAYS: y = way(w, a, b, np.random.default_rng(1)); r.append((w + ' shape, type, same draw same bytes', y.shape == a.shape and y.dtype == np.uint8 and np.array_equal(y, way(w, a, b, np.random.default_rng(1)))))
    y = way('flip', a, b, np.random.default_rng(3)); r.append(('flips keep every value', np.array_equal(np.sort(y.ravel()), np.sort(a.ravel())))); ds = [way('depth', a, b, np.random.default_rng(k)) for k in range(8)]; r.append(('depth: every layer comes from the spot, one step away', all(np.array_equal(d[1:16], a[2:17]) or np.array_equal(d[1:16], a[0:15]) for d in ds) and all(np.array_equal(d[0], a[0]) or np.array_equal(d[0], a[1]) for d in ds) and all(np.array_equal(d[16], a[16]) or np.array_equal(d[16], a[15]) for d in ds)))
    sd = [way(w, a, b, np.random.default_rng(k)).std() / a.std() for w in ('blend', 'seam') for k in range(5)]; r.append((f'blend and seam keep the spread ({min(sd):.3f} to {max(sd):.3f})', max(abs(np.array(sd) - 1)) < .03)); q = sees(np.stack([a[:, c, c], b[:, c, c]])); r.append(('measures finite', all(np.isfinite(v).all() for v in q)))
    for n, k in r: print('PASS' if k else 'FAIL', n)
if __name__ == '__main__': [make(av[1], w) for w in (WAYS if av[2] == 'all' else [av[2]]) if not os.path.exists(f'{H3}/big/PP_{av[1]}_{w}.npz')] if av[0] == 'make' else read() if av[0] == 'read' else test()
