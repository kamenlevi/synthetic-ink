""""""
import sys, os; os.environ['OMP_NUM_THREADS'] = '1'; av = sys.argv[1:]; sys.argv = ['x', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]); KIND = ['brightness', 'strength <.7 px', 'strength .7-2 px', 'strength 2-4 px', 'strength 4-8 px', 'lean', 'link to next layer', 'lines run on', 'lock fine to coarse']; GY, GX = np.mgrid[34:96:4, 34:96:4]
def feats(v, st):
    """v (17, 128, 128) -> (256 grid spots, 9 kinds x 5 depth ranges)"""
    x = (np.moveaxis(v, 0, -1).astype(np.float32) - st[0]) / st[1]; a, b, d, e = (g_(x, s) for s in (.7, 2., 4., 8.)); ff, f, m, c4 = x - a, a - b, b - d, d - e; fi = x - b; L = lambda q: g_(q, 3.); E = L(fi * fi) + 1e-4; M = L(m * m) + 1e-4; gy, gx = np.gradient(a, axis=(0, 1)); A, B, C_ = L(gy * gy), L(gx * gx), L(gy * gx); up = np.concatenate([L(fi[..., :-1] * fi[..., 1:]) / np.sqrt(E[..., :-1] * E[..., 1:]), np.zeros_like(E[..., :1])], -1)
    Q = [L(x), np.log(L(ff * ff) + 1e-4), np.log(L(f * f) + 1e-4), np.log(M), np.log(L(c4 * c4) + 1e-4), L(fi ** 3) / E ** 1.5, up, np.sqrt((A - B) ** 2 + 4 * C_ ** 2) / (A + B + 1e-4), L(fi * m) / np.sqrt(E * M)]; g = [q[GY.ravel(), GX.ravel()] for q in Q]; return np.stack([q[:, s:t if n != 6 else min(t, 16)].mean(1) for n, q in enumerate(g) for s, t in DEP.values()], 1)
def run6(ch):
    import torch, proof as P, resource; torch.set_num_threads(1); t0 = time.time(); ms = [P.reader(e)[0] for e in (511, 512, 513)]; S = side(); J = S.J[40 * ch:40 * ch + 40]; Y = []
    for i in J:
        x = (torch.from_numpy(S.x(i)[:, :, c, c].astype(np.float32)) - S.st[S.win[i]][0]) / S.st[S.win[i]][1]
        with torch.no_grad(): Y.append(np.stack([torch.cat([m(z) for z in x.split(2)]).numpy().reshape(4, 96, 96) for m in ms]))
    np.savez(f'{ROOT}/out/M6_{ch}.npz', y=np.array(Y, np.float32), idx=J, place=S.place[J]); print('maps chunk', ch, np.array(Y).shape, f'{time.time() - t0:.0f} s, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def model(X, y, fold, rows):
    """a smooth curved model: the numbers themselves plus 400 random waves of them, ridge, five turns over places; returns each spot's answer from a model that never saw its place"""
    Z = np.clip((X - X[rows].mean(0)) / (X[rows].std(0) + 1e-6), -4, 4); d = Z.shape[1]; g = np.random.default_rng(1); F = np.concatenate([np.ones((len(Z), 1)), Z, 2 ** .5 * np.cos(Z @ (g.standard_normal((d, 400)) * (1 / d) ** .5) + g.uniform(0, 2 * np.pi, 400))], 1).astype(np.float32); p = np.zeros(len(y), np.float32); G = []
    for f in range(5): m = rows & (fold == f); G.append(((F[m].T @ F[m]).astype(np.float64), (F[m].T @ y[m]).astype(np.float64), m.sum()))
    for f in range(5): A = sum(G[j][0] for j in range(5) if j != f); c_ = sum(G[j][1] for j in range(5) if j != f); n = sum(G[j][2] for j in range(5) if j != f); te = fold == f; p[te] = F[te] @ np.linalg.solve(A + 3e-3 * n * np.diag(np.r_[0, np.ones(len(A) - 1)]), c_).astype(np.float32)
    return p
def report(X, y, let, arm, pl):
    """X spots x 45, y the reader's answer, let = letter, arm 0 letter 1 near 2, 3 far, pl = place of each spot"""
    U = {p: j for j, p in enumerate(np.random.default_rng(3).permutation(sorted(set(pl))))}; fold = np.array([U[p] % 5 for p in pl]); r2 = lambda p, m: 1 - ((y[m] - p[m]) ** 2).mean() / y[m].var(); ink, bare, al = arm == 0, arm > 0, arm >= 0
    def won(q): a, b = (np.bincount(let[arm == e], q[arm == e], let.max() + 1) / np.maximum(np.bincount(let[arm == e], minlength=let.max() + 1), 1) for e in (0, 1)); ok = np.isin(np.arange(let.max() + 1), let[ink]); return (a[ok] > b[ok]).mean()
    P0 = model(X, y, fold, al); full = r2(P0, al); print(f'spots {len(y)}, letters {len(set(let))}, places {len(U)} | all 45 numbers explain: letters and bare {full:.2f}, within letters {r2(P0, ink):.2f}, within bare spots {r2(P0, bare):.2f} | letters that beat their near spot: reader {won(y):.0%}, these numbers {won(P0):.0%}')
    Pb = model(X, y, fold, bare); print(f'  learned on BARE papyrus only: explains bare {r2(Pb, bare):.2f}, letters {r2(Pb, ink):.2f}; letters that beat their near spot {won(Pb):.0%}, near and far bare spots differ from letters by {y[ink].mean() - y[bare].mean():+.2f}, of it predicted {Pb[ink].mean() - Pb[bare].mean():+.2f}'); res = {}
    for g, n in enumerate(KIND): o = np.isin(np.arange(45), range(5 * g, 5 * g + 5)); a, b = model(X[:, o], y, fold, al), model(X[:, ~o], y, fold, al); s, l = r2(a, al), r2(b, al); res[n] = 'DRIVER' if full >= .25 and s >= .5 * full and full - l >= .2 * full else ''; print(f'  {n:22s} alone {s:.2f} | without it {l:.2f} | letters over near, alone {won(a):.0%} | {res[n]}')
    for g, n in enumerate(DEP): o = np.arange(45) % 5 == g; a, b = model(X[:, o], y, fold, al), model(X[:, ~o], y, fold, al); print(f'  layers {n:15s} alone {r2(a, al):.2f} | without them {r2(b, al):.2f} | letters over near, alone {won(a):.0%}')
    print('  how each number moves with the answer (rank correlation, letters | bare), rows = kinds, columns = depth ranges', *DEP); rk = lambda v: np.argsort(np.argsort(v)); [print(f'  {n:22s}', ' '.join('%+.2f|%+.2f' % tuple(np.corrcoef(rk(X[m, 5 * g + d]), rk(y[m]))[0, 1] for m in (ink, bare)) for d in range(5))) for g, n in enumerate(KIND)]
    print('WORD:', ', '.join(n for n, w in res.items() if w) or 'NO SINGLE DRIVER', '' if full >= .25 else '| my numbers miss what it sees'); return full, res
def table(yf, nl=120):
    S = side(); X, y, let, arm, pl = [], [], [], [], []
    for n, i in enumerate(S.J[:nl]):
        A = S.x(i); ins = (S.sd[i] <= 0)[GY.ravel(), GX.ravel()]
        for e in range(4): F = feats(A[e], S.st[S.win[i]]); m = ins if e == 0 else np.ones(256, bool); X.append(F[m]); y.append(yf(n, i, e, F)[m]); let.append(np.full(m.sum(), n)); arm.append(np.full(m.sum(), e)); pl.append(np.full(m.sum(), S.place[i]))
    return tuple(map(np.concatenate, (X, y, let, arm, pl)))
def look():
    Z = [np.load(f'{ROOT}/out/M6_{q}.npz') for q in range(3)]; Y = np.concatenate([z['y'] for z in Z]).mean(1); assert np.array_equal(np.concatenate([z['idx'] for z in Z]), side().J[:120]); report(*table(lambda n, i, e, F: cv2.GaussianBlur(Y[n, e], (0, 0), 1.5)[GY.ravel() - 16, GX.ravel() - 16]))
def test6():
    g = np.random.default_rng(0); full, res = report(*table(lambda n, i, e, F: (3 * F[:, 32] + g.normal(0, .3, 256)).astype(np.float32), 30)); ok = [('a stand-in reader that looks at links in layers 8-10 only is named', full > .3 and [n for n, w in res.items() if w] == ['link to next layer'])]; full, res = report(*table(lambda n, i, e, F: g.normal(0, 1, 256).astype(np.float32), 30)); ok.append(('a reader of pure noise gets no driver', full < .05 and not any(res.values()))); [print('PASS' if b else 'FAIL', a) for a, b in ok]; sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test6() if av[0] == 'test' else look() if av[0] == 'look' else run6(int(av[1]))
