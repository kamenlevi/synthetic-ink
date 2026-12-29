""""""
import sys, os, time, json; av = sys.argv[1:]; sys.argv = ['x']; H3 = 'LABS/learned3'; M = 'LABS/match'; sys.path.insert(0, f'{M}/code'); sys.path.insert(0, f'{H3}/code')
import numpy as np; from base import Side, core; c = slice(16, 112); GRID = (0, 2, 4, 6, 8, 25); L = np.arange(17); FADE = np.interp(L, (0, 1, 5, 14, 17), (0, 0, 1, 1, 0)).astype(np.float32); KC = np.linalg.cholesky(np.exp(-.5 * ((L[:, None] - L[None]) / 2.5) ** 2) + 1e-6 * np.eye(17)).astype(np.float32)
def curve(side, i, k=0): return KC @ np.random.default_rng([919100, ord(side), int(i), k]).standard_normal(17).astype(np.float32) * FADE
def paper(side):
    f = f'{H3}/big/P11_{side}.npy'          # unpacked once, then read letter by letter (memory)
    if not os.path.exists(f): Z = np.load(f'{M}/out/P11_{side}_0.npz'); assert (Z['idx'] == np.arange(len(Z['idx']))).all(); np.save(f, Z['X']); del Z
    return np.load(f, mmap_mode='r')          # version 9's painted patches, lab match's own file
def edge(S, side):
    T = {h: json.load(open(f'{M}/out/T11_{side}_{h}.json')) for h in '01'}; return lambda i: np.interp(S.sd[i], T['0' if S.fit[i] else '1']['wb_px'], T['0' if S.fit[i] else '1']['wb_w']).astype(np.float32)
def widen(P, x, w, e, s): return np.where(x > 0, np.clip(np.rint(P.astype(np.float32) + s * e[:, None, None] * w), 1, 255), 0) if s else P.astype(np.float32)
def make(side):
    import torch, l3; torch.set_num_threads(1); t = time.time(); S = Side(side); P = paper(side); W = edge(S, side); O = {k: [] for k in [str(s) for s in GRID] + ['real', 'host']}
    with torch.no_grad():
        for i in range(S.n): X = S.x(i); w = W(i); e = curve(side, i); Y = np.stack([widen(P[i], X[1], w, e, s) for s in GRID] + [X[0], X[1]])[:, :, c, c].astype(np.float32); q = l3.measures(torch.from_numpy(Y), torch.from_numpy(core(S.sd[i])[c, c].astype(np.float32)).expand(len(Y), 96, 96)).numpy(); [O[k].append(v) for k, v in zip(O, q)]
    np.savez(f'{H3}/big/WD_{side}.npz', place=S.place, **{k: np.stack(v) for k, v in O.items()}); print(side, S.n, f'{time.time() - t:.0f} s', flush=True)
def read(side):
    import grain as Q; J, auc = Q.mine('judge2').judge, Q.mine('judge').auc; z = np.load(f'{H3}/big/WD_{side}.npz'); pl, R, H = z['place'], z['real'], z['host']; m, U = H[:, :17].mean(0), np.linalg.eigh(np.cov(H[:, :17].T))[1]; b = lambda f: (f[:, :17] - m) @ U; sb = b(H).std(0) + 1e-6; br = lambda f: (lambda q: np.concatenate([q, q * q], 1))(np.clip(b(f) / sb, -4, 4).astype(np.float64)); n = len(pl); u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng([919200, ord(side)]); W = np.stack([np.ones(len(u))] + [np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)])[:, ix]; A = lambda E: auc(np.r_[E[:, 0], E[:, 1]], np.r_[np.zeros(n), np.ones(n)], np.concatenate([W, W], 1)); o = {}
    for s in GRID:
        v = [A(Q.scores(z[str(s)], R, H, pl)), A(J(br(z[str(s)]), br(R), pl)[0])]; v0 = v if s == 0 else v0; o[s] = [(float(a[0]), float(a[0] - a0[0]), *map(float, np.quantile(a[1:] - a0[1:], [.025, .975]))) for a, a0 in zip(v, v0)]; print(f'side {side} s {s:2d} grey | ' + ' | '.join(f'{k} {a:.3f}, rise {d:+.3f} [{l:+.3f}, {h:+.3f}]' for k, (a, d, l, h) in zip(('all measures', 'brightness only'), o[s])), flush=True)
    json.dump(o, open(f'{H3}/out/WIDE_{side}.json', 'w'))
def copies(side):
    """lab match's guard 2: the changes of any two letters laid centre on centre, correlation over all 17 layers in the shared core px (at least 200; every second row and column, for speed)"""
    S = Side(side); P = paper(side); W = edge(S, side); J = np.sort(np.random.default_rng([919300, ord(side)]).permutation(S.n)[:200]); I = [core(S.sd[i])[32:96:2, 32:96:2] for i in J]; X = [S.x(i)[:2, :, 32:96:2, 32:96:2].copy() for i in J]
    def share(V):
        V = np.stack(V).astype(np.float32); hit = np.zeros(len(V), bool); K = np.stack(I).reshape(len(V), -1); V = V.reshape(len(V), 17, -1)
        for a in range(len(V)):
            q = K[a]; m = (K[:, q] & True).astype(np.float32); nn = m.sum(1) * 17; x = V[a][:, q]; y = V[:, :, q]; mx = m[:, None]; sx, sy = (x[None] * mx).sum((1, 2)) / np.maximum(nn, 1), (y * mx).sum((1, 2)) / np.maximum(nn, 1); dx, dy = (x[None] - sx[:, None, None]) * mx, (y - sy[:, None, None]) * mx; r = (dx * dy).sum((1, 2)) / np.sqrt(np.maximum((dx * dx).sum((1, 2)) * (dy * dy).sum((1, 2)), 1e-9)); r[a] = 0; r[nn < 50 * 17] = 0; hit[a] = r.max() >= .5
        return hit.mean()
    PP = [np.array(P[i][:, 32:96:2, 32:96:2]) for i in J]; WW = [W(i)[32:96:2, 32:96:2] for i in J]; out = {s: share([widen(p, x[1], w, curve(side, i), s) - x[1] for i, x, p, w in zip(J, X, PP, WW)]) for s in GRID}; import resource; print(f'side {side} ({resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB): letters whose change resembles another\'s (.5 or more), 200 letters: real - near bare {share([x[0].astype(np.float32) - x[1] for x in X]):.3f} | paint by s', {s: round(float(v), 3) for s, v in out.items()}, flush=True)
def word():
    o = {s: json.load(open(f'{H3}/out/WIDE_{s}.json')) for s in 'AB'}
    if min(o[s]['25'][1][1] for s in 'AB') < .05: print('WORD: NO WORD, the control is not seen'); return
    ok = None
    for s in GRID[1:-1]:
        if all(q[3] < .02 for a in 'AB' for q in o[a][str(s)]): ok = s
        else: break
    print('WORD: largest allowed s =', ok, 'grey')
def test():
    e = np.stack([curve('A', i) for i in range(4000)]); r = [(f'curve sd in the middle layers {e[:, 5:15].std(0).min():.3f} to {e[:, 5:15].std(0).max():.3f}', abs(e[:, 5:15].std(0) - 1).max() < .05), ('mean 0', abs(e.mean(0)).max() < .06), ('no two curves alike', len(np.unique(e.round(5), axis=0)) == 4000)]; P = np.full((17, 8, 8), 100, np.uint8); x = P.copy(); x[:, 0, 0] = 0; w = np.ones((8, 8), np.float32); y = widen(P, x, w, e[0], 6); r += [('empty px stay empty', not y[:, 0, 0].any()), ('added change is s x curve', np.abs(y[:, 1, 1] - 100 - 6 * e[0]).max() <= .51), ('s = 0 changes nothing', np.array_equal(widen(P, x, w, e[0], 0), P))]
    for n, k in r: print('PASS' if k else 'FAIL', n)
if __name__ == '__main__': dict(make=lambda: make(av[1]), read=lambda: read(av[1]), copies=lambda: copies(av[1]), word=word, test=test)[av[0]]()
