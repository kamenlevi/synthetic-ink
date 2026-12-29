""""""
import sys, hashlib; PF = 'LABS/seen/code/probe.py'; _s = open(PF).read(); assert hashlib.md5(_s.encode()).hexdigest() == 'ec49ee2d331850a3927b0580661a69bc'
exec(_s.rsplit('if __name__ ==', 1)[0].replace('R4_', 'R5_').replace('tmp_4_', 'tmp_5_').replace('round 4', 'round 5')); GR = np.stack(np.meshgrid(np.arange(128), np.arange(128), indexing='ij')).astype(np.float32)
def cells(t): return [(y, x) for y in range(0, 128, t) for x in range(0, 128, t)]
_KIT = {}
def bare_px(S, i):
    """px of the near crop that the teacher calls bare (under 64). Near spots lie about 60 px from their letter and are bare for sure only in the middle 80 px, so the crop's edges hold real ink (the checker)"""
    if not _KIT: import json as js; kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; _KIT.update(st=js.load(open(f'{kit}/STORES.json'))['stores'], t=C2.rows(f'{kit}/t_0.npy'), yx=np.load(f'{C2.OUT}/FM_clearB.npz')['yx'])
    y, x = (int(v) for v in _KIT['yx'][i][1]); return _KIT['t'](_KIT['st'][S.win[i]][1])[y - 64:y + 64, x - 64:x + 64] < 64
def quilt(N, t, g, soft=0, bare=None):
    """every t px cell gets a block from a random place of the same crop at least t px away; soft = px over which neighbours are blended. Returns the quilt and each cell's own brightness change per layer"""
    P = np.pad(N, ((8, 8), (8, 8), (0, 0)), mode='reflect'); o = np.zeros_like(P); n = np.zeros(P.shape[:2] + (1,), np.float32); st = np.zeros_like(N); h = soft // 2; r = np.minimum(1, (np.minimum(np.arange(t + 2 * h), np.arange(t + 2 * h)[::-1]) + .5) / max(2 * h, .5)).astype(np.float32); W = np.outer(r, r)[..., None]
    bad = np.pad(~bare if bare is not None else np.zeros((128, 128), bool), 8, mode='reflect').astype(np.int32).cumsum(0).cumsum(1); bad = np.pad(bad, ((1, 0), (1, 0))); u = t + 4; a_ = np.arange(129 - t) + 6; clean = bad[a_ + u][:, a_ + u] - bad[a_][:, a_ + u] - bad[a_ + u][:, a_] + bad[a_][:, a_] == 0; C_ = np.argwhere(clean)          # blocks without any px of ink, 2 px round them too, so that tile8 and tile8s take the same ones
    for y, x in cells(t):
        c_ = C_[np.maximum(abs(C_[:, 0] - y), abs(C_[:, 1] - x)) >= t]; a, b = c_[int(g.integers(len(c_)))] if len(c_) else (y, x)          # no clean block: the cell stays as it is
        s = P[a + 8 - h:a + 8 + t + h, b + 8 - h:b + 8 + t + h]; o[y + 8 - h:y + 8 + t + h, x + 8 - h:x + 8 + t + h] += W * s; n[y + 8 - h:y + 8 + t + h, x + 8 - h:x + 8 + t + h] += W; st[y:y + t, x:x + t] = N[a:a + t, b:b + t].mean((0, 1)) - N[y:y + t, x:x + t].mean((0, 1))
    return (o / np.maximum(n, 1e-6))[8:-8, 8:-8], st
def move(X, dy, dx): return np.stack([cv2.remap(X[..., l], GR[1] + dx, GR[0] + dy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT) for l in range(X.shape[-1])], -1)
def noise(N, k, band, m, g): z = part(g.standard_normal(N.shape).astype(np.float32), band, k); return N + m * z / z[k].std(0) * part(N, band, k)[k].std(0)
def probes(S, i, q):
    X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); L, N, F, G2 = X; sd = S.sd[i]; k = (sd <= 0) & BOX; w = np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]; g = lambda j: np.random.default_rng([900070, int(i), j]); M = {}
    bp = bare_px(S, i)
    for t in (4, 8, 16, 32): M[f'tile{t}'], st = quilt(N, t, g(t), 0, bp); (t == 8) and M.update(tile8m=M['tile8'] - st, step8=N + st)
    M['tile8s'] = quilt(N, 8, g(8), 4, bp)[0]; d = [cv2.GaussianBlur(z, (0, 0), 6.) for z in g(1).standard_normal((2, 128, 128)).astype(np.float32)]; d = [z / z[k].std() for z in d]; M.update({f'bend{a}': move(N, a * d[0], a * d[1]) for a in (2, 4)}); s = g(2).standard_normal((17, 2)).astype(np.float32); s = (s - s.mean(0)) / s.std(0)
    M.update({f'slide{a}': np.concatenate([move(N[..., l:l + 1], np.rint(a * s[l, 0]), np.rint(a * s[l, 1])) for l in range(17)], -1) for a in (2, 4, 8)}); M.update(turn90=np.rot90(N).copy(), upside=N[..., ::-1].copy(), noise05=noise(N, k, 'b0_2', .5, g(3)), noise1=noise(N, k, 'b0_2', 1, g(3)), noise1c=noise(N, k, 'b2_4', 1, g(4)))
    O = dict(real=L, near=N, far1=F, far2=G2, own=N + w * (L - N), own_t=N + w * (F - N)); O.update({n: N + w * (m - N) for n, m in M.items()}); V = np.stack(list(O.values())); h = np.stack([L if n == 'real' else F if n == 'far1' else G2 if n == 'far2' else N for n in O])
    return list(O), np.moveaxis(np.clip(np.rint(np.where(h == 0, 0, V)), 0, 255), -1, 1), k, M, None
def rough(n=120):
    """no reader: what each arm and real ink do to the papyrus, inside the stroke, as a multiple of the near bare spot's own value (median over letters): fine strength, and how well the fibres run on (coherence of the pattern's direction over 4 px)"""
    S = side(); R = {}
    def f(v, k):
        o = [part(np.moveaxis(v, 0, -1), 'b0_2', k)[k].std()]; v = np.moveaxis(v, 0, -1)[..., 6:14]; a, b = np.gradient(cv2.GaussianBlur(v, (0, 0), 1.), axis=(0, 1)); J = [cv2.GaussianBlur(z, (0, 0), 4.) for z in (a * a, b * b, a * b)]; c_ = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2) / (J[0] + J[1] + 1e-3); o.append(c_[k].mean()); y = part(np.moveaxis(np.moveaxis(v, -1, 0), 0, -1), 'b2_4', k)[k]; y = y - y.mean(0); o.append(np.mean([(y[:, l] * y[:, l + 1]).mean() / (y[:, l].std() * y[:, l + 1].std() + 1e-6) for l in range(7)])); return np.array(o)
    for i in S.J[:n]:
        a, V, k, _, _ = probes(S, i, None); V = V.astype(np.float32); e = f(V[1], k)
        for j, x in enumerate(a): R.setdefault(x, []).append(f(V[j], k) / e)
    print('against the near bare spot, median [25, 75 %]: fine strength | fibres run on (layers 6-13) | links to the next layer at 2-4 px'); [print(f'  {x:8s}', ' | '.join('%.2f [%.2f, %.2f]' % (np.median(v[:, c_]), *np.quantile(v[:, c_], (.25, .75))) for c_ in range(3))) for x, v in ((x, np.array(v)) for x, v in R.items())]; return R
def test5():
    S = side(); ok = []
    for i in S.J[:2]:
        n, V, k, M, _ = probes(S, i, None); N = np.moveaxis(S.x(i)[1].astype(np.float32), 0, -1); sd = S.sd[i]; far = sd >= 6; D = {a: np.moveaxis(v, 0, -1).astype(np.float32) for a, v in zip(n, V)}; cm = lambda Y, t: np.stack([Y[y:y + t, x:x + t].mean((0, 1)) for y, x in cells(t)])
        ok += [('nothing beyond 6 px', all((D[a][far] == N[far]).all() for a in n[4:])), ('hard blocks are pieces of the same crop, bit for bit', all(any((M[f'tile{t}'][32:32 + t, 64:64 + t] == N[a:a + t, b:b + t]).all() for a in range(129 - t) for b in range(129 - t)) for t in (8, 16))), ('tile8m keeps each cell\'s brightness, step8 has tile8\'s', abs(cm(M['tile8m'], 8) - cm(N, 8)).max() < .01 and abs(cm(M['step8'], 8) - cm(M['tile8'], 8)).max() < .01), ('step8 only adds a constant per cell', max((M['step8'] - N)[y:y + 8, x:x + 8].std((0, 1)).max() for y, x in cells(8)) < .01), ('soft blocks at a cell\'s middle are the hard ones', abs(M['tile8s'][35, 67] - M['tile8'][35, 67]).max() < .01), ('slide keeps each layer whole', abs(M['slide2'][20:-20, 20:-20].std((0, 1)) / N[20:-20, 20:-20].std((0, 1)) - 1).max() < .25), ('noise has the fine strength asked for', abs((M['noise1'] - N)[k].std(0) / part(N, 'b0_2', k)[k].std(0) - 1).max() < .01), ('no movement gives the crop back', abs(move(N, 0 * GR[0], 0 * GR[1]) - N).max() < .01)]
    g = np.random.default_rng(1); r = np.clip(g.normal(.5, .05, (120, len(n), 100)), 0, 1); [r.__setitem__((slice(None), n.index(a)), r[:, n.index(a)] + v) for a, v in (('own', .35), ('real', .4), ('tile8', .25))]; c_, o = read4((n, r, np.array([f'p{j % 40}' for j in range(120)]))); ok.append(('planted answers come back', bool(c_) and o['tile8'] == 'LOOKS LIKE INK' and o['bend2'] == 'NOTHING MUCH')); R = rough(2); ok.append(('sliding layers breaks links, blocks break fibres', np.median(np.array(R['slide4'])[:, 2]) < .7 and np.median(np.array(R['tile8'])[:, 1]) < .95)); ag = {}; [ag.setdefault(a, []).append(bool(b)) for a, b in ok]; [print('PASS' if all(b) else 'FAIL', a, len(b)) for a, b in ag.items()]; print(len(n), 'arms'); sys.exit(0 if all(b for _, b in ok) else 1)
if __name__ == '__main__': test5() if av[0] == 'test' else (read4(), rough()) if av[0] == 'read' else run4(int(av[1]))
