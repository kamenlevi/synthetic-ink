""""""
import sys, time; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink10 as I, cpaint as P, read_clear as R, warnings; warnings.simplefilter('ignore'); R.PX = 'C'
s = sys.argv[1]; n = 200; S = Side(s); L = np.arange(17); st = np.load(f'{HERE}/out/ST_{s}.npz')['o']; lf = .5 * np.log(st[:, :, 1]); D = json.load(open(f'{HERE}/out/D4g_{s}.json'))[s]; WF = json.load(open(f'{HERE}/out/WF_{s}.json')); WB = json.load(open(f'{HERE}/out/WB_{s}.json')); SG = (0, 1, 1.4, 2, 2.8, 4); c3 = np.array([1, 2, 1]) / 4; sm = lambda v: np.convolve(np.pad(v, 1, 'edge'), c3, 'valid')
f32 = lambda i, a: np.moveaxis(S.x(i)[a], 0, -1).astype(np.float32); ed = lambda i, f: tuple(np.interp(S.sd[i], w[f]['px'], w[f]['w']).astype(np.float32) for w in (WF, WB)); sel = {'0': ~S.fit, '1': S.fit}; H = {}
for f, m in sel.items():
    b = sm((st[m, 0, 0] - st[m, 1, 0]).mean(0)) * np.interp(L, (5, 6.5, 12.5, 14), (0, 1, 1, 0)); w = np.mean([ed(i, f)[1][core(S.sd[i])].mean() for i in np.flatnonzero(m)[::3]]); H[f] = dict(d0=np.maximum(b, 0) / w, t=np.maximum(sm((lf[m, 0] - lf[m, 1:4].mean(1)).mean(0)), 0), ref0=np.exp(lf[m, 1:].mean((0, 1))).astype(np.float32), C=[(f32(i, 1), core(S.sd[i]), *ed(i, f), lf[i, 1]) for i in np.random.default_rng([900050, ord(s)]).permutation(np.flatnonzero(m))[:40]])
def undo(d, z):
    if z < .6: return d
    k = np.exp(-.5 * ((L[:, None] - L[None]) / z) ** 2); k /= k.sum(1, keepdims=True); return np.maximum(2 * d - k @ d, 0)
bl = lambda N: np.r_[[N['b0']] * 8, [N['bm']] * 5, [N['b1']] * 4].astype(np.float32); ll = lambda N: np.r_[[0.] * 8, [N['lim']] * 5, [0.] * 4].astype(np.float32)
def solve(f, N):
    h = H[f]; q = dict(g=np.array(D[f]['g'], np.float32), h=np.array(D[f]['h'], np.float32), d=undo(h['d0'], N['z']).astype(np.float32), ref0=h['ref0'], s=np.ones(17, np.float32)); a = q['s'].copy(); C = [(x, m, I.look(x, wf, 0 * wb, q, N['p'], N['q'], N['r'], bl(N), sig=SG, lim=ll(N)), wb[..., None] * q['d'], l0) for x, m, wf, wb, l0 in h['C']]
    for _ in range(5): g = np.mean([.5 * np.log((((y := np.clip(np.rint(x + Y * a + W), 0, 255)) - P.G(y, 2.))[m] ** 2).mean(0)) - l0 for x, m, Y, W, l0 in C], 0); a = np.clip(a * np.clip((h['t'] + .01) / (g + .01), .5, 2), 0, 3).astype(np.float32)
    a[:2] = 0; return dict(q, s=a)
J = np.sort(np.random.default_rng([900057, ord(s)]).permutation(S.n)[200:]); Z0 = R.load(s); assert len(Z0['place']) == S.n; Z0 = {k: v[J][:, :4] if v.ndim > 1 else v[J] for k, v in Z0.items() if k in ('fine', 'mid', 'mean', 'band', 'J', 'cov', 'covm', 'skew', 'kurt', 'quant', 'patch', 'patchmean', 'acf', 'place')}; HO = [f32(i, 1) for i in J]
def paint(N):
    T = {f: solve(f, N) for f in '01'}; O = {}
    for x, i in zip(HO, J):
        f = '0' if S.fit[i] else '1'; z = np.random.default_rng([900060, ord(s), int(i)]).standard_normal(4); ln = lambda k, v: float(np.exp(N[k] * v - .5 * N[k] ** 2)); y = np.clip(np.rint(x + I.look(x, *ed(i, f), T[f], N['p'], N['q'], N['r'], bl(N) + N['sb'] * z[3], ln('F', z[0]), ln('d', z[1]), N['z'] * z[2], SG, ll(N))), 0, 255).astype(np.uint8)
        for k, v in measure(np.moveaxis(y, -1, 0)[None], S.sd[i] <= 0, np.where(BOX, S.sd[i], 999.), S.bad[i]).items(): O.setdefault(k, []).append(v)
    return R.props({k: np.concatenate([v, np.stack(O[k])], 1) if k != 'place' else v for k, v in Z0.items()})
W = R.Boot(Z0['place']).W; SE = {}
def rows(Q):
    o = {}
    for k, v in Q.items():
        g = v[:, 0] - v[:, 4]; ok = np.isfinite(v[:, 0]) & np.isfinite(v[:, 4])
        if ok.sum() < 30: continue
        a, b = v[ok, 0], v[ok, 4]
        if k not in SE: w = W[:, ok]; w = w / w.sum(1, keepdims=True); sdw = lambda u: np.sqrt(np.maximum(w @ (u * u) - (w @ u) ** 2, 1e-12)); SE[k] = (w @ (a - b)).std(), np.log(sdw(b) / sdw(a)).std()
        o[k] = (a - b).mean() / SE[k][0], np.log(b.std() / a.std()) / SE[k][1]
    return o

N12 = json.load(open(f'{HERE}/out/N12_{s}.json')); sp = N12['spread']; N = dict(q=N12['q'], p=N12['p'], r=N12['r'], b0=N12['b'][0], bm=N12['b'][10], b1=N12['b'][-1], lim=N12['lim'][10], F=sp['F'], d=sp['d'], z=sp['z'], sb=sp['b'])
P9 = np.load(f'{HERE}/out/P11_{s}_0.npz'); X9 = P9['X']; at = {int(i): j for j, i in enumerate(P9['idx'])}; O = {}
MODE = sys.argv[2]; CH = lambda c: f'{HERE}/out/C10_{s}_{c}.npz'
for i in ([] if MODE != '9' else J):
    for k, v in measure(X9[at[int(i)]][None], S.sd[i] <= 0, np.where(BOX, S.sd[i], 999.), S.bad[i]).items(): O.setdefault(k, []).append(v)
if MODE == '9': np.savez(CH('9'), **{k: np.stack(v) for k, v in O.items()}); sys.exit()
if MODE == '10':
    O = {}; T = {f: solve(f, N) for f in '01'}; w0 = int(sys.argv[3])
    for x, i in list(zip(HO, J))[w0::2]:
        f = '0' if S.fit[i] else '1'; z = np.random.default_rng([900060, ord(s), int(i)]).standard_normal(4); ln = lambda k, v: float(np.exp(N[k] * v - .5 * N[k] ** 2)); y = np.clip(np.rint(x + I.look(x, *ed(i, f), T[f], N['p'], N['q'], N['r'], bl(N) + N['sb'] * z[3], ln('F', z[0]), ln('d', z[1]), N['z'] * z[2], SG, ll(N))), 0, 255).astype(np.uint8)
        for k, v in measure(np.moveaxis(y, -1, 0)[None], S.sd[i] <= 0, np.where(BOX, S.sd[i], 999.), S.bad[i]).items(): O.setdefault(k, []).append(v)
    np.savez(CH(f'10_{w0}'), **{k: np.stack(v) for k, v in O.items()}); sys.exit()
q9 = dict(np.load(CH('9'))); u, v_ = (np.load(CH(f'10_{w}')) for w in (0, 1)); q10 = {}
for k in q9: z = np.empty_like(q9[k]); z[0::2], z[1::2] = u[k], v_[k]; q10[k] = z
put = lambda o: rows(R.props({k: np.concatenate([v, o[k]], 1) if k != 'place' else v for k, v in Z0.items()}))
A = put(q9); B = put(q10); K = [k for k in A if k in B]; a, b = (np.array([q[k] for k in K]) ** 2 for q in (A, B)); print(s, 'letters', len(J), 'rows', len(K), '| version 9: means %.3f spreads %.3f' % tuple(a.mean(0)), '| version 10: means %.3f spreads %.3f' % tuple(b.mean(0)), '| VERSION', 10 if b.mean(0).sum() < a.mean(0).sum() else 9, 'stays')
d = b[:, 0] - a[:, 0]; o = np.argsort(d); print(' better:', [(K[i], round(float(a[i, 0]), 1), round(float(b[i, 0]), 1)) for i in o[:8]]); print(' worse:', [(K[i], round(float(a[i, 0]), 1), round(float(b[i, 0]), 1)) for i in o[::-1][:8]])
