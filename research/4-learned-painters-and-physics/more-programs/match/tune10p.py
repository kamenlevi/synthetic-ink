""""""
import sys, time; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink10 as I, cpaint as P, read_clear as R, warnings; warnings.simplefilter('ignore'); R.PX = 'C'
s = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 200; S = Side(s); L = np.arange(17); st = np.load(f'{HERE}/out/ST_{s}.npz')['o']; lf = .5 * np.log(st[:, :, 1]); D = json.load(open(f'{HERE}/out/D4g_{s}.json'))[s]; WF = json.load(open(f'{HERE}/out/WF_{s}.json')); WB = json.load(open(f'{HERE}/out/WB_{s}.json')); SG = (0, 1, 1.4, 2, 2.8, 4); c3 = np.array([1, 2, 1]) / 4; sm = lambda v: np.convolve(np.pad(v, 1, 'edge'), c3, 'valid')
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
J = np.sort(np.random.default_rng([900057, ord(s)]).permutation(S.n)[:n]); Z0 = R.load(s); assert len(Z0['place']) == S.n; Z0 = {k: v[J][:, :4] if v.ndim > 1 else v[J] for k, v in Z0.items() if k in ('fine', 'mid', 'mean', 'band', 'J', 'cov', 'covm', 'skew', 'kurt', 'quant', 'patch', 'patchmean', 'acf', 'place')}; HO = [f32(i, 1) for i in J]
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
CF = f'{HERE}/out/T10CACHE_{s}.json'; CA = json.load(open(CF)) if os.path.exists(CF) else {}; T00 = time.time(); SEF = f'{HERE}/out/T10SE_{s}.json'; SE.update({tuple(k) if isinstance(k, list) else k: tuple(v) for k, v in json.load(open(SEF))} if os.path.exists(SEF) else {})
def loss(N):          # pieces: every value is kept on disk; a run stops itself before 60 s and the next one goes on
    k = json.dumps(N, sort_keys=True)
    if k not in CA:
        if time.time() - T00 > 55: sys.exit('more')
        r_ = np.array(list(rows(paint(N)).values())); CA[k] = (r_ ** 2).mean(0).tolist(); json.dump(CA, open(CF, 'w')); os.path.exists(SEF) or json.dump([[k, [float(x) for x in v]] for k, v in SE.items()], open(SEF, 'w'))
    return np.array(CA[k])
M0 = json.load(open(f'{HERE}/out/N10_{s}.json')); N = dict(q=M0['q'], p=M0['p'], r=M0['r'], b0=M0['b'][0], bm=M0['b'][0], b1=M0['b'][-1], F=M0['spread']['F'], sb=M0['spread']['b'], z=M0['spread']['z'], d=M0['spread']['d'], lim=0.); t0 = time.time(); best = loss(N); print(s, 'start', N, 'loss means %.3f spreads %.3f' % tuple(best), f'{time.time() - t0:.0f} s', flush=True)
for k, gr in (('bm', (0., .05, .1)), ('lim', (0., 8., 6., 5., 4.)), ('p', (.1, .2, .3, .4)), ('q', (2., 2.5, 3., 3.5)), ('b1', (.15, .25, .35, .45)), ('F', (0., .15, .3))):
    v0 = N[k]; tr = {v0: best}
    for v in gr:
        if v != v0: tr[v] = loss(dict(N, **{k: v}))
    v1 = min(tr, key=lambda v: tr[v].sum()); N[k], best = v1, tr[v1]; print(s, k, {v: '%.3f+%.3f=%.3f' % (*tr[v], tr[v].sum()) for v in sorted(tr)}, '->', v1, f'{time.time() - t0:.0f} s', flush=True)
json.dump(dict(p=N['p'], q=N['q'], r=N['r'], b=bl(N).round(4).tolist(), lim=ll(N).tolist(), sig=SG, spread=dict(F=N['F'], d=N['d'], z=N['z'], b=N['sb'])), open(f'{HERE}/out/N12_{s}.json', 'w')); print('done', N)
