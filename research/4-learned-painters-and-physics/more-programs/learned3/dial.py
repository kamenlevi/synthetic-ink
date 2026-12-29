"""lab learned3 dial.py: the cheap rival. Version 8 with ONE more number: its link dials h for 2 and 3 layers apart are multiplied by a (all three bands). a is picked on one half of the places by the link gap there and used on the other half (lab match's own halves), s solved again as in run4.py, everything else version 8.
pick SIDE | paint SIDE W NW (all letters of lab match's version 8 sample, share W of NW) | join SIDE.  k 910500"""
import sys; av = sys.argv[1:]; sys.argv = ['x']; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink as I, cpaint as P, copy, time
O = 'LABS/learned3/out'; s = av[1]; S = Side(s); L = np.arange(17); ID = np.load(f'{HERE}/out/M8_{s}_1.npz')['idx']; AS = (1., .75, .5, .25, 0.)
def tab(half): return json.load(open(f'{HERE}/out/T8_{s}_{half}.json'))
def arr(T): return {k: np.asarray(T[k], np.float32) for k in ('g', 'h', 's', 'd', 'ref0', 'wf_px', 'wf_w')}
def edges(sd, q): return np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32), P.weight(sd)
def with_a(T, a): T = copy.deepcopy(T); T['h'] = [[r[0], r[1] * a, r[2] * a] for r in T['h']]; return T
def solve_s(T, sel, t):
    """run4.py's step: s per layer so that the mean FINE log ratio meets the target t, on 60 letters of the solving half"""
    q = arr(T); C = []
    for i in np.random.default_rng([900050, ord(s)]).permutation(np.flatnonzero(sel))[:60]: x = np.moveaxis(S.x(i)[1], 0, -1).astype(np.float32); wf, wb = edges(S.sd[i], q); m = core(S.sd[i]); f = x - P.G(x, 2.); C.append((x, m, I.look(x, wf, 0 * wb, dict(q, s=np.ones(17, np.float32)), T['p'], T['q'], T['r'], T['b']), wb[..., None] * q['d'], .5 * np.log((f[m] ** 2).mean(0) + 1e-6)))
    a = np.array(T['s'], np.float32)
    for _ in range(4): g = np.mean([.5 * np.log((((y := np.clip(np.rint(x + Y * a + W), 0, 255)) - P.G(y, 2.))[m] ** 2).mean(0) + 1e-6) - l0 for x, m, Y, W, l0 in C], 0); a = np.clip(a * np.clip((t + .01) / (g + .01), .5, 2), 0, 3).astype(np.float32)
    a[:2] = 0; T['s'] = a.round(4).tolist(); return T
def one(i, T, q):
    sp = T['spread']; z = np.random.default_rng([900060, ord(s), int(i)]).standard_normal(3); ln = lambda k, v: float(np.exp(sp.get(k, 0.) * v - .5 * sp.get(k, 0.) ** 2)); B = S.x(i)[1]; x = np.moveaxis(B, 0, -1).astype(np.float32); y = np.rint(x + I.look(x, *edges(S.sd[i], q), q, T['p'], T['q'], T['r'], T['b'], ln('F', z[0]), ln('d', z[1]), sp.get('z', 0.) * z[2])); return np.moveaxis(np.clip(y, 0, 255), -1, 0).astype(np.uint8)
def links(x, m):
    x = x.astype(np.float32); g2, g4 = P.G(x, 2.), P.G(x, 4.); o = []
    for f in (x - g2, g2 - g4): c = np.corrcoef(f[m].T); o += [np.diagonal(c, k)[max(0, 7 - k):15 - k] for k in (1, 2, 3)]
    return np.concatenate(o)
if av[0] == 'pick':
    t0 = time.time(); o = np.load(f'{HERE}/out/ST_{s}.npz')['o']; lf = .5 * np.log(o[:, :, 1])
    for half, sel in (('0', ~S.fit), ('1', S.fit)):
        t = (lf[sel, 0] - lf[sel, 1:4].mean(1)).mean(0); t = np.maximum(np.convolve(np.pad(t, 1, 'edge'), np.array([1, 2, 1]) / 4, 'valid'), 0); J = np.random.default_rng([910500, ord(s)]).permutation(np.flatnonzero(sel))[:90]; R = np.mean([links(np.moveaxis(S.x(i)[0], 0, -1), core(S.sd[i])) for i in J], 0); best = None
        for a in AS:
            T = solve_s(with_a(tab(half), a), sel, t); q = arr(T); V = np.mean([links(np.moveaxis(one(i, T, q), 0, -1), core(S.sd[i])) for i in J], 0); e = 100 * (R - V); n = len(e) // 6; k = [np.sqrt((e[j * n:(j + 1) * n] ** 2).mean()) for j in range(6)]; sc = float(np.sqrt((e ** 2).mean())); print(f'side {s} half {half} a {a:.2f}: link gap, points, all {sc:.2f} | FINE 1, 2, 3 apart {k[0]:.1f} {k[1]:.1f} {k[2]:.1f} | MID {k[3]:.1f} {k[4]:.1f} {k[5]:.1f} | s largest {max(T["s"]):.2f} | {time.time() - t0:.0f} s', flush=True)
            if best is None or sc < best[0]: best = (sc, a, T)
        T = best[2]; T['version'] = 'v8+link'; T['a'] = best[1]; json.dump(T, open(f'{O}/TL_{s}_{half}.json', 'w'), indent=1); print('picked', best[1], flush=True)
elif av[0] == 'paint':
    w, nw = int(av[2]), int(av[3]); T = {h: json.load(open(f'{O}/TL_{s}_{h}.json')) for h in '01'}; Q = {h: arr(T[h]) for h in '01'}; R = {}; J = ID[w::nw]; t0 = time.time()
    for i in J:
        h = '0' if S.fit[i] else '1'; sd = S.sd[i]; q = np.where(BOX, sd, 999.)
        for k, v in measure(one(i, T[h], Q[h])[None], q <= 0, q, S.bad[i]).items(): R.setdefault(k, []).append(v[0])
    np.savez(f'{O}/LP_{s}_{w}of{nw}.npz', idx=J, **{k: np.stack(v) for k, v in R.items()}); print(s, len(J), f'{time.time() - t0:.0f} s')
elif av[0] == 'join':
    import glob; p = [np.load(f) for f in sorted(glob.glob(f'{O}/LP_{s}_*of*.npz'))]; ix = np.concatenate([q['idx'] for q in p]); o = np.argsort(ix); Z = dict(np.load(f'{HERE}/out/M8_{s}_1.npz')); assert (ix[o] == Z['idx']).all()
    for k in Z:
        if k not in ('idx', 'place'): v = Z[k].copy(); v[:, 4] = np.concatenate([q[k] for q in p])[o]; Z[k] = v
    np.savez(f'{O}/ML_{s}_1.npz', **Z); print(s, 'joined', len(ix))
