"""version 4: clearink.py itself, tables per side and per half of the places. s per layer solved so that the mean FINE log ratio in the core equals real's (letter - mean of three bare spots, smoothed 1-2-1) on 60 letters. Then paints: the random 240 or all letters, each with the other half's table.
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink9 as I, cpaint as P, hashlib
s, tag, N, mode = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4]; S = Side(s); o = np.load(f'{HERE}/out/ST_{s}.npz')['o']; lf = .5 * np.log(o[:, :, 1]); L = np.arange(17); fn = lambda f: f'{HERE}/out/T{tag}_{s}_{f}.json'
def bright(sel, wbc):
    """brightness per layer: letter - near bare spot (lab fine's own control), smoothed 1-2-1, only where the side's interval can leave out 0: layers 6..13, tapered to 0 beyond; divided by the brightness curve's mean in the core"""
    m = (o[sel, 0, 0] - o[sel, 1, 0]).mean(0); m = np.convolve(np.pad(m, 1, 'edge'), np.array([1, 2, 1]) / 4, 'valid') * np.interp(L, (5, 6.5, 12.5, 14), (0, 1, 1, 0)); w = np.mean([np.interp(S.sd[i], wbc['px'], wbc['w'])[core(S.sd[i])].mean() for i in np.flatnonzero(sel)[::3]]); return (np.maximum(m, 0) / w).round(3).tolist()
def undo(d, z):
    """the letters' own depth shifts (sd z layers) blur the average profile; sharpen it beforehand by the same amount (one step), never below 0"""
    if z < .6: return d
    d = np.array(d); k = np.exp(-.5 * ((L[:, None] - L[None]) / z) ** 2); k /= k.sum(1, keepdims=True); return np.maximum(2 * d - k @ d, 0).round(3).tolist()
def edges(sd, q): return np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32), np.interp(sd, q['wb_px'], q['wb_w']).astype(np.float32)
if mode == 'solve':
    D = json.load(open(f'{HERE}/out/D3g_{s}.json'))[s]; WF = json.load(open(f'{HERE}/out/WF_{s}.json'))
    WBC = json.load(open(f'{HERE}/out/WB_{s}.json'))
    for f, sel in (('0', ~S.fit), ('1', S.fit), ('all', np.ones(S.n, bool))):
        T = dict(side=s, train_half=dict(A='P4B', B='P4A')[s], frame='abs', wf_px=WF[f]['px'], wf_w=WF[f]['w'], wb_px=WBC[f]['px'], wb_w=WBC[f]['w'], g=[(np.array(D[f]['g'][0]) * N.get('tilt', 1.)).round(4).tolist()] + D[f]['g'][1:], h=D[f]['h'], d=undo(bright(sel, WBC[f]), N['spread'].get('z', 0.)), ref0=np.exp(lf[sel, 1:].mean((0, 1))).round(4).tolist(), **N); q = {k: np.asarray(T[k], np.float32) for k in ('g', 'h', 'd', 'ref0', 'wf_px', 'wf_w', 'wb_px', 'wb_w')}
        t = (lf[sel, 0] - lf[sel, 1:4].mean(1)).mean(0); t = np.maximum(np.convolve(np.pad(t, 1, 'edge'), np.array([1, 2, 1]) / 4, 'valid'), 0); C = []; a = np.ones(17, np.float32)
        for i in np.random.default_rng([900050, ord(s)]).permutation(np.flatnonzero(sel))[:60]: x = np.moveaxis(S.x(i)[1], 0, -1).astype(np.float32); wf, wb = edges(S.sd[i], q); C.append((x, core(S.sd[i]), I.look(x, wf, 0 * wb, dict(q, s=np.ones(17, np.float32)), N['p'], N['q'], N['r'], N['b']), wb[..., None] * q['d'], lf[i, 1]))
        for _ in range(5):
            g = np.mean([.5 * np.log((((y := np.clip(np.rint(x + Y * a + W), 0, 255)) - P.G(y, 2.))[m] ** 2).mean(0)) - l0 for x, m, Y, W, l0 in C], 0); a = np.clip(a * np.clip((t + .01) / (g + .01), .5, 2), 0, 3).astype(np.float32)
        a[:2] = 0; T['s'] = a.round(4).tolist(); json.dump(T, open(fn(f), 'w'), indent=1); print(s, f, 'miss before the last step', abs(g - t).max().round(4), 's', a.round(2), flush=True)
else:
    n, w0, nw = map(int, sys.argv[5:8]); J = np.sort(np.random.default_rng([900020, ord(s)]).permutation(S.n)[:n])[w0::nw]; md = {f: hashlib.md5(open(fn(f), 'rb').read()).hexdigest() for f in '01'}; X = []
    for i in J: f = '0' if S.fit[i] else '1'; t, q = I.table(fn(f), md[f]); q = dict(q, wb_px=t['wb_px'], wb_w=t['wb_w']); sp = t['spread']; z = np.random.default_rng([900060, ord(s), int(i)]).standard_normal(4); ln = lambda k, v: float(np.exp(sp.get(k, 0.) * v - .5 * sp.get(k, 0.) ** 2)); B = S.x(i)[1]; x = np.moveaxis(B, 0, -1).astype(np.float32); y = np.rint(x + I.look(x, *edges(S.sd[i], q), q, t['p'], t['q'], t['r'], np.asarray(t['b'], np.float32) + sp.get('b', 0.) * z[3], ln('F', z[0]), ln('d', z[1]), sp.get('z', 0.) * z[2])); X.append(np.moveaxis(np.clip(y, 0, 255), -1, 0).astype(np.uint8))
    np.savez(f'{HERE}/out/P{tag}_{s}_{w0}.npz', idx=J, X=np.stack(X)); print(s, 'painted', len(J))
