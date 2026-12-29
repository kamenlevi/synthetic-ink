""""""
import sys, os, time, json; av = sys.argv[1:]; sys.argv = ['x']
H3 = 'LABS/learned3'; M = 'LABS/match'; sys.path.insert(0, f'{M}/code'); sys.path.insert(0, f'{H3}/code')
import numpy as np, cv2; cv2.setNumThreads(1); from scipy import fft as sf
GRID = ('0', '0.25', '0.5', '0.75', '1'); c = slice(16, 112); G2 = lambda a: cv2.GaussianBlur(a, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101)
def redraw(x, g):
    """x (H, W, 17) float32 -> made-up papyrus with the same means, band strengths and layer links: all Fourier phases turned by one random field. The picture's jump at its border is taken off first (Moisan's periodic part), or it would show up as fine lines"""
    H, W, _ = x.shape; m = x.mean((0, 1)); u = x - m; v = np.zeros_like(u); d = u[-1] - u[0]; v[0] += d; v[-1] -= d; e = u[:, -1] - u[:, 0]; v[:, 0] += e; v[:, -1] -= e
    q = 2 * np.cos(2 * np.pi * np.arange(H) / H)[:, None] + 2 * np.cos(2 * np.pi * np.arange(W // 2 + 1) / W)[None] - 4; q[0, 0] = 1; s = sf.rfft2(v, axes=(0, 1)) / q[..., None].astype(np.float32); s[0, 0] = 0; n = sf.rfft2(g.standard_normal((H, W)).astype(np.float32)); n /= np.maximum(np.abs(n), 1e-9); return sf.irfft2((sf.rfft2(u, axes=(0, 1)) - s) * n[..., None], s=(H, W), axes=(0, 1)).astype(np.float32) + m
def mirror(x, g):
    k = int(g.integers(1, 4)); y = x[:, ::-1] if k & 1 else x; y = y[::-1] if k & 2 else y; dy, dx = (int(v) for v in g.integers(-40, 41, 2)); return np.ascontiguousarray(np.pad(y, ((40, 40), (40, 40), (0, 0)), 'reflect')[40 + dy:40 + dy + x.shape[0], 40 + dx:40 + dx + x.shape[1]])
KIND = 'mirror' if av and av[-1] == 'mirror' else ''; av = [a for a in av if a != 'mirror']; TG = '2' if KIND else ''
class Ink:
    """version 9 taken apart: detail, brightness, and the same formula's detail on made-up papyrus"""
    def __init__(s, side):
        from base import Side; import clearink9 as I; s.I, s.S, s.side = I, Side(side), side; s.T = {h: json.load(open(f'{M}/out/T11_{side}_{h}.json')) for h in '01'}; s.Q = {h: {k: np.asarray(s.T[h][k], np.float32) for k in ('g', 'h', 's', 'd', 'ref0', 'wf_px', 'wf_w')} for h in '01'}
    def parts(s, i, k=0, h=None):
        S, h = s.S, h or ('0' if s.S.fit[i] else '1'); t, q = s.T[h], s.Q[h]; X = S.x(i); sd = S.sd[i]; x = np.moveaxis(X[1], 0, -1).astype(np.float32); wf, wb = np.interp(sd, t['wf_px'], t['wf_w']).astype(np.float32), np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32); z = np.random.default_rng([900060, ord(s.side), i]).standard_normal(4); e = t['spread']; ln = lambda n, v: float(np.exp(e.get(n, 0.) * v - .5 * e.get(n, 0.) ** 2)); b = np.asarray(t['b'], np.float32) + e.get('b', 0.) * z[3]; L = lambda y, w, Q: s.I.look(y, wf, w, Q, t['p'], t['q'], t['r'], b, ln('F', z[0]), ln('d', z[1]), e.get('z', 0.) * z[2]); q0 = dict(q, d=0 * q['d']); D = L(x, 0 * wb, q0); return x, D, L(x, wb, dict(q, s=0 * q['s'])), L((mirror if KIND else redraw)(x, np.random.default_rng([918000, ord(s.side), i, k])), 0 * wb, q0), X[0]
def fine(y, m): f = y - G2(y); return .5 * np.log((f[m] ** 2).mean(0) + 1e-3)
def sample(K, h):
    from base import core; S = K.S; J = np.random.default_rng([918100, ord(K.side)]).permutation(np.flatnonzero(~S.fit if h == '0' else S.fit))[:60]; P = []
    for i in J: x, D, B, N, _ = K.parts(i, h=h); P.append((x[c, c], D[c, c], B[c, c], N[c, c], core(S.sd[i])[c, c]))
    return P
def solve(P, a):
    """c per layer, on 60 letters of the half that the table was solved on, so that the mean fine strength equals version 9's"""
    if a == 0: return np.zeros(17, np.float32), 0.
    F = lambda f: np.mean([fine(np.clip(np.rint(f(p)), 0, 255), p[4]) for p in P], 0); t = F(lambda p: p[0] + p[1] + p[2]); lo = F(lambda p: p[0] + (1 - a) * p[1] + p[2]); k = np.full(17, a + .5, np.float32)
    for _ in range(6): q = F(lambda p: p[0] + (1 - a) * p[1] + p[2] + k * p[3]); r = (np.exp(2 * t) - np.exp(2 * lo)) / np.maximum(np.exp(2 * q) - np.exp(2 * lo), 1e-3); k = np.clip(k * np.sqrt(np.clip(r, .25, 4)), 0, 6)
    return k.astype(np.float32), float(np.abs(F(lambda p: p[0] + (1 - a) * p[1] + p[2] + k * p[3]) - t).max())
def make(side, w=0, nw=1):
    """all settings in one pass over letters w, w + nw, ... (each letter's parts are made once)"""
    import torch, l3; torch.set_num_threads(1); from base import core; t0 = time.time(); K = Ink(side); f = f'{H3}/big/GC{TG}_{side}.npz'
    if not os.path.exists(f): P = {h: sample(K, h) for h in '01'}; C = {t: [solve(P[h], float(t)) for h in '01'] for t in GRID}; np.savez(f, **{t: np.stack([q[0] for q in v]) for t, v in C.items()}, miss=np.array([[q[1] for q in v] for v in C.values()])); P = None; print(side, 'strength missed by at most', max(q[1] for v in C.values() for q in v), f'{time.time() - t0:.0f} s', flush=True)
    C = dict(np.load(f)); T = GRID + ('strong',); O = {t: [] for t in T + ('real', 'host')}; I = np.arange(K.S.n)[w::nw]; buf = []
    with torch.no_grad():
        for n, i in enumerate(I):
            x, D, B, N, r = K.parts(i); h = 0 if K.S.fit[i] else 1; Y = [np.clip(np.rint(x + (1 - a) * D + B + g * C[t][h] * N), 0, 255) for t, a, g in [(t, float(t), 1.) for t in GRID] + [('1', 1., 2.)]] + [np.moveaxis(r, 0, -1).astype(np.float32), x]; m = torch.from_numpy(core(K.S.sd[i])[c, c].astype(np.float32)).expand(len(Y), 96, 96); q = l3.measures(torch.from_numpy(np.stack([np.moveaxis(y[c, c], -1, 0) for y in Y])), m).numpy(); [O[t].append(v) for t, v in zip(O, q)]
    np.savez(f'{H3}/big/GN{TG}_{side}_{w}of{nw}.npz', idx=I, place=K.S.place[I], fit=K.S.fit[I], **{t: np.stack(v) for t, v in O.items()}); print(side, w, len(I), f'{time.time() - t0:.0f} s', flush=True)
def load(side):
    import glob; p = [np.load(q) for q in sorted(glob.glob(f'{H3}/big/GN{TG}_{side}_*of*.npz'))]; z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; o = np.argsort(z['idx']); assert (z['idx'][o] == np.arange(len(o))).all(); return {k: v[o] for k, v in z.items()}
def mine(n):
    """my own judge.py / judge2.py by path: lab fine's folder has files of the same names"""
    import importlib.util as U
    for k in ('judge', n):
        if k not in sys.modules or not sys.modules[k].__file__.startswith(H3): sp = U.spec_from_file_location(k, f'{H3}/code/{k}.py'); m = U.module_from_spec(sp); sys.modules[k] = m; a, sys.argv = sys.argv, ['x', 'x']; sp.loader.exec_module(m); sys.argv = a
    return sys.modules[n]
def scores(F0, F1, sdref, pl):
    """judge2's ridge judge with squares added -> (n, 2)"""
    judge = mine('judge2').judge; m, s = np.median(sdref, 0), sdref.std(0) + 1e-6; Z = [np.clip((f - m) / s, -4, 4).astype(np.float64) for f in (F0, F1)]; Z = [np.concatenate([z, z * z], 1) for z in Z]; q = np.concatenate(Z); mu = q.mean(0); q = q - mu; e, U = np.linalg.eigh(q.T @ q / len(q)); return judge((Z[0] - mu) @ U[:, -200:], (Z[1] - mu) @ U[:, -200:], pl)[0]
def read(side):
    auc = mine('judge').auc; z = load(side); Z = GRID + ('strong',); pl, fit = z['place'], z['fit']; E = {t: scores(z[t], z['real'], z['host'], pl) for t in Z}; u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng([918200, ord(side)]); W = np.stack([np.ones(len(u))] + [np.bincount(g.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)])[:, ix]
    A = lambda t, s: auc(np.r_[E[t][s, 0], E[t][s, 1]], np.r_[np.zeros(s.sum()), np.ones(s.sum())], np.concatenate([W[:, s], W[:, s]], 1)); al = np.ones(len(pl), bool); v = {t: A(t, al) for t in Z}; ci = lambda q: '%+.3f [%+.3f, %+.3f]' % (q[0], *np.nanquantile(q[1:], [.025, .975]))
    for t in Z: print(f'side {side} a {t:6s} REAL AGAINST PAINT', ci(v[t]), '| gain over a = 0', ci(v['0'] - v[t]))
    pc = v['strong'][0] - v['0'][0]; G = []
    for h in (fit, ~fit):
        s = {t: A(t, h)[0] for t in GRID}; b = min(s.values()); t = next(t for t in GRID if s[t] <= b + .005); q = A('0', ~h) - A(t, ~h); G.append(q); print(f'  chosen on one half: a = {t}', {k: round(float(x), 3) for k, x in s.items()}, '| gain on the other half', ci(q))
    m = (G[0] + G[1]) / 2; lo, hi = np.nanquantile(m[1:], [.025, .975]); w = 'NO WORD (judge blind to grain)' if pc < .05 else 'BETTER' if m[0] >= .02 and lo > 0 else 'WORSE' if hi < 0 else 'EVEN' if lo > -.02 else 'UNCLEAR'
    q = v['0'] - v['0.25']; l2, h2 = np.nanquantile(q[1:], [.025, .975]); print('  the test page word:' if KIND else '  (a = .25 alone:)', 'NO WORD' if pc < .05 else 'FOLLOWS THE SPOT' if h2 < 0 else 'FREE VARIETY' if l2 > -.02 else 'UNCLEAR'); print(f'  positive control: +{pc:.3f} (bar .05) | mean gain', ci(m), '|', w)
def vary(side):
    from base import core; K = Ink(side); g = np.random.default_rng([918300, ord(side)]); J = g.permutation(K.S.n)[:40]; C = np.load(f'{H3}/big/GC{TG}_{side}.npz'); o = {t: [] for t in GRID}
    for i in J:
        p = [K.parts(i, k) for k in (1, 2)]; m = core(K.S.sd[i])
        for t in GRID: a = float(t); k = C[t][0 if K.S.fit[i] else 1]; d = [((1 - a) * q[1] + k * q[3])[m][:, 8:13] for q in p]; d = [v - v.mean(0) for v in d]; o[t].append((d[0] * d[1]).sum() / np.sqrt((d[0] ** 2).sum() * (d[1] ** 2).sum()))
    print(f'side {side}, same spot, two random numbers, correlation of the added detail (layers 8-12), median of 40:', {t: round(float(np.median(v)), 2) for t, v in o.items()})
def test():
    r = []; K = Ink('A'); g = np.random.default_rng(3); x, D, B, N, R = K.parts(5); y = redraw(x, g); f = lambda a: a - G2(a); r.append(('redraw: fine strength per layer within 6 %', np.abs(f(y).std((0, 1)) / f(x).std((0, 1)) - 1).max() < .06)); l = lambda a: np.array([np.corrcoef(f(a)[..., j].ravel(), f(a)[..., j + 1].ravel())[0, 1] for j in range(16)]); r.append((f'redraw: layer links within .04 ({np.abs(l(x) - l(y)).max():.3f})', np.abs(l(x) - l(y)).max() < .04)); q = [np.corrcoef(f(x).ravel(), f(redraw(x, np.random.default_rng(k))).ravel())[0, 1] for k in range(30)]; r.append((f'redraw: no trace of the spot itself: 30 draws, mean correlation {np.mean(q):+.3f}, sd {np.std(q):.3f} (all layers share one draw, so single draws scatter)', abs(np.mean(q)) < 3 * np.std(q) / 30 ** .5 and np.std(q) < .05)); y = mirror(x, np.random.default_rng(1)); w = np.stack([f(mirror(x, np.random.default_rng(k))).std((0, 1)) / f(x).std((0, 1)) - 1 for k in range(30)]); r.append((f'mirror: fine strength per layer, 30 draws: mean off by at most {np.abs(w.mean(0)).max():.3f}, single draws by up to {np.abs(w).max():.3f} (a moved spot shows other px, mirrored ones twice)', np.abs(w.mean(0)).max() < .06)); q = [np.corrcoef(f(x).ravel(), f(mirror(x, np.random.default_rng(k))).ravel())[0, 1] for k in range(30)]; r.append((f'mirror: not lined up with the spot: mean correlation {np.mean(q):+.3f}, largest {np.max(q):.3f}', abs(np.mean(q)) < .03 and np.max(q) < .2)); P = np.load(f'{M}/out/P11_A_0.npz', mmap_mode='r'); j = list(P['idx']).index(5); e = np.abs(np.clip(np.rint(x + D + B), 0, 255) - np.moveaxis(P['X'][j], 0, -1)); r.append((f'a = 0 is version 9 (largest difference {e.max():.0f} grey)', e.max() <= 1)); r.append(('grain keeps inside the stroke\'s edge curve', not N[K.S.sd[5] >= 11].any()))
    for n, k in r: print('PASS' if k else 'FAIL', n)
if __name__ == '__main__': dict(make=lambda: make(av[1], *map(int, av[2:4])), read=lambda: read(av[1]), vary=lambda: vary(av[1]), test=test)[av[0]]()
